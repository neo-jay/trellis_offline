"""Unified CLI for the DOM + DSM LoD-2 reconstruction, matching the interface
conventions used by reconstruct_cli.py and mesh_text_edit.py.

Inputs are an orthophoto (DOM), a height raster (DSM) and an optional building
mask. Everything runs in the TRELLIS base environment: sat2lod2_compat installs
the in-process shims for numpy/PyQt5/trimesh, and no upstream source file is
modified on disk.

Exit codes follow the document's convention:
    0  success
    1  path or output directory validation failed
    2  command line parsing failed
    3  input raster invalid / unreadable
    4  runtime environment check failed
    9  reconstruction or export failed
"""

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def fail(code, message):
    print(f"[FAIL] {message}", file=sys.stderr, flush=True)
    sys.exit(code)


def parse_args():
    ap = argparse.ArgumentParser(
        description="Reconstruct LoD-2 building models from a DOM + DSM pair.")
    ap.add_argument("--dom", required=True,
                    help="orthophoto GeoTIFF (RGB); a matching .tfw is written if absent")
    ap.add_argument("--dsm", required=True,
                    help="height GeoTIFF (float32), same grid as the orthophoto")
    ap.add_argument("--output-dir", required=True,
                    help="new or empty directory for all results")
    ap.add_argument("--building-mask", default=None,
                    help="optional 0/255 PNG/SHP mask; derived from DOM+DSM when omitted")
    ap.add_argument("--length-px", type=int, default=45,
                    help="upstream Tl in pixels (default 45)")
    ap.add_argument("--workers", type=int, default=1,
                    help="process count, 1..4 (default 1)")
    ap.add_argument("--roof-only", action="store_true",
                    help="skip the wall mesh and keep only the roof model")
    return ap.parse_args()


def validate_inputs(dom, dsm):
    for path, label in ((dom, "DOM"), (dsm, "DSM")):
        if not Path(path).is_file():
            fail(3, f"{label} raster not found: {path}")
    try:
        import numpy as np
        import rasterio
    except ImportError as exc:
        fail(4, f"rasterio/numpy not importable: {exc}")
    try:
        with rasterio.open(dom) as src_dom, rasterio.open(dsm) as src_dsm:
            if src_dom.crs and src_dsm.crs and str(src_dom.crs) != str(src_dsm.crs):
                fail(3, f"DOM/DSM CRS differ: {src_dom.crs} vs {src_dsm.crs}")
            if src_dom.shape != src_dsm.shape:
                fail(3, f"DOM/DSM size differ: {src_dom.shape} vs {src_dsm.shape}")
            if src_dom.count < 3:
                fail(3, f"DOM must have at least 3 bands, found {src_dom.count}")
            transform = src_dom.transform
            data = src_dsm.read(1)
    except Exception as exc:  # noqa: BLE001
        fail(3, f"raster unreadable: {exc}")
    values = data[np.isfinite(data)]
    if values.size == 0:
        fail(3, "DSM contains no valid elevation value")
    if not (-100 < float(values.min()) < float(values.max()) < 1000):
        fail(3, f"DSM elevation out of expected range: {values.min():.1f}..{values.max():.1f}")
    return transform


def write_tfw(dom, transform):
    """Upstream looks for <dom>.tfw next to the orthophoto."""
    tfw = Path(str(dom).replace(".tif", ".tfw"))
    if tfw.is_file():
        return tfw
    # world file order: A, D, B, E, C, F (pixel centre of the upper-left cell)
    a, b, c = transform.a, transform.b, transform.c
    d, e, f = transform.d, transform.e, transform.f
    cx = a * 0.5 + b * 0.5 + c
    cy = d * 0.5 + e * 0.5 + f
    tfw.write_text("".join(f"{v:.9f}\n" for v in (a, d, b, e, cx, cy)))
    print(f"[info] wrote world file {tfw}", flush=True)
    return tfw


def derive_mask(dom, dsm, out_png):
    """Same thresholds as the Potsdam experiment: height above ground + green removal."""
    import cv2
    import numpy as np
    import rasterio
    from scipy import ndimage as ndi

    PARAMS = {"ground_opening_m": 28, "ground_smoothing_sigma_m": 1,
              "min_above_ground_m": 2.35, "remove_green_exg_above": .115,
              "closing_radius_m": .45, "min_component_area_m2": 13.,
              "max_filled_hole_area_m2": 12.}

    def odd(n):
        return int(n) // 2 * 2 + 1

    with rasterio.open(dom) as src_dom, rasterio.open(dsm) as src_dsm:
        rgb = src_dom.read((1, 2, 3)).transpose(1, 2, 0).astype(np.float32)
        z = src_dsm.read(1).astype(np.float32)
        gsd = abs(src_dom.transform.a) or 0.1
        z = np.where(np.isfinite(z), z, np.nanmin(z))
        gsd_eff = max(gsd, 1e-6)

    ground = ndi.grey_opening(z, size=odd(PARAMS["ground_opening_m"] / gsd_eff), mode="nearest")
    ground = ndi.gaussian_filter(ground, PARAMS["ground_smoothing_sigma_m"] / gsd_eff, mode="nearest")
    height = z - ground
    R, G, B = np.moveaxis(rgb + 1., -1, 0)
    excess = (2 * G - R - B) / (R + G + B)
    candidate = (height >= PARAMS["min_above_ground_m"]) & (excess < PARAMS["remove_green_exg_above"])
    k = odd(2 * PARAMS["closing_radius_m"] / gsd_eff)
    closed = cv2.morphologyEx(candidate.astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    structure = np.ones((3, 3), dtype=np.uint8)
    labels, _ = ndi.label(closed, structure=structure)
    size = np.bincount(labels.ravel())
    keep = size >= max(1, int(np.ceil(PARAMS["min_component_area_m2"] / (gsd_eff * gsd_eff))))
    keep[0] = False
    out = keep[labels]
    holes = ndi.binary_fill_holes(out) & ~out
    hl, _ = ndi.label(holes, structure=structure)
    hs = np.bincount(hl.ravel())
    fill = hs <= max(1, int(np.floor(PARAMS["max_filled_hole_area_m2"] / (gsd_eff * gsd_eff))))
    fill[0] = False
    mask = (out | fill[hl]).astype(np.uint8) * 255
    from PIL import Image
    Image.fromarray(mask).save(out_png)
    covered = float((mask > 0).mean())
    print(f"[info] derived building mask, coverage {covered*100:.1f}% -> {out_png}", flush=True)
    return out_png, covered


def main():
    args = parse_args()

    dom = str(Path(args.dom).resolve())
    dsm = str(Path(args.dsm).resolve())
    out_dir = Path(args.output_dir).resolve()

    # --- 1. output directory
    if out_dir.exists() and any(out_dir.iterdir()):
        fail(1, f"output directory is not empty: {out_dir}")
    if out_dir.exists() and not out_dir.is_dir():
        fail(1, f"output path is not a directory: {out_dir}")

    transform = validate_inputs(dom, dsm)
    if not 1 <= args.workers <= 4:
        fail(2, "--workers must be between 1 and 4")
    if args.length_px <= 0:
        fail(2, "--length-px must be positive")

    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "log"
    work = out_dir / "log" / "work"
    work.mkdir(parents=True, exist_ok=True)

    # --- 2. stage inputs where upstream expects them
    try:
        shutil.copy2(dom, work / "dom.tif")
        shutil.copy2(dsm, work / "dsm.tif")
        write_tfw(str(work / "dom.tif"), transform)
        if args.building_mask:
            mask_src = Path(args.building_mask)
            if not mask_src.is_file():
                fail(3, f"building mask not found: {mask_src}")
            shutil.copy2(mask_src, work / "building_mask.png")
            shutil.copy2(mask_src, out_dir / "building_mask.png")
            mask_name = "building_mask.png"
            coverage = None
        else:
            derive_mask(str(work / "dom.tif"), str(work / "dsm.tif"),
                        str(work / "auto_building_mask.png"))
            shutil.copy2(work / "auto_building_mask.png", out_dir / "building_mask.png")
            mask_name = "auto_building_mask.png"
            coverage = None
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        fail(3, f"failed while preparing inputs: {exc}")

    # --- 3. environment + reconstruction
    try:
        import sat2lod2_compat
        sat2lod2_compat.install_all(ROOT / "source" / "SAT2LoD2" / "code")
        sys.path[:0] = [str(ROOT / "source" / "SAT2LoD2" / "code"),
                        str(ROOT / "source" / "mit_semseg_upstream")]
        import cv2
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
        from SAT2LoD2 import Ui_MainWindow
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        fail(4, f"cannot import the reconstruction module: {exc}")

    import json as _json
    record = {
        "upstream_commit": "dc85a9785713e7fe411f71514c4fc17ba6c9fd00",
        "upstream_code_modified": False,
        "environment": "TRELLIS base (/root/miniconda3)",
        "workers": args.workers,
        "reconstruction_parameters": {"Tl_px": args.length_px, "Td_RGB": 10,
                                      "Th1_m": 0.5, "Th2_m": 0.1},
        "inputs": {"dom": dom, "dsm": dsm, "building_mask": mask_name},
        "roof_only": bool(args.roof_only),
    }
    (out_dir / "invocation.json").write_text(_json.dumps(record, indent=2) + "\n")

    started = time.monotonic()
    window = Ui_MainWindow()
    cwd = os.getcwd()
    os.chdir(ROOT / "source" / "SAT2LoD2" / "code")
    try:
        window.run_fit_main(str(work / "dsm.tif"), str(work / "dom.tif"),
                            str(work / mask_name), "none", str(out_dir),
                            args.length_px, 10, 0.5, 0.1)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        record.update(status="failed", error=str(exc),
                      elapsed_seconds=round(time.monotonic() - started, 3))
        (out_dir / "invocation.json").write_text(_json.dumps(record, indent=2) + "\n")
        fail(9, f"reconstruction failed: {exc}")
    finally:
        os.chdir(cwd)

    elapsed = round(time.monotonic() - started, 3)

    # --- 4. required outputs
    required = ["building_model.obj", "building_model.mtl", "model_texture.jpg",
                "building_3dmodel.json"]
    missing = [n for n in required
               if not ((out_dir / n).is_file() and (out_dir / n).stat().st_size > 0)]
    if missing:
        record.update(status="failed", error=f"missing outputs: {missing}", elapsed_seconds=elapsed)
        (out_dir / "invocation.json").write_text(_json.dumps(record, indent=2) + "\n")
        fail(9, f"reconstruction did not produce: {missing}")

    if args.roof_only:
        for name in ("building_model.obj", "building_model.mtl", "model_texture.jpg"):
            p = out_dir / name
            if p.is_file():
                p.unlink()

    faces = None
    try:
        with open(out_dir / "building_model.obj", encoding="utf-8", errors="replace") as fh:
            faces = sum(1 for line in fh if line.startswith("f "))
    except Exception:  # noqa: BLE001
        pass

    record.update(status="ok", elapsed_seconds=elapsed, faces=faces)
    (out_dir / "invocation.json").write_text(_json.dumps(record, indent=2) + "\n")

    summary = {
        "status": "ok",
        "code": 0,
        "message": "LoD-2 building reconstruction complete",
        "elapsed_seconds": elapsed,
        "obj_path": str(out_dir / "building_model.obj"),
        "roof_obj_path": str(out_dir / "building_model_roof.obj"),
        "texture_path": str(out_dir / "model_texture.jpg"),
        "model_json_path": str(out_dir / "building_3dmodel.json"),
        "faces": faces,
    }
    (out_dir / "run_summary.json").write_text(_json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
