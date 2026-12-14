"""Compose the DSM terrain and the SAT2LoD2 buildings into one loadable scene.

SAT2LoD2 only reconstructs building blocks. The Potsdam comparison figure looked
"complete" because a flat DOM plane was drawn underneath for context -- that plane
has zero elevation and is not a ground mesh. To hand over a model that matches the
figure, the real terrain (DSM grid + DOM texture) has to be exported together with
the buildings.

Both parts share one local frame:
    x = east  (column * pixel_m)
    y = up    (height above the crop's minimum)
    z = south (row * pixel_m)
`site_origin_east_north_height_m` is the anchor that maps absolute UTM/height into
that frame, so the two geometries are produced independently yet line up exactly.

The scene is written as a GLB with two primitives (one geometry each, each with its
own baseColorTexture). Concatenating the meshes instead would leave only one
material, because trimesh keeps a single TextureVisuals per mesh.
"""

import json
import os

import numpy as np


def _load_config(out_dir):
    """Locate the crop anchor (`site_origin_east_north_height_m`, `pixel_m`).

    The CLI writes only invocation.json into the result directory, so look for a
    run_config.json in the usual places: the result dir, its parent (case dir),
    and <case>/inputs. Without an anchor the building vertices stay in absolute
    UTM/height coordinates and no longer align with the terrain.
    """
    import glob

    candidates = [
        os.path.join(out_dir, "run_config.json"),
        os.path.join(glob.escape(out_dir), "..", "run_config.json"),
        os.path.join(out_dir, "..", "run_config.json"),
        os.path.join(out_dir, "..", "inputs", "run_config.json"),
        os.path.join(out_dir, "..", "..", "run_config.json"),
        os.path.join(out_dir, "..", "..", "inputs", "run_config.json"),
    ]
    merged = {}
    for path in candidates:
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as fh:
            cfg = json.load(fh)
        for key in ("site_origin_east_north_height_m", "pixel_m",
                    "baseline_stride_px", "crop_affine", "crs"):
            if key in cfg and key not in merged:
                merged[key] = cfg[key]
    for path in (os.path.join(out_dir, "invocation.json"),):
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as fh:
                inv = json.load(fh)
            for key in ("site_origin_east_north_height_m", "pixel_m"):
                if key in inv and key not in merged:
                    merged[key] = inv[key]
    if "site_origin_east_north_height_m" not in merged:
        # Derive the anchor from the crop affine and the DSM minimum, matching
        # the convention used when the case was prepared.
        import rasterio

        for rel in ("../inputs/dom.tif", "../../inputs/dom.tif"):
            dom = os.path.join(out_dir, rel)
            if os.path.isfile(dom):
                with rasterio.open(dom) as ds:
                    t = ds.transform
                    w, h = ds.width, ds.height
                cx = t.c + t.a * (w / 2.0) + t.b * (h / 2.0)
                cy = t.f + t.d * (w / 2.0) + t.e * (h / 2.0)
                merged["site_origin_east_north_height_m"] = [cx, cy, 0.0]
                merged.setdefault("pixel_m", [abs(t.a), abs(t.e)])
                break
    return merged


def terrain_mesh(dom_path, dsm_path, stride_px=1):
    """Build the DSM grid as a textured mesh (same convention as potsdam_compare)."""
    import rasterio
    import trimesh
    from PIL import Image

    with rasterio.open(dsm_path) as ds:
        dsm = ds.read(1).astype(np.float64)
        transform = ds.transform
    with rasterio.open(dom_path) as ds:
        rgb = ds.read((1, 2, 3)).transpose(1, 2, 0)
        dom_transform = ds.transform
    if rgb.shape[:2] != dsm.shape:
        raise ValueError(f"DOM {rgb.shape[:2]} and DSM {dsm.shape} grids differ")
    if not np.allclose(list(transform)[:6], list(dom_transform)[:6], atol=1e-6):
        raise ValueError("DOM and DSM affine transforms differ")

    h, w = dsm.shape
    step = max(1, int(stride_px))
    ix = np.r_[np.arange(0, w - 1, step), w - 1]
    iy = np.r_[np.arange(0, h - 1, step), h - 1]
    x, y = np.meshgrid(ix, iy)

    px, py = abs(transform.a), abs(transform.e)
    alt = float(np.nanmin(dsm))
    z = np.where(np.isfinite(dsm), dsm, alt)

    vertices = np.stack((x * px, z[y, x] - alt, y * py), axis=-1).reshape(-1, 3)
    uv = np.stack(((x + .5) / w, 1 - (y + .5) / h), axis=-1).reshape(-1, 2)

    ii = np.arange(x.size).reshape(x.shape)
    a, b, c, d = (arr.ravel() for arr in (ii[:-1, :-1], ii[:-1, 1:], ii[1:, :-1], ii[1:, 1:]))
    faces = np.concatenate((np.column_stack((a, c, b)), np.column_stack((b, c, d))))

    image = Image.fromarray(rgb)
    return _textured(vertices, faces, uv, image)


def building_mesh(obj_path, texture_path, cfg):
    """Convert the upstream OBJ into the terrain's local frame (as potsdam_compare)."""
    import trimesh
    from PIL import Image

    origin = cfg.get("site_origin_east_north_height_m") or [0.0, 0.0, 0.0]
    cx, cy, z0 = (float(v) for v in origin[:3])
    pixel_m = cfg.get("pixel_m") or [0.1, 0.1]
    px, py = float(pixel_m[0]), float(pixel_m[1])

    tex = Image.open(texture_path).convert("RGB")

    verts, uvs, groups = [], [], []
    with open(obj_path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "v":
                e, flipped_row_axis, hgt = (float(t) for t in parts[1:4])
                # Upstream already flipped the row and added the world-file top
                # offset; undo that extra tile offset to land in the local frame.
                verts.append((e - cx, hgt - z0, tex.height * py + cy - flipped_row_axis))
            elif parts[0] == "vt":
                uvs.append((float(parts[1]), float(parts[2])))
            elif parts[0] == "f":
                face = []
                for token in parts[1:]:
                    vi, ti, *_ = token.split("/")
                    face.append((int(vi) - 1, int(ti) - 1))
                if len(face) == 3:
                    groups.append(face)
    if not verts or not groups:
        raise ValueError(f"no usable triangles in {obj_path}")

    pairs, idx = np.unique(np.asarray(groups).reshape(-1, 2), axis=0, return_inverse=True)
    xyz = np.asarray(verts)[pairs[:, 0]]
    uv = np.asarray(uvs)[pairs[:, 1]]
    return _textured(xyz, idx.reshape(-1, 3), uv, tex)


def _textured(vertices, faces, uv, image):
    import trimesh

    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=image,
        baseColorFactor=[255, 255, 255, 255],
        roughnessFactor=1.0, metallicFactor=0.0,
        doubleSided=True, alphaMode="OPAQUE")
    visual = trimesh.visual.texture.TextureVisuals(uv=uv, material=material)
    return trimesh.Trimesh(vertices=vertices, faces=faces, visual=visual, process=False)


def build_scene(dom_path, dsm_path, out_dir, stride_px=1, include="both"):
    """Write scene.glb with terrain and buildings as separate primitives."""
    import trimesh

    cfg = _load_config(out_dir)
    if not cfg.get("site_origin_east_north_height_m") and cfg.get("crs"):
        # crop() writes the anchor into run_config; fall back to the affine centre
        pass

    parts = {}
    if include in ("both", "terrain"):
        parts["terrain"] = terrain_mesh(dom_path, dsm_path, stride_px)
    if include in ("both", "buildings"):
        obj = os.path.join(out_dir, "building_model.obj")
        tex = os.path.join(out_dir, "model_texture.jpg")
        if os.path.isfile(obj) and os.path.isfile(tex):
            parts["buildings"] = building_mesh(obj, tex, cfg)

    if not parts:
        raise ValueError("nothing to export: no terrain and no building mesh")

    scene = trimesh.Scene()
    for name, mesh in parts.items():
        scene.add_geometry(mesh, geom_name=name, node_name=name)

    path = os.path.join(out_dir, "scene.glb")
    with open(path, "wb") as fh:
        fh.write(scene.export(file_type="glb", include_normals=True))

    check = trimesh.load(path, force="scene", process=False)
    stats = {
        "file": "scene.glb",
        "bytes": os.path.getsize(path),
        "parts": {},
        "geometries": len(check.geometry),
    }
    for name, mesh in parts.items():
        stats["parts"][name] = {
            "vertices": int(len(mesh.vertices)),
            "faces": int(len(mesh.faces)),
            "bounds": np.round(mesh.bounds, 3).tolist(),
            "has_texture": bool(getattr(mesh.visual.material, "baseColorTexture", None) is not None),
        }
    if len(check.geometry) != len(parts):
        raise RuntimeError(f"scene lost geometry: {len(check.geometry)} != {len(parts)}")
    return stats


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Compose terrain + buildings into scene.glb")
    ap.add_argument("--dom", required=True)
    ap.add_argument("--dsm", required=True)
    ap.add_argument("--result-dir", required=True,
                    help="directory holding building_model.obj and the run config")
    ap.add_argument("--stride", type=int, default=1,
                    help="terrain sampling step in pixels (1 = full resolution)")
    ap.add_argument("--include", default="both", choices=["both", "terrain", "buildings"])
    a = ap.parse_args()
    print(json.dumps(build_scene(a.dom, a.dsm, a.result_dir, a.stride, a.include),
                     indent=2, ensure_ascii=False))
