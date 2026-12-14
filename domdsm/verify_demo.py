"""Create a small synthetic raster pair and check the delivered 3D scene."""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
import trimesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    case = parser.parse_args().directory.resolve()
    case.mkdir(parents=True, exist_ok=False)
    rows, cols = np.indices((320, 320))
    building = (rows >= 90) & (rows < 230) & (cols >= 70) & (cols < 250)
    rgb = np.full((3, 320, 320), 90, dtype=np.uint8)
    rgb[:, building] = np.array([[185], [120], [94]])
    surface = np.full((320, 320), 40, dtype=np.float32)
    surface[building] = 52 - np.abs(rows[building] - 160) * 0.05
    for name, pixels in [("dom.tif", rgb), ("dsm.tif", surface[None])]:
        with rasterio.open(case / name, "w", driver="GTiff", count=len(pixels),
                           width=320, height=320, dtype=pixels.dtype, crs="EPSG:32633",
                           transform=from_origin(367000, 5808000, 0.1, 0.1)) as dst:
            dst.write(pixels)
    output = case / "results"
    cli = Path(__file__).with_name("dom_dsm_reconstruct_cli.py")
    subprocess.run([sys.executable, str(cli), "--scene", "--dom", str(case / "dom.tif"),
                    "--dsm", str(case / "dsm.tif"), "--output-dir", str(output)], check=True)
    scene = trimesh.load(output / "scene.glb", force="scene", process=False)
    if set(scene.geometry) != {"terrain", "buildings"}:
        raise RuntimeError("Expected terrain and buildings")
    for mesh in scene.geometry.values():
        if not len(mesh.faces) or mesh.visual.material.baseColorTexture is None:
            raise RuntimeError("Empty geometry or missing texture")
    bounds = scene.geometry["buildings"].bounds
    if bounds.min() < -1 or bounds[:, [0, 2]].max() > 33 or not np.isfinite(bounds).all():
        raise RuntimeError(f"Unexpected local building bounds: {bounds}")
    print("PASS", output / "scene.glb")


if __name__ == "__main__":
    main()
