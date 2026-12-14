"""Drop-in replacement for the pyrender-based rendering in potsdam_compare.py.

Public API mirrors the names used by the experiment scripts so the call sites can
switch with a single import:

    render_view(renderer_like, meshes, ref_mesh, yaw, gray) -> PIL.Image
    OffscreenRenderer(width, height) -> object with .delete()
    Mesh / Scene  ... not needed; meshes are plain trimesh.Trimesh objects.

`prepare_env()` must run before the process starts (LD_PRELOAD), which
`potsdam_multi_examples.py` handles by re-executing itself once.
"""

import os
import sys

from potsdam_render_gl import render_meshes, prepare_env

DRIVERS_PATH = "/usr/lib/x86_64-linux-gnu/dri"
SYSTEM_STDCXX = "/usr/lib/x86_64-linux-gnu/libstdc++.so.6"


def ensure_preloaded(argv):
    """Re-exec with LD_PRELOAD so Mesa's llvmpipe can load its DRI module."""
    if os.environ.get("LD_PRELOAD") == SYSTEM_STDCXX:
        return
    if not os.path.isfile(SYSTEM_STDCXX):
        print("[render] system libstdc++ not found; rendering may fail", flush=True)
        return
    print("[render] re-exec with LD_PRELOAD=" + SYSTEM_STDCXX, flush=True)
    os.execve(sys.executable, [sys.executable] + list(argv), prepare_env())


class OffscreenRenderer:
    """Compatibility shim: the GL context is created per draw call."""

    def __init__(self, width, height):
        self.viewport_width = width
        self.viewport_height = height

    def delete(self):
        pass


def trimesh_to_gl_mesh(mesh, gray=False):
    """The GL renderer takes trimesh meshes directly; this documents the intent."""
    return mesh


def render_view(renderer, meshes, ref, yaw, gray, perspective=False):
    """Equivalent of the pyrender helper with the same signature.

    ref: trimesh.Trimesh used to frame the camera (kept identical across panels)
    """
    width = getattr(renderer, "viewport_width", 1160)
    height = getattr(renderer, "viewport_height", 730)
    bounds = ref.bounds
    return render_meshes(meshes, bounds, width, height, yaw_deg=yaw, gray=gray)
