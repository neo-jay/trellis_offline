"""Offscreen mesh rendering with moderngl only (no pyrender / PyOpenGL / Qt).

The DOM/DSM experiment used pyrender + PyOpenGL + pyglet purely to produce
comparison screenshots. TRELLIS's environment already ships moderngl, so the
rendering can be reproduced with a ~150-line renderer and zero new packages.

Rendering uses Mesa's software rasteriser (llvmpipe) through EGL. Two things are
required on this host and are set by `prepare_env()`:

  * LIBGL_DRIVERS_PATH  -> the system DRI directory (swrast_dri.so lives there)
  * LD_PRELOAD          -> the system libstdc++; conda's copy is older than the
                           one libLLVM-15 (used by swrast) was built against.

Both must be set *before* the process starts for LD_PRELOAD, so the CLI entry
point re-execs itself once when they are missing.
"""

import os

DRIVERS_PATH = "/usr/lib/x86_64-linux-gnu/dri"
SYSTEM_STDCXX = "/usr/lib/x86_64-linux-gnu/libstdc++.so.6"


def prepare_env():
    """Return the environment needed for EGL/llvmpipe rendering."""
    env = dict(os.environ)
    env.setdefault("PYOPENGL_PLATFORM", "egl")
    env.setdefault("EGL_PLATFORM", "surfaceless")
    env.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    env.setdefault("LIBGL_DRIVERS_PATH", DRIVERS_PATH)
    env.setdefault("LP_NUM_THREADS", "3")
    env["LD_PRELOAD"] = SYSTEM_STDCXX
    return env


def ensure_preloaded(argv):
    """Re-exec once with LD_PRELOAD set; Mesa's swrast needs the newer libstdc++."""
    if os.environ.get("LD_PRELOAD") == SYSTEM_STDCXX:
        return
    if not os.path.isfile(SYSTEM_STDCXX):
        return
    env = prepare_env()
    os.execve(sys.executable, [sys.executable] + argv, env)


import sys  # noqa: E402  (imported after the execve helper for clarity)


def _load_shaders():
    vertex = """
        #version 330
        uniform mat4 u_mvp;
        uniform mat4 u_model;
        in vec3 in_position;
        in vec3 in_normal;
        in vec2 in_uv;
        out vec3 v_normal;
        out vec2 v_uv;
        out vec3 v_world;
        void main() {
            v_world = (u_model * vec4(in_position, 1.0)).xyz;
            v_normal = mat3(u_model) * in_normal;
            v_uv = in_uv;
            gl_Position = u_mvp * vec4(in_position, 1.0);
        }
    """
    fragment = """
        #version 330
        uniform sampler2D u_texture;
        uniform vec3 u_light_dir;
        uniform vec3 u_light_color;
        uniform vec3 u_fill_color;
        uniform vec3 u_base_color;
        uniform int u_use_texture;
        uniform int u_flat;
        in vec3 v_normal;
        in vec2 v_uv;
        in vec3 v_world;
        out vec4 frag;
        void main() {
            vec3 n = normalize(v_normal);
            float key = max(dot(n, normalize(u_light_dir)), 0.0);
            float fill = max(dot(n, normalize(vec3(-0.4, 0.2, 0.8))), 0.0);
            vec3 sampled = texture(u_texture, v_uv).rgb;
            vec3 base = u_base_color;
            if (u_use_texture == 1) { base = sampled; }
            if (u_flat == 1) { base = u_base_color; }
            vec3 lit = base * (u_light_color * key + u_fill_color * fill + vec3(0.55));
            // Textures are sRGB but are sampled as linear; re-apply the sRGB
            // transfer curve so the render matches the source imagery.
            lit = pow(clamp(lit, 0.0, 1.0), vec3(1.0 / 2.2));
            frag = vec4(lit, 1.0);
        }
    """
    return vertex, fragment


def _matrix(eye, target, up=(0.0, 1.0, 0.0), extent=1.0, aspect=1.0):
    """Look-at view matrix combined with an orthographic projection.

    Built in float64 and converted once at the end; mixing float32 into the
    cross products caused visible shear at these coordinate magnitudes.
    """
    import numpy as np

    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)

    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)

    view = np.eye(4)
    view[0, :3] = r
    view[1, :3] = u
    view[2, :3] = -f
    view[0, 3] = -r @ eye
    view[1, 3] = -u @ eye
    view[2, 3] = f @ eye

    half_h = extent * 0.5
    half_w = half_h * aspect
    ortho = np.eye(4)
    ortho[0, 0] = 1.0 / half_w
    ortho[1, 1] = 1.0 / half_h
    ortho[2, 2] = -1.0 / (extent * 8.0)

    return (ortho @ view).astype("f4")


def render_meshes(meshes, bounds, width, height, yaw_deg=35.0, elevation_deg=40.0,
                  gray=False, bg=(0.92, 0.94, 0.96), texture_size=None):
    """Render trimesh meshes from one orthographic camera; return a PIL image.

    meshes: list of trimesh.Trimesh (textured or plain)
    bounds: (min_xyz, max_xyz) used to frame the camera, same for every panel
    """
    import moderngl
    import numpy as np
    from PIL import Image

    import math

    ctx = moderngl.create_standalone_context(require=330, backend="egl")
    fbo = ctx.simple_framebuffer((width, height), components=4)
    fbo.use()
    ctx.clear(*bg, 1.0)
    ctx.enable(moderngl.DEPTH_TEST)
    ctx.enable(moderngl.CULL_FACE)

    vertex_src, fragment_src = _load_shaders()
    prog = ctx.program(vertex_shader=vertex_src, fragment_shader=fragment_src)

    bmin, bmax = np.asarray(bounds[0], dtype="f4"), np.asarray(bounds[1], dtype="f4")
    centre = (bmin + bmax) / 2.0
    extent = float(max(bmax[0] - bmin[0], bmax[2] - bmin[2], bmax[1] - bmin[1]))

    yaw = math.radians(yaw_deg)
    elev = math.radians(elevation_deg)
    direction = np.array([math.sin(yaw) * math.cos(elev),
                          math.sin(elev),
                          math.cos(yaw) * math.cos(elev)])
    eye = centre + direction * extent * 2.5

    view = _matrix(eye, centre, extent=extent * 1.15, aspect=width / height)
    # moderngl expects column-major; numpy matrices are written row-major here.
    prog["u_mvp"].write(np.ascontiguousarray(view.T, dtype="f4").tobytes())
    prog["u_light_dir"].value = (-0.6, 1.0, -0.4)
    prog["u_light_color"].value = (1.0, 0.97, 0.93)
    prog["u_fill_color"].value = (0.30, 0.36, 0.44)
    prog["u_base_color"].value = (0.66, 0.70, 0.75)

    def set_uniform(name, value):
        if name in prog:
            prog[name].value = value

    # Sampler and branch uniforms: bound defensively because a GLSL compiler may
    # strip uniforms it considers unreachable.
    set_uniform("u_texture", 0)
    set_uniform("u_use_texture", 0)
    set_uniform("u_flat", 1 if gray else 0)

    for mesh in meshes:
        v = np.asarray(mesh.vertices, dtype="f4")
        f = np.asarray(mesh.faces, dtype="u4").reshape(-1)
        if len(v) == 0 or len(f) == 0:
            continue
        normals = np.asarray(mesh.vertex_normals, dtype="f4")
        uv = getattr(mesh.visual, "uv", None)
        if uv is None or len(uv) != len(v):
            uv = np.zeros((len(v), 2), dtype="f4")
        else:
            uv = np.asarray(uv, dtype="f4")

        material = getattr(mesh.visual, "material", None)
        image = getattr(material, "baseColorTexture", None) if material is not None else None
        tex = None
        if image is not None and not gray:
            tex = ctx.texture(image.size, 3, image.convert("RGB").tobytes())
            tex.build_mipmaps()
            tex.use(0)
            if "u_use_texture" in prog:
                prog["u_use_texture"].value = 1
        elif "u_use_texture" in prog:
            prog["u_use_texture"].value = 0

        vbo = ctx.buffer(v.tobytes())
        nbo = ctx.buffer(normals.tobytes())
        ubo = ctx.buffer(uv.tobytes())
        ibo = ctx.buffer(f.tobytes())
        vao = ctx.vertex_array(
            prog,
            [(vbo, "3f", "in_position"), (nbo, "3f", "in_normal"), (ubo, "2f", "in_uv")],
            index_buffer=ibo, index_element_size=4)

        vao.render(mode=moderngl.TRIANGLES)

        vao.release()
        for buf in (vbo, nbo, ubo, ibo):
            buf.release()
        if tex is not None:
            tex.release()

    data = fbo.read(components=4)
    image = Image.frombytes("RGBA", (width, height), data).transpose(Image.FLIP_TOP_BOTTOM).convert("RGB")
    fbo.release()
    prog.release()
    ctx.release()
    return image
