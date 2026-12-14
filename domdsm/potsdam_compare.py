"""Crop ISPRS 2_10, export a textured raster mesh, and compare published LoD2 outputs."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import rasterio as rio
import trimesh as tm
from PIL import Image, ImageDraw, ImageFont
from rasterio.transform import Affine
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parent
SOURCE, INPUTS, RESULTS = (ROOT / a for a in ('source', 'inputs', 'results'))
TILE = ('top_potsdam_2_10_RGB.tif', 'dsm_potsdam_02_10.tif', 'top_potsdam_2_10_label.tif')


def source_transform(ds, path):
    tfw = path.with_suffix('.tfw')
    if tfw.exists():
        a, d, b, e, c, f = np.loadtxt(tfw)
        t = Affine(a, b, c, d, e, f) * Affine.translation(-0.5, -0.5)
        if ds.transform != Affine.identity() and not np.allclose(t, ds.transform, rtol=0, atol=1e-6):
            raise ValueError(f'{path.name}: GeoTIFF and world file disagree: {ds.transform} / {t}')
        return t
    return ds.transform


def overview():
    path = SOURCE / TILE[0]
    with rio.open(path) as ds:
        print(path.name, ds.width, ds.height, ds.count, ds.crs, source_transform(ds, path))
        img = Image.fromarray(ds.read((1, 2, 3), out_shape=(3, 1000, 1000)).transpose(1, 2, 0))
    p = ImageDraw.Draw(img)
    for a in range(100, 1000, 100):
        p.line((a, 0, a, 1000), fill=(245, 245, 245), width=1)
        p.line((0, a, 1000, a), fill=(245, 245, 245), width=1)
        p.text((a+4, 4), str(a*6), fill='yellow', stroke_width=1, stroke_fill='black')
        p.text((4, a+4), str(a*6), fill='yellow', stroke_width=1, stroke_fill='black')
    img.save(RESULTS / 'tile_overview.jpg', quality=92)


def crop(args):
    col, row, size = args.window
    w = Window(col, row, size, size)
    values = []
    fields = []
    for name in TILE:
        path = SOURCE / name
        if not path.is_file() and '_label.' in name:
            path, = SOURCE.glob('*2_10*label*.tif')
        with rio.open(path) as ds:
            t = source_transform(ds, path)
            if not (0 <= row < row + size <= ds.height and 0 <= col < col + size <= ds.width):
                raise ValueError((w, ds.shape))
            values.append(ds.read(window=w))
            fields.append({'file': path.name, 'shape': list(ds.shape), 'crs': str(ds.crs or ''),
                           'affine': list(t)[:6], 'crs_text': ds.crs.to_wkt() if ds.crs else None,
                           'sha256': hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()
                           if hasattr(hashlib, 'file_digest') else hash_file(path)})
    dom, dsm_, label = values
    dsm = dsm_[0].astype(np.float32)
    t = Affine(*fields[0]['affine'])
    assert fields[0]['shape'] == fields[1]['shape'] == fields[2]['shape']
    assert np.allclose(fields[0]['affine'], fields[1]['affine'], rtol=0, atol=1e-6), fields[:2]
    if Affine(*fields[2]['affine']) != Affine.identity():
        assert np.allclose(fields[0]['affine'], fields[2]['affine'], rtol=0, atol=1e-6), fields
    assert not (fields[0]['crs'] and fields[1]['crs'] and fields[0]['crs'] != fields[1]['crs']), fields[:2]
    assert np.allclose([t.a, t.b, t.d, t.e], [.05, 0, 0, -.05], rtol=0, atol=1e-6), t
    assert dom.shape[0] == 3 and dom.dtype == np.uint8 and label.shape[0] >= 3
    assert np.isfinite(dsm).all() and -100 < float(dsm.min()) < float(dsm.max()) < 1000
    t = t * Affine.translation(col, row)
    # Official benchmark classes use blue, not cyan, for buildings.
    mask = np.all(label[:3] == np.array([0, 0, 255])[:, None, None], axis=0)
    assert 0.01 < mask.mean() < 0.75
    crs = fields[0]['crs_text'] or fields[1]['crs_text']
    for file, data in [('dom.tif', dom), ('dsm.tif', dsm[None])]:
        rgb_options = {'photometric':'RGB','interleave':'pixel'} if len(data)==3 else {}
        with rio.open(INPUTS / file, 'w', driver='GTiff', width=size, height=size, count=len(data),
                      dtype=data.dtype, transform=t, crs=crs, **rgb_options) as dst:
            dst.write(data)
    cx, cy = t * (.5, .5)
    (INPUTS / 'dom.tfw').write_text(''.join(f'{v:.9f}\n' for v in (t.a, t.d, t.b, t.e, cx, cy)))
    Image.fromarray(mask.astype(np.uint8)*255).save(INPUTS / 'building_mask.png')
    Image.fromarray(np.moveaxis(dom, 0, 2)).save(RESULTS / 'dom_crop.jpg', quality=95)
    m = {'tile': '2_10', 'window_col_row_px': [col, row, size, size], 'source': fields,
         'crop_affine': list(t)[:6], 'site_origin_east_north_height_m': [cx, cy, float(dsm.min())],
         'pixel_m': [t.a, -t.e], 'height_range_m': [float(dsm.min()), float(dsm.max())],
         'baseline_stride_px': args.stride, 'label_building_pixels': int(mask.sum()),
         'glb_axes': 'east/up/south; local origin is upper-left pixel center and min raw DSM height',
         'mask_source': 'ISPRS official semantic building label; SAT2LoD2 reconstruction only, not segmentation'}
    (INPUTS / 'run_config.json').write_text(json.dumps(m, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:v for k,v in m.items() if k!='source'}, indent=2))


def hash_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda: f.read(1024*1024), b''):
            h.update(buf)
    return h.hexdigest()


def config():
    return json.loads((INPUTS / 'run_config.json').read_text())


def texture_mesh(vertices, faces, uv, image):
    material = tm.visual.material.PBRMaterial(baseColorTexture=image.convert('RGB'),
                   baseColorFactor=[255, 255, 255, 255], roughnessFactor=1., metallicFactor=0.,
                   doubleSided=True, alphaMode='OPAQUE')
    visual = tm.visual.texture.TextureVisuals(uv=uv, material=material)
    return tm.Trimesh(vertices=vertices, faces=faces, visual=visual, process=False)


def raster_mesh(plane=False):
    cfg = config()
    step = cfg['baseline_stride_px']
    with rio.open(INPUTS / 'dsm.tif') as ds:
        dsm = ds.read(1)
    img = Image.open(INPUTS/'dom.tif')
    h,w = dsm.shape
    ix,iy = np.r_[np.arange(0,w-1,step),w-1],np.r_[np.arange(0,h-1,step),h-1]
    if plane:
        ix, iy = ix[[0,-1]], iy[[0,-1]]
    x,y = np.meshgrid(ix,iy)
    dx,dy = cfg['pixel_m']
    alt = cfg['site_origin_east_north_height_m'][2]
    heights = dsm[y,x] - alt if not plane else np.zeros_like(x, dtype=float) - .05
    vertices = np.stack((x*dx, heights, y*dy),axis=-1).reshape(-1,3)
    uv=np.stack(((x+.5)/w, 1-(y+.5)/h),axis=-1).reshape(-1,2)
    ii=np.arange(x.size).reshape(x.shape)
    a,b,c,d=(ar.ravel() for ar in (ii[:-1,:-1],ii[:-1,1:],ii[1:,:-1],ii[1:,1:]))
    faces=np.concatenate((np.column_stack((a,c,b)),np.column_stack((b,c,d))))
    return texture_mesh(vertices,faces,uv,img)


def sat_mesh():
    cfg = config()
    cx,cy,z0=cfg['site_origin_east_north_height_m']
    folder=RESULTS/'sat2lod2'
    tex = Image.open(folder/'model_texture.jpg')
    px, py = cfg['pixel_m']
    vt,v,groups=[],[],[]
    with (folder/'building_model.obj').open() as f:
        for line in f:
            kind,*tokens=line.split() or ['']
            if kind=='v':
                # Upstream flips row to (height-row), then adds the world file's top-row offset.
                # Undo that extra tile-height offset when converting to local east/up/south.
                e,flipped_row_axis,h=map(float,tokens[:3]);v.append((e-cx,h-z0,tex.height*py+cy-flipped_row_axis))
            elif kind=='vt':
                vt.append(tuple(map(float,tokens[:2])))
            elif kind=='f':
                face=[]
                for token in tokens:
                    a,b,*_=token.split('/');face.append((int(a)-1,int(b)-1))
                assert len(face)==3
                groups.append(face)
    assert v and groups and vt
    # Keep UV seams; keep position coordinates and source triangles unchanged.
    pairs,idx=np.unique(np.array(groups).reshape(-1,2),axis=0,return_inverse=True)
    xyz, uv = np.asarray(v)[pairs[:,0]],np.asarray(vt)[pairs[:,1]]
    # Confirm OBJ coordinates and orthophoto UVs agree on the row direction and scale.
    xy = xyz[:,[0,2]] / [px,py]
    uv_xy = np.column_stack([uv[:,0],1.-uv[:,1]]) * np.array(tex.size)
    assert np.percentile(np.linalg.norm(xy-uv_xy,axis=1),90) < 2, 'OBJ to orthophoto alignment failed'
    return texture_mesh(xyz,idx.reshape(-1,3),uv,tex)


def export_model(name, mesh):
    path=RESULTS/name
    scene=tm.Scene(mesh)
    path.write_bytes(scene.export(file_type='glb', include_normals=True))
    check=tm.load(path, force='scene',process=False)
    assert len(check.geometry)==1
    back=next(iter(check.geometry.values()))
    assert len(back.faces)==len(mesh.faces) and back.visual.material.baseColorTexture is not None
    return {'file':name,'vertices':len(mesh.vertices),'faces':len(mesh.faces),
            'bounds_x_y_z_m':mesh.bounds.tolist(),'bytes':path.stat().st_size,
            'texture_px':list(back.visual.material.baseColorTexture.size)}


def look_at(eye,target):
    back=np.array(eye)-target;back/=np.linalg.norm(back)
    right=np.cross([0.,1.,0.],back);right/=np.linalg.norm(right)
    up=np.cross(back,right)
    x=np.eye(4);x[:3,:3]=np.column_stack([right,up,back]);x[:3,3]=eye
    return x


def render_view(renderer, meshes, ref, yaw, gray, perspective=False):
    # Rendering now goes through moderngl (already present in the TRELLIS
    # environment). pyrender/PyOpenGL/pyglet are no longer required.
    import potsdam_render_compat as renderer_backend
    width = getattr(renderer, "viewport_width", 1160)
    height = getattr(renderer, "viewport_height", 730)
    return renderer_backend.render_meshes(
        meshes, ref.bounds, width, height, yaw_deg=yaw, gray=gray)


def render_pair(base, sat=None):
    import potsdam_render_compat as pr
    renderer=pr.OffscreenRenderer(1160,730)
    try:
        for suffix,angle in [('se',35),('nw',215)]:
            view=render_view(renderer,[base],base,angle,False)
            view.save(RESULTS / f'baseline_{suffix}.png')
            if sat is None:
                continue
            render_view(renderer,[sat,raster_mesh(plane=True)],base,angle,False).save(RESULTS/f'sat_context_{suffix}.png')
            render_view(renderer,[sat],base,angle,False).save(RESULTS/f'sat_buildings_{suffix}.png')
        if sat is not None:
            for name,m in [('baseline',base),('sat',sat)]:
                render_view(renderer,[m],base,35,True).save(RESULTS/f'{name}_geometry.png')
    finally:
        renderer.delete()


def contact_sheet():
    cols = ['A  |  DOM-textured DSM mesh', 'B  |  SAT2LoD2 reconstructed buildings']
    rows = [('baseline_se.png','sat_context_se.png'),('baseline_nw.png','sat_context_nw.png'),
            ('baseline_geometry.png','sat_geometry.png')]
    foots = [('View 1  /  DSM includes vegetation and ground', 'View 1  /  Flat DOM context for display only'),
             ('View 2  /  DSM includes vegetation and ground', 'View 2  /  Flat DOM context for display only'),
             ('Geometry only  /  Same camera', 'Geometry only  /  Building mask supplied; no ground exported')]
    p=Image.new('RGB',(1720,1910),'#f4f7fa');d=ImageDraw.Draw(p)
    reg='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    bold='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
    def font(size,strong=False):
        try:return ImageFont.truetype(bold if strong else reg,size)
        except OSError:return ImageFont.load_default()
    d.text((38,27),'Potsdam 2_10  /  DOM + DSM reconstruction',font=font(42,True),fill='#162b44')
    cfg=config();_,_,n,_=cfg['window_col_row_px']
    d.text((41,90),f'{n*.05:g} m x {n*.05:g} m   |   Source GSD: 5 cm   |   Identical orthographic cameras, no height exaggeration',
           font=font(21),fill='#49627e')
    for j,title in enumerate(cols):
        x=38+j*832
        d.rounded_rectangle((x,135,x+812,190),radius=9,fill=['#17466a','#315548'][j]);
        d.text((x+18,150),title,font=font(24,True),fill='white')
    for i,(row,notes) in enumerate(zip(rows,foots)):
        for j,(name,note) in enumerate(zip(row,notes)):
            x,y=38+j*832,205+i*554
            p.paste(Image.open(RESULTS/name).resize((812,512),Image.Resampling.LANCZOS),(x,y))
            d.text((x+10,y+518),note,font=font(19),fill='#334e66')
    p.save(RESULTS/'potsdam_comparison.png', optimize=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['overview','crop','baseline','compare'])
    p.add_argument('--window',nargs=3,type=int);p.add_argument('--stride',type=int,default=3)
    a=p.parse_args(); then=time.monotonic()
    if a.action=='overview':overview();return
    if a.action=='crop':crop(a);return
    base=raster_mesh()
    if a.action=='baseline':
        stat={'baseline':export_model('potsdam_dsm_dom_baseline.glb',base)}
        (RESULTS/'baseline_stats.json').write_text(json.dumps(stat,indent=2)+'\n')
        print(stat, flush=True); render_pair(base)
    else:
        sat=sat_mesh()
        assert np.all(sat.bounds[0,[0,2]] >= base.bounds[0,[0,2]]-.1), (sat.bounds,base.bounds)
        assert np.all(sat.bounds[1,[0,2]] <= base.bounds[1,[0,2]]+.1), (sat.bounds,base.bounds)
        stat={'sat2lod2':export_model('potsdam_sat2lod2_buildings.glb',sat)}
        (RESULTS/'sat2lod2_stats.json').write_text(json.dumps(stat,indent=2)+'\n')
        print(stat, flush=True); render_pair(base,sat);contact_sheet()
    print('Seconds:',round(time.monotonic()-then,1),flush=True)


if __name__=='__main__':
    main()
