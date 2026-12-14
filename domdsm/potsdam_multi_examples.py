"""Additional DOM/DSM-only experiments; manual masks are used for evaluation only."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import rasterio as rio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.windows import Window
from scipy import ndimage as ndi

import potsdam_compare as mesh

ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT / 'dom_dsm_only_examples'
CASES = {
    'A1': ('Pitched roofs and trees', (300, 120, 1320)),
    'A2': ('Large roof by a highway', (3050, 230, 1440)),
    'A3': ('Apartments and access roads', (4230, 4250, 1320)),
}
FACTOR = 2
PARAMETERS = {'dsm_working_gsd_m': .10, 'ground_opening_m': 28, 'ground_smoothing_sigma_m': 1,
              'min_above_ground_m': 2.35, 'remove_green_exg_above': .115,
              'closing_radius_m': .45, 'min_component_area_m2': 13., 'max_filled_hole_area_m2': 12.}


def load_info(case_id):
    case=EXPERIMENT/case_id
    return case, json.loads((case/'inputs/run_config.json').read_text())


def odd(n):
    return int(n)//2*2+1


def building_mask(rgb, z, gsd):
    # Ground estimate with a halo around the target crop. No DOM/DSM labels are used here.
    ground=ndi.grey_opening(z, size=odd(PARAMETERS['ground_opening_m']/gsd), mode='nearest')
    ground=ndi.gaussian_filter(ground, PARAMETERS['ground_smoothing_sigma_m']/gsd, mode='nearest')
    height=z-ground
    R,G,B=np.moveaxis(rgb.astype(np.float32)+1.,-1,0)
    excess=(2*G-R-B)/(R+G+B)
    candidate=(height>=PARAMETERS['min_above_ground_m']) & (excess<PARAMETERS['remove_green_exg_above'])
    k=odd(2*PARAMETERS['closing_radius_m']/gsd)
    closed=cv2.morphologyEx(candidate.astype(np.uint8),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))>0
    structure=np.ones((3,3),dtype=np.uint8)
    labels,n=ndi.label(closed,structure=structure)
    size=np.bincount(labels.ravel()); keep=size>=math.ceil(PARAMETERS['min_component_area_m2']/(gsd*gsd));keep[0]=False
    output=keep[labels]
    holes=ndi.binary_fill_holes(output)&~output
    hl,_=ndi.label(holes,structure=structure)
    hs=np.bincount(hl.ravel()); fill=hs<=math.floor(PARAMETERS['max_filled_hole_area_m2']/(gsd*gsd));fill[0]=False
    return output|fill[hl], height


def evaluate_mask(pred, labelfile, window):
    # This happens after mask generation. The reference mask has no path to the reconstruction.
    with rio.open(labelfile) as ds:
        ref=ds.read((1,2,3),window=window,out_shape=(3,*pred.shape),resampling=Resampling.nearest)
    ref=(ref[0]==0)&(ref[1]==0)&(ref[2]==255)
    tp=int(np.count_nonzero(ref&pred)); p=int(pred.sum()); g=int(ref.sum())
    return {'iou':tp/(p+g-tp) if p+g-tp else None, 'precision':tp/p if p else None,
            'recall':tp/g if g else None, 'predicted_pixels':p,'reference_pixels':g},ref


def prepare(case_id):
    title,(x,y,n)=CASES[case_id]
    case=EXPERIMENT/case_id
    for f in ['inputs','results','logs']:
        (case/f).mkdir(parents=True,exist_ok=True)
    (case/'source').symlink_to(ROOT/'source',target_is_directory=True) if not (case/'source').exists() else None
    shutil.copy2(ROOT/'run_sat2lod2.py', case/'run_sat2lod2.py')
    source=ROOT/'source'
    rgbfile=source/mesh.TILE[0]; dsmfile=source/mesh.TILE[1]
    halo=340
    with rio.open(rgbfile) as rgb, rio.open(dsmfile) as dsm:
        tr=mesh.source_transform(rgb,rgbfile)
        assert rgb.crs==dsm.crs and rgb.shape==dsm.shape and np.allclose(tr,mesh.source_transform(dsm,dsmfile),rtol=0,atol=1e-6)
        assert tr.a==.05 and tr.e==-.05 and tr.b==tr.d==0
        ox,oy=max(0,x-halo),max(0,y-halo)
        endx,endy=min(rgb.width,x+n+halo),min(rgb.height,y+n+halo)
        bw=Window(ox,oy,endx-ox,endy-oy)
        bh,bw_px=(endy-oy)//FACTOR,(endx-ox)//FACTOR
        color=rgb.read((1,2,3),window=bw,out_shape=(3,bh,bw_px),resampling=Resampling.average)
        heights=dsm.read(1,window=bw,out_shape=(bh,bw_px),resampling=Resampling.average).astype(np.float32)
        crs=rgb.crs
    assert np.isfinite(heights).all() and -100<heights.min()<heights.max()<1000
    mask,_=building_mask(np.moveaxis(color,0,2),heights, tr.a*FACTOR)
    sx,sy=(x-ox)//FACTOR,(y-oy)//FACTOR
    s=n//FACTOR; subset=np.s_[sy:sy+s,sx:sx+s]
    color=color[:,subset[0],subset[1]]; heights=heights[subset];mask=mask[subset]
    assert heights.shape==(s,s) and mask.any()
    tr=tr*Affine.translation(x,y)*Affine.scale(FACTOR)
    cx,cy=tr*(.5,.5)
    for name,data in [('dom.tif',color),('dsm.tif',heights[None])]:
        kwargs={'photometric':'RGB','interleave':'pixel'} if len(data)==3 else {}
        with rio.open(case/'inputs'/name,'w',driver='GTiff',width=s,height=s,count=len(data),
                      dtype=data.dtype,transform=tr,crs=crs,**kwargs) as dst:
            dst.write(data)
    (case/'inputs/dom.tfw').write_text(''.join(f'{v:.9f}\n' for v in (tr.a,tr.d,tr.b,tr.e,cx,cy)))
    Image.fromarray(mask.astype(np.uint8)*255).save(case/'inputs/auto_building_mask.png')
    color=np.moveaxis(color,0,2)
    Image.fromarray(color).save(case/'results/dom_crop.jpg',quality=94)
    labelfile=source/mesh.TILE[2]
    score,ref=evaluate_mask(mask,labelfile,Window(x,y,n,n))
    tp=mask&ref; fp=mask&~ref; fn=~mask&ref
    overlay=color.astype(np.float32)
    for pixels,paint in ((tp,(0,225,125)),(fp,(255,106,25)),(fn,(219,81,255))):
        overlay[pixels]=.46*overlay[pixels]+.54*np.array(paint)
    Image.fromarray(overlay.astype(np.uint8)).save(case/'results/mask_comparison.jpg',quality=95)
    cfg={'case_id':case_id,'title':title,'tile':'Potsdam 2_10','window_col_row_px':[x,y,n,n],
         'crop_affine':list(tr)[:6],'crs':str(crs),'source_gsd_m':.05,
         'site_origin_east_north_height_m':[cx,cy,float(heights.min())], 'pixel_m':[tr.a,-tr.e],
         'baseline_stride_px':1,'size_m':n*.05,'input_resampling':'aligned 2x2 mean over official 5 cm inputs',
         'source_tifs':{'dom':rgbfile.name,'dsm':dsmfile.name},'mask_generation_parameters':PARAMETERS,
         'mask_source':'Automatically derived from DOM and DSM. Official labels only for mask evaluation.',
         'mask_metrics':score,'sat_tl_px':45,'elevation_range_m':[float(heights.min()),float(heights.max())]}
    (case/'inputs/run_config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print(case_id,cfg['window_col_row_px'],score,flush=True)


def point_mesh(case, with_sat=False):
    mesh.INPUTS=case/'inputs';mesh.RESULTS=case/'results'
    base=mesh.raster_mesh()
    if not with_sat:
        val=mesh.export_model('baseline.glb',base)
        (mesh.RESULTS/'baseline_stats.json').write_text(json.dumps(val,indent=2)+'\n')
        print('baseline',val,flush=True)
    else:
        sat=mesh.sat_mesh()
        assert np.all(sat.bounds[0,[0,2]]>=base.bounds[0,[0,2]]-.3) and np.all(sat.bounds[1,[0,2]]<=base.bounds[1,[0,2]]+.3)
        val=mesh.export_model('sat2lod2.glb',sat)
        (mesh.RESULTS/'sat2lod2_stats.json').write_text(json.dumps(val,indent=2)+'\n')
        print('sat',val,flush=True)
    import potsdam_render_compat as pr
    renderer=pr.OffscreenRenderer(870,570)
    try:
        if not with_sat:
            mesh.render_view(renderer,[base],base,35,False).save(mesh.RESULTS/'baseline.png')
        else:
            mesh.render_view(renderer,[sat,mesh.raster_mesh(plane=True)],base,35,False).save(mesh.RESULTS/'sat_context.png')
            mesh.render_view(renderer,[sat],base,35,True).save(mesh.RESULTS/'sat_geometry.png')
    finally:
        renderer.delete()


def pack_obj(case):
    d=case/'results/sat2lod2'
    dest=case/'results/sat2lod2_original_obj.zip'
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in ('building_model.obj','building_model.mtl','model_texture.jpg'):
            z.write(d/name,name)
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None


def summary():
    all_cfg=[]
    for cid in CASES:
        case,cfg=load_info(cid)
        for f in ['baseline_stats','sat2lod2_stats','status']:
            p=case/'results'/f'{f}.json'
            if p.is_file():cfg[f]=json.loads(p.read_text())
        invocation=case/'results/sat2lod2/invocation.json'
        if invocation.is_file():cfg['sat_invocation']=json.loads(invocation.read_text())
        all_cfg.append(cfg)
    (EXPERIMENT/'summary.json').write_text(json.dumps(all_cfg,indent=2)+'\n')
    return all_cfg


def grid(summary_rows, figure, masks=False):
    W=1660; H=1350
    g=Image.new('RGB',(W,H),'#f2f6f9');d=ImageDraw.Draw(g)
    def f(size,bold=False):
        return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf',size)
    d.text((30,23),'Potsdam 2_10  /  Three additional DOM + DSM examples',fill='#1b3149',font=f(35,True))
    if masks:
        labels=['Aerial RGB crop','Auto mask vs. official labels','SAT2LoD2 fitted geometry']
        text='Mask comparison only   •   green: agreement   •   orange: extra   •   purple: missed'
        files=['dom_crop.jpg','mask_comparison.jpg','sat_geometry.png']
    else:
        labels=['Aerial RGB crop','Textured DSM baseline','SAT2LoD2 + flat visual context']
        text='Official 5 cm input rasters, aligned 10 cm working grid   •   No manual building masks supplied'
        files=['dom_crop.jpg','baseline.png','sat_context.png']
    d.text((32,75),text,fill='#445c76',font=f(20))
    for j,h in enumerate(labels):
        x=30+j*540
        d.rounded_rectangle((x,110,x+520,158),radius=8,fill=['#375977','#17466a','#315548'][j])
        d.text((x+15,121),h,fill='white',font=f(21,True))
    for i,row in enumerate(summary_rows):
        cid=row['case_id'];y=168+i*385;status=row.get('status',{}).get('sat','not_run')
        for j,name in enumerate(files):
            x=30+j*540
            p=EXPERIMENT/cid/'results'/name
            d.rectangle((x,y,x+520,y+345),fill='#e8edf3')
            if not p.exists():
                d.text((x+35,y+145),f'SAT2LoD2: {status}',fill='#a13535',font=f(23,True))
                continue
            im=Image.open(p).convert('RGB');im.thumbnail((520,345),Image.Resampling.LANCZOS)
            g.paste(im,(x+(520-im.width)//2,y+(345-im.height)//2))
        r=row['size_m']; iou=row['mask_metrics']['iou']; score=f'   |   mask IoU {iou:.2f}' if masks else ''
        d.text((32,y+353),f'{cid}   {row["title"]}   |   {r:g} m x {r:g} m{score}',fill='#1b3149',font=f(19,True))
    g.save(EXPERIMENT/figure,optimize=True)


def report():
    s=summary()
    grid(s,'model_comparison.png');grid(s,'mask_comparison.png',masks=True)


def render_command(case_id, kind):
    env=dict(os.environ, LIBGL_ALWAYS_SOFTWARE='1', LP_NUM_THREADS='3',
             LIBGL_DRIVERS_PATH='/usr/lib/x86_64-linux-gnu/dri',
             LD_PRELOAD='/usr/lib/x86_64-linux-gnu/libstdc++.so.6')
    subprocess.run([sys.executable,str(__file__),'--render',kind,case_id],cwd=ROOT,env=env,check=True)


def fit(cid, retry=False):
    case,_=load_info(cid)
    print('BEGIN SAT',cid,flush=True)
    rec={'sat':'failed'};t=time.monotonic()
    executable = [sys.executable,'-u',str(ROOT/'run_sat2lod2_base_env.py'),'--case',str(case)]
    original_log=case/'logs/sat2lod2.log'
    # The legacy resume path existed because trimesh's removed decimation API
    # aborted A1/A2 during mesh export. run_sat2lod2_base_env.py now shims that
    # call, so a fresh run completes in one pass; resume is kept as a fallback.
    can_resume=False
    if retry and (case/'results/status.json').is_file():
        shutil.copy2(case/'results/status.json',case/'results/status_first_attempt.json')
    if can_resume:
        executable=[sys.executable,'-u',str(ROOT/'potsdam_sat_resume_mesh.py'),str(case)]
        rec['resumed_from']='completed upstream roof fit; resumed mesh export'
    try:
        with (case/'logs'/('sat2lod2_retry.log' if retry else 'sat2lod2.log')).open('w') as log:
            subprocess.run(executable+([] if can_resume else ['--workers','1','--length-px','45','--mask','auto_building_mask.png']),
                           cwd=case,stdout=log,stderr=subprocess.STDOUT,timeout=420,check=True)
        pack_obj(case)
        render_command(cid,'sat')
        rec['sat']='ok'
    except Exception as e:
        rec['error']=str(e); traceback.print_exc()
    finally:
        rec['elapsed_seconds']=round(time.monotonic()-t,1)
        (case/'results/status.json').write_text(json.dumps(rec,indent=2)+'\n')
        print('END SAT',cid,rec,flush=True)


def run():
    for cid in CASES:
        prepare(cid)
        render_command(cid,'baseline')
    for cid in CASES:fit(cid)
    report()


def retry():
    for cid in CASES:
        case,_=load_info(cid)
        p=case/'results/status.json'
        if p.is_file() and json.loads(p.read_text()).get('sat')=='ok':continue
        fit(cid,retry=True)
    report()


if __name__=='__main__':
    cv2.setNumThreads(1)
    p=argparse.ArgumentParser();p.add_argument('--render',nargs=2);p.add_argument('--report',action='store_true');p.add_argument('--retry',action='store_true')
    a=p.parse_args()
    if a.render:
        k,cid=a.render;point_mesh(EXPERIMENT/cid, k=='sat')
    elif a.report:report()
    elif a.retry:retry()
    else:run()
