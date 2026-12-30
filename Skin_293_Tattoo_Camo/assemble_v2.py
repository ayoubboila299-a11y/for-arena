import sys, json
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
W='/tmp/work_293/v2'
g=se.load_geometry(open('/tmp/slim/ogloc.dff','rb').read())
uvm=se.UVMaps(g)
canvas=np.array(Image.open('/home/user/for-arena/Skin_293_Tank_Jeans/293_ogloc_2048.png').convert('RGB')).astype(np.float32)
meta=json.load(open(f'{W}/parts.json'))
BG=np.array([70,68,66],np.float32)
def sil(r): return np.abs(r-BG).max(2)>10
PLAN=[('LEGS',[('pf',0.0,'f'),('pb',np.pi,'b')]),
      ('TORSO',[('tf',0.0,'f'),('tb',np.pi,'b')]),
      ('ARMS',[('af',0.0,'f'),('ab',np.pi,'b')])]
for part,vlist in PLAN:
    ids=meta[part]['ids']; box=tuple(meta[part]['box'])
    views=[]; paintings={}
    for nm,yaw,kind in vlist:
        base_r=np.array(Image.open(f'{W}/{nm}.png').convert('RGB')).astype(np.float32)
        gen=np.array(Image.open(f'{W}/gen_{nm}.png').convert('RGB')).astype(np.float32)
        if gen.shape[:2]!=(1024,1024):
            gen=cv2.resize(gen,(1024,1024),interpolation=cv2.INTER_LINEAR)
        views.append((nm,yaw,box,kind))
        paintings[nm]=(gen, sil(base_r))
    acc,cnt=se.part_accumulate(g,uvm,ids,views,paintings)
    ok=cnt>1e-4
    col=np.zeros_like(acc); col[ok]=acc[ok]/cnt[ok][:,None]
    dist=cv2.distanceTransform(ok.astype(np.uint8),cv2.DIST_L2,5)
    al=np.clip(dist/12.0,0,1)
    canvas[ok]=canvas[ok]*(1-al[ok][:,None])+col[ok]*al[ok][:,None]
    print(part,'done', int(ok.sum()))
# head/neck/chain from v1 (face-map landmark version)
v1=np.load('/tmp/work_293/canvas_final.npy')
headmask=np.zeros((2048,2048),bool)
for i in [24,25,26,27,28,29,30,31,33,42,22,23,32,6]+list(range(12,22)):
    P,N,M=uvm.raster_first([i])
    headmask|=M
canvas[headmask]=v1[headmask]
print('head copied', int(headmask.sum()))
np.save(f'{W}/canvas_final2.npy',canvas)
Image.fromarray(np.clip(canvas,0,255).astype(np.uint8)).save(f'{W}/design_v2.png')
# renders
T=np.clip(canvas,0,255).astype(np.uint8)
boxf=(0.0,(g.v[:,0].min()+g.v[:,0].max())/2,(g.v[:,0].max()-g.v[:,0].min())*1.05)
for nm,yaw in [('front',0.0),('back',np.pi),('side',-np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=420,H=840,box=boxf,bg=(70,68,66))).save(f'{W}/v2_{nm}.png')
hb=se.part_box(g,[24,25,26,27,28,29,30,31,33,42],pad=1.3)
Image.fromarray(se.render(g,T,yaw=0.0,W=640,H=640,box=hb,bg=(70,68,66))).save(f'{W}/v2_hf.png')
se.preview_sheet(g,T).save(f'{W}/v2_sheet.png')
print('rendered')
