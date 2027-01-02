import sys, os, json
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image, ImageDraw
import Skin_Discord_Bot.skinengine as se
se.SW,se.SH=2048,2048
W='/tmp/work_161'; U=f'{W}/u'; os.makedirs(U,exist_ok=True)
g=se.load_geometry(open('/tmp/slim/cwmyfr.dff','rb').read())
uvm=se.UVMaps(g)
# original texture at 2048 (flat UV layout, untouched)
if os.path.exists(f'{W}/canvas161nc.npy'):
    orig=np.load(f'{W}/canvas161nc.npy').astype(np.float32)
else:
    t=np.load(f'{W}/canvas_orig161.npy')
    orig=cv2.resize(t,(2048,2048),interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
    np.save(f'{W}/canvas161nc.npy',orig)
print('orig canvas',orig.shape,flush=True)
def zone(ids,cond):
    P,Nn,M=uvm.raster_first(ids)
    up,dep,lat=P[...,0],P[...,1],P[...,2]
    return M & cond(up,dep,lat)
Z={}
Z['torsoF']=zone([0,6,7,8,17,29],lambda u,d,l:(d>0.005)&(u>0.015)&(u<0.62))
Z['torsoB']=zone([0,6,7,8,17,29],lambda u,d,l:(d<-0.005)&(u>0.015)&(u<0.62))
Z['sleeveL']=zone([11],lambda u,d,l:np.ones_like(u,dtype=bool))
Z['sleeveR']=zone([12],lambda u,d,l:np.ones_like(u,dtype=bool))
Z['armL']=zone([13],lambda u,d,l:np.ones_like(u,dtype=bool))
Z['armR']=zone([14],lambda u,d,l:np.ones_like(u,dtype=bool))
Z['jeansL']=zone([1],lambda u,d,l:l<0)
Z['jeansR']=zone([1],lambda u,d,l:l>0)
Z['bootL']=zone([22,31,33],lambda u,d,l:np.ones_like(u,dtype=bool))
Z['bootR']=zone([23,32,34],lambda u,d,l:np.ones_like(u,dtype=bool))
Z['headF']=zone([10,21,2],lambda u,d,l:(d>0.03)&(u>0.53))
Z['headSide']=zone([10],lambda u,d,l:(d<=0.03)&(d>-0.045)&(u>0.53))
Z['headB']=zone([10],lambda u,d,l:(d<-0.04)&(u>0.55))
Z['hat']=zone([27,30,35],lambda u,d,l:np.ones_like(u,dtype=bool))
meta={}
GRAY=np.array([125,125,125],np.float32)
for name,M in Z.items():
    ys,xs=np.where(M)
    if len(ys)==0:
        print(name,'EMPTY'); continue
    y0,y1,x0,x1=int(ys.min()),int(ys.max()),int(xs.min()),int(xs.max())
    h,w=y1-y0+1,x1-x0+1; S=max(h,w)
    py,px=(S-h)//2,(S-w)//2
    crop=np.tile(GRAY,(S,S,1)).astype(np.float32)
    sub=M[y0:y1+1,x0:x1+1]
    crop[py:py+h,px:px+w][sub]=orig[y0:y1+1,x0:x1+1][sub]
    mcrop=np.zeros((S,S),np.float32); mcrop[py:py+h,px:px+w]=sub.astype(np.float32)
    Image.fromarray(np.clip(crop,0,255).astype(np.uint8)).save(f'{U}/{name}_crop.png')
    Image.fromarray((mcrop*255).astype(np.uint8)).save(f'{U}/{name}_mask.png')
    meta[name]={'bbox':[x0,y0,x1,y1],'pad':[px,py],'S':int(S),'texels':int(M.sum())}
    print(name,'texels',int(M.sum()),'bbox',w,'x',h,'S',S,flush=True)
json.dump(meta,open(f'{U}/zones.json','w'),indent=1)
# contact sheet of crops (downscaled thumbs)
names=list(Z.keys())
cols=4; rows=(len(names)+cols-1)//cols; cw=340; chh=380
sheet=Image.new('RGB',(cols*cw,rows*chh),(30,30,30)); dr=ImageDraw.Draw(sheet)
for i,nm in enumerate(names):
    if not os.path.exists(f'{U}/{nm}_crop.png'): continue
    im=Image.open(f'{U}/{nm}_crop.png').convert('RGB'); im.thumbnail((cw-16,chh-40))
    x=(i%cols)*cw+8; y=(i//cols)*chh+30
    dr.text(((i%cols)*cw+8,(i//cols)*chh+8),f'{nm} ({meta[nm]["texels"]})',fill=(255,255,0))
    sheet.paste(im,(x,y))
sheet.save(f'{U}/sheet_zones.png')
print('done',meta.keys())
