import sys, json, copy
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
se.VIEW=1254
W='/tmp/work_124/v2'
g=se.load_geometry(open('/tmp/slim/vmaff1.dff','rb').read())
uvm=se.UVMaps(g)
meta=json.load(open(f'{W}/parts.json')); HB=tuple(meta['HB'])
topb=json.load(open(f'{W}/topbox.json')); TB3=tuple(topb['TB3']); PITCH=np.deg2rad(topb['pitch_deg'])
upc=g.v[g.tri][...,0].mean(1)
head_tri=np.where((upc>0.55)&~np.isin(g.isl,[20,21]))[0]
head_ids=sorted(set(g.isl[head_tri].tolist()))
Ph,Nh,Mh=uvm.raster_first(head_ids)
seq=np.load(f'{W}/canvas_v4i.npy').astype(np.float32)
wta=np.load(f'{W}/canvas_v4j.npy').astype(np.float32)
zone=Mh&(Ph[...,1]<-0.005)&(Ph[...,0]>0.60)&(Ph[...,0]<0.78)&(np.abs(Ph[...,2])<0.09)
# exclude ear islands texels (they have |lat|~0.09+ anyway; be safe: keep zone only where not ear via island masks)
for isl in (23,27):
    _,_,Mi=uvm.raster_first([isl]); zone&=~Mi
dist=cv2.distanceTransform(zone.astype(np.uint8),cv2.DIST_L2,5)
al=np.clip(dist/12.0,0,1)
canvas=seq.copy()
canvas[zone]=seq[zone]*(1-al[zone][:,None])+wta[zone]*al[zone][:,None]
print('graft texels',int(zone.sum()))
np.save(f'{W}/canvas_v4q.npy',canvas)
Image.fromarray(np.clip(canvas,0,255).astype(np.uint8)).save(f'{W}/design_v4q.png')
T=np.clip(canvas,0,255).astype(np.uint8)
for nm,yaw in [('hf3',0.0),('hb3',np.pi),('hl3',-np.pi/2),('hr3',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=900,H=900,box=HB,bg=(128,128,128))).save(f'{W}/v37_{nm}.png')
g2=copy.copy(g); th=PITCH
def rotf(P):
    Q=P.copy().astype(np.float32)
    Q[...,0]=P[...,0]*np.cos(th)+P[...,1]*np.sin(th); Q[...,1]=-P[...,0]*np.sin(th)+P[...,1]*np.cos(th)
    return Q
g2.v=rotf(g.v); g2.n=rotf(g.n)
Image.fromarray(se.render(g2,T,yaw=0.0,W=900,H=900,box=TB3,bg=(128,128,128))).save(f'{W}/v37_ht.png')
boxf=(0.0,(g.v[:,0].min()+g.v[:,0].max())/2,(g.v[:,0].max()-g.v[:,0].min())*1.05)
Image.fromarray(se.render(g,T,yaw=0.0,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/v37_front.png')
print('done')
