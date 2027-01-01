import sys, json
sys.path.insert(0,'/home/user/for-arena')
import numpy as np
from PIL import Image
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
W='/tmp/work_124/v2'
g=se.load_geometry(open('/tmp/slim/vmaff1.dff','rb').read())
uvm=se.UVMaps(g)
canvas=np.load(f'{W}/canvas_final8.npy').astype(np.float32)
fresh=np.load(f'{W}/canvas_final.npy').astype(np.float32)
orig=np.array(Image.open('/home/user/for-arena/Skin_124_Detective/124_vmaff1_2048.png').convert('RGB')).astype(np.float32)
LUM=np.array([0.299,0.587,0.114],np.float32)
Pt,_,Mt=uvm.raster_first([1,12,25,28])
up,dep,lat=Pt[...,0],Pt[...,1],Pt[...,2]
lum=canvas@LUM; flum=fresh@LUM; olum=orig@LUM
zone=Mt&(up>0.48)&(up<0.68)&(dep>-0.02)&(dep<0.20)&(np.abs(lat)<0.09)
dark=zone&(olum>70)&(lum<52)
print('zone dark texels',int(dark.sum()),'fresh lum mean',round(float(flum[dark].mean()),1) if dark.any() else 0,'cur mean',round(float(lum[dark].mean()),1) if dark.any() else 0)
canvas[dark]=fresh[dark]
# second pass: any zone texel still much darker than fresh
lum=canvas@LUM
dark2=zone&(olum>70)&(lum<flum-30)&(lum<70)
print('pass2',int(dark2.sum()))
canvas[dark2]=fresh[dark2]
np.save(f'{W}/canvas_final9.npy',canvas)
Image.fromarray(np.clip(canvas,0,255).astype(np.uint8)).save(f'{W}/design_final.png')
T=np.clip(canvas,0,255).astype(np.uint8)
meta=json.load(open(f'{W}/parts.json')); HB=tuple(meta['HB'])
Image.fromarray(se.render(g,T,yaw=0.0,W=900,H=900,box=HB,bg=(128,128,128))).save(f'{W}/v17_hf.png')
boxf=(0.0,(g.v[:,0].min()+g.v[:,0].max())/2,(g.v[:,0].max()-g.v[:,0].min())*1.05)
Image.fromarray(se.render(g,T,yaw=0.0,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/v17_front.png')
print('done')
