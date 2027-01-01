import sys, json
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
W='/tmp/work_124/v2'
g=se.load_geometry(open('/tmp/slim/vmaff1.dff','rb').read())
uvm=se.UVMaps(g)
canvas=np.load(f'{W}/canvas_final7.npy').astype(np.float32)
fresh=np.load(f'{W}/canvas_final.npy').astype(np.float32)
orig=np.array(Image.open('/home/user/for-arena/Skin_124_Detective/124_vmaff1_2048.png').convert('RGB')).astype(np.float32)
LUM=np.array([0.299,0.587,0.114],np.float32)
Pt,_,Mt=uvm.raster_first([1,12,25,28])
up,dep,lat=Pt[...,0],Pt[...,1],Pt[...,2]
lum=canvas@LUM; flum=fresh@LUM; olum=orig@LUM
zone=Mt&(up>0.50)&(up<0.66)&(dep>0.02)&(dep<0.18)&(np.abs(lat)<0.07)
restore=zone&(olum>75)&(flum>72)&(lum<flum-35)
print('restore2 texels',int(restore.sum()))
canvas[restore]=fresh[restore]
np.save(f'{W}/canvas_final8.npy',canvas)
Image.fromarray(np.clip(canvas,0,255).astype(np.uint8)).save(f'{W}/design_final.png')
T=np.clip(canvas,0,255).astype(np.uint8)
meta=json.load(open(f'{W}/parts.json')); HB=tuple(meta['HB'])
boxf=(0.0,(g.v[:,0].min()+g.v[:,0].max())/2,(g.v[:,0].max()-g.v[:,0].min())*1.05)
for nm,yaw in [('v16_front',0.0),('v16_back',np.pi),('v16_side',-np.pi/2),('v16_side2',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=900,H=900,box=HB,bg=(128,128,128))).save(f'{W}/v16_hf.png')
print('done')
