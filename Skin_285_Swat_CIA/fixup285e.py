import sys
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
W='/tmp/work_285'
g=se.load_geometry(open('/tmp/slim/swat.dff','rb').read())
canvas=np.load(f'{W}/canvas285g.npy').astype(np.float32)
orig=np.load(f'{W}/canvas_orig.npy').astype(np.float32)
oR,oG,oB=orig[...,0],orig[...,1],orig[...,2]
skin=(oR>58)&(oR>oB+16)&(oR>oG+6)
print('orig skin texels',int(skin.sum()))
dist=cv2.distanceTransform(skin.astype(np.uint8),cv2.DIST_L2,5)
al=np.clip(dist/2.0,0,1)
canvas[skin]=canvas[skin]*(1-al[skin][:,None])+(canvas[skin]*0.32)*al[skin][:,None]
np.save(f'{W}/canvas285h.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design285h.png')
HB=(0.0,0.74,0.32)
Image.fromarray(se.render(g,T,yaw=0.0,W=900,H=900,box=HB,bg=(128,128,128))).save(f'{W}/hh_front.png')
Image.fromarray(se.render(g,T,yaw=-np.pi/2,W=900,H=900,box=HB,bg=(128,128,128))).save(f'{W}/hh_left.png')
Image.fromarray(se.render(g,T,yaw=np.pi,W=900,H=900,box=HB,bg=(128,128,128))).save(f'{W}/hh_back.png')
print('done')
