import sys
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
W='/tmp/work_285'
g=se.load_geometry(open('/tmp/slim/swat.dff','rb').read())
canvas=np.load(f'{W}/canvas285f.npy').astype(np.float32)
R,G,B=canvas[...,0],canvas[...,1],canvas[...,2]
warm=(R>34)&(R>B+7)&(R>G+2)
print('global warm2 texels',int(warm.sum()))
dist=cv2.distanceTransform(warm.astype(np.uint8),cv2.DIST_L2,5)
al=np.clip(dist/2.0,0,1)
tgt=np.array([19,19,21],np.float32)
canvas[warm]=canvas[warm]*(1-al[warm][:,None])+tgt*al[warm][:,None]
np.save(f'{W}/canvas285g.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design285g.png')
HB=(0.0,0.74,0.32)
Image.fromarray(se.render(g,T,yaw=0.0,W=900,H=900,box=HB,bg=(128,128,128))).save(f'{W}/gh_front.png')
Image.fromarray(se.render(g,T,yaw=-np.pi/2,W=900,H=900,box=HB,bg=(128,128,128))).save(f'{W}/gh_left.png')
boxf=(0.0,(g.v[:,0].min()+g.v[:,0].max())/2,(g.v[:,0].max()-g.v[:,0].min())*1.05)
Image.fromarray(se.render(g,T,yaw=0.0,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/g_front.png')
print('done')
