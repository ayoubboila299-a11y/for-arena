import sys
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
W='/tmp/work_234'
g=se.load_geometry(open('/tmp/slim/swmocd.dff','rb').read())
uvm=se.UVMaps(g)
canvas=np.load(f'{W}/canvas234_finalF.npy').astype(np.float32)
P,Nn,M=uvm.raster_first([1,0])
idx=np.where(M); Pv=P[M]
up,dep,lat=Pv[:,0],Pv[:,1],Pv[:,2]
rv=np.sqrt(lat**2+dep**2)
zone=np.zeros((2048,2048),bool)
sel=(dep>0.015)&(up>0.450)&(up<0.565)&(rv<0.17)
zone[idx[0][sel],idx[1][sel]]=True
lum=0.299*canvas[...,0]+0.587*canvas[...,1]+0.114*canvas[...,2]
sat=canvas.max(2)-canvas.min(2)
chain=zone&(lum>145)&(sat<48)
print('chain brighten texels',int(chain.sum()))
canvas[chain]=np.clip(canvas[chain]*1.18+18,0,255)
dil=cv2.dilate(chain.astype(np.uint8),np.ones((3,3),np.uint8))>0
ring=dil&~chain&zone
canvas[ring]=np.clip(canvas[ring]*1.10+8,0,255)
print('ring texels',int(ring.sum()))
np.save(f'{W}/canvas234_finalG.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design234_finalG.png')
NB=(0.0,0.62,0.50)
Image.fromarray(se.render(g,T,yaw=0.0,W=800,H=800,box=NB,bg=(128,128,128))).save(f'{W}/finG_neckf.png')
up2=g.v[:,0]
boxf=(0.0,(up2.min()+up2.max())/2,(up2.max()-up2.min())*1.02)
Image.fromarray(se.render(g,T,yaw=0.0,W=480,H=960,box=boxf,bg=(70,68,66))).save(f'{W}/finG_bodyf.png')
print('done')
