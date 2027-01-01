import sys
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
W='/tmp/work_285'
g=se.load_geometry(open('/tmp/slim/swat.dff','rb').read())
uvm=se.UVMaps(g)
canvas=np.load(f'{W}/canvas285d.npy').astype(np.float32)
HEAD=[12,13,14,15,17,18,19,20,21,22,27,40,45,57,58,59,60]
TORSO=[0,1,4,8,10,11,16,46,47,48,49,52,53,54,55,56,61,62,63,64,67]
def islm(ids):
    m=np.zeros((2048,2048),bool)
    for i in ids:
        _,_,M=uvm.raster_first([i]); m|=M
    return m
def Pmap(ids):
    P,Nn,M=uvm.raster_first(ids)
    up=np.zeros((2048,2048),np.float32); up[M]=P[M,0]
    return M,up
R,G,B=canvas[...,0],canvas[...,1],canvas[...,2]
lum=(R+G+B)/3
warm=(R>48)&(R>B+14)&(R>G+3)
allmask=islm(list(range(68)))
warm&=allmask
print('global warm texels',int(warm.sum()))
dist=cv2.distanceTransform(warm.astype(np.uint8),cv2.DIST_L2,5)
al=np.clip(dist/3.0,0,1)
tgt=np.array([19,19,21],np.float32)
canvas[warm]=canvas[warm]*(1-al[warm][:,None])+tgt*al[warm][:,None]
# collar second darken
Mt,upt=Pmap(TORSO); Mh,uph=Pmap(HEAD)
band=((Mt&(upt>0.55)&(upt<0.72))|(Mh&(uph>0.55)&(uph<0.72)))&(lum>38)
print('collar2 texels',int(band.sum()))
if band.any():
    dist=cv2.distanceTransform(band.astype(np.uint8),cv2.DIST_L2,5)
    al=np.clip(dist/4.0,0,1)
    canvas[band]=canvas[band]*(1-al[band][:,None])+(canvas[band]*0.6)*al[band][:,None]
np.save(f'{W}/canvas285e.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design285e.png')
HB=(0.0,0.74,0.32)
boxf=(0.0,(g.v[:,0].min()+g.v[:,0].max())/2,(g.v[:,0].max()-g.v[:,0].min())*1.05)
for nm,yaw in [('e_front',0.0),('e_back',np.pi),('e_left',-np.pi/2),('e_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
for nm,yaw in [('eh_front',0.0),('eh_back',np.pi),('eh_left',-np.pi/2),('eh_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=900,H=900,box=HB,bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=900,H=900,box=(0.0,-0.47,1.08),bg=(128,128,128))).save(f'{W}/e_legs.png')
print('done')
