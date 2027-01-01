import sys
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image, ImageDraw
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
W='/tmp/work_234'
g=se.load_geometry(open('/tmp/slim/swmocd.dff','rb').read())
uvm=se.UVMaps(g)
canvas=np.load(f'{W}/canvas234_finalV5.npy').astype(np.float32)
P,Nn,MH=uvm.raster_first([1])
idxH=np.where(MH); PVH=P[MH]
upH,depH,latH=PVH[:,0],PVH[:,1],PVH[:,2]
yyH,xxH=idxH
def mask_of(cond):
    t=np.zeros((2048,2048),bool); t[yyH[cond],xxH[cond]]=True; return t
# stronger cheek blur first
cond=(np.abs(latH)>0.045)&(depH>-0.05)&(depH<0.05)&(upH>0.575)&(upH<0.645)
tgt=mask_of(cond)
d=cv2.distanceTransform(tgt.astype(np.uint8),cv2.DIST_L2,5)
al=np.clip(d/6.0,0,1)*0.8
blur=cv2.GaussianBlur(canvas,(0,0),3.0)
yy,xx=np.where(tgt)
canvas[yy,xx]=canvas[yy,xx]*(1-al[yy,xx][:,None])+blur[yy,xx]*al[yy,xx][:,None]
print('cheek blur3',int(tgt.sum()))
# inpaint splat (sideburn front) + nape spots zones
z1=mask_of((np.abs(latH)>0.048)&(depH>0.002)&(depH<0.045)&(upH>0.62)&(upH<0.672))
z2=mask_of((depH<-0.018)&(upH>0.54)&(upH<0.605)&(np.abs(latH)>0.018))
zone=(z1|z2)&MH
print('inpaint zone',int(zone.sum()),'z1',int(z1.sum()),'z2',int(z2.sum()))
c8=np.clip(canvas,0,255).astype(np.uint8)
c8=cv2.inpaint(c8,zone.astype(np.uint8),4,cv2.INPAINT_TELEA)
canvas=c8.astype(np.float32)
np.save(f'{W}/canvas234_finalV6.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design234_finalV6.png')
NB=(0.0,0.62,0.50)
for nm,yaw in [('finV6_neckf',0.0),('finV6_neckb',np.pi),('finV6_neckl',-np.pi/2),('finV6_neckr',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=800,H=800,box=NB,bg=(128,128,128))).save(f'{W}/{nm}.png')
for sfx in ['l','r']:
    imx=Image.open(f'{W}/finV6_neck{sfx}.png').convert('RGB')
    imx.crop((150,60,650,560)).resize((1000,1000),Image.LANCZOS).save(f'{W}/zoomV6_{sfx}.png')
im=Image.open(f'{W}/finV6_neckf.png').convert('RGB')
im.crop((180,60,620,560)).resize((880,1000),Image.LANCZOS).save(f'{W}/zoomV6_f.png')
print('done')
