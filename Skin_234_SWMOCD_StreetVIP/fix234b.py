import sys
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image, ImageDraw
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
W='/tmp/work_234'
g=se.load_geometry(open('/tmp/slim/swmocd.dff','rb').read())
uvm=se.UVMaps(g)
canvas=np.load(f'{W}/canvas234_finalV4.npy').astype(np.float32)
base=np.load(f'{W}/canvas234nc.npy').astype(np.float32)
P,Nn,MH=uvm.raster_first([1])
idxH=np.where(MH); PVH=P[MH]
upH,depH,latH=PVH[:,0],PVH[:,1],PVH[:,2]
yyH,xxH=idxH
def mask_of(cond):
    t=np.zeros((2048,2048),bool); t[yyH[cond],xxH[cond]]=True; return t
def feather_alpha(tgt,px):
    d=cv2.distanceTransform(tgt.astype(np.uint8),cv2.DIST_L2,5)
    return np.clip(d/px,0,1)
# 1) cheek streak stronger blur
cond=(np.abs(latH)>0.045)&(depH>-0.05)&(depH<0.05)&(upH>0.56)&(upH<0.66)
tgt=mask_of(cond); al=feather_alpha(tgt,6.0)*0.7
blur=cv2.GaussianBlur(canvas,(0,0),2.2)
yy,xx=np.where(tgt)
canvas[yy,xx]=canvas[yy,xx]*(1-al[yy,xx][:,None])+blur[yy,xx]*al[yy,xx][:,None]
print('cheek blur2',int(tgt.sum()))
# 2) neck back-side revert to base (kills chain scribbles/spots on side neck)
cond=(depH<0.0)&(upH>0.48)&(upH<0.575)&(np.abs(latH)>0.032)
tgt=mask_of(cond); al=feather_alpha(tgt,8.0)
yy,xx=np.where(tgt)
canvas[yy,xx]=canvas[yy,xx]*(1-al[yy,xx][:,None])+base[yy,xx]*al[yy,xx][:,None]
print('neck revert2',int(tgt.sum()))
# 3) ear restore clean (late)
Pe,Ne,ME=uvm.raster_first([8,9,10,11,13])
canvas[ME]=base[ME]
print('ear restored',int(ME.sum()))
# 4) temple hair remap inside ear mask only (orig-hair texels)
origc=np.load(f'{W}/canvas_orig234.npy').astype(np.float32)
lum0=0.299*origc[...,0]+0.587*origc[...,1]+0.114*origc[...,2]
sat0=origc.max(2)-origc.min(2)
hc=(lum0>108)&(sat0<38)
tmp=np.zeros((2048,2048),bool); tmp[yyH,xxH]=hc[yyH,xxH]
upimg=np.zeros((2048,2048),np.float32); depimg=np.zeros((2048,2048),np.float32)
upimg[yyH,xxH]=upH; depimg[yyH,xxH]=depH
tmp=tmp&~((depimg>0.02)&(upimg<0.70))
tmp=cv2.morphologyEx(tmp.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((11,11),np.uint8))>0
tmp=cv2.dilate(tmp.astype(np.uint8),np.ones((5,5),np.uint8))>0
tgt=tmp&ME
dist=cv2.distanceTransform(tgt.astype(np.uint8),cv2.DIST_L2,5)
al=np.clip(dist/5.0,0,1)
yy,xx=np.where(tgt)
lum=0.299*canvas[yy,xx,0]+0.587*canvas[yy,xx,1]+0.114*canvas[yy,xx,2]
ln=np.clip((lum-4)/100.0,0,1)
newc=np.stack([10+30*ln,8+25*ln,9+22*ln],1).astype(np.float32)
canvas[yy,xx]=canvas[yy,xx]*(1-al[yy,xx][:,None])+newc*al[yy,xx][:,None]
print('temple hair remap',int(tgt.sum()))
np.save(f'{W}/canvas234_finalV5.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design234_finalV5.png')
NB=(0.0,0.62,0.50)
for nm,yaw in [('finV5_neckf',0.0),('finV5_neckb',np.pi),('finV5_neckl',-np.pi/2),('finV5_neckr',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=800,H=800,box=NB,bg=(128,128,128))).save(f'{W}/{nm}.png')
up=g.v[:,0]
boxf=(0.0,(up.min()+up.max())/2,(up.max()-up.min())*1.05)
for nm,yaw in [('finV5_front',0.0),('finV5_back',np.pi),('finV5_left',-np.pi/2),('finV5_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
im=Image.open(f'{W}/finV5_neckf.png').convert('RGB')
im.crop((180,60,620,560)).resize((880,1000),Image.LANCZOS).save(f'{W}/zoomV5_f.png')
for sfx in ['l','r']:
    imx=Image.open(f'{W}/finV5_neck{sfx}.png').convert('RGB')
    imx.crop((150,60,650,560)).resize((1000,1000),Image.LANCZOS).save(f'{W}/zoomV5_{sfx}.png')
M3=Image.new('RGB',(2000,528),(35,35,35)); dr3=ImageDraw.Draw(M3)
for i,nm in enumerate(['finV5_neckf','finV5_neckb','finV5_neckl','finV5_neckr']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,500))
    dr3.text((i*500+8,6),nm,fill=(255,255,0)); M3.paste(im,(i*500,28))
M3.save(f'{W}/checkV5_neck.png')
print('done')
