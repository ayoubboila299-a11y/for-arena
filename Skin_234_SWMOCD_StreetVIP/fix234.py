import sys
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image, ImageDraw
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
se.VIEW = 1254
def _samp_chunk(a,x,y):
    x=np.asarray(x); y=np.asarray(y)
    if x.size<=30000: return se._samp_orig(a,x,y)
    xf=x.ravel().astype(np.float32); yf=y.ravel().astype(np.float32); res=[]
    for i in range(0,xf.size,20000):
        res.append(se._samp_orig(a,xf[i:i+20000].reshape(1,-1),yf[i:i+20000].reshape(1,-1)))
    return np.concatenate(res,axis=1).reshape((x.shape[0],x.shape[1])+a.shape[2:])
se._samp_orig=se._samp; se._samp=_samp_chunk
W='/tmp/work_234'
g=se.load_geometry(open('/tmp/slim/swmocd.dff','rb').read())
uvm=se.UVMaps(g)
canvas=np.load(f'{W}/canvas234_final2.npy').astype(np.float32)
base=np.load(f'{W}/canvas234nc.npy').astype(np.float32)
NB=(0.0,0.62,0.50)
BG=np.array([128,128,128],np.float32)
def load1254(p):
    im=Image.open(p).convert('RGB')
    if im.size!=(1254,1254): im=im.resize((1254,1254),Image.LANCZOS)
    return np.array(im).astype(np.float32)
def silof(img,t=12): return np.abs(img-BG).max(2)>t
P,Nn,MH=uvm.raster_first([1])
idxH=np.where(MH); PVH=P[MH]
upv,depv,latv=PVH[:,0],PVH[:,1],PVH[:,2]
rv=np.sqrt(latv**2+depv**2)
# B) neck sides revert to base (feathered) - removes scribbles
cond=(np.abs(latv)>0.026)&(upv>0.482)&(upv<0.602)&(depv<0.04)&(rv<0.12)
tgt=np.zeros((2048,2048),bool); tgt[idxH[0][cond],idxH[1][cond]]=True
dist=cv2.distanceTransform(tgt.astype(np.uint8),cv2.DIST_L2,5)
al=np.clip(dist/10.0,0,1)
yy,xx=np.where(tgt)
canvas[yy,xx]=canvas[yy,xx]*(1-al[yy,xx][:,None])+base[yy,xx]*al[yy,xx][:,None]
print('neck revert texels',int(tgt.sum()))
# A) throat front sides repaint from front gen
sx,sy,_=se._px(0.0,PVH,NB,1254)
sel=(depv>0.005)&(np.abs(latv)>0.025)&(np.abs(latv)<0.058)&(upv>0.488)&(upv<0.568)&(rv<0.12)&(sx>=150)&(sx<=1104)&(sy>=200)&(sy<=1150)
gen=load1254(f'{W}/gen_neck_f.png')
gm=(silof(load1254(f'{W}/neck_f.png'))&silof(gen)).astype(np.float32)
msk=se._samp(gm,sx[sel].reshape(1,-1),sy[sel].reshape(1,-1)).reshape(-1)
cols=se._samp(gen,sx[sel].reshape(1,-1),sy[sel].reshape(1,-1)).reshape(-1,3).astype(np.float32)
tgt2=np.zeros((2048,2048),bool); tgt2[idxH[0][sel],idxH[1][sel]]=True
dist2=cv2.distanceTransform(tgt2.astype(np.uint8),cv2.DIST_L2,5)
yy,xx=idxH[0][sel],idxH[1][sel]
al2=np.clip(dist2[yy,xx]/8.0,0,1)*msk
canvas[yy,xx]=canvas[yy,xx]*(1-al2[:,None])+cols*al2[:,None]
print('throat repaint texels',int(sel.sum()),'mean al %.2f'%al2.mean())
# C) ear boundary softening blur band
Pe,Ne,ME=uvm.raster_first([8,9,10,11,13])
dil=cv2.dilate(ME.astype(np.uint8),np.ones((13,13),np.uint8))>0
ero=cv2.erode(ME.astype(np.uint8),np.ones((13,13),np.uint8))>0
band=dil&~ero
blur=cv2.GaussianBlur(canvas,(0,0),1.5)
canvas[band]=blur[band]
print('ear edge band',int(band.sum()))
np.save(f'{W}/canvas234_finalF.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design234_finalF.png')
up=g.v[:,0]
boxf=(0.0,(up.min()+up.max())/2,(up.max()-up.min())*1.05)
for nm,yaw in [('finF_front',0.0),('finF_back',np.pi),('finF_left',-np.pi/2),('finF_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
for nm,yaw in [('finF_neckf',0.0),('finF_neckb',np.pi),('finF_neckl',-np.pi/2),('finF_neckr',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=800,H=800,box=NB,bg=(128,128,128))).save(f'{W}/{nm}.png')
M2=Image.new('RGB',(2000,1028),(35,35,35)); dr=ImageDraw.Draw(M2)
for i,nm in enumerate(['finF_front','finF_back','finF_left','finF_right']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,1000))
    dr.text((i*500+8,6),nm,fill=(255,255,0)); M2.paste(im,(i*500,28))
M2.save(f'{W}/check234finalF_body.png')
M3=Image.new('RGB',(2000,528),(35,35,35)); dr3=ImageDraw.Draw(M3)
for i,nm in enumerate(['finF_neckf','finF_neckb','finF_neckl','finF_neckr']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,500))
    dr3.text((i*500+8,6),nm,fill=(255,255,0)); M3.paste(im,(i*500,28))
M3.save(f'{W}/check234finalF_neck.png')
im=Image.open(f'{W}/finF_neckf.png').convert('RGB')
im.crop((180,60,620,560)).resize((880,1000),Image.LANCZOS).save(f'{W}/zoomF_fin_f.png')
for sfx in ['l','r']:
    imx=Image.open(f'{W}/finF_neck{sfx}.png').convert('RGB')
    imx.crop((150,60,650,560)).resize((1000,1000),Image.LANCZOS).save(f'{W}/zoomF_fin_{sfx}.png')
print('done')
