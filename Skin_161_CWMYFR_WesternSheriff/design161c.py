import sys
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image, ImageDraw
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
W='/tmp/work_161'
g=se.load_geometry(open('/tmp/slim/cwmyfr.dff','rb').read())
uvm=se.UVMaps(g)
orig=np.load(f'{W}/canvas_orig161.npy').astype(np.float32)
canvas=np.load(f'{W}/canvas161_final1.npy').astype(np.float32)
def _samp_chunk(a,x,y):
    x=np.asarray(x); y=np.asarray(y)
    if x.size<=30000: return se._samp_orig(a,x,y)
    xf=x.ravel().astype(np.float32); yf=y.ravel().astype(np.float32); res=[]
    for i in range(0,xf.size,20000):
        res.append(se._samp_orig(a,xf[i:i+20000].reshape(1,-1),yf[i:i+20000].reshape(1,-1)))
    return np.concatenate(res,axis=1).reshape((x.shape[0],x.shape[1])+a.shape[2:])
se._samp_orig=se._samp; se._samp=_samp_chunk
BG=np.array([128,128,128],np.float32)
def loadZ(p,Z=1024):
    im=Image.open(p).convert('RGB')
    if im.size!=(Z,Z): im=im.resize((Z,Z),Image.LANCZOS)
    return np.array(im).astype(np.float32)
def silof(img,t=12): return np.abs(img-BG).max(2)>t
def getP(ids):
    P,Nn,M=uvm.raster_first(ids)
    return (np.where(M),P[M],M)
def lum_of(c): return (0.299*c[...,0]+0.587*c[...,1]+0.114*c[...,2])
BOXH=(0.0,0.74,0.50)
def sample_gen(data,yaw,genpath,cond):
    idx,Pv,_=data
    upv,depv,latv=Pv[:,0],Pv[:,1],Pv[:,2]
    sx,sy,_=se._px(yaw,Pv,BOXH,1024)
    sel=cond(upv,depv,latv)&(sx>=2)&(sx<=1021)&(sy>=2)&(sy<=1021)
    gen=loadZ(genpath)
    gm=silof(gen).astype(np.float32)
    msk=se._samp(gm,sx[sel].reshape(1,-1),sy[sel].reshape(1,-1)).reshape(-1)
    cols=se._samp(gen,sx[sel].reshape(1,-1),sy[sel].reshape(1,-1)).reshape(-1,3).astype(np.float32)
    yy,xx=idx[0][sel],idx[1][sel]
    return yy,xx,cols,np.clip(msk*1.6,0,1)
def paint(data,yaw,genpath,cond,label,feather=3.0):
    yy,xx,cols,msk=sample_gen(data,yaw,genpath,cond)
    tgt=np.zeros((2048,2048),bool); tgt[yy,xx]=True
    dist=cv2.distanceTransform(tgt.astype(np.uint8),cv2.DIST_L2,5)
    al=np.clip(dist[yy,xx]/feather,0,1)*msk
    canvas[yy,xx]=canvas[yy,xx]*(1-al[:,None])+cols*al[:,None]
    print(label,'texels',len(yy),'mean al %.2f'%al.mean(),flush=True)
# 1) restore face+mouth texels from orig
_,_,Mface=getP([10,21])
canvas[Mface]=orig[Mface]
print('face restored',int(Mface.sum()))
faceData=getP([10,21])
UPLO,UPHI=0.572,0.695
# 2) bandana front (covers mouth/cig isl21)
paint(faceData,0.0,f'{W}/gen_headF.png',
  lambda u,d,l:(d>0.015)&(u>UPLO)&(u<UPHI)&(np.abs(l)<0.095),'BAND_F')
# 3) bandana sides wrap
paint(faceData,-np.pi/2,f'{W}/gen_headL.png',
  lambda u,d,l:(l<-0.045)&(u>UPLO)&(u<0.69),'BAND_L')
paint(faceData,np.pi/2,f'{W}/gen_headR.png',
  lambda u,d,l:(l>0.045)&(u>UPLO)&(u<0.69),'BAND_R')
# 4) bandana back tails (procedural dark red, fold-shaded)
blum9=lum_of(cv2.blur(orig,(9,9)))
fold=np.clip(blum9/150.0,0,1)
idx,Pv,_=faceData
upv,depv,latv=Pv[:,0],Pv[:,1],Pv[:,2]
sel=(depv<-0.055)&(upv>0.565)&(upv<0.665)&(np.abs(latv)<0.055)
yy,xx=idx[0][sel],idx[1][sel]
red=np.stack([118*(0.82+0.3*fold[yy,xx]),26*(0.82+0.3*fold[yy,xx]),24*(0.82+0.3*fold[yy,xx])],1).astype(np.float32)
tgt=np.zeros((2048,2048),bool); tgt[yy,xx]=True
dist=cv2.distanceTransform(tgt.astype(np.uint8),cv2.DIST_L2,5)
al=np.clip(dist[yy,xx]/3.0,0,1)*0.92
canvas[yy,xx]=canvas[yy,xx]*(1-al[:,None])+red*al[:,None]
print('bandana back tails',int(sel.sum()))
# 5) hat repaint full (overwrite face colors on crown/brim texels)
hatData=getP([27,30])
paint(hatData,0.0,f'{W}/gen_headF.png',lambda u,d,l:(d>-0.02),'HAT_F2')
paint(hatData,np.pi,f'{W}/gen_headB.png',lambda u,d,l:(d<0.02),'HAT_B2')
canvas[958:994,2014:2048]=np.array([30,24,18],np.float32)
# 6) boots darken
_,_,Mboot=getP([22,23,31,32,33,34])
canvas[Mboot]*=0.70
print('boots darkened',int(Mboot.sum()))
np.save(f'{W}/canvas161_final2.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design161_final2.png')
up=g.v[:,0]
boxf=(0.0,(up.min()+up.max())/2,(up.max()-up.min())*1.05)
for nm,yaw in [('v2_front',0.0),('v2_back',np.pi),('v2_left',-np.pi/2),('v2_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=700,H=700,box=BOXH,bg=(128,128,128))).save(f'{W}/v2_headF.png')
Image.fromarray(se.render(g,T,yaw=-np.pi/2,W=700,H=700,box=BOXH,bg=(128,128,128))).save(f'{W}/v2_headL.png')
Image.fromarray(se.render(g,T,yaw=np.pi,W=700,H=700,box=BOXH,bg=(128,128,128))).save(f'{W}/v2_headB.png')
M=Image.new('RGB',(2000,1028),(35,35,35)); dr=ImageDraw.Draw(M)
for i,nm in enumerate(['v2_front','v2_back','v2_left','v2_right']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,1000))
    dr.text((i*500+8,6),nm,fill=(255,255,0)); M.paste(im,(i*500,28))
M.save(f'{W}/check161v2_body.png')
print('done')
