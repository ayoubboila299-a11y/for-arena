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
canvas=np.load(f'{W}/canvas161_final2.npy').astype(np.float32)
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
def paint(data,yaw,genpath,cond,label,feather=3.0,prefilter=None):
    idx,Pv,_=data
    upv,depv,latv=Pv[:,0],Pv[:,1],Pv[:,2]
    sx,sy,_=se._px(yaw,Pv,BOXH,1024)
    sel=cond(upv,depv,latv)&(sx>=2)&(sx<=1021)&(sy>=2)&(sy<=1021)
    if prefilter is not None: sel=sel&prefilter(idx)
    if sel.sum()==0:
        print(label,'EMPTY'); return
    gen=loadZ(genpath)
    gm=silof(gen).astype(np.float32)
    msk=se._samp(gm,sx[sel].reshape(1,-1),sy[sel].reshape(1,-1)).reshape(-1)
    cols=se._samp(gen,sx[sel].reshape(1,-1),sy[sel].reshape(1,-1)).reshape(-1,3).astype(np.float32)
    yy,xx=idx[0][sel],idx[1][sel]
    tgt=np.zeros((2048,2048),bool); tgt[yy,xx]=True
    dist=cv2.distanceTransform(tgt.astype(np.uint8),cv2.DIST_L2,5)
    al=np.clip(dist[yy,xx]/feather,0,1)*np.clip(msk*1.6,0,1)
    canvas[yy,xx]=canvas[yy,xx]*(1-al[:,None])+cols*al[:,None]
    print(label,'texels',int(sel.sum()),'mean al %.2f'%al.mean(),flush=True)
# a) hat atlas bbox paint (up>0.73)
def inbbox(idx):
    yy,xx=idx
    return (xx>=1550)&(yy>=630)&(yy<=1095)
hatAll=getP([10,27,30])
paint(hatAll,0.0,f'{W}/gen_headF.png',lambda u,d,l:(d>-0.02)&(u>0.73),'HATBOX_F',feather=2.0,prefilter=inbbox)
paint(hatAll,np.pi,f'{W}/gen_headB.png',lambda u,d,l:(d<0.02)&(u>0.73),'HATBOX_B',feather=2.0,prefilter=inbbox)
canvas[958:994,2014:2048]=np.array([30,24,18],np.float32)
# b) bandana extend sides+front lower
faceData=getP([10,21])
paint(faceData,-np.pi/2,f'{W}/gen_headL.png',lambda u,d,l:(l<-0.035)&(u>0.545)&(u<0.70),'BAND_L2')
paint(faceData,np.pi/2,f'{W}/gen_headR.png',lambda u,d,l:(l>0.035)&(u>0.545)&(u<0.70),'BAND_R2')
paint(faceData,0.0,f'{W}/gen_headF.png',lambda u,d,l:(d>0.015)&(u>0.545)&(u<0.695)&(np.abs(l)<0.10),'BAND_F2')
# cig texels solid dark red
_,_,M21=getP([21])
canvas[M21]=np.array([92,20,20],np.float32)
print('cig texels darkened',int(M21.sum()))
# c) back hair darken
idx,Pv,_=getP([10])
upv,depv,latv=Pv[:,0],Pv[:,1],Pv[:,2]
sel=(depv<-0.03)&(upv>0.60)&(upv<0.745)
yy,xx=idx[0][sel],idx[1][sel]
canvas[yy,xx]*=0.48
print('back hair darken',int(sel.sum()))
# d) collar texels up>0.60 (isl7/29) -> dark shirt
blum21=lum_of(cv2.blur(orig,(21,21)))
shade=np.clip((blum21-35)/170.0,0,1)
v=(30+25*shade).astype(np.float32)
shirtD=np.stack([v,v,v*1.01],2)
idx,Pv,_=getP([7,29])
upv=Pv[:,0]
sel=upv>0.60
yy,xx=idx[0][sel],idx[1][sel]
canvas[yy,xx]=shirtD[yy,xx]
print('collar darken',int(sel.sum()))
np.save(f'{W}/canvas161_final3.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design161_final3.png')
up=g.v[:,0]
boxf=(0.0,(up.min()+up.max())/2,(up.max()-up.min())*1.05)
for nm,yaw in [('v3_front',0.0),('v3_back',np.pi),('v3_left',-np.pi/2),('v3_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=700,H=700,box=BOXH,bg=(128,128,128))).save(f'{W}/v3_headF.png')
Image.fromarray(se.render(g,T,yaw=-np.pi/2,W=700,H=700,box=BOXH,bg=(128,128,128))).save(f'{W}/v3_headL.png')
Image.fromarray(se.render(g,T,yaw=np.pi,W=700,H=700,box=BOXH,bg=(128,128,128))).save(f'{W}/v3_headB.png')
M=Image.new('RGB',(2000,1028),(35,35,35)); dr=ImageDraw.Draw(M)
for i,nm in enumerate(['v3_front','v3_back','v3_left','v3_right']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,1000))
    dr.text((i*500+8,6),nm,fill=(255,255,0)); M.paste(im,(i*500,28))
M.save(f'{W}/check161v3_body.png')
print('done')
