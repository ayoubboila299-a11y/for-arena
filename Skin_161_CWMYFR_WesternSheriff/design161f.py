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
canvas=np.load(f'{W}/canvas161_final4.npy').astype(np.float32)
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
# 1) hat darken
idx,Pv,_=getP(list(range(36)))
upv=Pv[:,0]; yy0,xx0=idx[0],idx[1]
sel=(upv>0.73)&(xx0>=1550)&(yy0>=630)&(yy0<=1095)
yy,xx=yy0[sel],xx0[sel]
canvas[yy,xx]*=np.array([0.58,0.56,0.91],np.float32)
print('hat darken',int(sel.sum()))
canvas[958:994,2014:2048]=np.array([26,21,16],np.float32)
# 2) restore face/chin texels then bandana with redness mask
_,_,Mr=getP([10,21,2,6])
idx6,Pv6,_=getP([6])
m6=np.zeros((2048,2048),bool)
sel6=Pv6[:,0]>0.545
m6[idx6[0][sel6],idx6[1][sel6]]=True
canvas[Mr]=orig[Mr]
canvas[m6]=orig[m6]
print('restored face+chin6',int(Mr.sum()),int(m6.sum()))
def paint_red(data,yaw,genpath,cond,label):
    idx,Pv,_=data
    upv,depv,latv=Pv[:,0],Pv[:,1],Pv[:,2]
    sx,sy,_=se._px(yaw,Pv,BOXH,1024)
    sel=cond(upv,depv,latv)&(sx>=2)&(sx<=1021)&(sy>=2)&(sy<=1021)
    if sel.sum()==0:
        print(label,'EMPTY'); return
    gen=loadZ(genpath)
    gm=silof(gen).astype(np.float32)
    msk=se._samp(gm,sx[sel].reshape(1,-1),sy[sel].reshape(1,-1)).reshape(-1)
    cols=se._samp(gen,sx[sel].reshape(1,-1),sy[sel].reshape(1,-1)).reshape(-1,3).astype(np.float32)
    yy,xx=idx[0][sel],idx[1][sel]
    tgt=np.zeros((2048,2048),bool); tgt[yy,xx]=True
    dist=cv2.distanceTransform(tgt.astype(np.uint8),cv2.DIST_L2,5)
    redm=((cols[:,0]>55)&(cols[:,0]>cols[:,1]*1.35)&(cols[:,0]>cols[:,2]*1.25)).astype(np.float32)
    al=np.clip(dist[yy,xx]/3.0,0,1)*np.clip(msk*1.6,0,1)*redm
    canvas[yy,xx]=canvas[yy,xx]*(1-al[:,None])+cols*al[:,None]
    print(label,'texels',int(sel.sum()),'red %.2f'%redm.mean(),'mean al %.2f'%al.mean(),flush=True)
faceData=getP([10,21,2,6])
paint_red(faceData,-np.pi/2,f'{W}/gen_headL_al.png',lambda u,d,l:(l<-0.035)&(u>0.535)&(u<0.70),'BAND_L4')
paint_red(faceData,np.pi/2,f'{W}/gen_headR_al.png',lambda u,d,l:(l>0.035)&(u>0.535)&(u<0.70),'BAND_R4')
paint_red(faceData,0.0,f'{W}/gen_headF_al.png',lambda u,d,l:(d>0.015)&(u>0.535)&(u<0.695)&(np.abs(l)<0.10),'BAND_F4')
_,_,M21=getP([21]); canvas[M21]*=0.55
print('cig darken',int(M21.sum()))
# 3) small sleeve islands rects -> shirt dark
blum21=lum_of(cv2.blur(orig,(21,21))); shade=np.clip((blum21-35)/170.0,0,1)
v=(30+25*shade).astype(np.float32); shirtD=np.stack([v,v,v*1.01],2)
for isl in (15,16,19,20):
    f=np.where(g.isl==isl)[0]
    if len(f)==0: continue
    verts=np.unique(g.tri[f].ravel())
    u0,u1=g.uv[verts,0].min(),g.uv[verts,0].max()
    v0,v1=g.uv[verts,1].min(),g.uv[verts,1].max()
    x0,x1=int(u0*2047),int(u1*2047)+1
    y0,y1=int((1-v1)*2047),int((1-v0)*2047)+1
    x0,y0=max(x0,0),max(y0,0); x1,y1=min(x1,2048),min(y1,2048)
    canvas[y0:y1,x0:x1]=shirtD[y0:y1,x0:x1]
    print('isl',isl,'rect x',x0,x1,'y',y0,y1)
np.save(f'{W}/canvas161_final5.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design161_final5.png')
up=g.v[:,0]
boxf=(0.0,(up.min()+up.max())/2,(up.max()-up.min())*1.05)
for nm,yaw in [('v5_front',0.0),('v5_back',np.pi),('v5_left',-np.pi/2),('v5_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=700,H=700,box=BOXH,bg=(128,128,128))).save(f'{W}/v5_headF.png')
Image.fromarray(se.render(g,T,yaw=-np.pi/2,W=700,H=700,box=BOXH,bg=(128,128,128))).save(f'{W}/v5_headL.png')
Image.fromarray(se.render(g,T,yaw=np.pi,W=700,H=700,box=BOXH,bg=(128,128,128))).save(f'{W}/v5_headB.png')
M=Image.new('RGB',(2000,1028),(35,35,35)); dr=ImageDraw.Draw(M)
for i,nm in enumerate(['v5_front','v5_back','v5_left','v5_right']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,1000))
    dr.text((i*500+8,6),nm,fill=(255,255,0)); M.paste(im,(i*500,28))
M.save(f'{W}/check161v5_body.png')
print('done')
