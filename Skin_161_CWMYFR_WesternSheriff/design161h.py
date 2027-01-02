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
canvas=np.load(f'{W}/canvas161_final6.npy').astype(np.float32)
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
def paint_pal(data,yaw,genpath,cond,label):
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
    L=(0.299*cols[:,0]+0.587*cols[:,1]+0.114*cols[:,2]).astype(np.float32)
    cols=np.stack([28+0.62*L,7+0.13*L,6+0.11*L],1).astype(np.float32)
    yy,xx=idx[0][sel],idx[1][sel]
    tgt=np.zeros((2048,2048),bool); tgt[yy,xx]=True
    dist=cv2.distanceTransform(tgt.astype(np.uint8),cv2.DIST_L2,5)
    al=np.clip(dist[yy,xx]/4.0,0,1)*np.clip(msk*1.6,0,1)
    canvas[yy,xx]=canvas[yy,xx]*(1-al[:,None])+cols*al[:,None]
    print(label,'texels',int(sel.sum()),'mean al %.2f'%al.mean(),flush=True)
# 1) restore side bandana zones from orig (isl10 sides)
idx,Pv,_=getP([10])
upv,depv,latv=Pv[:,0],Pv[:,1],Pv[:,2]
sel=(np.abs(latv)>0.040)&(upv>0.53)&(upv<0.70)
yy,xx=idx[0][sel],idx[1][sel]
canvas[yy,xx]=orig[yy,xx]
print('side restore',int(sel.sum()))
# restore cig texels
_,_,M21=getP([21]); canvas[M21]=orig[M21]
# restore front neck center below jaw
sel=(depv>0.04)&(upv>0.545)&(upv<0.578)&(np.abs(latv)<0.055)
yy,xx=idx[0][sel],idx[1][sel]
canvas[yy,xx]=orig[yy,xx]
print('neck restore',int(sel.sum()))
# 2) side bandana palette full zone
faceData=getP([10,21,2])
paint_pal(faceData,-np.pi/2,f'{W}/gen_headL_al.png',lambda u,d,l:(l<-0.040)&(u>0.545)&(u<0.70),'BAND_Lpal')
paint_pal(faceData,np.pi/2,f'{W}/gen_headR_al.png',lambda u,d,l:(l>0.040)&(u>0.545)&(u<0.70),'BAND_Rpal')
# front cheek corners palette (kill purple bits)
paint_pal(faceData,0.0,f'{W}/gen_headF_al.png',lambda u,d,l:(d>0.015)&(u>0.60)&(u<0.695)&(np.abs(l)>0.075)&(np.abs(l)<0.105),'BAND_cheek')
# cig palette from front gen
paint_pal(getP([21]),0.0,f'{W}/gen_headF_al.png',lambda u,d,l: np.ones_like(u,dtype=bool),'CIG_pal')
# 3) plaid remnant cleanup by orig-equality on torso texels
blum21=lum_of(cv2.blur(orig,(21,21))); shade=np.clip((blum21-35)/170.0,0,1)
v=(30+25*shade).astype(np.float32); shirtD=np.stack([v,v,v*1.01],2)
idx,Pv,_=getP([0,6,7,8,11,12,29])
upv=Pv[:,0]; yy,xx=idx[0],idx[1]
cur=canvas[yy,xx]; ori=orig[yy,xx]
same=(np.abs(cur-ori).max(1)<14)
plaidish=((ori[:,0]-ori[:,1])>14)&((ori[:,2]-ori[:,1])>6)
m=same&plaidish&(upv>0.20)
canvas[yy[m],xx[m]]=shirtD[yy[m],xx[m]]
print('plaid equality cleanup',int(m.sum()))
np.save(f'{W}/canvas161_final7.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design161_final7.png')
up=g.v[:,0]
boxf=(0.0,(up.min()+up.max())/2,(up.max()-up.min())*1.05)
for nm,yaw in [('v7_front',0.0),('v7_back',np.pi),('v7_left',-np.pi/2),('v7_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=700,H=700,box=BOXH,bg=(128,128,128))).save(f'{W}/v7_headF.png')
Image.fromarray(se.render(g,T,yaw=-np.pi/2,W=700,H=700,box=BOXH,bg=(128,128,128))).save(f'{W}/v7_headL.png')
Image.fromarray(se.render(g,T,yaw=np.pi,W=700,H=700,box=BOXH,bg=(128,128,128))).save(f'{W}/v7_headB.png')
M=Image.new('RGB',(2000,1028),(35,35,35)); dr=ImageDraw.Draw(M)
for i,nm in enumerate(['v7_front','v7_back','v7_left','v7_right']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,1000))
    dr.text((i*500+8,6),nm,fill=(255,255,0)); M.paste(im,(i*500,28))
M.save(f'{W}/check161v7_body.png')
print('done')
