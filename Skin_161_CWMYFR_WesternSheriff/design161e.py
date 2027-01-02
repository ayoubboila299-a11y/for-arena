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
def align(genp,orgp,outp):
    gen=loadZ(genp); org=loadZ(orgp)
    def bbox(s):
        ys,xs=np.where(s)
        return xs.min(),ys.min(),xs.max(),ys.max()
    gx0,gy0,gx1,gy1=bbox(silof(gen)); ox0,oy0,ox1,oy1=bbox(silof(org))
    gw,gh=gx1-gx0+1,gy1-gy0+1; ow,oh=ox1-ox0+1,oy1-oy0+1
    s=((ow/gw)+(oh/gh))/2
    gcx,gcy=(gx0+gx1)/2,(gy0+gy1)/2; ocx,ocy=(ox0+ox1)/2,(oy0+oy1)/2
    M=np.array([[s,0,ocx-s*gcx],[0,s,ocy-s*gcy]],np.float32)
    out=cv2.warpAffine(gen,M,(1024,1024),borderValue=(128,128,128))
    Image.fromarray(np.clip(out,0,255).astype(np.uint8)).save(outp)
    print(outp,'scale %.3f'%s)
for nm in ['headF','headB','headL','headR']:
    align(f'{W}/gen_{nm}.png',f'{W}/orig_{nm}.png',f'{W}/gen_{nm}_al.png')
def getP(ids):
    P,Nn,M=uvm.raster_first(ids)
    return (np.where(M),P[M],M)
def lum_of(c): return (0.299*c[...,0]+0.587*c[...,1]+0.114*c[...,2])
BOXH=(0.0,0.74,0.50)
def paint(data,yaw,genpath,cond,label,feather=3.0):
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
    al=np.clip(dist[yy,xx]/feather,0,1)*np.clip(msk*1.6,0,1)
    canvas[yy,xx]=canvas[yy,xx]*(1-al[:,None])+cols*al[:,None]
    print(label,'texels',int(sel.sum()),'mean al %.2f'%al.mean(),flush=True)
# 1) hat ratio paint (bbox & up>0.73) preserving orig shading
genF=loadZ(f'{W}/gen_headF.png')
hatreg=genF[40:300,300:724].reshape(-1,3)
hatBase=np.median(hatreg,axis=0)
_,_,Mhat=getP([27,30])
origMean=orig[Mhat].mean(0)
ratio=np.clip(hatBase/np.maximum(origMean,1),0.25,1.7).astype(np.float32)
print('hatBase',hatBase,'origMean',origMean.round(1),'ratio',ratio.round(2))
idx,Pv,_=getP(list(range(36)))
upv=Pv[:,0]
yy0,xx0=idx[0],idx[1]
sel=(upv>0.73)&(xx0>=1550)&(yy0>=630)&(yy0<=1095)
yy,xx=yy0[sel],xx0[sel]
canvas[yy,xx]=orig[yy,xx]*ratio
print('hat ratio paint',int(sel.sum()))
canvas[958:994,2014:2048]=np.array([30,24,18],np.float32)
# 2) restore face, bandana with aligned gens
_,_,Mface=getP([10,21,2])
canvas[Mface]=orig[Mface]
faceData=getP([10,21,2])
paint(faceData,-np.pi/2,f'{W}/gen_headL_al.png',lambda u,d,l:(l<-0.035)&(u>0.545)&(u<0.70),'BAND_L3')
paint(faceData,np.pi/2,f'{W}/gen_headR_al.png',lambda u,d,l:(l>0.035)&(u>0.545)&(u<0.70),'BAND_R3')
paint(faceData,0.0,f'{W}/gen_headF_al.png',lambda u,d,l:(d>0.015)&(u>0.545)&(u<0.695)&(np.abs(l)<0.10),'BAND_F3')
_,_,M21=getP([21]); canvas[M21]=np.array([92,20,20],np.float32)
# back tails re-paint feathered
idx,Pv,_=faceData
upv,depv,latv=Pv[:,0],Pv[:,1],Pv[:,2]
sel=(depv<-0.055)&(upv>0.565)&(upv<0.665)&(np.abs(latv)<0.055)
yy,xx=idx[0][sel],idx[1][sel]
blum9=lum_of(cv2.blur(orig,(9,9))); fold=np.clip(blum9/150.0,0,1)
red=np.stack([118*(0.82+0.3*fold[yy,xx]),26*(0.82+0.3*fold[yy,xx]),24*(0.82+0.3*fold[yy,xx])],1).astype(np.float32)
tgt=np.zeros((2048,2048),bool); tgt[yy,xx]=True
dist=cv2.distanceTransform(tgt.astype(np.uint8),cv2.DIST_L2,5)
al=np.clip(dist[yy,xx]/5.0,0,1)*0.92
canvas[yy,xx]=canvas[yy,xx]*(1-al[:,None])+red*al[:,None]
print('tails',int(sel.sum()))
# 3) back hair darken + collar + small sleeve islands
idx,Pv,_=getP([10])
upv,depv,latv=Pv[:,0],Pv[:,1],Pv[:,2]
sel=(depv<-0.03)&(upv>0.60)&(upv<0.745)
yy,xx=idx[0][sel],idx[1][sel]
canvas[yy,xx]=orig[yy,xx]*0.48
print('back hair',int(sel.sum()))
blum21=lum_of(cv2.blur(orig,(21,21))); shade=np.clip((blum21-35)/170.0,0,1)
v=(30+25*shade).astype(np.float32); shirtD=np.stack([v,v,v*1.01],2)
idx,Pv,_=getP([7,29])
sel=Pv[:,0]>0.60
yy,xx=idx[0][sel],idx[1][sel]
canvas[yy,xx]=shirtD[yy,xx]
print('collar',int(sel.sum()))
# small islands 15,16,19,20 sleeve details -> dark shirt sampled from aligned wide gens? use shirtD multiply orig shading
idx,Pv,_=getP([15,16,19,20])
yy,xx=idx[0],idx[1]
canvas[yy,xx]=shirtD[yy,xx]
print('small sleeve isl',int(len(yy)))
# boot tops isl4,5 darken like boots
_,_,Mb45=getP([4,5])
canvas[Mb45]*=0.70
np.save(f'{W}/canvas161_final4.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design161_final4.png')
up=g.v[:,0]
boxf=(0.0,(up.min()+up.max())/2,(up.max()-up.min())*1.05)
for nm,yaw in [('v4_front',0.0),('v4_back',np.pi),('v4_left',-np.pi/2),('v4_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=700,H=700,box=BOXH,bg=(128,128,128))).save(f'{W}/v4_headF.png')
Image.fromarray(se.render(g,T,yaw=-np.pi/2,W=700,H=700,box=BOXH,bg=(128,128,128))).save(f'{W}/v4_headL.png')
Image.fromarray(se.render(g,T,yaw=np.pi,W=700,H=700,box=BOXH,bg=(128,128,128))).save(f'{W}/v4_headB.png')
M=Image.new('RGB',(2000,1028),(35,35,35)); dr=ImageDraw.Draw(M)
for i,nm in enumerate(['v4_front','v4_back','v4_left','v4_right']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,1000))
    dr.text((i*500+8,6),nm,fill=(255,255,0)); M.paste(im,(i*500,28))
M.save(f'{W}/check161v4_body.png')
print('done')
