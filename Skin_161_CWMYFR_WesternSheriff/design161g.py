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
canvas=np.load(f'{W}/canvas161_final5.npy').astype(np.float32)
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
def rectify(data,yaw,box,genpath,origpath,cond,label,feather=3.0,mode='direct'):
    idx,Pv,_=data
    upv,depv,latv=Pv[:,0],Pv[:,1],Pv[:,2]
    sx,sy,_=se._px(yaw,Pv,box,1024)
    sel=cond(upv,depv,latv)&(sx>=2)&(sx<=1021)&(sy>=2)&(sy<=1021)
    if sel.sum()==0:
        print(label,'EMPTY'); return
    gen=loadZ(genpath); org=loadZ(origpath)
    gm=(silof(org)&silof(gen)).astype(np.float32)
    msk=se._samp(gm,sx[sel].reshape(1,-1),sy[sel].reshape(1,-1)).reshape(-1)
    cols=se._samp(gen,sx[sel].reshape(1,-1),sy[sel].reshape(1,-1)).reshape(-1,3).astype(np.float32)
    if mode=='palette':
        L=(0.299*cols[:,0]+0.587*cols[:,1]+0.114*cols[:,2]).astype(np.float32)
        cols=np.stack([28+0.62*L,7+0.13*L,6+0.11*L],1).astype(np.float32)
    yy,xx=idx[0][sel],idx[1][sel]
    tgt=np.zeros((2048,2048),bool); tgt[yy,xx]=True
    dist=cv2.distanceTransform(tgt.astype(np.uint8),cv2.DIST_L2,5)
    al=np.clip(dist[yy,xx]/feather,0,1)*np.clip(msk*1.6,0,1)
    canvas[yy,xx]=canvas[yy,xx]*(1-al[:,None])+cols*al[:,None]
    print(label,'texels',int(sel.sum()),'mean al %.2f'%al.mean(),flush=True)
BOXT=(0.0,0.34,0.90); BOXH=(0.0,0.74,0.50)
# a) repaint isl6 front shirt (fix tan restore regression)
for k in range(2):
    rectify(getP([6]),0.0,BOXT,f'{W}/gen_torsoF.png',f'{W}/orig_torsoF.png',
      lambda u,d,l:(d>0.01)&(u<0.60),f'ISL6_F{k}')
# b) restore face texels, bandana core+palette lower
_,_,Mface=getP([10,21,2])
canvas[Mface]=orig[Mface]
faceData=getP([10,21,2,6])
rectify(faceData,-np.pi/2,BOXH,f'{W}/gen_headL_al.png',f'{W}/orig_headL.png',
  lambda u,d,l:(l<-0.035)&(u>0.60)&(u<0.70),'BAND_Lcore')
rectify(faceData,np.pi/2,BOXH,f'{W}/gen_headR_al.png',f'{W}/orig_headR.png',
  lambda u,d,l:(l>0.035)&(u>0.60)&(u<0.70),'BAND_Rcore')
rectify(faceData,0.0,BOXH,f'{W}/gen_headF_al.png',f'{W}/orig_headF.png',
  lambda u,d,l:(d>0.015)&(u>0.60)&(u<0.695)&(np.abs(l)<0.10),'BAND_Fcore')
rectify(faceData,-np.pi/2,BOXH,f'{W}/gen_headL_al.png',f'{W}/orig_headL.png',
  lambda u,d,l:(l<-0.035)&(u>0.555)&(u<=0.60),'BAND_Llow',mode='palette')
rectify(faceData,np.pi/2,BOXH,f'{W}/gen_headR_al.png',f'{W}/orig_headR.png',
  lambda u,d,l:(l>0.035)&(u>0.555)&(u<=0.60),'BAND_Rlow',mode='palette')
rectify(faceData,0.0,BOXH,f'{W}/gen_headF_al.png',f'{W}/orig_headF.png',
  lambda u,d,l:(d>0.015)&(u>0.555)&(u<=0.60)&(np.abs(l)<0.10),'BAND_Flow',mode='palette')
# c) plaid remnant cleanup on torso/sleeve texels
blum21=lum_of(cv2.blur(orig,(21,21))); shade=np.clip((blum21-35)/170.0,0,1)
v=(30+25*shade).astype(np.float32); shirtD=np.stack([v,v,v*1.01],2)
idx,Pv,_=getP([0,6,7,8,11,12,29])
upv=Pv[:,0]; yy,xx=idx[0],idx[1]
cur=canvas[yy,xx]
plaid=(upv>0.25)&((cur[:,0]-cur[:,1])>18)&((cur[:,2]-cur[:,1])>10)&(lum_of(cur)<135)
canvas[yy[plaid],xx[plaid]]=shirtD[yy[plaid],xx[plaid]]
print('plaid cleanup',int(plaid.sum()))
np.save(f'{W}/canvas161_final6.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design161_final6.png')
up=g.v[:,0]
boxf=(0.0,(up.min()+up.max())/2,(up.max()-up.min())*1.05)
for nm,yaw in [('v6_front',0.0),('v6_back',np.pi),('v6_left',-np.pi/2),('v6_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=700,H=700,box=BOXH,bg=(128,128,128))).save(f'{W}/v6_headF.png')
Image.fromarray(se.render(g,T,yaw=-np.pi/2,W=700,H=700,box=BOXH,bg=(128,128,128))).save(f'{W}/v6_headL.png')
Image.fromarray(se.render(g,T,yaw=np.pi,W=700,H=700,box=BOXH,bg=(128,128,128))).save(f'{W}/v6_headB.png')
M=Image.new('RGB',(2000,1028),(35,35,35)); dr=ImageDraw.Draw(M)
for i,nm in enumerate(['v6_front','v6_back','v6_left','v6_right']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,1000))
    dr.text((i*500+8,6),nm,fill=(255,255,0)); M.paste(im,(i*500,28))
M.save(f'{W}/check161v6_body.png')
print('done')
