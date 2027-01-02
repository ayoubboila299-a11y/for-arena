import sys
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image, ImageDraw
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
W='/tmp/work_161'
g=se.load_geometry(open('/tmp/slim/cwmyfr.dff','rb').read())
uvm=se.UVMaps(g)
canvas=np.load(f'{W}/canvas_orig161.npy').astype(np.float32)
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
def rectify(data,yaw,box,genpath,origpath,cond,label,feather=3.0):
    idx,Pv,_=data
    upv,depv,latv=Pv[:,0],Pv[:,1],Pv[:,2]
    sx,sy,_=se._px(yaw,Pv,box,1024)
    sel=cond(upv,depv,latv)&(sx>=2)&(sx<=1021)&(sy>=2)&(sy<=1021)
    if sel.sum()==0:
        print(label,'EMPTY skipped'); return
    gen=loadZ(genpath); org=loadZ(origpath)
    gm=(silof(org)&silof(gen)).astype(np.float32)
    msk=se._samp(gm,sx[sel].reshape(1,-1),sy[sel].reshape(1,-1)).reshape(-1)
    cols=se._samp(gen,sx[sel].reshape(1,-1),sy[sel].reshape(1,-1)).reshape(-1,3).astype(np.float32)
    tgt=np.zeros((2048,2048),bool); tgt[idx[0][sel],idx[1][sel]]=True
    dist=cv2.distanceTransform(tgt.astype(np.uint8),cv2.DIST_L2,5)
    yy,xx=idx[0][sel],idx[1][sel]
    al=np.clip(dist[yy,xx]/feather,0,1)*msk
    old=canvas[yy,xx]
    canvas[yy,xx]=old*(1-al[:,None])+cols*al[:,None]
    print(label,'texels',int(sel.sum()),'mean al %.2f'%al.mean(),flush=True)
BOXH=(0.0,0.74,0.50); BOXT=(0.0,0.34,0.90); BOXL=(0.0,-0.42,1.05); BOXF=(0.0,-0.92,0.42)
torsoData=getP([0,6,7,8,11,12,29])
armData=getP([13,14])
faceData=getP([10,21])
hatData=getP([27,30])
for k in range(2):
    rectify(torsoData,0.0,BOXT,f'{W}/gen_torsoF.png',f'{W}/orig_torsoF.png',
      lambda u,d,l:(d>-0.005)&(u<0.615)&(u>0.02),f'TORSO_F{k}')
    rectify(torsoData,np.pi,BOXT,f'{W}/gen_torsoB.png',f'{W}/orig_torsoB.png',
      lambda u,d,l:(d<0.005)&(u<0.615)&(u>0.02),f'TORSO_B{k}')
BOXW=(0.0,0.24,1.25)
rectify(armData,0.0,BOXW,f'{W}/gen_wideF.png',f'{W}/orig_wideF.png',
  lambda u,d,l:(d>0.0),'ARMS_F')
rectify(armData,np.pi,BOXW,f'{W}/gen_wideB.png',f'{W}/orig_wideB.png',
  lambda u,d,l:(d<0.0),'ARMS_B')
rectify(getP([1]),0.0,BOXL,f'{W}/gen_legsF.png',f'{W}/orig_legsF.png',
  lambda u,d,l:(u<0.09),'JEANS')
rectify(getP([22,23,31,32,33,34]),0.0,BOXF,f'{W}/gen_feetF.png',f'{W}/orig_feetF.png',
  lambda u,d,l: np.ones_like(u,dtype=bool),'BOOTS',feather=4.0)
rectify(faceData,0.0,BOXH,f'{W}/gen_headF.png',f'{W}/orig_headF.png',
  lambda u,d,l:(d>0.01)&(u>0.585),'FACE_F')
rectify(faceData,np.pi,BOXH,f'{W}/gen_headB.png',f'{W}/orig_headB.png',
  lambda u,d,l:(d<-0.01)&(u>0.585),'FACE_B')
rectify(faceData,-np.pi/2,BOXH,f'{W}/gen_headL.png',f'{W}/orig_headL.png',
  lambda u,d,l:(l<-0.02)&(u>0.585),'FACE_L')
rectify(faceData,np.pi/2,BOXH,f'{W}/gen_headR.png',f'{W}/orig_headR.png',
  lambda u,d,l:(l>0.02)&(u>0.585),'FACE_R')
rectify(hatData,0.0,BOXH,f'{W}/gen_headF.png',f'{W}/orig_headF.png',
  lambda u,d,l:(d>-0.02),'HAT_F')
rectify(hatData,np.pi,BOXH,f'{W}/gen_headB.png',f'{W}/orig_headB.png',
  lambda u,d,l:(d<0.02),'HAT_B')
# brim-top sliver block -> black leather
canvas[958:994,2014:2048]=np.array([30,24,18],np.float32)
print('sliver block painted')
np.save(f'{W}/canvas161_final1.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design161_final1.png')
up=g.v[:,0]
boxf=(0.0,(up.min()+up.max())/2,(up.max()-up.min())*1.05)
for nm,yaw in [('v1_front',0.0),('v1_back',np.pi),('v1_left',-np.pi/2),('v1_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=700,H=700,box=BOXH,bg=(128,128,128))).save(f'{W}/v1_headF.png')
Image.fromarray(se.render(g,T,yaw=-np.pi/2,W=700,H=700,box=BOXH,bg=(128,128,128))).save(f'{W}/v1_headL.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=700,H=700,box=BOXT,bg=(128,128,128))).save(f'{W}/v1_torsoF.png')
Image.fromarray(se.render(g,T,yaw=np.pi,W=700,H=700,box=BOXT,bg=(128,128,128))).save(f'{W}/v1_torsoB.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=650,H=650,box=BOXF,bg=(128,128,128))).save(f'{W}/v1_feetF.png')
M=Image.new('RGB',(2000,1028),(35,35,35)); dr=ImageDraw.Draw(M)
for i,nm in enumerate(['v1_front','v1_back','v1_left','v1_right']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,1000))
    dr.text((i*500+8,6),nm,fill=(255,255,0)); M.paste(im,(i*500,28))
M.save(f'{W}/check161_body.png')
print('done')
