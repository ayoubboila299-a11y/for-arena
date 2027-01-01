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
canvas=np.load(f'{W}/canvas234_final.npy').astype(np.float32)
base=np.load(f'{W}/canvas234nc.npy').astype(np.float32)
NB=(0.0,0.62,0.50)
BG=np.array([128,128,128],np.float32)
def load1254(p):
    im=Image.open(p).convert('RGB')
    if im.size!=(1254,1254): im=im.resize((1254,1254),Image.LANCZOS)
    return np.array(im).astype(np.float32)
def silof(img,t=12): return np.abs(img-BG).max(2)>t
def getP(ids):
    P,Nn,M=uvm.raster_first(ids)
    return np.where(M),P[M]
idxH,PVH=getP([1]); idxC,PVC=getP([1,0])
def rectify(data,yaw,genpath,origpath,cond,bbox,label,feather=8.0):
    idx,Pv=data
    upv,depv,latv=Pv[:,0],Pv[:,1],Pv[:,2]
    rv=np.sqrt(latv**2+depv**2)
    sx,sy,_=se._px(yaw,Pv,NB,1254)
    x0,y0,x1,y1=bbox
    sel=cond(upv,depv,latv,rv)&(sx>=x0)&(sx<=x1)&(sy>=y0)&(sy<=y1)
    gen=load1254(genpath)
    gm=(silof(load1254(origpath))&silof(gen)).astype(np.float32)
    msk=se._samp(gm,sx[sel].reshape(1,-1),sy[sel].reshape(1,-1)).reshape(-1)
    cols=se._samp(gen,sx[sel].reshape(1,-1),sy[sel].reshape(1,-1)).reshape(-1,3).astype(np.float32)
    tgt=np.zeros((2048,2048),bool); tgt[idx[0][sel],idx[1][sel]]=True
    dist=cv2.distanceTransform(tgt.astype(np.uint8),cv2.DIST_L2,5)
    yy,xx=idx[0][sel],idx[1][sel]
    al=np.clip(dist[yy,xx]/feather,0,1)*msk
    old=canvas[yy,xx]
    canvas[yy,xx]=old*(1-al[:,None])+cols*al[:,None]
    print(label,'texels',int(sel.sum()),'mean al %.2f'%al.mean(),flush=True)

# A) forehead + hairline front (extend up/dep ranges)
rectify((idxC,PVC),0.0,f'{W}/gen_neck_f.png',f'{W}/neck_f.png',
  lambda u,d,l,r:(d>-0.01)&(u<0.735)&(u>0.635)&(r<0.17)&(np.abs(l)<0.09),(180,230,1074,1090),'FOREHEAD')
# B) side seam bands (45deg corners) from side gens
rectify((idxH,PVH),-np.pi/2,f'{W}/gen_neck_l.png',f'{W}/neck_l.png',
  lambda u,d,l,r:(l>0.035)&(d>-0.045)&(d<0.045)&(u<0.705)&(u>0.53)&(r<0.135),(300,230,1000,1090),'SEAM_L')
rectify((idxH,PVH),np.pi/2,f'{W}/gen_neck_r.png',f'{W}/neck_r.png',
  lambda u,d,l,r:(l<-0.035)&(d>-0.045)&(d<0.045)&(u<0.705)&(u>0.53)&(r<0.135),(260,230,960,1090),'SEAM_R')
# C) neck sides down to collar
rectify((idxH,PVH),-np.pi/2,f'{W}/gen_neck_l.png',f'{W}/neck_l.png',
  lambda u,d,l,r:(l>0.028)&(d<0.035)&(u<0.605)&(u>0.485)&(r<0.12),(300,230,1000,1090),'NECK_L')
rectify((idxH,PVH),np.pi/2,f'{W}/gen_neck_r.png',f'{W}/neck_r.png',
  lambda u,d,l,r:(l<-0.028)&(d<0.035)&(u<0.605)&(u>0.485)&(r<0.12),(260,230,960,1090),'NECK_R')
# D) restore ear + glasses island texels from base (undo shared-UV leakage)
for label,ids in [('EARS',[8,9,10,11,13]),('GLASSES',[18,30,31])]:
    P,Nn,M=uvm.raster_first(ids)
    canvas[M]=base[M]
    print(label,'restored',int(M.sum()))
np.save(f'{W}/canvas234_final2.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design234_final2.png')
up=g.v[:,0]
boxf=(0.0,(up.min()+up.max())/2,(up.max()-up.min())*1.05)
for nm,yaw in [('fin2_front',0.0),('fin2_back',np.pi),('fin2_left',-np.pi/2),('fin2_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
for nm,yaw in [('fin2_neckf',0.0),('fin2_neckb',np.pi),('fin2_neckl',-np.pi/2),('fin2_neckr',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=800,H=800,box=NB,bg=(128,128,128))).save(f'{W}/{nm}.png')
M3=Image.new('RGB',(2000,528),(35,35,35)); dr3=ImageDraw.Draw(M3)
for i,nm in enumerate(['fin2_neckf','fin2_neckb','fin2_neckl','fin2_neckr']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,500))
    dr3.text((i*500+8,6),nm,fill=(255,255,0)); M3.paste(im,(i*500,28))
M3.save(f'{W}/check234final2_neck.png')
im=Image.open(f'{W}/fin2_neckf.png').convert('RGB')
im.crop((180,60,620,560)).resize((880,1000),Image.LANCZOS).save(f'{W}/zoom2_fin_f.png')
im2=Image.open(f'{W}/fin2_neckl.png').convert('RGB')
im2.crop((150,60,650,560)).resize((1000,1000),Image.LANCZOS).save(f'{W}/zoom2_fin_l.png')
im3=Image.open(f'{W}/fin2_neckr.png').convert('RGB')
im3.crop((150,60,650,560)).resize((1000,1000),Image.LANCZOS).save(f'{W}/zoom2_fin_r.png')
print('done')
