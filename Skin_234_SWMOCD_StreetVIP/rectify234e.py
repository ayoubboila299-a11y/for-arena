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
canvas=np.load(f'{W}/canvas234nc.npy').astype(np.float32)
base=canvas.copy()
NB=(0.0,0.62,0.50)
BG=np.array([128,128,128],np.float32)
def load1254(p):
    im=Image.open(p).convert('RGB')
    if im.size!=(1254,1254): im=im.resize((1254,1254),Image.LANCZOS)
    return np.array(im).astype(np.float32)
def silof(img,t=12): return np.abs(img-BG).max(2)>t
def getP(ids):
    P,Nn,M=uvm.raster_first(ids)
    return np.where(M),P[M],M
idxH,PVH,MH=getP([1]); idxC,PVC,MC=getP([1,0])
def rectify(data,yaw,genpath,origpath,cond,bbox,label,feather=6.0):
    idx,Pv,_=data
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

rectify((idxH,PVH,MH),-np.pi/2,f'{W}/gen_neck_l.png',f'{W}/neck_l.png',
  lambda u,d,l,r:(l>0.045)&(u<0.72)&(u>0.50)&(r<0.135),(150,180,1104,1150),'SIDE_L')
rectify((idxH,PVH,MH),np.pi/2,f'{W}/gen_neck_r.png',f'{W}/neck_r.png',
  lambda u,d,l,r:(l<-0.045)&(u<0.72)&(u>0.50)&(r<0.135),(150,180,1104,1150),'SIDE_R')
rectify((idxC,PVC,MC),0.0,f'{W}/gen_neck_f.png',f'{W}/neck_f.png',
  lambda u,d,l,r:(d>-0.01)&(u<0.735)&(u>0.455)&(r<0.17),(120,180,1134,1150),'FRONT')
rectify((idxC,PVC,MC),np.pi,f'{W}/gen_neck_b.png',f'{W}/neck_b.png',
  lambda u,d,l,r:(d<-0.01)&(u<0.72)&(u>0.475)&(r<0.15),(120,180,1134,1150),'BACK')
# full ear + glasses restore from base
for label,ids in [('EARS',[8,9,10,11,13]),('GLASSES',[18,30,31])]:
    P,Nn,M=uvm.raster_first(ids)
    canvas[M]=base[M]
    print(label,'restored',int(M.sum()))
# inpaint UV gaps near head (center seam bleed fix)
Pall,Nall,Mall=uvm.raster_first(list(range(38)))
dil=cv2.dilate(MH.astype(np.uint8),np.ones((15,15),np.uint8))>0
gap=dil&~Mall
print('uv gap inpaint texels',int(gap.sum()))
c8=np.clip(canvas,0,255).astype(np.uint8)
c8=cv2.inpaint(c8,gap.astype(np.uint8),4,cv2.INPAINT_TELEA)
canvas=c8.astype(np.float32)
def lum_of(c): return (0.299*c[...,0]+0.587*c[...,1]+0.114*c[...,2])
upH,depH,latH=PVH[:,0],PVH[:,1],PVH[:,2]
rvH=np.sqrt(latH**2+depH**2)
yyH,xxH=idxH
# neck side tone match to face skin
fm=(depH>0.05)&(upH>0.56)&(upH<0.66)&(np.abs(latH)<0.05)
faceMean=canvas[yyH[fm],xxH[fm]].mean(0)
faceLum=float((0.299*faceMean[0]+0.587*faceMean[1]+0.114*faceMean[2]))
ratio=(faceMean/max(faceLum,1e-6)).astype(np.float32)
cond=(depH<0.012)&(depH>-0.012)&(np.abs(latH)>0.018)&(upH>0.478)&(upH<0.600)
tgt=np.zeros((2048,2048),bool); tgt[yyH[cond],xxH[cond]]=True
dist=cv2.distanceTransform(tgt.astype(np.uint8),cv2.DIST_L2,5)
al=np.clip(dist/8.0,0,1)
yy,xx=np.where(tgt)
lum=lum_of(canvas[yy,xx])
newc=lum[:,None]*ratio[None,:]
canvas[yy,xx]=canvas[yy,xx]*(1-al[yy,xx][:,None])+newc*al[yy,xx][:,None]
print('neck tone texels',int(tgt.sum()),'faceMean',faceMean.round(1))
# cheek streak mild blur
cond=(np.abs(latH)>0.04)&(depH>-0.07)&(depH<0.07)&(upH>0.54)&(upH<0.69)
tgt=np.zeros((2048,2048),bool); tgt[yyH[cond],xxH[cond]]=True
dist=cv2.distanceTransform(tgt.astype(np.uint8),cv2.DIST_L2,5)
al=np.clip(dist/6.0,0,1)*0.55
blur=cv2.GaussianBlur(canvas,(0,0),1.5)
yy,xx=np.where(tgt)
canvas[yy,xx]=canvas[yy,xx]*(1-al[yy,xx][:,None])+blur[yy,xx]*al[yy,xx][:,None]
print('cheek blur texels',int(tgt.sum()))
# chain silver paint (front dip + back nape), only over dark current texels
def chainpaint(yaw,genpath,cond,label):
    upv,depv,latv=PVC[:,0],PVC[:,1],PVC[:,2]
    rv=np.sqrt(latv**2+depv**2)
    sx,sy,_=se._px(yaw,PVC,NB,1254)
    sel=cond(upv,depv,latv,rv)&(sx>=120)&(sx<=1134)&(sy>=180)&(sy<=1150)
    gen=load1254(genpath)
    cols=se._samp(gen,sx[sel].reshape(1,-1),sy[sel].reshape(1,-1)).reshape(-1,3).astype(np.float32)
    gl=0.299*cols[:,0]+0.587*cols[:,1]+0.114*cols[:,2]
    gs=cols.max(1)-cols.min(1)
    yy,xx=idxC[0][sel],idxC[1][sel]
    cur=lum_of(canvas[yy,xx])
    m=(gl>140)&(gs<55)&(cur<150)
    chain=np.zeros((2048,2048),bool); chain[yy[m],xx[m]]=True
    tgt=chain.copy()
    dist=cv2.distanceTransform(tgt.astype(np.uint8),cv2.DIST_L2,5)
    al=np.clip(dist/3.0,0,1)
    silver=np.clip(cols[m]*1.13+12,0,255)
    canvas[yy[m],xx[m]]=canvas[yy[m],xx[m]]*(1-al[yy[m],xx[m]][:,None])+silver*al[yy[m],xx[m]][:,None]
    dil=cv2.dilate(chain.astype(np.uint8),np.ones((3,3),np.uint8))>0
    ring=dil&~chain
    curl=lum_of(canvas)
    ring=ring&(curl<155)
    grey=np.array([150,155,165],np.float32)
    canvas[ring]=canvas[ring]*0.45+grey*0.55
    print(label,'chain texels',int(m.sum()),'halo',int(ring.sum()))
chainpaint(0.0,f'{W}/gen_neck_f.png',lambda u,d,l,r:(d>0.015)&(u>0.38)&(u<0.565)&(r<0.17),'CHAIN_F')
chainpaint(np.pi,f'{W}/gen_neck_b.png',lambda u,d,l,r:(d<-0.03)&(u>0.455)&(u<0.565)&(r<0.16),'CHAIN_B')
# uniform hair remap (final)
origc=np.load(f'{W}/canvas_orig234.npy').astype(np.float32)
lum0=0.299*origc[...,0]+0.587*origc[...,1]+0.114*origc[...,2]
sat0=origc.max(2)-origc.min(2)
hc=(lum0>108)&(sat0<38)&(np.zeros((2048,2048),np.float32)==0)
tmp=np.zeros((2048,2048),bool); tmp[yyH,xxH]=hc[yyH,xxH]&MH[yyH,xxH]
upimg=np.zeros((2048,2048),np.float32); depimg=np.zeros((2048,2048),np.float32)
upimg[yyH,xxH]=upH; depimg[yyH,xxH]=depH
tmp=tmp&~((depimg>0.02)&(upimg<0.70))
tmp=cv2.morphologyEx(tmp.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((11,11),np.uint8))>0
tmp=cv2.dilate(tmp.astype(np.uint8),np.ones((5,5),np.uint8))>0
tgt=tmp&MH
dist=cv2.distanceTransform(tgt.astype(np.uint8),cv2.DIST_L2,5)
al=np.clip(dist/5.0,0,1)
yy,xx=np.where(tgt)
lum=lum_of(canvas[yy,xx])
ln=np.clip((lum-4)/100.0,0,1)
newc=np.stack([10+30*ln,8+25*ln,9+22*ln],1).astype(np.float32)
canvas[yy,xx]=canvas[yy,xx]*(1-al[yy,xx][:,None])+newc*al[yy,xx][:,None]
print('hair remap texels',int(tgt.sum()))
np.save(f'{W}/canvas234_finalV4.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design234_finalV4.png')
up=g.v[:,0]
boxf=(0.0,(up.min()+up.max())/2,(up.max()-up.min())*1.05)
for nm,yaw in [('finV4_front',0.0),('finV4_back',np.pi),('finV4_left',-np.pi/2),('finV4_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
for nm,yaw in [('finV4_neckf',0.0),('finV4_neckb',np.pi),('finV4_neckl',-np.pi/2),('finV4_neckr',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=800,H=800,box=NB,bg=(128,128,128))).save(f'{W}/{nm}.png')
for nm,yaw in [('finV4_feetf',0.0),('finV4_feets',-np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=600,H=600,box=(0.0,-0.88,0.52),bg=(128,128,128))).save(f'{W}/{nm}.png')
M2=Image.new('RGB',(2000,1028),(35,35,35)); dr=ImageDraw.Draw(M2)
for i,nm in enumerate(['finV4_front','finV4_back','finV4_left','finV4_right']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,1000))
    dr.text((i*500+8,6),nm,fill=(255,255,0)); M2.paste(im,(i*500,28))
M2.save(f'{W}/checkV4_body.png')
M3=Image.new('RGB',(2000,528),(35,35,35)); dr3=ImageDraw.Draw(M3)
for i,nm in enumerate(['finV4_neckf','finV4_neckb','finV4_neckl','finV4_neckr']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,500))
    dr3.text((i*500+8,6),nm,fill=(255,255,0)); M3.paste(im,(i*500,28))
M3.save(f'{W}/checkV4_neck.png')
im=Image.open(f'{W}/finV4_neckf.png').convert('RGB')
im.crop((180,60,620,560)).resize((880,1000),Image.LANCZOS).save(f'{W}/zoomV4_f.png')
for sfx in ['l','r']:
    imx=Image.open(f'{W}/finV4_neck{sfx}.png').convert('RGB')
    imx.crop((150,60,650,560)).resize((1000,1000),Image.LANCZOS).save(f'{W}/zoomV4_{sfx}.png')
print('done')
