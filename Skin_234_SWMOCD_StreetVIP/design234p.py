import sys
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image, ImageDraw
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
W='/tmp/work_234'
g=se.load_geometry(open('/tmp/slim/swmocd.dff','rb').read())
uvm=se.UVMaps(g)
orig=np.load(f'{W}/canvas_orig234.npy').astype(np.float32)
canvas=np.load(f'{W}/canvas234_finalV16.npy').astype(np.float32)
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
def rectify(data,yaw,box,genpath,origpath,cond,label,feather=5.0):
    idx,Pv,_=data
    upv,depv,latv=Pv[:,0],Pv[:,1],Pv[:,2]
    sx,sy,_=se._px(yaw,Pv,box,1024)
    sel=cond(upv,depv,latv)&(sx>=2)&(sx<=1021)&(sy>=2)&(sy<=1021)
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
torsoData=getP([0,12,14,17])
# 1) jeans from island 3 (script leg)
rectify(getP([3]),0.0,(0.0,-0.40,0.95),f'{W}/gen_legsF.png',f'{W}/orig_legsF.png',
  lambda u,d,l:(u<0.02)&(u>-0.90),'JEANS3',feather=3.0)
# 2) torso front + back(wings) expanded, double pass
for k in range(2):
    rectify(torsoData,0.0,(0.0,0.30,0.85),f'{W}/gen_torsoF.png',f'{W}/orig_torsoF.png',
      lambda u,d,l:(d>-0.005)&(u>-0.06)&(u<0.515),f'TORSO_F{k}',feather=2.5)
    rectify(torsoData,np.pi,(0.0,0.30,0.85),f'{W}/gen_torsoB2.png',f'{W}/orig_torsoB.png',
      lambda u,d,l:(d<0.005)&(u>-0.06)&(u<0.515),f'TORSO_B{k}',feather=2.5)
# 3) shoes front blurred-gen center, lace bars, white sole
gf=loadZ(f'{W}/gen_feetF.png')
gfb=cv2.GaussianBlur(gf,(0,0),2.5)
Image.fromarray(np.clip(gfb,0,255).astype(np.uint8)).save(f'{W}/gen_feetF_blur.png')
rectify(getP([28,29,36,37]),0.0,(0.0,-0.88,0.45),f'{W}/gen_feetF_blur.png',f'{W}/orig_feetF.png',
  lambda u,d,l:(d>0.02)&(np.abs(l)<0.17),'SHOES_FIX',feather=3.0)
def Pmap(ids):
    P,Nn,M=uvm.raster_first(ids)
    up=np.zeros((2048,2048),np.float32); dep=np.zeros((2048,2048),np.float32); lat=np.zeros((2048,2048),np.float32)
    up[M]=P[M,0]; dep[M]=P[M,1]; lat[M]=P[M,2]
    return M,up,dep,lat
def sm(x,a,b):
    t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def lum_of(c): return (0.299*c[...,0]+0.587*c[...,1]+0.114*c[...,2])
blum9=lum_of(cv2.blur(orig,(9,9)))
fold=np.clip(blum9/150.0,0,1)
Ms28,us28,ds28,ls28=Pmap([28])
shoeBlk=np.stack([7+30*fold,7+30*fold,9+32*fold],2).astype(np.float32)
lzone=Ms28&(ds28>0.088)&(us28>-0.880)&(us28<-0.842)&(np.abs(ls28+0.155)<0.038)
canvas[lzone]=shoeBlk[lzone]
dist=cv2.distanceTransform(lzone.astype(np.uint8),cv2.DIST_L2,5)
base=np.clip(dist/2.5,0,1); al=base*0.97
laceCol=np.stack([212*(0.88+0.14*fold)]*3,2).astype(np.float32)
ph=(ds28*150)%1.0; sep=(ph<0.18)
laceCol[sep&lzone]*=0.30
canvas[lzone]=canvas[lzone]*(1-al[lzone][:,None])+laceCol[lzone]*al[lzone][:,None]
print('laces zone',int(lzone.sum()))
Msh,ush,dsh,lsh=Pmap([28,29,36,37])
soleW=np.stack([228*(0.88+0.12*fold)]*3,2).astype(np.float32)
asole=(1-sm(ush,-0.908,-0.894))*Msh
canvas[Msh]=canvas[Msh]*(1-asole[Msh][:,None]*0.98)+soleW[Msh]*asole[Msh][:,None]*0.98
print('sole texels',int((asole>0.5).sum()))
# neutral light pass
_,_,Mg=getP([0,12,14,17,15,16,2,3,28,29,36,37])
lum=lum_of(canvas)
neu=lum[...,None]+(canvas-lum[...,None])*0.6
canvas[Mg]=neu[Mg]
np.save(f'{W}/canvas234_finalV17.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design234_finalV17.png')
up=g.v[:,0]
boxf=(0.0,(up.min()+up.max())/2,(up.max()-up.min())*1.05)
for nm,yaw in [('v17_front',0.0),('v17_back',np.pi),('v17_left',-np.pi/2),('v17_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=700,H=700,box=(0.0,0.33,0.66),bg=(128,128,128))).save(f'{W}/v17_chest.png')
Image.fromarray(se.render(g,T,yaw=np.pi,W=700,H=700,box=(0.0,0.30,0.66),bg=(128,128,128))).save(f'{W}/v17_backclose.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=700,H=700,box=(0.0,-0.40,0.95),bg=(128,128,128))).save(f'{W}/v17_legs.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=650,H=650,box=(0.0,-0.88,0.45),bg=(128,128,128))).save(f'{W}/v17_feetf.png')
Image.fromarray(se.render(g,T,yaw=-np.pi/2,W=650,H=650,box=(0.0,-0.88,0.45),bg=(128,128,128))).save(f'{W}/v17_feets.png')
M=Image.new('RGB',(2000,1028),(35,35,35)); dr=ImageDraw.Draw(M)
for i,nm in enumerate(['v17_front','v17_back','v17_left','v17_right']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,1000))
    dr.text((i*500+8,6),nm,fill=(255,255,0)); M.paste(im,(i*500,28))
M.save(f'{W}/checkV17_body.png')
print('done')
