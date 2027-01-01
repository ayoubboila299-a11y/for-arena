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
canvas=np.load(f'{W}/canvas234_finalV6.npy').astype(np.float32)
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
def latmed(isl):
    P,Nn,M=uvm.raster_first([isl]); return float(np.median(P[M,2])) if M.sum() else 0.0
leftLeg=2 if latmed(2)<latmed(3) else 3
leftShoe=28 if latmed(28)<latmed(29) else 29
rightShoe=29 if leftShoe==28 else 28
print('leftLeg isl',leftLeg,'leftShoe',leftShoe,'rightShoe',rightShoe)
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
legData=getP([leftLeg])
shoeData=getP([28,29,36,37])
shoeLData=getP([leftShoe]); shoeRData=getP([rightShoe])
rectify(torsoData,0.0,(0.0,0.30,0.85),f'{W}/gen_torsoF.png',f'{W}/orig_torsoF.png',
  lambda u,d,l:(d>0.02)&(u>-0.06)&(u<0.515),'TORSO_F')
rectify(torsoData,np.pi,(0.0,0.30,0.85),f'{W}/gen_torsoB.png',f'{W}/orig_torsoB.png',
  lambda u,d,l:(d<-0.03)&(u>-0.06)&(u<0.515),'TORSO_B')
rectify(legData,0.0,(0.0,-0.40,0.95),f'{W}/gen_legsF.png',f'{W}/orig_legsF.png',
  lambda u,d,l:(u<0.02)&(u>-0.90),'JEANS')
rectify(shoeData,0.0,(0.0,-0.88,0.45),f'{W}/gen_feetF.png',f'{W}/orig_feetF.png',
  lambda u,d,l:(d>-0.02),'SHOES_F')
rectify(shoeLData,-np.pi/2,(0.0,-0.88,0.45),f'{W}/gen_feetL.png',f'{W}/orig_feetL.png',
  lambda u,d,l:(l<-0.13),'SHOES_L')
rectify(shoeRData,np.pi/2,(0.0,-0.88,0.45),f'{W}/gen_feetR.png',f'{W}/orig_feetR.png',
  lambda u,d,l:(l>0.13),'SHOES_R')
# neutral-black enforcement on garments (kill blue cast)
def lum_of(c): return (0.299*c[...,0]+0.587*c[...,1]+0.114*c[...,2])
_,_,Mg=getP([0,12,14,17,15,16,2,3,28,29,36,37])
lum=lum_of(canvas)
neu=lum[...,None]+(canvas-lum[...,None])*0.45
canvas[Mg]=neu[Mg]
print('neutralized garment texels',int(Mg.sum()))
# watch band + face (neutral silver)
def Pmap(ids):
    P,Nn,M=uvm.raster_first(ids)
    up=np.zeros((2048,2048),np.float32); dep=np.zeros((2048,2048),np.float32); lat=np.zeros((2048,2048),np.float32)
    up[M]=P[M,0]; dep[M]=P[M,1]; lat[M]=P[M,2]
    return M,up,dep,lat
def sm(x,a,b):
    t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
blum9=lum_of(cv2.blur(orig,(9,9)))
fold=np.clip(blum9/150.0,0,1)
Marm,uarm,darm,larm=Pmap([6,7,32,33])
nc=np.load(f'{W}/canvas234nc.npy').astype(np.float32)
band=Marm&(uarm>0.028)&(uarm<0.066)
canvas[band]=nc[band]
ab=sm(uarm,0.030,0.038)*(1-sm(uarm,0.056,0.064))*band
silv=np.stack([152*(0.85+0.25*fold),157*(0.85+0.25*fold),166*(0.85+0.25*fold)],2).astype(np.float32)
groove=((uarm-0.030)/0.0085)%1.0<0.32
silv[groove&band]*=0.55
canvas[band]=canvas[band]*(1-ab[band][:,None]*0.97)+silv[band]*ab[band][:,None]*0.97
face=band&(np.abs(larm)>0.292)&(uarm>0.038)&(uarm<0.056)
rim=band&(np.abs(larm)>0.286)&(np.abs(larm)<=0.292)&(uarm>0.036)&(uarm<0.058)
silv2=np.stack([185*(0.9+0.15*fold)]*3,2).astype(np.float32)
af=(sm(np.abs(larm),0.292,0.297)*(1-sm(uarm,0.052,0.056))*sm(uarm,0.038,0.042)*face*0.96).astype(np.float32)
dark=np.array([11,14,22],np.float32)
canvas[face]=canvas[face]*(1-af[face][:,None])+dark*af[face][:,None]
ar=(sm(np.abs(larm),0.284,0.288)*(1-sm(np.abs(larm),0.290,0.294))*rim*0.9).astype(np.float32)
canvas[rim]=canvas[rim]*(1-ar[rim][:,None])+silv2[rim]*ar[rim][:,None]
print('watch face',int(face.sum()),'rim',int(rim.sum()))
np.save(f'{W}/canvas234_finalV16.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design234_finalV16.png')
up=g.v[:,0]
boxf=(0.0,(up.min()+up.max())/2,(up.max()-up.min())*1.05)
for nm,yaw in [('v16_front',0.0),('v16_back',np.pi),('v16_left',-np.pi/2),('v16_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=700,H=700,box=(0.0,0.33,0.66),bg=(128,128,128))).save(f'{W}/v16_chest.png')
Image.fromarray(se.render(g,T,yaw=np.pi,W=700,H=700,box=(0.0,0.30,0.66),bg=(128,128,128))).save(f'{W}/v16_backclose.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=700,H=700,box=(0.0,-0.40,0.95),bg=(128,128,128))).save(f'{W}/v16_legs.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=650,H=650,box=(0.0,-0.88,0.45),bg=(128,128,128))).save(f'{W}/v16_feetf.png')
Image.fromarray(se.render(g,T,yaw=-np.pi/2,W=650,H=650,box=(0.0,-0.88,0.45),bg=(128,128,128))).save(f'{W}/v16_feets.png')
M=Image.new('RGB',(2000,1028),(35,35,35)); dr=ImageDraw.Draw(M)
for i,nm in enumerate(['v16_front','v16_back','v16_left','v16_right']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,1000))
    dr.text((i*500+8,6),nm,fill=(255,255,0)); M.paste(im,(i*500,28))
M.save(f'{W}/checkV16_body.png')
print('done')
