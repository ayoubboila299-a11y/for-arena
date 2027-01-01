import sys
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image, ImageDraw
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
W='/tmp/work_234'
UPL='/tmp/arena-coding-uploads'
g=se.load_geometry(open('/tmp/slim/swmocd.dff','rb').read())
uvm=se.UVMaps(g)
orig=np.load(f'{W}/canvas_orig234.npy').astype(np.float32)
canvas=np.load(f'{W}/canvas234_finalV8.npy').astype(np.float32)
def Pmap(ids):
    P,Nn,M=uvm.raster_first(ids)
    up=np.zeros((2048,2048),np.float32); dep=np.zeros((2048,2048),np.float32); lat=np.zeros((2048,2048),np.float32)
    up[M]=P[M,0]; dep[M]=P[M,1]; lat[M]=P[M,2]
    return M,up,dep,lat
def sm(x,a,b):
    t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def lum_of(c): return (0.299*c[...,0]+0.587*c[...,1]+0.114*c[...,2])
blum9=lum_of(cv2.blur(orig,(9,9)))
blum21=lum_of(cv2.blur(orig,(21,21)))
fold=np.clip(blum9/150.0,0,1)
shade=np.clip((blum21-35)/170.0,0,1)
v=13+30*shade
shirtBlk=np.stack([v*0.95,v*0.98,v*1.09],2)
vJ=np.clip(9+0.135*(blum9-15),7,44)
jeansBlk=np.stack([vJ*0.90,vJ*0.97,vJ*1.12],2)
Mt,ut,dt,lt=Pmap([0])
Ml,ul,dl,ll=Pmap([2,3])
Ms28,us28,ds28,ls28=Pmap([28])
Mslv,uslv,dslv,lslv=Pmap([15,16])
Marm,uarm,darm,larm=Pmap([6,7,32,33])
# 1) sleeves blacken: sleeve-only texels freely; overlap only outside back-script lat range
lumC=lum_of(canvas)
ms=(Mslv&~Mt&(lumC>72))|(Mslv&Mt&(np.abs(lt)>0.145)&(lumC>72))
canvas[ms]=shirtBlk[ms]
print('sleeve blacken',int(ms.sum()))
msh=Mt&(np.abs(lt)>0.115)&(ut>0.43)&(lumC>95)
canvas[msh]=shirtBlk[msh]
print('shoulder specks',int(msh.sum()))
# 2) leg script thicken
M2l,u2l,d2l,l2l=Pmap([2])
bins=np.arange(-0.90,0.041,0.06)
bc=[];cc=[];cdc=[];rl=[];rd=[]
for i in range(len(bins)-1):
    m=M2l&(u2l>=bins[i])&(u2l<bins[i+1])&(l2l<-0.04)
    if m.sum()<50: continue
    bc.append((bins[i]+bins[i+1])/2); cc.append(float(l2l[m].mean())); cdc.append(float(d2l[m].mean()))
    rl.append(float((l2l[m].max()-l2l[m].min())/2)); rd.append(float((d2l[m].max()-d2l[m].min())/2))
bc=np.array(bc);cc=np.array(cc);cdc=np.array(cdc);rl=np.array(rl);rd=np.array(rd)
cL=np.interp(ul,bc,cc); cdL=np.interp(ul,bc,cdc); rL=np.interp(ul,bc,rl); rD=np.interp(ul,bc,rd)
xn=(ll-cL)/np.maximum(rL,1e-4); yn=(dl-cdL)/np.maximum(rD,1e-4)
def samp(img,sx,sy):
    sx=np.asarray(sx).ravel().astype(np.float32); sy=np.asarray(sy).ravel().astype(np.float32)
    out=[]
    for i in range(0,sx.size,20000):
        out.append(se._samp(img,sx[i:i+20000].reshape(1,-1),sy[i:i+20000].reshape(1,-1)).reshape(-1,3))
    return np.concatenate(out,0)
im35=Image.open(f'{UPL}/image-35.png').convert('RGB')
w35,h35=im35.size
legC=np.array(im35.crop((int(w35*0.782),int(h35*0.468),int(w35*0.922),int(h35*0.758)))).astype(np.float32)
zone=Ml&(xn<-0.70)&(np.abs(yn)<0.45)&(ul>-0.74)&(ul<-0.08)
canvas[zone]=jeansBlk[zone]
vv=((ul[zone]+0.74)/0.66).astype(np.float32)
w=np.clip((xn[zone]+1.02)/0.32,0,1).astype(np.float32)
sx=w*(legC.shape[1]-1); sy=(1-vv)*(legC.shape[0]-1)
cols=samp(legC,sx,sy)
lumS=0.299*cols[:,0]+0.587*cols[:,1]+0.114*cols[:,2]
al=(np.clip((lumS-168)/62,0,1)*sm(vv,0.0,0.05)*(1-sm(vv,0.95,1.0))*sm(w,0.0,0.08)*(1-sm(w,0.94,1.0))).astype(np.float32)
alM=np.zeros((2048,2048),np.float32); alM[zone]=al
alD=cv2.dilate(alM,np.ones((7,7),np.float32))
al2=np.maximum(al,alD[zone]*0.85)*0.97
cols=np.clip(cols*(0.88+0.22*fold[zone])[:,None],0,255)
canvas[zone]=canvas[zone]*(1-al2[:,None])+cols*al2[:,None]
print('leg script texels',int(zone.sum()),'painted>0.5',int((al2>0.5).sum()))
# 3) rips v2 darker
rng=np.random.default_rng(11)
noise=cv2.GaussianBlur(rng.random((2048,2048)).astype(np.float32),(0,0),0.8)
noise=(noise-noise.min())/(noise.max()-noise.min()+1e-9)
for (cx,cy) in [(-0.152,-0.255),(-0.132,-0.465),(-0.158,-0.625),(-0.118,-0.345)]:
    old=Ml&(dl>0.010)&(np.abs(ll-cx)<0.030)&(np.abs(ul-cy)<0.014)
    canvas[old]=jeansBlk[old]
    rz=Ml&(dl>0.018)&(np.abs(ll-cx)<0.024)&(np.abs(ul-cy)<0.0058)
    dist=cv2.distanceTransform(rz.astype(np.uint8),cv2.DIST_L2,5)
    n=noise[rz]
    al=np.clip(dist[rz]/1.4,0,1)*np.clip((n-0.30)/0.42,0,1)*0.95
    fray=np.stack([48+36*n,46+34*n,44+32*n],1).astype(np.float32)
    slit=(np.abs(ul[rz]-cy)<0.0022)&(np.abs(ll[rz]-cx)<0.013)
    fray[slit]=[10,9,9]
    thr=((np.abs(ul[rz]-(cy-0.0016))<0.0006)|(np.abs(ul[rz]-(cy+0.0016))<0.0006))&(np.abs(ll[rz]-cx)<0.010)
    fray[thr]=[112,108,98]
    canvas[rz]=canvas[rz]*(1-al[:,None])+fray*al[:,None]
    print('rip',cx,cy,int(rz.sum()))
# 4) shoes stripes + solid laces with dark separators
shoeBlk=np.stack([7+30*fold,7+30*fold,9+32*fold],2).astype(np.float32)
whiteSh=np.stack([236*(0.88+0.13*fold)]*3,2).astype(np.float32)
s=us28+0.85*(ds28-0.015)
ozone=Ms28&(ls28<-0.172)&(ds28>-0.05)&(ds28<0.09)&(us28>-0.892)&(us28<-0.822)
canvas[ozone]=shoeBlk[ozone]
for b in (-0.862,-0.844,-0.826):
    dd=np.abs(s-b)
    ab=(1-np.clip((dd-0.0035)/0.0045,0,1))*ozone
    canvas[ozone]=canvas[ozone]*(1-ab[ozone][:,None])+whiteSh[ozone]*ab[ozone][:,None]
print('stripes zone',int(ozone.sum()))
lzone=Ms28&(ds28>0.088)&(us28>-0.880)&(us28<-0.842)&(np.abs(ls28+0.155)<0.038)
canvas[lzone]=shoeBlk[lzone]
dist=cv2.distanceTransform(lzone.astype(np.uint8),cv2.DIST_L2,5)
base=np.clip(dist/2.5,0,1)
al=base*0.97
laceCol=np.stack([208*(0.88+0.14*fold)]*3,2).astype(np.float32)
ph=((us28*95)+(ds28*40))%1.0
sep=(ph<0.16)
laceCol[sep&lzone]*=0.30
canvas[lzone]=canvas[lzone]*(1-al[lzone][:,None])+laceCol[lzone]*al[lzone][:,None]
print('laces zone',int(lzone.sum()))
# 5) watch face
band=Marm&(uarm>0.028)&(uarm<0.066)
face=band&(np.abs(larm)>0.292)&(uarm>0.038)&(uarm<0.056)
rim=band&(np.abs(larm)>0.286)&(np.abs(larm)<=0.292)&(uarm>0.036)&(uarm<0.058)
silv=np.stack([185*(0.9+0.15*fold)]*3,2).astype(np.float32)
af=(sm(np.abs(larm),0.292,0.297)*(1-sm(uarm,0.052,0.056))*sm(uarm,0.038,0.042)*face*0.96).astype(np.float32)
dark=np.array([11,14,22],np.float32)
canvas[face]=canvas[face]*(1-af[face][:,None])+dark*af[face][:,None]
ar=(sm(np.abs(larm),0.284,0.288)*(1-sm(np.abs(larm),0.290,0.294))*rim*0.9).astype(np.float32)
canvas[rim]=canvas[rim]*(1-ar[rim][:,None])+silv[rim]*ar[rim][:,None]
print('watch face',int(face.sum()),'rim',int(rim.sum()))
np.save(f'{W}/canvas234_finalV10.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design234_finalV10.png')
up=g.v[:,0]
boxf=(0.0,(up.min()+up.max())/2,(up.max()-up.min())*1.05)
for nm,yaw in [('v10_front',0.0),('v10_back',np.pi),('v10_left',-np.pi/2),('v10_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
for nm,yaw in [('v10_feetf',0.0),('v10_feets',-np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=650,H=650,box=(0.0,-0.88,0.52),bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=700,H=700,box=(0.0,0.33,0.66),bg=(128,128,128))).save(f'{W}/v10_chest.png')
fr=Image.open(f'{W}/v10_front.png')
fr.crop((0,430,640,1280)).resize((640,850),Image.LANCZOS).save(f'{W}/v10_lower.png')
M=Image.new('RGB',(2000,1028),(35,35,35)); dr=ImageDraw.Draw(M)
for i,nm in enumerate(['v10_front','v10_back','v10_left','v10_right']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,1000))
    dr.text((i*500+8,6),nm,fill=(255,255,0)); M.paste(im,(i*500,28))
M.save(f'{W}/checkV10_body.png')
print('done')
