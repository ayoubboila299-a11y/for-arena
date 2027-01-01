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
canvas=np.load(f'{W}/canvas234_finalV7.npy').astype(np.float32)
nc=np.load(f'{W}/canvas234nc.npy').astype(np.float32)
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
Marm,uarm,darm,larm=Pmap([6,7,32,33])
# 1) remove white collar stripe
mc=Mt&(ut>0.50)&(ut<0.55)
canvas[mc]=shirtBlk[mc]
print('collar repaint',int(mc.sum()))
# 2) lips bottom-right corner dash cleanup
md=Mt&(dt>0.04)&(lt>0.060)&(lt<0.108)&(ut>0.212)&(ut<0.250)
canvas[md]=shirtBlk[md]
print('dash cleanup',int(md.sum()))
# bins for leg zones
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
# 3) rips redo: repaint old rects expanded, then ragged darker rips
rng=np.random.default_rng(7)
noise=cv2.GaussianBlur(rng.random((2048,2048)).astype(np.float32),(0,0),1.5)
noise=(noise-noise.min())/(noise.max()-noise.min()+1e-9)
for (cx,cy) in [(-0.152,-0.255),(-0.132,-0.465),(-0.158,-0.625),(-0.118,-0.345)]:
    old=Ml&(dl>0.012)&(np.abs(ll-cx)<0.022)&(np.abs(ul-cy)<0.015)
    canvas[old]=jeansBlk[old]
    rz=Ml&(dl>0.018)&(np.abs(ll-cx)<0.017)&(np.abs(ul-cy)<0.011)
    dist=cv2.distanceTransform(rz.astype(np.uint8),cv2.DIST_L2,5)
    n=noise[rz]
    al=np.clip(dist[rz]/2.5,0,1)*np.clip((n-0.22)/0.45,0,1)*0.92
    fray=np.stack([88+55*n,85+52*n,80+48*n],1).astype(np.float32)
    slit=(np.abs(ul[rz]-cy)<0.0032)&(np.abs(ll[rz]-cx)<0.0072)
    fray[slit]=[14,12,12]
    canvas[rz]=canvas[rz]*(1-al[:,None])+fray*al[:,None]
    print('rip redo',cx,cy,int(rz.sum()))
# 4) leg script stronger: repaint zone then repaint script
im35=Image.open(f'{UPL}/image-35.png').convert('RGB')
w35,h35=im35.size
legC=np.array(im35.crop((int(w35*0.782),int(h35*0.468),int(w35*0.922),int(h35*0.758)))).astype(np.float32)
def samp(img,sx,sy):
    sx=np.asarray(sx).ravel().astype(np.float32); sy=np.asarray(sy).ravel().astype(np.float32)
    out=[]
    for i in range(0,sx.size,20000):
        out.append(se._samp(img,sx[i:i+20000].reshape(1,-1),sy[i:i+20000].reshape(1,-1)).reshape(-1,3))
    return np.concatenate(out,0)
zone=Ml&(xn<-0.70)&(np.abs(yn)<0.45)&(ul>-0.74)&(ul<-0.08)
canvas[zone]=jeansBlk[zone]
vv=((ul[zone]+0.74)/0.66).astype(np.float32)
w=np.clip((xn[zone]+1.02)/0.32,0,1).astype(np.float32)
sx=w*(legC.shape[1]-1); sy=(1-vv)*(legC.shape[0]-1)
cols=samp(legC,sx,sy)
lumS=0.299*cols[:,0]+0.587*cols[:,1]+0.114*cols[:,2]
al=(np.clip((lumS-168)/62,0,1)*sm(vv,0.0,0.05)*(1-sm(vv,0.95,1.0))*sm(w,0.0,0.08)*(1-sm(w,0.94,1.0))*0.97).astype(np.float32)
cols=np.clip(cols*(0.85+0.25*fold[zone])[:,None],0,255)
canvas[zone]=canvas[zone]*(1-al[:,None])+cols*al[:,None]
print('leg script2 texels',int(zone.sum()),'painted>0.5',int((al>0.5).sum()))
# 5) shoe stripes + laces via isl28 coords
whiteSh=np.stack([236*(0.85+0.15*fold)]*3,2).astype(np.float32)
s=us28+0.85*(ds28-0.015)
ozone=Ms28&(ls28<-0.180)&(ds28>-0.04)&(ds28<0.08)&(us28>-0.888)&(us28<-0.828)
for b in (-0.866,-0.845,-0.824):
    dd=np.abs(s-b)
    ab=(1-np.clip((dd-0.004)/0.005,0,1))*ozone
    canvas[ozone]=canvas[ozone]*(1-ab[ozone][:,None])+whiteSh[ozone]*ab[ozone][:,None]
print('stripes zone28',int(ozone.sum()))
lzone=Ms28&(ds28>0.082)&(us28>-0.882)&(us28<-0.838)&(np.abs(ls28+0.155)<0.040)
dist=cv2.distanceTransform(lzone.astype(np.uint8),cv2.DIST_L2,5)
al=np.clip(dist/3.0,0,1)*0.96
laceCol=np.stack([205*(0.85+0.15*fold)]*3,2).astype(np.float32)
ph1=((us28*170)+(ls28*140))%1.0<0.38
ph2=((us28*170)-(ls28*140))%1.0<0.38
laceCol[(ph1|ph2)&lzone]*=0.32
canvas[lzone]=canvas[lzone]*(1-al[lzone][:,None])+laceCol[lzone]*al[lzone][:,None]
print('laces zone28',int(lzone.sum()))
# 6) watch redo: restore skin, metal band with grooves, dark face on outer wrist
band=Marm&(uarm>0.028)&(uarm<0.066)
canvas[band]=nc[band]
ab=sm(uarm,0.030,0.038)*(1-sm(uarm,0.056,0.064))*band
silv=np.stack([148*(0.85+0.25*fold),153*(0.85+0.25*fold),164*(0.85+0.25*fold)],2).astype(np.float32)
groove=((uarm-0.030)/0.0085)%1.0<0.32
silv[groove&band]*=0.55
canvas[band]=canvas[band]*(1-ab[band][:,None]*0.97)+silv[band]*ab[band][:,None]*0.97
face=band&(np.abs(larm)>0.282)&(darm>-0.02)&(uarm>0.037)&(uarm<0.057)
af=(sm(uarm,0.037,0.043)*(1-sm(uarm,0.051,0.057))*np.clip((np.abs(larm)-0.282)/0.012,0,1)*face*0.95).astype(np.float32)
dark=np.array([15,18,26],np.float32)
canvas[face]=canvas[face]*(1-af[face][:,None])+dark*af[face][:,None]
print('watch band',int(band.sum()),'face',int(face.sum()))
np.save(f'{W}/canvas234_finalV8.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design234_finalV8.png')
up=g.v[:,0]
boxf=(0.0,(up.min()+up.max())/2,(up.max()-up.min())*1.05)
for nm,yaw in [('v8_front',0.0),('v8_back',np.pi),('v8_left',-np.pi/2),('v8_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
for nm,yaw in [('v8_feetf',0.0),('v8_feets',-np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=650,H=650,box=(0.0,-0.88,0.52),bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=700,H=700,box=(0.0,0.33,0.66),bg=(128,128,128))).save(f'{W}/v8_chest.png')
fr=Image.open(f'{W}/v8_front.png')
fr.crop((0,430,640,1280)).resize((640,850),Image.LANCZOS).save(f'{W}/v8_lower.png')
M=Image.new('RGB',(2000,1028),(35,35,35)); dr=ImageDraw.Draw(M)
for i,nm in enumerate(['v8_front','v8_back','v8_left','v8_right']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,1000))
    dr.text((i*500+8,6),nm,fill=(255,255,0)); M.paste(im,(i*500,28))
M.save(f'{W}/checkV8_body.png')
print('done')
