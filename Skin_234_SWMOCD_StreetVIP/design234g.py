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
canvas=np.load(f'{W}/canvas234_finalV6.npy').astype(np.float32)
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
Mt,ut,dt,lt=Pmap([0])
Ml,ul,dl,ll=Pmap([2,3])
Msh,ush,dsh,lsh=Pmap([28,29,36,37])
Marm,uarm,darm,larm=Pmap([6,7,32,33])
# shirt/jeans black formulas from orig shading
shade=np.clip((blum21-35)/170.0,0,1)
v=13+30*shade
shirtBlk=np.stack([v*0.95,v*0.98,v*1.09],2)
vJ=np.clip(9+0.135*(blum9-15),7,44)
jeansBlk=np.stack([vJ*0.90,vJ*0.97,vJ*1.12],2)
# a) repaint front/back design zones to plain black
mf=Mt&(dt>0.055)&(ut>0.18)&(ut<0.515)
canvas[mf]=shirtBlk[mf]
mb=Mt&(dt<-0.045)&(ut>-0.06)&(ut<0.50)
canvas[mb]=shirtBlk[mb]
print('repaint front/back black',int(mf.sum()),int(mb.sum()))
# crops from reference uploads
im35=Image.open(f'{UPL}/image-35.png').convert('RGB')
im36=Image.open(f'{UPL}/image-36.png').convert('RGB')
def cropf(im,x0,x1,y0,y1):
    w,h=im.size
    return np.array(im.crop((int(w*x0),int(h*y0),int(w*x1),int(h*y1)))).astype(np.float32)
lipsC=cropf(im35,0.262,0.532,0.148,0.382)
legC=cropf(im35,0.782,0.922,0.468,0.758)
backC=cropf(im36,0.380,0.478,0.158,0.382)
print('crops',lipsC.shape,legC.shape,backC.shape)
def samp(img,sx,sy):
    sx=np.asarray(sx).ravel().astype(np.float32); sy=np.asarray(sy).ravel().astype(np.float32)
    out=[]
    for i in range(0,sx.size,20000):
        out.append(se._samp(img,sx[i:i+20000].reshape(1,-1),sy[i:i+20000].reshape(1,-1)).reshape(-1,3))
    return np.concatenate(out,0) if out else np.zeros((0,3),np.float32)
# b) LIPS graphic on chest front
zone=Mt&(dt>0.055)&(np.abs(lt)<0.108)&(ut>0.215)&(ut<0.495)
u=((lt[zone]+0.108)/0.216).astype(np.float32)
vv=((ut[zone]-0.215)/0.280).astype(np.float32)
sx=u*(lipsC.shape[1]-1); sy=(1-vv)*(lipsC.shape[0]-1)
cols=samp(lipsC,sx,sy)
al=(sm(u,0.0,0.08)*(1-sm(u,0.92,1.0))*sm(vv,0.0,0.08)*(1-sm(vv,0.92,1.0))).astype(np.float32)
shf=(0.82+0.30*fold[zone])[:,None]
cols=np.clip(cols*shf,0,255)
canvas[zone]=canvas[zone]*(1-al[:,None])+cols*al[:,None]
print('lips graphic texels',int(zone.sum()))
# c) BACK white script (flipped u so text reads correctly from back)
zone=Mt&(dt<-0.045)&(lt>0.008)&(lt<0.108)&(ut>0.115)&(ut<0.445)
u0=((lt[zone]-0.008)/0.100).astype(np.float32)
u=1-u0
vv=((ut[zone]-0.115)/0.330).astype(np.float32)
sx=u*(backC.shape[1]-1); sy=(1-vv)*(backC.shape[0]-1)
cols=samp(backC,sx,sy)
lumS=0.299*cols[:,0]+0.587*cols[:,1]+0.114*cols[:,2]
al=(np.clip((lumS-70)/130,0,1)*sm(u0,0.0,0.06)*(1-sm(u0,0.94,1.0))*sm(vv,0.0,0.06)*(1-sm(vv,0.94,1.0))*0.95).astype(np.float32)
canvas[zone]=canvas[zone]*(1-al[:,None])+cols*al[:,None]
print('back script texels',int(zone.sum()),'painted',int((al>0.5).sum()))
# d) jeans repaint plain black
canvas[Ml]=jeansBlk[Ml]
print('jeans repaint',int(Ml.sum()))
# e) rips (mirrored to both legs via shared UV)
rng=np.random.default_rng(7)
noise=cv2.GaussianBlur(rng.random((2048,2048)).astype(np.float32),(0,0),1.5)
noise=(noise-noise.min())/(noise.max()-noise.min()+1e-9)
for (cx,cy) in [(-0.152,-0.255),(-0.132,-0.465),(-0.158,-0.625),(-0.118,-0.345)]:
    rz=Ml&(dl>0.018)&(np.abs(ll-cx)<0.017)&(np.abs(ul-cy)<0.011)
    dist=cv2.distanceTransform(rz.astype(np.uint8),cv2.DIST_L2,5)
    al=np.clip(dist/2.5,0,1)*0.95
    n=noise[rz]
    fray=np.stack([118+72*n,112+66*n,102+58*n],1).astype(np.float32)
    slit=(np.abs(ul[rz]-cy)<0.0038)&(np.abs(ll[rz]-cx)<0.0072)
    fray[slit]=[14,12,12]
    canvas[rz]=canvas[rz]*(1-al[rz][:,None])+fray*al[rz][:,None]
    print('rip',cx,cy,int(rz.sum()))
# f) white script down outer leg (both legs mirrored)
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
zone=Ml&(xn<-0.70)&(np.abs(yn)<0.45)&(ul>-0.74)&(ul<-0.08)
vv=((ul[zone]+0.74)/0.66).astype(np.float32)
w=np.clip((xn[zone]+1.02)/0.32,0,1).astype(np.float32)
sx=w*(legC.shape[1]-1); sy=(1-vv)*(legC.shape[0]-1)
cols=samp(legC,sx,sy)
lumS=0.299*cols[:,0]+0.587*cols[:,1]+0.114*cols[:,2]
al=(np.clip((lumS-185)/60,0,1)*sm(vv,0.0,0.05)*(1-sm(vv,0.95,1.0))*sm(w,0.0,0.08)*(1-sm(w,0.92,1.0))*0.96).astype(np.float32)
cols=np.clip(cols*(0.85+0.25*fold[zone])[:,None],0,255)
canvas[zone]=canvas[zone]*(1-al[:,None])+cols*al[:,None]
print('leg script texels',int(zone.sum()),'painted',int((al>0.5).sum()))
# g) sneakers: repaint black upper, white sole+gum, 3 white stripes, white laces
sh=np.clip(blum9/175.0,0,1)
shoeBlk=np.stack([7+30*sh,7+30*sh,9+32*sh],2)
canvas[Msh]=shoeBlk[Msh]
whiteSh=np.stack([236*(0.85+0.15*fold)]*3,2).astype(np.float32)
a_sole=(1-sm(ush,-0.902,-0.890))*0.98
canvas[Msh]=canvas[Msh]*(1-a_sole[Msh][:,None])+whiteSh[Msh]*a_sole[Msh][:,None]
a_gum=(1-sm(ush,-0.926,-0.919))*0.95
gum=np.array([105,84,60],np.float32)
canvas[Msh]=canvas[Msh]*(1-a_gum[Msh][:,None])+gum*a_gum[Msh][:,None]
s=ush+0.85*(dsh-0.015)
ozone=Msh&(lsh<-0.182)&(dsh>-0.04)&(dsh<0.08)&(ush>-0.888)&(ush<-0.828)
for b in (-0.866,-0.845,-0.824):
    dd=np.abs(s-b)
    ab=(1-np.clip((dd-0.004)/0.005,0,1))*ozone
    canvas[ozone]=canvas[ozone]*(1-ab[ozone][:,None])+whiteSh[ozone]*ab[ozone][:,None]
print('shoe stripes zone',int(ozone.sum()))
lzone=Msh&(dsh>0.082)&(ush>-0.880)&(ush<-0.840)&(np.abs(lsh+0.155)<0.042)
dist=cv2.distanceTransform(lzone.astype(np.uint8),cv2.DIST_L2,5)
al=np.clip(dist/3.0,0,1)*0.96
laceCol=np.stack([205*(0.85+0.15*fold)]*3,2).astype(np.float32)
ph1=((ush*170)+(lsh*140))%1.0<0.38
ph2=((ush*170)-(lsh*140))%1.0<0.38
laceCol[(ph1|ph2)&lzone]*=0.32
canvas[lzone]=canvas[lzone]*(1-al[lzone][:,None])+laceCol[lzone]*al[lzone][:,None]
print('laces zone',int(lzone.sum()))
# h) silver watch bands + dark faces on both wrists
band=Marm&(uarm>0.030)&(uarm<0.064)
ab=sm(uarm,0.030,0.038)*(1-sm(uarm,0.056,0.064))*band
silv=np.stack([172*(0.82+0.28*fold),178*(0.82+0.28*fold),190*(0.82+0.28*fold)],2).astype(np.float32)
canvas[band]=canvas[band]*(1-ab[band][:,None]*0.97)+silv[band]*ab[band][:,None]*0.97
armc=np.where(larm<0,-0.267,0.269)
face=band&(darm>0.030)&(np.abs(larm-armc)<0.020)&(uarm>0.038)&(uarm<0.056)
af=sm(uarm,0.038,0.044)*(1-sm(uarm,0.050,0.056))*face
dark=np.array([16,19,27],np.float32)
canvas[face]=canvas[face]*(1-af[face][:,None]*0.94)+dark*af[face][:,None]*0.94
print('watch band',int(band.sum()),'face',int(face.sum()))
np.save(f'{W}/canvas234_finalV7.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design234_finalV7.png')
up=g.v[:,0]
boxf=(0.0,(up.min()+up.max())/2,(up.max()-up.min())*1.05)
for nm,yaw in [('v7_front',0.0),('v7_back',np.pi),('v7_left',-np.pi/2),('v7_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
NB=(0.0,0.62,0.50)
for nm,yaw in [('v7_neckf',0.0),('v7_neckb',np.pi)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=800,H=800,box=NB,bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=700,H=700,box=(0.0,0.33,0.66),bg=(128,128,128))).save(f'{W}/v7_chest.png')
Image.fromarray(se.render(g,T,yaw=np.pi,W=700,H=700,box=(0.0,0.25,0.80),bg=(128,128,128))).save(f'{W}/v7_backclose.png')
for nm,yaw in [('v7_feetf',0.0),('v7_feets',-np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=650,H=650,box=(0.0,-0.88,0.52),bg=(128,128,128))).save(f'{W}/{nm}.png')
M=Image.new('RGB',(2000,1028),(35,35,35)); dr=ImageDraw.Draw(M)
for i,nm in enumerate(['v7_front','v7_back','v7_left','v7_right']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,1000))
    dr.text((i*500+8,6),nm,fill=(255,255,0)); M.paste(im,(i*500,28))
M.save(f'{W}/checkV7_body.png')
print('done')
