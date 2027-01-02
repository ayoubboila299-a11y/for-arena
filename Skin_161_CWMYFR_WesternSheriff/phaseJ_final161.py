import sys, json
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image, ImageDraw
import Skin_Discord_Bot.skinengine as se
se.SW,se.SH=2048,2048
W='/tmp/work_161'; U=f'{W}/u'
g=se.load_geometry(open('/tmp/slim/cwmyfr.dff','rb').read()); uvm=se.UVMaps(g)
meta=json.load(open(f'{U}/zones.json'))
orig=np.load(f'{W}/canvas161nc.npy').astype(np.float32)
canvas=np.load(f'{W}/canvas161_v33.npy').astype(np.float32)
def lum_of(c): return (0.299*c[...,0]+0.587*c[...,1]+0.114*c[...,2])
blum=lum_of(cv2.blur(orig,(21,21))); shade=np.clip((blum-35)/170.0,0,1)
v=(30+26*shade).astype(np.float32); shirtD=np.stack([v,v,v*1.02],2)
def zmask_flat(name):
    m=meta[name]; x0,y0,x1,y1=m['bbox']; px,py=m['pad']; h,w=y1-y0+1,x1-x0+1
    mm=np.array(Image.open(f'{U}/{name}_mask.png'))>127
    M=np.zeros((2048,2048),bool); M[y0:y1+1,x0:x1+1]=mm[py:py+h,px:px+w]
    return M
MF=zmask_flat('torsoF'); MB=zmask_flat('torsoB')
# ---------- 1) remove old badge: restore warped shirt fabric ----------
def warped_torsoF_piece():
    m=meta['torsoF']; x0,y0,x1,y1=m['bbox']; px,py=m['pad']; S=m['S']
    gen=np.array(Image.open(f'{U}/gen3_torsoF2.png').convert('RGB')).astype(np.float32)
    if gen.shape[0]!=S: gen=cv2.resize(gen,(S,S),interpolation=cv2.INTER_LANCZOS4)
    AL=np.array([835-x0+px,722-y0+py],float); AR=np.array([229-x0+px,764-y0+py],float)
    GL=np.array([672,465],float)*S/1024; GR=np.array([365,465],float)*S/1024
    vA=AL-AR; vG=GL-GR
    s=np.linalg.norm(vA)/np.linalg.norm(vG)
    th=np.arctan2(vA[1],vA[0])-np.arctan2(vG[1],vG[0])
    R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
    A=s*R; t=(AL+AR)/2-A@((GL+GR)/2)
    Minv=np.linalg.inv(np.vstack([np.hstack([A,t.reshape(2,1)]),[0,0,1]]))
    xs,ys=np.meshgrid(np.arange(S,dtype=np.float32),np.arange(S,dtype=np.float32))
    sx=(Minv[0,0]*xs+Minv[0,1]*ys+Minv[0,2]).astype(np.float32)
    sy=(Minv[1,0]*xs+Minv[1,1]*ys+Minv[1,2]).astype(np.float32)
    return cv2.remap(gen,sx,sy,cv2.INTER_LINEAR,borderValue=(125,125,125)),m
warped,mF=warped_torsoF_piece()
x0,y0,x1,y1=mF['bbox']; px,py=mF['pad']; h,w=y1-y0+1,x1-x0+1
piece=warped[py:py+h,px:px+w]
preg=np.zeros((2048,2048),bool); preg[670:820,720:1017]=True
oldbadge=MF&preg&(lum_of(canvas)>135)&((canvas[...,0]-canvas[...,2])>40)&(canvas[...,0]>130)
oldbadge=cv2.dilate(oldbadge.astype(np.uint8),np.ones((5,5),np.uint8),iterations=1)>0
oldbadge&=MF&preg
yy,xx=np.where(oldbadge)
vals=piece[yy-y0,xx-x0].copy()
gray=(np.abs(vals-125).max(1)<18)&((vals.max(1)-vals.min(1))<14)
vals[gray]=shirtD[yy[gray],xx[gray]]
canvas[yy,xx]=vals
print('old badge removed texels',int(len(yy)),flush=True)
# ---------- 2) paste badge into FL-exclusive component (best window) ----------
excl=np.load(f'{U}/fl_exclusive.npy')
n,lab,stats,cents=cv2.connectedComponentsWithStats(excl.astype(np.uint8),8)
big=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
bx,by,bw,bh=stats[big,0],stats[big,1],stats[big,2],stats[big,3]
print(f'exclusive component bbox x[{bx},{bx+bw}] y[{by},{by+bh}] area={stats[big,4]}',flush=True)
best=None
for (ww,hh) in [(130,40),(115,39),(100,37),(85,35),(70,33)]:
    for wy in range(by,by+bh-hh+1,3):
        for wx in range(bx,bx+bw-ww+1,3):
            frac=excl[wy:wy+hh,wx:wx+ww].mean()
            score=frac*np.sqrt(ww*hh)
            if best is None or score>best[0]: best=(score,wx,wy,ww,hh,frac)
score,wx,wy,ww,hh,frac=best
print(f'badge window x[{wx},{wx+ww}] y[{wy},{wy+hh}] fill={frac:.2f}',flush=True)
star=np.array(Image.open(f'{U}/gen3_badge.png').convert('RGB')).astype(np.float32)
sl=lum_of(star); sat=star.max(2)-star.min(2)
sm=(sl>95)&(sat>45)
sys_,sxs=np.where(sm); sx0,sx1,sy0,sy1=int(sxs.min()),int(sxs.max()),int(sys_.min()),int(sys_.max())
sub=star[sy0:sy1+1,sx0:sx1+1]; subm=sm[sy0:sy1+1,sx0:sx1+1]
subr=cv2.resize(sub,(ww,hh),interpolation=cv2.INTER_LANCZOS4)
submr=cv2.resize(subm.astype(np.float32),(ww,hh),interpolation=cv2.INTER_AREA)>0.4
pm=np.zeros((2048,2048),bool); pm[wy:wy+hh,wx:wx+ww]=submr
pm&=excl
ring=(cv2.dilate(pm.astype(np.uint8),np.ones((3,3),np.uint8))>0)&~pm&excl
canvas[ring]=np.array([70,54,22],np.float32)
yy,xx=np.where(pm)
canvas[yy,xx]=subr[yy-wy,xx-wx]
print('new badge pasted texels',int(pm.sum()),'ring',int(ring.sum()),flush=True)
# ---------- 3) tone matching ----------
def meanlum(mask): return float(lum_of(canvas[mask]).mean()) if mask.sum() else 0
P10,_,M10=uvm.raster_first([10])
up10,dep10=P10[...,0],P10[...,1]
faceSkin=M10&(up10>0.68)&(dep10>0.03)
neck=M10&(up10>=0.56)&(up10<=0.63)&(dep10>0.03)
_,_,M24=uvm.raster_first([24,25])
P13,_,M13=uvm.raster_first([13,14])
up13=P13[...,0]
armHand=M13&(up13<0.03)&(lum_of(canvas)>100)&((canvas[...,0]-canvas[...,2])<70)
goldExcl=(lum_of(canvas)>135)&((canvas[...,0]-canvas[...,2])>40)
frontLum=meanlum(MF&~goldExcl); backLum=meanlum(MB)
print(f'tone: faceSkin={meanlum(faceSkin):.1f} neck={meanlum(neck):.1f} handsOrig={meanlum(M24):.1f} armHandGen={meanlum(armHand):.1f} frontTorso={frontLum:.1f} backTorso={backLum:.1f}',flush=True)
fscale=float(np.clip(backLum/max(frontLum,1),0.9,1.12))
canvas[MF&~goldExcl]*=fscale
print('front torso lum scale %.3f'%fscale,flush=True)
hscale=float(np.clip(meanlum(M24)/max(meanlum(armHand),1),0.9,1.12))
canvas[armHand]*=hscale
print('arm hand skin lum scale %.3f'%hscale,flush=True)
# ---------- 4) edge padding into free atlas space (dist<=10) ----------
claimed=np.zeros((2048,2048),bool)
for i in range(36):
    _,_,Mi=uvm.raster_first([i]); claimed|=Mi
free=~claimed
dist,labels=cv2.distanceTransformWithLabels(free.astype(np.uint8),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
src=labels.reshape(-1)
padmask=free&(dist<=10)
ys,xs=np.where(padmask)
lin=labels[padmask]
sy2,sx2=np.divmod(lin,2048)
canvas[ys,xs]=canvas[sy2,sx2]
print(f'edge padding filled {int(padmask.sum())} free texels (dist<=10); claimed={int(claimed.sum())} free={int(free.sum())}',flush=True)
# check isl35 point area color
print('isl35 point (2029,1083) canvas RGB:',canvas[1083,2029].round(0),flush=True)
np.save(f'{W}/canvas161_finalv4.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design161_finalv4.png')
# ---------- 5) pack + MAE ----------
template=open('/home/user/for-arena/Skin_Discord_Bot/template144.bin','rb').read()
img=Image.fromarray(T)
txd=se.pack_txd(img,template,'CWMYFR')
dec=se.decode_txd(txd).astype(np.float32)
mae2048=np.abs(dec-T.astype(np.float32)).mean()
print(f'TXD2048 bytes={len(txd)} MAE={mae2048:.2f}',flush=True)
img1024=img.resize((1024,1024),Image.LANCZOS)
txd1024=se.pack_txd(img1024,template,'CWMYFR')
dec1024=se.decode_txd(txd1024).astype(np.float32)
mae1024=np.abs(dec1024-np.array(img1024).astype(np.float32)).mean()
print(f'TXD1024 bytes={len(txd1024)} MAE={mae1024:.2f}',flush=True)
open(f'{W}/txd2048_v4.bin','wb').write(txd); open(f'{W}/txd1024_v4.bin','wb').write(txd1024)
np.save(f'{W}/dec2048_v4.npy',dec); np.save(f'{W}/dec1024_v4.npy',dec1024)
# ---------- 6) QA renders ----------
upv=g.v[:,0]; boxf=(0.0,(upv.min()+upv.max())/2,(upv.max()-upv.min())*1.05)
def R(Tx,yaw,Wd,Ht,box,name):
    Image.fromarray(se.render(g,Tx,yaw=yaw,W=Wd,H=Ht,box=box,bg=(128,128,128))).save(f'{W}/{name}.png')
R(T,0.0,640,1280,boxf,'q_front'); R(T,np.pi,640,1280,boxf,'q_back')
R(T,-np.pi/2,640,1280,boxf,'q_left'); R(T,np.pi/2,640,1280,boxf,'q_right')
R(T,0.0,700,700,(0.0,0.74,0.50),'q_headF')
R(T,-np.pi/2,700,700,(0.10,0.71,0.20),'q_earL')
R(T,0.0,700,700,(0.0,0.42,0.85),'q_chest')
R(T,0.0,700,700,(0.48,-0.08,0.34),'q_handR')
R(T,0.0,700,700,(0.0,-0.55,0.95),'q_legs')
R(T,0.0,700,700,(0.0,-0.90,0.45),'q_feet')
# mip simulation renders (front full view at 512 / 256 texture res)
T512=cv2.resize(T,(512,512),interpolation=cv2.INTER_AREA)
T256=cv2.resize(T,(256,256),interpolation=cv2.INTER_AREA)
R(T512,0.0,640,1280,boxf,'q_mip512')
R(T256,0.0,640,1280,boxf,'q_mip256')
R(dec.astype(np.uint8),0.0,640,1280,boxf,'q_dxt_front')
print('renders done',flush=True)
