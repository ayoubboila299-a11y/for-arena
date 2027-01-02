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
canvas=np.load(f'{W}/canvas161_finalv7.npy').astype(np.float32)
def lum_of(c): return (0.299*c[...,0]+0.587*c[...,1]+0.114*c[...,2])
blum=lum_of(cv2.blur(orig,(21,21))); shade=np.clip((blum-35)/170.0,0,1)
v=(30+26*shade).astype(np.float32); shirtD=np.stack([v,v,v*1.02],2)
# warped torsoF2 piece (phaseJ/G method)
def warped_piece():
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
warped,mF=warped_piece()
x0,y0,x1,y1=mF['bbox']; px,py=mF['pad']
def restore_bbox(X0,X1,Y0,Y1):
    sub=canvas[Y0:Y1+1,X0:X1+1]
    wp=warped[Y0-y0+py:Y1-y0+py+1, X0-x0+px:X1-x0+px+1]
    gray=(np.abs(wp-125).max(2)<18)&((wp.max(2)-wp.min(2))<14)
    fill=wp.copy(); fill[gray]=shirtD[Y0:Y1+1,X0:X1+1][gray]
    canvas[Y0:Y1+1,X0:X1+1]=fill
# 1) remove lower badge (kills collar spots from faces 684/686)
restore_bbox(791,936,846,887)
print('lower badge window restored',flush=True)
# 2) SAFESET faces + SAFE map (correct barycentric, all faces)
FUV=uvm.U[g.tri].astype(np.float64).copy(); mean=FUV.mean(1,keepdims=True); FUV-=np.floor((mean+.5)/2048.)*2048.
FVv=g.v[g.tri]
def is_SAFE(f):
    vv=FVv[f]
    return (vv[:,2].min()>0.0 and vv[:,1].min()>-0.02 and vv[:,0].max()<0.60 and vv[:,0].min()>0.05)
SAFE=np.array([is_SAFE(f) for f in range(len(g.tri))])
print('SAFE faces:',int(SAFE.sum()),'654:',bool(SAFE[654]),'686:',bool(SAFE[686]),'684:',bool(SAFE[684]),'610:',bool(SAFE[610]),'631:',bool(SAFE[631]))
RX0,RX1,RY0,RY1=650,1050,600,950
p0,p1,p2=FUV[:,0],FUV[:,1],FUV[:,2]
d=(p1[:,1]-p2[:,1])*(p0[:,0]-p2[:,0])+(p2[:,0]-p1[:,0])*(p0[:,1]-p2[:,1])
valid=np.abs(d)>1e-9
W_=RX1-RX0+1; H_=RY1-RY0+1
safemap=np.zeros((H_,W_),bool)
ys,xs=np.mgrid[RY0:RY1+1,RX0:RX1+1]
xf=xs.ravel().astype(float); yf=ys.ravel().astype(float)
CH=8000
for s0 in range(0,len(xf),CH):
    x=xf[s0:s0+CH]; y=yf[s0:s0+CH]
    with np.errstate(divide='ignore',invalid='ignore'):
        l0=((p1[:,1]-p2[:,1])[:,None]*(x-p2[:,0][:,None])+(p2[:,0]-p1[:,0])[:,None]*(y-p2[:,1][:,None]))/d[:,None]
        l1=((p2[:,1]-p0[:,1])[:,None]*(x-p2[:,0][:,None])+(p0[:,0]-p2[:,0])[:,None]*(y-p2[:,1][:,None]))/d[:,None]
    l2=1-l0-l1
    inside=valid[:,None]&(l0>=-1e-4)&(l1>=-1e-4)&(l2>=-1e-4)
    anycov=inside.any(0); allsafe=(inside&~SAFE[:,None]).sum(0)==0
    idx=slice(s0,min(s0+CH,len(xf)))
    safemap.ravel()[idx]=anycov&allsafe
SAFEFULL=np.zeros((2048,2048),bool); SAFEFULL[RY0:RY1+1,RX0:RX1+1]=safemap
np.save(f'{U}/safeFL.npy',SAFEFULL)
print('SAFE texels in region:',int(safemap.sum()),flush=True)
# 3) star sprite from v7 lower window BEFORE restore? canvas already restored bbox 791-936/846-887 -> use saved v7 file
v7=np.load(f'{W}/canvas161_finalv7.npy').astype(np.float32)
L7=lum_of(v7)
win=np.zeros((2048,2048),bool); win[846:888,811:925]=True
smask=win&(L7>135)&((v7[...,0]-v7[...,2])>35)
ysb,xsb=np.where(smask)
print('star sprite texels:',len(xsb),'bbox x[%d,%d] y[%d,%d]'%(xsb.min(),xsb.max(),ysb.min(),ysb.max()))
sx0,sx1,sy0,sy1=xsb.min(),xsb.max(),ysb.min(),ysb.max()
sprite=v7[sy0:sy1+1,sx0:sx1+1].copy(); sm=smask[sy0:sy1+1,sx0:sx1+1]
# target pocket bbox (v3 paste): x[753,917] y[687,753]
TX0,TX1,TY0,TY1=753,917,687,753
tw,th=TX1-TX0+1,TY1-TY0+1
sprite_r=cv2.resize(np.clip(sprite,0,255),(tw,th),interpolation=cv2.INTER_LANCZOS4)
sm_r=cv2.resize(sm.astype(np.uint8),(tw,th),interpolation=cv2.INTER_NEAREST)>0
tgt_safe=SAFEFULL[TY0:TY1+1,TX0:TX1+1]
paste=sm_r&tgt_safe
print('badge paste texels:',int(paste.sum()),'of sprite',int(sm_r.sum()),'clipped by SAFE:',int((sm_r&~tgt_safe).sum()))
sub=canvas[TY0:TY1+1,TX0:TX1+1]
sub[paste]=sprite_r[paste]
# ring: dilate placed star, SAFE only, dark gold-brown
dil=cv2.dilate(paste.astype(np.uint8),np.ones((5,5),np.uint8))>0
ring=dil&tgt_safe&~paste
sub[ring]=np.array([70.,54.,22.])
print('ring texels:',int(ring.sum()))
canvas[TY0:TY1+1,TX0:TX1+1]=sub
np.save(f'{W}/canvas161_finalv8.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design161_finalv8.png')
template=open('/home/user/for-arena/Skin_Discord_Bot/template144.bin','rb').read()
img=Image.fromarray(T)
txd=se.pack_txd(img,template,'CWMYFR')
dec=se.decode_txd(txd).astype(np.float32)
print(f'TXD2048 bytes={len(txd)} MAE={np.abs(dec-T.astype(np.float32)).mean():.2f}',flush=True)
img1024=img.resize((1024,1024),Image.LANCZOS)
txd1024=se.pack_txd(img1024,template,'CWMYFR')
dec1024=se.decode_txd(txd1024).astype(np.float32)
print(f'TXD1024 bytes={len(txd1024)} MAE={np.abs(dec1024-np.array(img1024).astype(np.float32)).mean():.2f}',flush=True)
open(f'{W}/txd2048_v8.bin','wb').write(txd); open(f'{W}/txd1024_v8.bin','wb').write(txd1024)
upv=g.v[:,0]; boxf=(0.0,(upv.min()+upv.max())/2,(upv.max()-upv.min())*1.05)
def R(Tx,yaw,Wd,Ht,box,name):
    Image.fromarray(se.render(g,Tx,yaw=yaw,W=Wd,H=Ht,box=box,bg=(128,128,128))).save(f'{W}/{name}.png')
R(T,0.0,640,1280,boxf,'f_front'); R(T,np.pi,640,1280,boxf,'f_back')
R(T,0.0,700,700,(0.0,0.74,0.50),'f_headF')
R(T,0.0,700,700,(0.0,0.42,0.85),'f_chest')
T256=cv2.resize(T,(256,256),interpolation=cv2.INTER_AREA)
R(T256,0.0,640,1280,boxf,'f_mip256')
R(dec.astype(np.uint8),0.0,640,1280,boxf,'f_dxtfront')
def thumb(name,w,h):
    im=Image.open(f'{W}/{name}.png').convert('RGB'); im.thumbnail((w,h)); return im
labels=[('f_front','FRONT 2048'),('f_back','BACK'),('f_left','LEFT'),('f_right','RIGHT'),
        ('f_headF','FACE/HEAD'),('f_earL','EAR/NECK'),('f_chest','CHEST/BADGE'),('f_handR','HAND'),
        ('f_legs','PANTS'),('f_feet','SHOES'),('f_mip256','FRONT @256 mip'),('f_dxtfront','FRONT DXT1-decoded')]
cw,chh=460,520
sheet=Image.new('RGB',(4*cw,3*chh),(30,30,30)); dr=ImageDraw.Draw(sheet)
for i,(nm,lb) in enumerate(labels):
    im=thumb(nm,cw-14,chh-34)
    x=(i%4)*cw+7; y=(i//4)*chh+26
    dr.text(((i%4)*cw+8,(i//4)*chh+8),lb,fill=(255,255,0))
    sheet.paste(im,(x,y))
sheet.save(f'{W}/preview_qa161.jpg',quality=88)
print('QA sheet v8 rebuilt',flush=True)
print('DONE')
