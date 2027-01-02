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
canvas=np.load(f'{W}/canvas161_finalv4.npy').astype(np.float32)
def lum_of(c): return (0.299*c[...,0]+0.587*c[...,1]+0.114*c[...,2])
blum=lum_of(cv2.blur(orig,(21,21))); shade=np.clip((blum-35)/170.0,0,1)
v=(30+26*shade).astype(np.float32); shirtD=np.stack([v,v,v*1.02],2)
def zmask_flat(name):
    m=meta[name]; x0,y0,x1,y1=m['bbox']; px,py=m['pad']; h,w=y1-y0+1,x1-x0+1
    mm=np.array(Image.open(f'{U}/{name}_mask.png'))>127
    M=np.zeros((2048,2048),bool); M[y0:y1+1,x0:x1+1]=mm[py:py+h,px:px+w]
    return M
MF=zmask_flat('torsoF')
_,_,M8=uvm.raster_first([8])
# warped torsoF piece for restorations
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
# covering faces (vectorized brute force)
SP=np.array([2048.,2048.])
FUV=uvm.U[g.tri].copy(); mean=FUV.mean(1,keepdims=True); FUV-=np.floor((mean+.5)/SP)*SP
fcen=g.v[g.tri].mean(1)
p0,p1,p2=FUV[:,0],FUV[:,1],FUV[:,2]
d=(p1[:,1]-p2[:,1])*(p0[:,0]-p2[:,0])+(p2[:,0]-p1[:,0])*(p0[:,1]-p2[:,1])
valid=np.abs(d)>1e-9
def keep_texel(x,y):
    l0=((p1[:,1]-p2[:,1])*(x-p2[:,0])+(p2[:,0]-p1[:,0])*(y-p2[:,1]))/d
    l1=((p2[:,1]-p0[:,1])*(x-p2[:,0])+(p1[:,0]-p0[:,0])*(y-p2[:,1]))/d
    l2=1-l0-l1
    inside=valid&(l0>=-1e-4)&(l1>=-1e-4)&(l2>=-1e-4)
    fs=np.where(inside)[0]
    if len(fs)==0: return False
    for f in fs:
        up,dep,lat=fcen[f]
        if not (dep>0.02 and lat>0.015 and up<=0.53): return False
    return True
L=lum_of(canvas)
gold=MF&(L>128)&((canvas[...,0]-canvas[...,2])>36)&(canvas[...,0]>122)&~M8
# exclude chain/medallion zone (center chest) from removal candidates: keep reg texels of chain (x440-690,y620-850)
reg=np.zeros((2048,2048),bool); reg[620:850,440:690]=True
cand=gold&~reg
ys,xs=np.where(cand)
print('gold candidate texels (outside chain zone):',len(ys),flush=True)
revert=[]
for i in range(len(ys)):
    if not keep_texel(float(xs[i]),float(ys[i])): revert.append(i)
print('reverted (bad coverage):',len(revert),flush=True)
if revert:
    ry=np.array([ys[i] for i in revert]); rx=np.array([xs[i] for i in revert])
    inb=(rx>=x0)&(rx<=x1)&(ry>=y0)&(ry<=y1)
    vals=shirtD[ry,rx].copy()
    if inb.any():
        wp=warped[ry[inb]-y0+py,rx[inb]-x0+px]
        gray=(np.abs(wp-125).max(1)<18)&((wp.max(1)-wp.min(1))<14)
        tmp=vals[inb]; tmp[~gray]=wp[~gray]; vals[inb]=tmp
    canvas[ry,rx]=vals
np.save(f'{W}/canvas161_finalv5.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design161_finalv5.png')
# re-pack txd from finalv5
template=open('/home/user/for-arena/Skin_Discord_Bot/template144.bin','rb').read()
img=Image.fromarray(T)
txd=se.pack_txd(img,template,'CWMYFR')
dec=se.decode_txd(txd).astype(np.float32)
print(f'TXD2048 bytes={len(txd)} MAE={np.abs(dec-T.astype(np.float32)).mean():.2f}',flush=True)
img1024=img.resize((1024,1024),Image.LANCZOS)
txd1024=se.pack_txd(img1024,template,'CWMYFR')
dec1024=se.decode_txd(txd1024).astype(np.float32)
print(f'TXD1024 bytes={len(txd1024)} MAE={np.abs(dec1024-np.array(img1024).astype(np.float32)).mean():.2f}',flush=True)
open(f'{W}/txd2048_v5.bin','wb').write(txd); open(f'{W}/txd1024_v5.bin','wb').write(txd1024)
# ---------- QA renders + sheet ----------
upv=g.v[:,0]; boxf=(0.0,(upv.min()+upv.max())/2,(upv.max()-upv.min())*1.05)
def R(Tx,yaw,Wd,Ht,box,name,bg=(128,128,128)):
    Image.fromarray(se.render(g,Tx,yaw=yaw,W=Wd,H=Ht,box=box,bg=bg)).save(f'{W}/{name}.png')
R(T,0.0,640,1280,boxf,'f_front'); R(T,np.pi,640,1280,boxf,'f_back')
R(T,-np.pi/2,640,1280,boxf,'f_left'); R(T,np.pi/2,640,1280,boxf,'f_right')
R(T,0.0,700,700,(0.0,0.74,0.50),'f_headF')
R(T,-np.pi/2,700,700,(0.10,0.71,0.20),'f_earL')
R(T,0.0,700,700,(0.0,0.42,0.85),'f_chest')
R(T,0.0,700,700,(0.48,-0.08,0.34),'f_handR')
R(T,0.0,700,700,(0.0,-0.55,0.95),'f_legs')
R(T,0.0,700,700,(0.0,-0.90,0.45),'f_feet')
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
print('QA sheet saved',sheet.size,flush=True)
print('DONE')
