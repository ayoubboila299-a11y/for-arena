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
uv1=np.load(f'{W}/canvas161_uv1.npy').astype(np.float32)
uv4=np.load(f'{W}/canvas161_uv4.npy').astype(np.float32)
canvas=np.load(f'{W}/canvas161_v3.npy').astype(np.float32)
def lum_of(c): return (0.299*c[...,0]+0.587*c[...,1]+0.114*c[...,2])
blum=lum_of(cv2.blur(orig,(21,21))); shade=np.clip((blum-35)/170.0,0,1)
v=(30+26*shade).astype(np.float32); shirtD=np.stack([v,v,v*1.02],2)
def zmask_flat(name):
    m=meta[name]; x0,y0,x1,y1=m['bbox']; px,py=m['pad']; h,w=y1-y0+1,x1-x0+1
    mm=np.array(Image.open(f'{U}/{name}_mask.png'))>127
    M=np.zeros((2048,2048),bool); M[y0:y1+1,x0:x1+1]=mm[py:py+h,px:px+w]
    return M
MF=zmask_flat('torsoF'); MB=zmask_flat('torsoB')
# A) gap cover: torso union texels in neither F nor B
P,Nn,Mall=uvm.raster_first([0,6,7,8,17,29])
up,dep=P[...,0],P[...,1]
union=Mall&(up>0.015)&(up<0.62)
gap=union&~MF&~MB
print('gap texels',int(gap.sum()),flush=True)
# sample torsoB gen piece inside its bbox
mb=meta['torsoB']; bx0,by0,bx1,by1=mb['bbox']; bpx,bpy=mb['pad']; S=mb['S']
genB=np.array(Image.open(f'{U}/gen3_torsoB.png').convert('RGB')).astype(np.float32)
if genB.shape[0]!=S: genB=cv2.resize(genB,(S,S),interpolation=cv2.INTER_LANCZOS4)
yy,xx=np.where(gap)
inside=(xx>=bx0)&(xx<=bx1)&(yy>=by0)&(yy<=by1)
vals=np.tile(shirtD[yy,xx],(1,1)).reshape(-1,3) if False else shirtD[yy,xx].copy()
if inside.any():
    gy=yy[inside]-by0+bpy; gx=xx[inside]-bx0+bpx
    samp=genB[gy,gx]
    gray=(np.abs(samp-125).max(1)<18)&((samp.max(1)-samp.min(1))<14)
    keep=np.where(inside)[0][~gray]
    vals[keep]=samp[~gray]
dist=cv2.distanceTransform(gap.astype(np.uint8),cv2.DIST_L2,5)
al=np.clip(dist[yy,xx]/2.0,0,1)
canvas[yy,xx]=canvas[yy,xx]*(1-al[:,None])+vals*al[:,None]
print('gap painted',int(len(yy)),flush=True)
# B) darken torsoF (exclude badge gold + isl8)
preg=np.zeros((2048,2048),bool); preg[670:820,720:1017]=True
badgeG=MF&preg&(lum_of(canvas)>135)&((canvas[...,0]-canvas[...,2])>40)
_,_,M8=uvm.raster_first([8])
dk=MF&~badgeG&~M8
canvas[dk]*=0.80
print('torsoF darkened',int(dk.sum()),flush=True)
# C) chain re-copy from uv4 via diff set vs uv1
reg=np.zeros((2048,2048),bool); reg[620:850,440:690]=True
diff=(np.abs(uv4-uv1).max(2)>12)&MF&reg
diff=cv2.dilate(diff.astype(np.uint8),np.ones((3,3),np.uint8),iterations=1)>0
diff&=MF
dist=cv2.distanceTransform(diff.astype(np.uint8),cv2.DIST_L2,5)
yy,xx=np.where(diff)
al=np.clip(dist[yy,xx]/2.0,0,1)
canvas[yy,xx]=canvas[yy,xx]*(1-al[:,None])+uv4[yy,xx]*al[:,None]
print('chain recopied',int(diff.sum()),flush=True)
# D) bandana center fill
P10,_,M10=uvm.raster_first([10,2,21,26])
up2,dep2,lat2=P10[...,0],P10[...,1],P10[...,2]
gh=np.array(Image.open(f'{U}/gen3_headAll.png').convert('RGB')).astype(np.float32)
red=(gh[...,0]>100)&((gh[...,0]-gh[...,1])>45)
ys,xs=np.where(red); ty0,ty1,tx0,tx1=int(ys.min()),int(ys.max()),int(xs.min()),int(xs.max())
tile=gh[ty0:ty1+1,tx0:tx1+1]; th,tw=tile.shape[:2]; T=300; cy,cx=th//2,tw//2
tile=tile[max(0,cy-150):max(0,cy-150)+300, max(0,cx-150):max(0,cx-150)+300]
if tile.shape[0]!=300 or tile.shape[1]!=300: tile=cv2.resize(tile,(300,300),interpolation=cv2.INTER_LANCZOS4)
def msample(yy,xx):
    u=np.mod(xx+517,600); vv=np.mod(yy+913,600)
    u=np.where(u>=300,599-u,u); vv=np.where(vv>=300,599-vv,vv)
    return tile[vv,u]
gapb=M10&(dep2>0.03)&(np.abs(lat2)<0.022)&(up2>=0.54)&(up2<=0.605)
# only where currently skin (not red)
notred=~((canvas[...,0]>100)&((canvas[...,0]-canvas[...,1])>45))
fill=gapb&notred
yy,xx=np.where(fill)
samp=msample(yy,xx).astype(np.float32)
sh=np.clip(0.55+0.5*(blum[yy,xx]-40)/140.0,0.6,1.12)
canvas[yy,xx]=samp*sh[:,None]
print('bandana center filled',int(fill.sum()),flush=True)
np.save(f'{W}/canvas161_v31.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design161_v31.png')
upv=g.v[:,0]; boxf=(0.0,(upv.min()+upv.max())/2,(upv.max()-upv.min())*1.05)
for nm,yaw in [('v31_front',0.0),('v31_back',np.pi),('v31_left',-np.pi/2),('v31_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
BOXH=(0.0,0.74,0.50)
for nm,yaw in [('v31_headF',0.0),('v31_headL',-np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=700,H=700,box=BOXH,bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=700,H=700,box=(0.0,0.42,0.85),bg=(128,128,128))).save(f'{W}/v31_chest.png')
M=Image.new('RGB',(2000,1028),(35,35,35)); dr=ImageDraw.Draw(M)
for i,nm in enumerate(['v31_front','v31_back','v31_left','v31_right']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,1000))
    dr.text((i*500+8,6),nm,fill=(255,255,0)); M.paste(im,(i*500,28))
M.save(f'{W}/check161v31_body.png')
print('done')
