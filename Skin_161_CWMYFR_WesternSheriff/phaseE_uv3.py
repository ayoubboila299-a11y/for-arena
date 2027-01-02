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
v10=np.load(f'{W}/canvas161_final10.npy').astype(np.float32)
canvas=np.load(f'{W}/canvas161_uv1.npy').astype(np.float32)
def lum_of(c): return (0.299*c[...,0]+0.587*c[...,1]+0.114*c[...,2])
def zmask_flat(name):
    m=meta[name]; x0,y0,x1,y1=m['bbox']; px,py=m['pad']; h,w=y1-y0+1,x1-x0+1
    mm=np.array(Image.open(f'{U}/{name}_mask.png'))>127
    M=np.zeros((2048,2048),bool); M[y0:y1+1,x0:x1+1]=mm[py:py+h,px:px+w]
    return M
MF=zmask_flat('torsoF')
P10,_,M10=uvm.raster_first([10,2,21])
up,dep=P10[...,0],P10[...,1]
origLum=lum_of(cv2.blur(orig,(21,21)))
# B) face skin restore
zone=M10&(up>0.682)&(dep>-0.045)
canvas[zone]=orig[zone]
print('face restored',int(zone.sum()),flush=True)
# C) bandana tile
gh=np.array(Image.open(f'{U}/gen_headF.png').convert('RGB')).astype(np.float32)
red=(gh[...,0]>105)&((gh[...,0]-gh[...,1])>55)&(gh[...,1]<95)
ys,xs=np.where(red); ty0,ty1,tx0,tx1=int(ys.min()),int(ys.max()),int(xs.min()),int(xs.max())
tile=gh[ty0:ty1+1,tx0:tx1+1]; th,tw=tile.shape[:2]; T=300; cy,cx=th//2,tw//2
tile=tile[max(0,cy-150):max(0,cy-150)+300, max(0,cx-150):max(0,cx-150)+300]
if tile.shape[0]!=300 or tile.shape[1]!=300: tile=cv2.resize(tile,(300,300),interpolation=cv2.INTER_LANCZOS4)
def mirror_sample(yy,xx):
    u=np.mod(xx,600); v=np.mod(yy,600)
    u=np.where(u>=300,599-u,u); v=np.where(v>=300,599-v,v)
    return tile[v,u]
def paint_tile(mask,bright=1.0,label=''):
    yy,xx=np.where(mask)
    samp=mirror_sample(yy+913,xx+517).astype(np.float32)
    sh=np.clip(0.55+0.5*(origLum[yy,xx]-40)/140.0,0.6,1.12)*bright
    canvas[yy,xx]=samp*sh[:,None]
    print('tile',label,int(mask.sum()),flush=True)
paint_tile(M10&(up>=0.545)&(up<=0.682)&(dep>-0.06),1.0,'front')
paint_tile(M10&(up>=0.555)&(up<=0.66)&(dep<=-0.06),0.8,'tails')
_,_,M21=uvm.raster_first([21]); paint_tile(M21,0.75,'cig')
# D1) chain+medallion restore from v10 texels (flat)
def gold_loose(img):
    return (img[...,0]>95)&(img[...,1]>68)&(img[...,2]<88)&((img[...,0]-img[...,2])>45)
reg=np.zeros((2048,2048),bool); reg[620:850,440:690]=True
chain=gold_loose(v10)&MF&reg
chain=cv2.dilate(chain.astype(np.uint8),np.ones((3,3),np.uint8),iterations=2)>0
chain=chain&MF
dist=cv2.distanceTransform(chain.astype(np.uint8),cv2.DIST_L2,5)
yy,xx=np.where(chain)
al=np.clip(dist[yy,xx]/2.0,0,1)
canvas[yy,xx]=canvas[yy,xx]*(1-al[:,None])+v10[yy,xx]*al[:,None]
print('chain restored texels',int(chain.sum()),flush=True)
# D2) badge paste from gen onto atlas pocket star bbox
preg=np.zeros((2048,2048),bool); preg[670:820,720:1017]=True
vlum=(0.299*v10[...,0]+0.587*v10[...,1]+0.114*v10[...,2])
bgold=MF&preg&(vlum>135)&((v10[...,0]-v10[...,2])>35)
ys,xs=np.where(bgold)
bx0,bx1,by0,by1=int(xs.min()),int(xs.max()),int(ys.min()),int(ys.max())
print('v10 badge gold bbox x[%d,%d] y[%d,%d] n=%d'%(bx0,bx1,by0,by1,len(ys)),flush=True)
gt=np.array(Image.open(f'{U}/gen_torsoF.png').convert('RGB')).astype(np.float32)
gg=gold_loose(gt)
n,lab,stats,cents=cv2.connectedComponentsWithStats(gg.astype(np.uint8),8)
# badge = compact cluster near (562,359): choose cluster containing that region centroid closest to (564,357)
best=None;bd=1e18
for i in range(1,n):
    if stats[i,cv2.CC_STAT_AREA]<150: continue
    d=(cents[i][0]-564)**2+(cents[i][1]-357)**2
    if d<bd: bd=d; best=i
print('gen badge cluster',best,'area',int(stats[best,cv2.CC_STAT_AREA]),'bbox',stats[best,:4],flush=True)
gys,gxs=np.where(lab==best)
gx0,gx1,gys0,gys1=int(gxs.min()),int(gxs.max()),int(gys.min()),int(gys.max())
# pad target a bit
bx0-=6;bx1+=6;by0-=6;by1+=6
sx=(bx1-bx0)/max(gx1-gx0,1); sy=(by1-by0)/max(gys1-gys0,1)
nx=np.round(bx0+(gxs-gx0)*sx).astype(int); ny=np.round(by0+(gys-gys0)*sy).astype(int)
ok=(nx>=0)&(nx<2048)&(ny>=0)&(ny<2048)&MF[ny.clip(0,2047),nx.clip(0,2047)]
nx,ny=gx2,gxs2=nx[ok],ny[ok]; gxs2,gys2=gxs[ok],gys[ok]
# outline ring: dilate pasted set by1, dark gold-brown where not pasted
pm=np.zeros((2048,2048),bool); pm[ny,nx]=True
ring=(cv2.dilate(pm.astype(np.uint8),np.ones((3,3),np.uint8))>0)&~pm&MF
canvas[ring]=np.array([82,64,32],np.float32)
canvas[ny,nx]=gt[gys2,gxs2]
print('badge pasted',int(len(nx)),'ring',int(ring.sum()),flush=True)
np.save(f'{W}/canvas161_uv3.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design161_uv3.png')
upv=g.v[:,0]
boxf=(0.0,(upv.min()+upv.max())/2,(upv.max()-upv.min())*1.05)
for nm,yaw in [('uv3_front',0.0),('uv3_back',np.pi),('uv3_left',-np.pi/2),('uv3_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
BOXH=(0.0,0.74,0.50)
for nm,yaw in [('uv3_headF',0.0)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=700,H=700,box=BOXH,bg=(128,128,128))).save(f'{W}/{nm}.png')
# chest closeup render
Image.fromarray(se.render(g,T,yaw=0.0,W=700,H=700,box=(0.0,0.42,0.85),bg=(128,128,128))).save(f'{W}/uv3_chest.png')
M=Image.new('RGB',(2000,1028),(35,35,35)); dr=ImageDraw.Draw(M)
for i,nm in enumerate(['uv3_front','uv3_back','uv3_left','uv3_right']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,1000))
    dr.text((i*500+8,6),nm,fill=(255,255,0)); M.paste(im,(i*500,28))
M.save(f'{W}/check161uv3_body.png')
print('done')
