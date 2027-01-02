import sys, os, json
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image, ImageDraw
import Skin_Discord_Bot.skinengine as se
se.SW,se.SH=2048,2048
W='/tmp/work_161'; U=f'{W}/u'
g=se.load_geometry(open('/tmp/slim/cwmyfr.dff','rb').read()); uvm=se.UVMaps(g)
meta=json.load(open(f'{U}/zones.json'))
base=np.load(f'{W}/canvas161_final10.npy').astype(np.float32)
orig=np.load(f'{W}/canvas161nc.npy').astype(np.float32)
canvas=base.copy()
def lum_of(c): return (0.299*c[...,0]+0.587*c[...,1]+0.114*c[...,2])
def zone_mask(name):
    return np.array(Image.open(f'{U}/{name}_mask.png'))>127
def apply_gen(zonename, genname):
    m=meta[zonename]; x0,y0,x1,y1=m['bbox']; px,py=m['pad']; S=m['S']
    w,h=x1-x0+1,y1-y0+1
    gen=np.array(Image.open(f'{W}/u/{genname}.png').convert('RGB')).astype(np.float32)
    if gen.shape[0]!=S: gen=cv2.resize(gen,(S,S),interpolation=cv2.INTER_LANCZOS4)
    piece=gen[py:py+h,px:px+w]
    M=np.zeros((2048,2048),bool); M[y0:y1+1,x0:x1+1]=zone_mask(zonename)[py:py+h,px:px+w]
    # gray-background detection on the piece (within bbox coords)
    subM=M[y0:y1+1,x0:x1+1]
    gray=(np.abs(piece-125).max(2)<18)&((piece.max(2)-piece.min(2))<14)
    use=subM&~gray
    dist=cv2.distanceTransform(M.astype(np.uint8),cv2.DIST_L2,5)
    yy,xx=np.where(use)
    cy,cx=yy+y0,xx+x0
    al=np.clip(dist[cy,cx]/3.0,0,1)
    vals=piece[yy,xx]
    canvas[cy,cx]=canvas[cy,cx]*(1-al[:,None])+vals*al[:,None]
    print(zonename,'<-',genname,'texels',int(use.sum()),'gray-skipped',int((subM&gray).sum()),flush=True)
apply_gen('torsoF','gen_torsoF')
apply_gen('torsoB','gen_torsoB')
apply_gen('jeansAll','gen_jeansAll')
apply_gen('sleeveL','gen_sleeveL')
apply_gen('sleeveR','gen_sleeveL')
apply_gen('armL','gen_armL')
apply_gen('armR','gen_armL')
apply_gen('bootL','gen_bootL')
apply_gen('bootR','gen_bootL')
apply_gen('hat','gen_hat')
apply_gen('headF','gen_headF')
apply_gen('headSide','gen_headSide')
apply_gen('headB','gen_headB')
# isl6 (undershirt V) -> black shirt shading, flat
P,Nn,M6=uvm.raster_first([6])
front=M6&(P[...,1]>0.02)
blum=lum_of(cv2.blur(orig,(21,21))); shade=np.clip((blum-35)/170.0,0,1)
v=(30+26*shade).astype(np.float32); shirtD=np.stack([v,v,v*1.02],2)
canvas[front]=shirtD[front]
print('isl6 front painted',int(front.sum()))
# cig island -> dark maroon (bandana shadow), flat
_,_,M21=uvm.raster_first([21])
rng=np.random.default_rng(7); noise=rng.normal(0,6,(2048,2048)).astype(np.float32)
bm=np.zeros((2048,2048,3),np.float32); bm[...,0]=46; bm[...,1]=9; bm[...,2]=9; bm+=noise[...,None]
canvas[M21]=bm[M21]
print('cig painted',int(M21.sum()))
np.save(f'{W}/canvas161_uv1.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design161_uv1.png')
up=g.v[:,0]
boxf=(0.0,(up.min()+up.max())/2,(up.max()-up.min())*1.05)
for nm,yaw in [('uv1_front',0.0),('uv1_back',np.pi),('uv1_left',-np.pi/2),('uv1_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
BOXH=(0.0,0.74,0.50)
for nm,yaw in [('uv1_headF',0.0),('uv1_headL',-np.pi/2),('uv1_headR',np.pi/2),('uv1_headB',np.pi)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=700,H=700,box=BOXH,bg=(128,128,128))).save(f'{W}/{nm}.png')
M=Image.new('RGB',(2000,1028),(35,35,35)); dr=ImageDraw.Draw(M)
for i,nm in enumerate(['uv1_front','uv1_back','uv1_left','uv1_right']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,1000))
    dr.text((i*500+8,6),nm,fill=(255,255,0)); M.paste(im,(i*500,28))
M.save(f'{W}/check161uv1_body.png')
print('done')
