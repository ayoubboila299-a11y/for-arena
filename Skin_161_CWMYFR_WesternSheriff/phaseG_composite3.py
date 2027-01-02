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
uv4=np.load(f'{W}/canvas161_uv4.npy').astype(np.float32)
canvas=orig.copy()
def lum_of(c): return (0.299*c[...,0]+0.587*c[...,1]+0.114*c[...,2])
blum=lum_of(cv2.blur(orig,(21,21))); shade=np.clip((blum-35)/170.0,0,1)
v=(30+26*shade).astype(np.float32); shirtD=np.stack([v,v,v*1.02],2)
def zmask_flat(name):
    m=meta[name]; x0,y0,x1,y1=m['bbox']; px,py=m['pad']; h,w=y1-y0+1,x1-x0+1
    mm=np.array(Image.open(f'{U}/{name}_mask.png'))>127
    M=np.zeros((2048,2048),bool); M[y0:y1+1,x0:x1+1]=mm[py:py+h,px:px+w]
    return M
def gen_piece(zonename,genfile):
    m=meta[zonename]; S=m['S']
    gen=np.array(Image.open(f'{U}/{genfile}.png').convert('RGB')).astype(np.float32)
    if gen.shape[0]!=S: gen=cv2.resize(gen,(S,S),interpolation=cv2.INTER_LANCZOS4)
    return gen
def apply_direct(zonename,genfile,fallback,label):
    m=meta[zonename]; x0,y0,x1,y1=m['bbox']; px,py=m['pad']; h,w=y1-y0+1,x1-x0+1
    gen=gen_piece(zonename,genfile)
    piece=gen[py:py+h,px:px+w]
    M=zmask_flat(zonename)
    subM=M[y0:y1+1,x0:x1+1]
    gray=(np.abs(piece-125).max(2)<18)&((piece.max(2)-piece.min(2))<14)
    use=subM&~gray
    dist=cv2.distanceTransform(M.astype(np.uint8),cv2.DIST_L2,5)
    yy,xx=np.where(use); cy,cx=yy+y0,xx+x0
    al=np.clip(dist[cy,cx]/3.0,0,1)
    vals=piece[yy,xx]
    canvas[cy,cx]=canvas[cy,cx]*(1-al[:,None])+vals*al[:,None]
    # fallback on gray-skipped zone texels
    fy,fx=np.where(subM&gray)
    if len(fy):
        if isinstance(fallback,str) and fallback=='shirtD': canvas[fy+y0,fx+x0]=shirtD[fy+y0,fx+x0]
        elif isinstance(fallback,float): canvas[fy+y0,fx+x0]=orig[fy+y0,fx+x0]*fallback
    print(label,'texels',int(use.sum()),'fallback',int(len(fy)),flush=True)
    return M
# --- torsoF warped F2 aligned by pocket anchors ---
def apply_torsoF_warp():
    name='torsoF'; m=meta[name]; x0,y0,x1,y1=m['bbox']; px,py=m['pad']; S=m['S']; h,w=y1-y0+1,x1-x0+1
    genS=gen_piece(name,'gen3_torsoF2')  # S x S, direct layout
    # atlas anchors (piece S coords): pocketL badge center (835,722), pocketR centroid (229,764)
    AL=np.array([835-x0+px,722-y0+py],float); AR=np.array([229-x0+px,764-y0+py],float)
    # gen pocket centers in 1024 coords -> S coords
    GL=np.array([672,465],float)*S/1024; GR=np.array([365,465],float)*S/1024
    vA=AL-AR; vG=GL-GR
    s=np.linalg.norm(vA)/np.linalg.norm(vG)
    th=np.arctan2(vA[1],vA[0])-np.arctan2(vG[1],vG[0])
    R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
    A=s*R; t=(AL+AR)/2 - A@((GL+GR)/2)
    print('torsoF warp scale %.3f rot %.1fdeg t %s'%(s,np.degrees(th),t.round(1)),flush=True)
    # dest piece coords -> gen sample coords (inverse)
    Minv=np.linalg.inv(np.vstack([np.hstack([A,t.reshape(2,1)]),[0,0,1]]))
    xs,ys=np.meshgrid(np.arange(S,dtype=np.float32),np.arange(S,dtype=np.float32))
    sx=Minv[0,0]*xs+Minv[0,1]*ys+Minv[0,2]; sy=Minv[1,0]*xs+Minv[1,1]*ys+Minv[1,2]
    warped=cv2.remap(genS,sx.astype(np.float32),sy.astype(np.float32),cv2.INTER_LINEAR,borderValue=(125,125,125))
    piece=warped[py:py+h,px:px+w]
    M=zmask_flat(name); subM=M[y0:y1+1,x0:x1+1]
    gray=(np.abs(piece-125).max(2)<18)&((piece.max(2)-piece.min(2))<14)
    use=subM&~gray
    dist=cv2.distanceTransform(M.astype(np.uint8),cv2.DIST_L2,5)
    yy,xx=np.where(use); cy,cx=yy+y0,xx+x0
    al=np.clip(dist[cy,cx]/3.0,0,1)
    canvas[cy,cx]=canvas[cy,cx]*(1-al[:,None])+piece[yy,xx]*al[:,None]
    fy,fx=np.where(subM&gray)
    canvas[fy+y0,fx+x0]=shirtD[fy+y0,fx+x0]
    print('torsoF warped texels',int(use.sum()),'fallback',int(len(fy)),flush=True)
    return M
MF=apply_torsoF_warp()
apply_direct('torsoB','gen3_torsoB','shirtD','torsoB')
MSL=apply_direct('sleeveL','gen3_sleeveL','shirtD','sleeveL')
MSR=apply_direct('sleeveR','gen3_sleeveL','shirtD','sleeveR')
apply_direct('armL','gen3_armL',0.0,'armL')  # fallback orig (0.0 mult handled below)
apply_direct('armR','gen3_armL',0.0,'armR')
apply_direct('jeansAll','gen3_jeansAll',0.35,'jeans')
apply_direct('bootL','gen3_bootL',0.5,'bootL')
apply_direct('bootR','gen3_bootL',0.5,'bootR')
apply_direct('hat','gen3_hat',0.35,'hat')
# arm fallback fix: texels skipped kept orig already (mult 0 would blacken!) -> restore orig where gray was: recompute not needed if skip count small; check by restoring orig on arm masks where canvas==0 approx
# (apply_direct with fallback 0.0 multiplied orig -> black; fix:)
for zn in ['armL','armR']:
    M=zmask_flat(zn)
    black=M&(np.abs(canvas).max(2)<1)
    canvas[black]=orig[black]
    print(zn,'black fallback fixed',int(black.sum()))
# isl8 belt/buckle from orig
_,_,M8=uvm.raster_first([8]); canvas[M8]=orig[M8]
print('isl8 restored orig',int(M8.sum()))
# sleeve lum harmonize to torsoF
def meanlum(M): return lum_of(canvas[M]).mean()
tL=meanlum(MF&(np.indices((2048,2048))[0]>0))
sM=MSL|MSR
sc=np.clip(meanlum(MF)/max(meanlum(sM),1),0.85,1.2)
canvas[sM]*=sc
print('sleeve lum scale %.2f'%sc)
# --- head adaptive bandana + hair ---
def head_zone(ids):
    P,Nn,M=uvm.raster_first(ids); return P,M
Pall,Mhead=head_zone([10,2,21,26])
up,dep,lat=Pall[...,0],Pall[...,1],Pall[...,2]
mh=meta['headAll']; hx0,hy0,hx1,hy1=mh['bbox']; hpx,hpy=mh['pad']; hh,hw=hy1-hy0+1,hx1-hx0+1
genH=gen_piece('headAll','gen3_headAll')
pieceH=genH[hpy:hpy+hh,hpx:hpx+hw]
red=(pieceH[...,0]>100)&((pieceH[...,0]-pieceH[...,1])>45)
redFull=np.zeros((2048,2048),bool); redFull[hy0:hy1+1,hx0:hx1+1]=red
redDil=cv2.dilate(redFull.astype(np.uint8),np.ones((9,9),np.uint8),iterations=1)>0
zone=(dep>-0.08)&(up<=0.688)&(up>=0.50)&((up>=0.545)|(np.abs(lat)<0.055))
zone|=(dep<=-0.08)&(up>=0.555)&(up<=0.67)
take=Mhead&zone&redDil
dist=cv2.distanceTransform(take.astype(np.uint8),cv2.DIST_L2,5)
yy,xx=np.where(take)
al=np.clip(dist[yy,xx]/3.0,0,1)
vals=pieceH[yy-hy0,xx-hx0]
canvas[yy,xx]=canvas[yy,xx]*(1-al[:,None])+vals*al[:,None]
print('bandana texels',int(take.sum()),flush=True)
hair=Mhead&(dep<-0.045)&(up>0.60)
dist=cv2.distanceTransform(hair.astype(np.uint8),cv2.DIST_L2,5)
yy,xx=np.where(hair)
al=np.clip(dist[yy,xx]/3.0,0,1)
vals=pieceH[yy-hy0,xx-hx0]
canvas[yy,xx]=canvas[yy,xx]*(1-al[:,None])+vals*al[:,None]
print('hair texels',int(hair.sum()),flush=True)
# --- sharpen garment zones ---
gzones=MF|zmask_flat('torsoB')|(MSL|MSR)|zmask_flat('jeansAll')|zmask_flat('bootL')|zmask_flat('hat')
blur=cv2.GaussianBlur(canvas,(0,0),1.2)
canvas[gzones]=canvas[gzones]+0.35*(canvas[gzones]-blur[gzones])
# --- chain copy from uv4 (flat) ---
def gold_loose(img):
    return (img[...,0]>95)&(img[...,1]>68)&(img[...,2]<88)&((img[...,0]-img[...,2])>45)
reg=np.zeros((2048,2048),bool); reg[620:850,440:690]=True
chain=gold_loose(uv4)&MF&reg
chain=cv2.dilate(chain.astype(np.uint8),np.ones((3,3),np.uint8),iterations=2)>0
chain&=MF
dist=cv2.distanceTransform(chain.astype(np.uint8),cv2.DIST_L2,5)
yy,xx=np.where(chain)
al=np.clip(dist[yy,xx]/2.0,0,1)
canvas[yy,xx]=canvas[yy,xx]*(1-al[:,None])+uv4[yy,xx]*al[:,None]
print('chain texels',int(chain.sum()),flush=True)
# --- badge paste from gen3_badge ---
preg=np.zeros((2048,2048),bool); preg[670:820,720:1017]=True
vlum=lum_of(uv4)
bg=MF&preg&(vlum>135)&((uv4[...,0]-uv4[...,2])>35)
ys,xs=np.where(bg); bx0,bx1,by0,by1=int(xs.min()),int(xs.max()),int(ys.min()),int(ys.max())
bx0-=4;bx1+=4;by0-=4;by1+=4
print('badge target bbox x[%d,%d] y[%d,%d]'%(bx0,bx1,by0,by1),flush=True)
star=np.array(Image.open(f'{U}/gen3_badge.png').convert('RGB')).astype(np.float32)
sl=lum_of(star); sat=star.max(2)-star.min(2)
sm=(sl>95)&(sat>45)
sys_,sxs=np.where(sm); sx0,sx1,sy0,sy1=int(sxs.min()),int(sxs.max()),int(sys_.min()),int(sys_.max())
sub=star[sy0:sy1+1,sx0:sx1+1]; subm=sm[sy0:sy1+1,sx0:sx1+1]
th,tw=by1-by0+1,bx1-bx0+1
subr=cv2.resize(sub,(tw,th),interpolation=cv2.INTER_LANCZOS4)
submr=cv2.resize(subm.astype(np.float32),(tw,th),interpolation=cv2.INTER_AREA)>0.4
pm=np.zeros((2048,2048),bool); pm[by0:by1+1,bx0:bx1+1]=submr
pm&=MF
ring=(cv2.dilate(pm.astype(np.uint8),np.ones((3,3),np.uint8))>0)&~pm&MF
canvas[ring]=np.array([70,54,22],np.float32)
yy,xx=np.where(pm)
canvas[yy,xx]=subr[yy-by0,xx-bx0]
print('badge pasted',int(pm.sum()),flush=True)
np.save(f'{W}/canvas161_v3.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design161_v3.png')
upv=g.v[:,0]; boxf=(0.0,(upv.min()+upv.max())/2,(upv.max()-upv.min())*1.05)
for nm,yaw in [('v3_front',0.0),('v3_back',np.pi),('v3_left',-np.pi/2),('v3_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
BOXH=(0.0,0.74,0.50)
for nm,yaw in [('v3_headF',0.0),('v3_headL',-np.pi/2),('v3_headR',np.pi/2),('v3_headB',np.pi)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=700,H=700,box=BOXH,bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=700,H=700,box=(0.0,0.42,0.85),bg=(128,128,128))).save(f'{W}/v3_chest.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=700,H=700,box=(0.0,-0.55,0.95),bg=(128,128,128))).save(f'{W}/v3_legs.png')
M=Image.new('RGB',(2000,1028),(35,35,35)); dr=ImageDraw.Draw(M)
for i,nm in enumerate(['v3_front','v3_back','v3_left','v3_right']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,1000))
    dr.text((i%500+8,6),nm,fill=(255,255,0)); M.paste(im,(i*500,28))
M.save(f'{W}/check161v3_body.png')
print('done')
