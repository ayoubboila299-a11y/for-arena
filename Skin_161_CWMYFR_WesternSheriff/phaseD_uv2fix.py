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
up,dep,lat=P10[...,0],P10[...,1],P10[...,2]
origLum=lum_of(cv2.blur(orig,(21,21)))
# ---- B) restore upper face skin from orig ----
zone=M10&(up>0.682)&(dep>-0.045)
canvas[zone]=orig[zone]
print('face skin restored',int(zone.sum()),flush=True)
# ---- C) bandana tile from gen_headF ----
gh=np.array(Image.open(f'{U}/gen_headF.png').convert('RGB')).astype(np.float32)
red=(gh[...,0]>105)&((gh[...,0]-gh[...,1])>55)&(gh[...,1]<95)
ys,xs=np.where(red)
ty0,ty1,tx0,tx1=int(ys.min()),int(ys.max()),int(xs.min()),int(xs.max())
print('gen bandana bbox x',tx0,tx1,'y',ty0,ty1,flush=True)
tile=gh[ty0:ty1+1,tx0:tx1+1]
# center 300x300 densest-ish crop
th,tw=tile.shape[:2]; T=300
cy,cx=th//2,tw//2
tile=tile[max(0,cy-T//2):max(0,cy-T//2)+T, max(0,cx-T//2):max(0,cx-T//2)+T]
if tile.shape[0]!=T or tile.shape[1]!=T: tile=cv2.resize(tile,(T,T),interpolation=cv2.INTER_LANCZOS4)
def mirror_sample(yy,xx):
    u=np.mod(xx,2*T); v=np.mod(yy,2*T)
    u=np.where(u>=T,2*T-1-u,u); v=np.where(v>=T,2*T-1-v,v)
    return tile[v,u]
def paint_tile(mask,bright=1.0):
    yy,xx=np.where(mask)
    samp=mirror_sample(yy+913,xx+517).astype(np.float32)
    sh=np.clip(0.55+0.5*(origLum[yy,xx]-40)/140.0,0.6,1.12)*bright
    canvas[yy,xx]=samp*sh[:,None]
    print('tile painted',int(mask.sum()),'bright',bright,flush=True)
band=M10&(up>=0.545)&(up<=0.682)&(dep>-0.06)
paint_tile(band,1.0)
tails=M10&(up>=0.555)&(up<=0.66)&(dep<=-0.06)
paint_tile(tails,0.8)
_,_,M21=uvm.raster_first([21]); paint_tile(M21,0.75)
_,_,M2=uvm.raster_first([2]); paint_tile(M2&(up<=0.682),0.9)
# ---- D) gold transplant: clusters in v10 (targets) ----
def gold_mask(img):
    return (img[...,0]>95)&(img[...,1]>68)&(img[...,2]<88)&((img[...,0]-img[...,2])>45)
def clusters(mask,minarea=25):
    n,lab,stats,cents=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    out=[]
    for i in range(1,n):
        if stats[i,cv2.CC_STAT_AREA]>=minarea:
            out.append({'id':i,'area':int(stats[i,cv2.CC_STAT_AREA]),
                        'bbox':[int(stats[i,0]),int(stats[i,1]),int(stats[i,0]+stats[i,2]),int(stats[i,1]+stats[i,3])],
                        'cent':[float(cents[i][0]),float(cents[i][1])]})
    return lab,out
tmask=gold_mask(v10)&MF
tlab,tcl=clusters(tmask,25)
print('v10 gold clusters:',tcl,flush=True)
gmask=gold_mask(gh)  # NOTE gh is headF gen; need torsoF gen below
gt=np.array(Image.open(f'{U}/gen_torsoF.png').convert('RGB')).astype(np.float32)
gmask=gold_mask(gt)
glab,gcl=clusters(gmask,120)
print('gen gold clusters:',gcl,flush=True)
# classify: chain = largest area; badge = most compact (area/(bbox area) high, bbox roughly square)
def bbox_area(c): b=c['bbox']; return (b[2]-b[0])*(b[3]-b[1])
gcl_sorted=sorted(gcl,key=lambda c:-c['area'])
chain_g=gcl_sorted[0]
badge_cands=[c for c in gcl if c is not chain_g]
badge_g=max(badge_cands,key=lambda c:c['area']/max(bbox_area(c),1)) if badge_cands else None
tcl_sorted=sorted(tcl,key=lambda c:-c['area'])
chain_t=tcl_sorted[0]
badge_cands_t=[c for c in tcl if c is not chain_t]
badge_t=max(badge_cands_t,key=lambda c:c['area']/max(bbox_area(c),1)) if badge_cands_t else None
print('gen chain',chain_g,'badge',badge_g,flush=True)
print('tgt chain',chain_t,'badge',badge_t,flush=True)
def paste_cluster(genimg,glab,cg,tgt_cent,uniform=True):
    ys,xs=np.where(glab==cg['id'])
    gb=cg['bbox']; tb_w=max(tgt_cent[2]-tgt_cent[0],1)
    # target bbox from passed bbox
    tw=max(tgt_cent[2]-tgt_cent[0],1); th=max(tgt_cent[3]-tgt_cent[1],1)
    gw=max(gb[2]-gb[0],1); ghh=max(gb[3]-gb[1],1)
    if uniform:
        s=th/ghh; sx=sy=s
    else:
        sx=tw/gw; sy=th/ghh
    tcx,tcy=(tgt_cent[0]+tgt_cent[2])/2,(tgt_cent[1]+tgt_cent[3])/2
    gcx,gcy=(gb[0]+gb[2])/2,(gb[1]+gb[3])/2
    nx=np.round(tcx+(xs-gcx)*sx).astype(int); ny=np.round(tcy+(ys-gcy)*sy).astype(int)
    ok=(nx>=0)&(nx<2048)&(ny>=0)&(ny<2048)
    nx,ny,xs2,ys2=nx[ok],ny[ok],xs[ok],ys[ok]
    use=MF[ny,nx]
    vals=genimg[ys2[use],xs2[use]]
    canvas[ny[use],nx[use]]=vals
    print('pasted',int(use.sum()),'of',len(ys),flush=True)
if badge_g and badge_t: paste_cluster(gt,glab,badge_g,badge_t['bbox'],uniform=True)
if chain_t: paste_cluster(gt,glab,chain_g,chain_t['bbox'],uniform=False)
np.save(f'{W}/canvas161_uv2.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design161_uv2.png')
upv=g.v[:,0]
boxf=(0.0,(upv.min()+upv.max())/2,(upv.max()-upv.min())*1.05)
for nm,yaw in [('uv2_front',0.0),('uv2_back',np.pi),('uv2_left',-np.pi/2),('uv2_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
BOXH=(0.0,0.74,0.50)
for nm,yaw in [('uv2_headF',0.0),('uv2_headL',-np.pi/2),('uv2_headR',np.pi/2),('uv2_headB',np.pi)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=700,H=700,box=BOXH,bg=(128,128,128))).save(f'{W}/{nm}.png')
M=Image.new('RGB',(2000,1028),(35,35,35)); dr=ImageDraw.Draw(M)
for i,nm in enumerate(['uv2_front','uv2_back','uv2_left','uv2_right']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,1000))
    dr.text((i*500+8,6),nm,fill=(255,255,0)); M.paste(im,(i*500,28))
M.save(f'{W}/check161uv2_body.png')
print('done')
