import sys, json
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
se.VIEW=1254
def _samp_chunk(a,x,y):
    x=np.asarray(x); y=np.asarray(y)
    if x.size<=30000: return se._samp_orig(a,x,y)
    xf=x.ravel().astype(np.float32); yf=y.ravel().astype(np.float32); res=[]
    for i in range(0,xf.size,20000):
        res.append(se._samp_orig(a,xf[i:i+20000].reshape(1,-1),yf[i:i+20000].reshape(1,-1)))
    return np.concatenate(res,axis=1).reshape((x.shape[0],x.shape[1])+a.shape[2:])
se._samp_orig=se._samp; se._samp=_samp_chunk
W='/tmp/work_124/v2'
g=se.load_geometry(open('/tmp/slim/vmaff1.dff','rb').read())
uvm=se.UVMaps(g); nn=uvm.nn; U=uvm.U; SP=uvm.SP
canvas=np.load(f'{W}/canvas_final9.npy').astype(np.float32)
meta=json.load(open(f'{W}/parts.json')); TB=tuple(meta['TB']); HB=tuple(meta['HB'])
BG=np.array([128,128,128],np.float32)
def load1254(p):
    im=Image.open(p).convert('RGB')
    if im.size!=(1254,1254): im=im.resize((1254,1254),Image.LANCZOS)
    return np.array(im).astype(np.float32)
def silof(img,t=12): return np.abs(img-BG).max(2)>t

def acc_view(tri_idx,yaw,box,gen,mask,fac_lo,fac_hi):
    acc=np.zeros((2048,2048,3),np.float32); wsum=np.zeros((2048,2048),np.float32)
    cy,sy=np.cos(yaw),np.sin(yaw)
    for k in tri_idx:
        p=U[g.tri[k]].copy(); p-=np.floor((p.mean(0)+.5)/SP)*SP
        x0,y0=np.maximum(np.floor(p.min(0)).astype(int),0)
        x1,y1=np.minimum(np.ceil(p.max(0)).astype(int),[2047,2047])
        if x1<x0 or y1<y0: continue
        dd=(p[1,1]-p[2,1])*(p[0,0]-p[2,0])+(p[2,0]-p[1,0])*(p[0,1]-p[2,1])
        if abs(dd)<1e-9: continue
        X,Y=np.meshgrid(np.arange(x0,x1+1),np.arange(y0,y1+1))
        l0=((p[1,1]-p[2,1])*(X-p[2,0])+(p[2,0]-p[1,0])*(Y-p[2,1]))/dd
        l1=((p[2,1]-p[0,1])*(X-p[2,0])+(p[0,0]-p[2,0])*(Y-p[2,1]))/dd
        l2=1-l0-l1; m=(l0>=-1e-6)&(l1>=-1e-6)&(l2>=-1e-6)
        if not m.any(): continue
        L=np.stack([l0[m],l1[m],l2[m]],1)
        Pp=(L@g.v[g.tri[k]]).astype(np.float32); Np=(L@nn[g.tri[k]]).astype(np.float32)
        fac=Np[:,1]*cy-Np[:,2]*sy; w=se.sm(fac,fac_lo,fac_hi)
        if not (w>1e-4).any(): continue
        x,y,_=se._px(yaw,Pp,box,1254)
        c=se._samp(gen,x.reshape(1,-1),y.reshape(1,-1)).reshape(-1,3).astype(np.float32)
        msk=se._samp(mask.astype(np.float32),x.reshape(1,-1),y.reshape(1,-1)).reshape(-1)
        w=w*msk; ok=w>1e-4
        if not ok.any(): continue
        h,ww=(y1-y0+1,x1-x0+1); vm=np.zeros((h,ww),bool); vm[m]=ok
        ra=acc[y0:y1+1,x0:x1+1]; rc=wsum[y0:y1+1,x0:x1+1]
        tmp=np.zeros_like(ra); tmp[vm]=(c*w[:,None])[ok]; ra+=tmp; acc[y0:y1+1,x0:x1+1]=ra
        tmpw=np.zeros(rc.shape,np.float32); tmpw[vm]=w[ok]; rc+=tmpw; wsum[y0:y1+1,x0:x1+1]=rc
    return acc,wsum

def islm(ids):
    m=np.zeros((2048,2048),bool)
    for i in ids:
        _,_,M=uvm.raster_first([i]); m|=M
    return m

def apply_acc(ids, tri_sel, yaw, box, gen, mask, flo, fhi, feather, label):
    gm=mask & silof(gen)
    a,w=acc_view(tri_sel,yaw,box,gen,gm,flo,fhi)
    ok=w>1e-3
    col=np.zeros_like(a); col[ok]=a[ok]/w[ok][:,None]
    dist=cv2.distanceTransform(ok.astype(np.uint8),cv2.DIST_L2,5)
    al=np.clip(dist/feather,0,1)*np.clip(w*3.0,0,1)
    mm=islm(ids)
    sel=ok&mm
    canvas[sel]=canvas[sel]*(1-al[sel][:,None])+col[sel]*al[sel][:,None]
    print(label,'texels',int(sel.sum()))

# ---- face warp: squeeze eye zone of gen_hf2 toward center ----
gen_hf=load1254(f'{W}/gen_hf2.png')
cx=643.0
yy,xx=np.mgrid[0:1254,0:1254].astype(np.float32)
fx=np.clip(1-np.abs(xx-cx)/340.0,0,1); fx=fx*fx*(3-2*fx)
fy=np.clip(1-np.abs(yy-545)/210.0,0,1); fy=fy*fy*(3-2*fy)
fall=fx*fy
src_x=(cx+(xx-cx)*(1+0.16*fall)).astype(np.float32)
warped=cv2.remap(gen_hf,src_x,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
Image.fromarray(np.clip(warped,0,255).astype(np.uint8)).save(f'{W}/gen_hf2w.png')
base_hf=load1254(f'{W}/hf2.png')
diff=np.abs(base_hf-warped).max(2)
band=(diff>16).astype(np.uint8)
band=cv2.morphologyEx(band,cv2.MORPH_CLOSE,np.ones((21,21),np.uint8))
zone=np.zeros((1254,1254),bool); zone[int(1254*0.30):int(1254*0.60),int(1254*0.26):int(1254*0.74)]=True
band=(band>0)&zone
band=cv2.dilate(band.astype(np.uint8),np.ones((35,35),np.uint8))>0
upc=g.v[g.tri][...,0].mean(1)
head_tri=np.where((upc>0.55)&~np.isin(g.isl,[20,21]))[0]
head_ids=sorted(set(g.isl[head_tri].tolist()))
apply_acc(head_ids,head_tri,0.0,HB,warped,band&silof(base_hf,10),0.02,0.22,14.0,'FACE')

# ---- badge removal ----
gen_tf=load1254(f'{W}/gen_tf2.png'); base_tf=load1254(f'{W}/tf2.png')
diff=np.abs(base_tf-gen_tf).max(2)
bm=(diff>10).astype(np.uint8)
bm=cv2.morphologyEx(bm,cv2.MORPH_CLOSE,np.ones((15,15),np.uint8))
zone=np.zeros((1254,1254),bool); zone[int(1254*0.15):int(1254*0.76),int(1254*0.28):int(1254*0.72)]=True
bm=(bm>0)&zone
bm=cv2.dilate(bm.astype(np.uint8),np.ones((41,41),np.uint8))>0
tor_tri=np.where(np.isin(g.isl,[1,12,25,28]))[0]
apply_acc([1,12,25,28],tor_tri,0.0,TB,gen_tf,bm&silof(base_tf,10),0.05,0.30,10.0,'BADGE')

np.save(f'{W}/canvas_v3c.npy',canvas)
Image.fromarray(np.clip(canvas,0,255).astype(np.uint8)).save(f'{W}/design_v3c.png')
T=np.clip(canvas,0,255).astype(np.uint8)
boxf=(0.0,(g.v[:,0].min()+g.v[:,0].max())/2,(g.v[:,0].max()-g.v[:,0].min())*1.05)
for nm,yaw in [('v20_front',0.0),('v20_back',np.pi),('v20_side',-np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=900,H=900,box=HB,bg=(128,128,128))).save(f'{W}/v20_hf.png')
Image.fromarray(se.render(g,T,yaw=-np.pi/2,W=900,H=900,box=HB,bg=(128,128,128))).save(f'{W}/v20_hl.png')
print('done')
