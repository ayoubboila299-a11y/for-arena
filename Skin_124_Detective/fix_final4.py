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
canvas=np.load(f'{W}/canvas_final.npy').astype(np.float32)
orig=np.array(Image.open('/home/user/for-arena/Skin_124_Detective/124_vmaff1_2048.png').convert('RGB')).astype(np.float32)
meta=json.load(open(f'{W}/parts.json')); TB=tuple(meta['TB']); HB=tuple(meta['HB'])
LUM=np.array([0.299,0.587,0.114],np.float32)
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

def masked_fill(bad, known, label):
    work=canvas.copy(); kn=known.copy()
    for _ in range(400):
        kf=kn.astype(np.float32)
        num=cv2.blur(work*kf[...,None],(5,5)); den=cv2.blur(kf,(5,5))
        frontier=bad&~kn&(den>0.03)
        if not frontier.any(): break
        avg=np.zeros_like(work); avg[den>0.03]=num[den>0.03]/den[den>0.03][:,None]
        work[frontier]=avg[frontier]; kn|=frontier
        if kn[bad].all(): break
    canvas[bad]=work[bad]
    print(label,'bad',int(bad.sum()),'filled',int(kn[bad].sum()))

Pt,_,Mt=uvm.raster_first([1,12,25,28])
up,dep,lat=Pt[...,0],Pt[...,1],Pt[...,2]
lum=canvas@LUM; olum=orig@LUM; otint=orig[...,0]-orig[...,2]; tint=canvas[...,0]-canvas[...,2]
skin_mask=Mt&(olum>100)&(otint>14)
badge_zone=Mt&(up>0.26)&(up<0.44)&(dep>0.11)&(np.abs(lat)<0.055)&(olum>40)

# hem
bad=Mt&(up<0.19)&(lum>55)
masked_fill(bad, Mt&~bad&(lum<60), 'hem')

# chest: overwrite with tf-only accumulation (clean front shirt), skin/badge protected
gen_tf=load1254(f'{W}/gen_tf.png'); base_tf=load1254(f'{W}/tf.png')
gm=silof(base_tf,10)&silof(gen_tf)
tri_sel=np.where(np.isin(g.isl,[1,12,25,28]))[0]
a,w=acc_view(tri_sel,0.0,TB,gen_tf,gm,0.05,0.30)
ok=w>1e-3
col=np.zeros_like(a); col[ok]=a[ok]/w[ok][:,None]
region=Mt&(up>0.40)&(up<0.60)&(dep>0.05)&(np.abs(lat)<0.175)&~skin_mask&~badge_zone
sel=region&ok&(w>0.25)
dist=cv2.distanceTransform(sel.astype(np.uint8),cv2.DIST_L2,5)
al=np.clip(dist/8.0,0,1)*np.clip(w*2.0,0,1)
canvas[sel]=canvas[sel]*(1-al[sel][:,None])+col[sel]*al[sel][:,None]
print('chest tf overwrite texels',int(sel.sum()))

lum=canvas@LUM; tint=canvas[...,0]-canvas[...,2]
# strap remnants anywhere on torso (orig-brown gate, skin protected, lum<88)
strap_gate=Mt&(otint>18)&(olum>25)&(olum<125)
bad=strap_gate&(tint>9)&(lum>28)&(lum<88)&~badge_zone&~skin_mask
masked_fill(bad, Mt&~bad&(lum<62), 'strap-all')
lum=canvas@LUM; tint=canvas[...,0]-canvas[...,2]
# side front rim remnants
bad=Mt&(np.abs(lat)>0.14)&(dep>-0.02)&(dep<0.15)&(up>0.10)&(up<0.44)&(tint>3)&(lum>30)&(lum<88)&~skin_mask
masked_fill(bad, Mt&~bad&(lum<62), 'rim')

# glabella strip
Ph,_,Mh=uvm.raster_first([i for i in sorted(set(g.isl.tolist())) if i not in (1,20,21)])
lum=canvas@LUM
strip=Mh&(Ph[...,0]>0.735)&(Ph[...,0]<0.80)&(np.abs(Ph[...,2])<0.025)&(Ph[...,1]>0.06)
bad2=strip&(lum<125)
masked_fill(bad2, Mh&~bad2, 'glabella')
# specks neck/ear
for rnd in range(3):
    lum=canvas@LUM
    dark=(Mh&(lum<82)).astype(np.uint8)
    n2,lab2,stats2,_=cv2.connectedComponentsWithStats(dark,8)
    blur=cv2.blur(canvas,(11,11))
    fixm=np.zeros((2048,2048),bool)
    for i in range(1,n2):
        x,y,w2,h2,ar=stats2[i]
        if ar>400 or w2>55 or h2>55: continue
        comp=(lab2==i)
        if lum[comp].mean()>72: continue
        ring=(cv2.dilate(comp.astype(np.uint8),np.ones((9,9),np.uint8))>0)&~comp
        if ring.sum()==0 or lum[ring].mean()<88: continue
        pu,pd,pl=[float(Ph[comp][:,j].mean()) for j in range(3)]
        neckfront=(0.60<pu<0.71 and pd>0.0 and abs(pl)>0.045)
        earback=(pd<0.0 and abs(pl)>0.055 and 0.65<pu<0.80)
        if neckfront or earback: fixm|=comp
    print('speck round',rnd,int(fixm.sum()))
    if not fixm.any(): break
    canvas[fixm]=blur[fixm]

np.save(f'{W}/canvas_final2.npy',canvas)
Image.fromarray(np.clip(canvas,0,255).astype(np.uint8)).save(f'{W}/design_final.png')
T=np.clip(canvas,0,255).astype(np.uint8)
boxf=(0.0,(g.v[:,0].min()+g.v[:,0].max())/2,(g.v[:,0].max()-g.v[:,0].min())*1.05)
for nm,yaw in [('v10_front',0.0),('v10_back',np.pi),('v10_side',-np.pi/2),('v10_side2',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=900,H=900,box=HB,bg=(128,128,128))).save(f'{W}/v10_hf.png')
print('done')
