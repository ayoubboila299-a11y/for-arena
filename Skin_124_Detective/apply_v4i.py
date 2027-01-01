import sys, json, copy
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
def samp(a,x,y):
    return se._samp(a,np.asarray(x,np.float32).reshape(1,-1),np.asarray(y,np.float32).reshape(1,-1)).reshape(-1,3)
W='/tmp/work_124/v2'
g=se.load_geometry(open('/tmp/slim/vmaff1.dff','rb').read())
uvm=se.UVMaps(g); nn=uvm.nn; U=uvm.U; SP=uvm.SP
base_canvas=np.load(f'{W}/canvas_v3c.npy').astype(np.float32)
canvas=base_canvas.copy()
meta=json.load(open(f'{W}/parts.json')); HB=tuple(meta['HB'])
topb=json.load(open(f'{W}/topbox.json')); TB3=tuple(topb['TB3']); PITCH=np.deg2rad(topb['pitch_deg'])
LUM=np.array([0.299,0.587,0.114],np.float32)
BG=np.array([128,128,128],np.float32)
def load1254(p):
    im=Image.open(p).convert('RGB')
    if im.size!=(1254,1254): im=im.resize((1254,1254),Image.LANCZOS)
    return np.array(im).astype(np.float32)
def silof(img,t=12): return np.abs(img-BG).max(2)>t
upc=g.v[g.tri][...,0].mean(1)
head_tri=np.where((upc>0.55)&~np.isin(g.isl,[20,21]))[0]
head_ids=sorted(set(g.isl[head_tri].tolist()))
Ph,Nh,Mh=uvm.raster_first(head_ids)
lum_base=base_canvas@LUM
browbox=(Ph[...,0]>0.731)&(Ph[...,0]<0.773)&(Ph[...,1]>0.04)&(np.abs(Ph[...,2])<0.089)&Mh
brow_protect=browbox&(lum_base<120)
eye_protect=(Ph[...,0]>0.700)&(Ph[...,0]<0.748)&(Ph[...,1]>0.03)&(np.abs(Ph[...,2])<0.078)&Mh
protect=(brow_protect|eye_protect)

def acc_generic(tri_idx, yaw, box, gen, mask, flo, fhi, zone_fn, rot=None):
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
        isl=int(g.isl[k])
        zone=zone_fn(Pp,isl)
        if rot is not None:
            c_,s_=np.cos(rot),np.sin(rot)
            Pp2=Pp.copy(); Np2=Np.copy()
            Pp2[:,0]=Pp[:,0]*c_+Pp[:,1]*s_; Pp2[:,1]=-Pp[:,0]*s_+Pp[:,1]*c_
            Np2[:,0]=Np[:,0]*c_+Np[:,1]*s_; Np2[:,1]=-Np[:,0]*s_+Np[:,1]*c_
            Pp,Np=Pp2,Np2
        fac=Np[:,1]*cy-Np[:,2]*sy; w=se.sm(fac,flo,fhi)*zone
        if not (w>1e-4).any(): continue
        x,y,_=se._px(yaw,Pp,box,1254)
        c=se._samp(gen,x.reshape(1,-1),y.reshape(1,-1)).reshape(-1,3).astype(np.float32)
        msk=se._samp(mask.astype(np.float32),x.reshape(1,-1),y.reshape(1,-1)).reshape(-1)
        xs=X[m].astype(np.float32); ys=Y[m].astype(np.float32)
        pr=se._samp(protect.astype(np.float32),xs.reshape(1,-1),ys.reshape(1,-1)).reshape(-1)
        w=w*msk*(1-pr); ok=w>1e-4
        if not ok.any(): continue
        h,ww=(y1-y0+1,x1-x0+1); vm=np.zeros((h,ww),bool); vm[m]=ok
        ra=acc[y0:y1+1,x0:x1+1]; rc=wsum[y0:y1+1,x0:x1+1]
        tmp=np.zeros_like(ra); tmp[vm]=(c*w[:,None])[ok]; ra+=tmp; acc[y0:y1+1,x0:x1+1]=ra
        tmpw=np.zeros(rc.shape,np.float32); tmpw[vm]=w[ok]; rc+=tmpw; wsum[y0:y1+1,x0:x1+1]=rc
    return acc,wsum

def z_hf(P,isl):
    if isl in (23,27): return np.ones(len(P),np.float32)
    return (P[:,0]>0.66).astype(np.float32)
def z_hb(P,isl):
    if isl in (23,27): return np.ones(len(P),np.float32)
    return ((P[:,0]>0.60)&(P[:,1]<0.02)).astype(np.float32)
def temple(P):
    return (P[:,0]>0.72)&(P[:,1]>0.0)&(P[:,1]<0.10)&(np.abs(P[:,2])>0.05)
def z_hl(P,isl):
    if isl==27: return np.ones(len(P),np.float32)
    if isl==23: return np.zeros(len(P),np.float32)
    return (((P[:,0]>0.64)&(P[:,1]<0.0))|temple(P)).astype(np.float32)
def z_hr(P,isl):
    if isl==23: return np.ones(len(P),np.float32)
    if isl==27: return np.zeros(len(P),np.float32)
    return (((P[:,0]>0.64)&(P[:,1]<0.0))|temple(P)).astype(np.float32)
def z_ht(P,isl):
    if isl in (23,27): return np.zeros(len(P),np.float32)
    return ((P[:,0]>0.72)&(P[:,1]<0.04)).astype(np.float32)

def darkcomps(img, lumthr, top_frac):
    lum=img@LUM; sil=silof(img,10)
    dark=(sil&(lum<lumthr)).astype(np.uint8)
    n_,lab_,st_,_=cv2.connectedComponentsWithStats(dark,8)
    keep=np.zeros_like(dark)
    for i in range(1,n_):
        x,y,w,h,a=st_[i]
        if a>700 and y<top_frac*1254: keep[lab_==i]=1
    return keep>0
def writemask(base, gen, top_frac, eboxes):
    region=darkcomps(gen,82,top_frac)|darkcomps(base,78,top_frac)
    region=cv2.dilate(region.astype(np.uint8),np.ones((41,41),np.uint8))>0
    region&=silof(gen,10)
    region&=cv2.dilate(silof(base,10).astype(np.uint8),np.ones((9,9),np.uint8))>0
    m=region.copy()
    if eboxes:
        em=np.zeros((1254,1254),bool)
        d2=(np.abs(base-gen).max(2)>12)
        for (x0,x1,y0,y1) in eboxes:
            z=np.zeros((1254,1254),bool); z[y0:y1,x0:x1]=True; em|=(d2&z)
        em=cv2.dilate(em.astype(np.uint8),np.ones((15,15),np.uint8))>0
        m|=em&silof(gen,10)
    return m

VIEWS=[
 ('hf3',0.0,HB,None,(0.05,0.35),z_hf,0.34,[(270,400,460,720),(855,985,460,720)]),
 ('hb3',np.pi,HB,None,(0.25,0.50),z_hb,0.34,[(280,400,470,710),(855,975,470,710)]),
 ('hl3',-np.pi/2,HB,None,(0.35,0.60),z_hl,0.32,[(560,780,500,750)]),
 ('hr3',np.pi/2,HB,None,(0.35,0.60),z_hr,0.32,[(560,780,500,750)]),
 ('ht3',0.0,TB3,PITCH,(0.30,0.55),z_ht,0.45,[]),
]
for nm,yaw,box,rot,(flo,fhi),zfn,tfrac,eboxes in VIEWS:
    base=load1254(f'{W}/{nm}.png'); gen=load1254(f'{W}/gen_{nm}.png')
    hm=writemask(base,gen,tfrac,eboxes)
    a,w=acc_generic(head_tri,yaw,box,gen,hm,flo,fhi,zfn,rot=rot)
    ok=(w>1e-3)&Mh
    col=np.zeros_like(a); col[ok]=a[ok]/w[ok][:,None]
    dist=cv2.distanceTransform(ok.astype(np.uint8),cv2.DIST_L2,5)
    al=np.clip(dist/10.0,0,1)*np.clip(w*2.5,0,1)
    canvas[ok]=canvas[ok]*(1-al[ok][:,None])+col[ok]*al[ok][:,None]
    print(nm,'applied',int(ok.sum()))


# --- strip overwrites: pure gen texture at centerline (no blending) ---
def z_strip_b(P,isl):
    return ((P[:,0]>0.62)&(P[:,0]<=0.76)&(np.abs(P[:,2])<0.03)&(P[:,1]<0.02)).astype(np.float32)
def z_strip_c(P,isl):
    if isl in (23,27): return np.zeros(len(P),np.float32)
    return ((P[:,0]>0.76)&(np.abs(P[:,2])<0.03)&(P[:,1]<0.04)).astype(np.float32)
for nm2,yaw2,box2,rot2,(flo2,fhi2),zfn2 in [('hb3',np.pi,HB,None,(0.25,0.50),z_strip_b),('ht3',0.0,TB3,PITCH,(0.30,0.55),z_strip_c)]:
    gen2=load1254(f'{W}/gen_{nm2}.png')
    a2,w2=acc_generic(head_tri,yaw2,box2,gen2,silof(gen2,10),flo2,fhi2,zfn2,rot=rot2)
    ok2=(w2>0.30)&Mh
    canvas[ok2]=a2[ok2]/w2[ok2][:,None]
    print(nm2,'strip overwrite',int(ok2.sum()))

# --- rect paint: corner triangles direct overwrite ---
gen_hf=load1254(f'{W}/gen_hf3.png')
genc=cv2.dilate(darkcomps(gen_hf,82,0.34).astype(np.uint8),np.ones((9,9),np.uint8))>0
gen_hf_blur=cv2.blur(gen_hf,(15,15))
cent=g.v[g.tri].mean(1)
corner_tri=[k for k in head_tri if cent[k,0]>0.755 and 0.048<abs(cent[k,2])<0.09 and 0.015<cent[k,1]<0.10]
print('corner tris',len(corner_tri))
lum_cur=canvas@LUM
painted=0
for k in corner_tri:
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
    Pp=(L@g.v[g.tri[k]]).astype(np.float32)
    x,y,_=se._px(0.0,Pp,HB,1254)
    ins=se._samp(genc.astype(np.float32),x.reshape(1,-1),y.reshape(1,-1)).reshape(-1)>0.5
    xs=X[m]; ys=Y[m]
    sel=ins&(lum_cur[ys,xs]>100)
    if sel.any():
        cols=samp(gen_hf_blur,x[sel],y[sel])
        canvas[ys[sel],xs[sel]]=cols
        painted+=int(sel.sum())
print('rect painted texels',painted)

# --- tone-only symmetric seam correction ---
T=np.clip(canvas,0,255).astype(np.uint8)
g2=copy.copy(g); th=PITCH
def rotf(P):
    Q=P.copy().astype(np.float32)
    Q[...,0]=P[...,0]*np.cos(th)+P[...,1]*np.sin(th); Q[...,1]=-P[...,0]*np.sin(th)+P[...,1]*np.cos(th)
    return Q
g2.v=rotf(g.v); g2.n=rotf(g.n)
def lowimg(geom,yaw,box):
    im=np.array(se.render(geom,T,yaw=yaw,W=1254,H=1254,box=box,bg=(128,128,128))).astype(np.float32)
    return cv2.blur(im,(25,25))
lowT=lowimg(g2,0.0,TB3); lowB=lowimg(g,np.pi,HB); lowF=lowimg(g,0.0,HB)
def tone_pass(mask, yaw, box, low, rot, lat_half, feather):
    P=Ph[mask].astype(np.float32)
    if rot is not None:
        Q=rotf(P); x,y,_=se._px(0.0,Q,box,1254)
    else:
        x,y,_=se._px(yaw,P,box,1254)
    xm=np.clip(1254.0-x,0,1253)
    c1=samp(low,x,y); c2=samp(low,xm,y)
    delta=np.clip(0.5*(c1+c2)-c1,-40,40)
    al=np.clip((lat_half-np.abs(P[:,2]))/feather,0,1)
    canvas[mask]=canvas[mask]+delta*al[:,None]
    print('tone texels',int(mask.sum()),'mean|delta|',round(float(np.abs(delta).mean()),2))
sb_=Mh&(np.abs(Ph[...,2])<0.030)&(Ph[...,0]>0.62)&(Ph[...,0]<=0.76)&(Ph[...,1]<0.02)&~protect
sc_=Mh&(np.abs(Ph[...,2])<0.030)&(Ph[...,0]>0.76)&(Ph[...,1]<0.02)&~protect
sf_=Mh&(np.abs(Ph[...,2])<0.018)&(Ph[...,0]>0.775)&(Ph[...,1]>0.0)&~protect
tone_pass(sb_,np.pi,HB,lowB,False,0.030,0.014)
tone_pass(sc_,0.0,TB3,lowT,True,0.030,0.014)
canvas=np.clip(canvas,0,255)

np.save(f'{W}/canvas_v4i.npy',canvas)
Image.fromarray(np.clip(canvas,0,255).astype(np.uint8)).save(f'{W}/design_v4i.png')
T=np.clip(canvas,0,255).astype(np.uint8)
for nm,yaw in [('hf3',0.0),('hb3',np.pi),('hl3',-np.pi/2),('hr3',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=900,H=900,box=HB,bg=(128,128,128))).save(f'{W}/v29_{nm}.png')
Image.fromarray(se.render(g2,T,yaw=0.0,W=900,H=900,box=TB3,bg=(128,128,128))).save(f'{W}/v29_ht.png')
boxf=(0.0,(g.v[:,0].min()+g.v[:,0].max())/2,(g.v[:,0].max()-g.v[:,0].min())*1.05)
Image.fromarray(se.render(g,T,yaw=0.0,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/v29_front.png')
print('done')
