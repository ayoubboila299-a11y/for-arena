import sys, json
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
se.VIEW = 1254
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
canvas=np.array(Image.open('/home/user/for-arena/Skin_124_Detective/124_vmaff1_2048.png').convert('RGB')).astype(np.float32)
meta=json.load(open(f'{W}/parts.json'))
TB=tuple(meta['TB']); HB=tuple(meta['HB'])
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
        p=U[g.tri[k]].copy()
        p-=np.floor((p.mean(0)+.5)/SP)*SP
        x0,y0=np.maximum(np.floor(p.min(0)).astype(int),0)
        x1,y1=np.minimum(np.ceil(p.max(0)).astype(int),[2047,2047])
        if x1<x0 or y1<y0: continue
        dd=(p[1,1]-p[2,1])*(p[0,0]-p[2,0])+(p[2,0]-p[1,0])*(p[0,1]-p[2,1])
        if abs(dd)<1e-9: continue
        X,Y=np.meshgrid(np.arange(x0,x1+1),np.arange(y0,y1+1))
        l0=((p[1,1]-p[2,1])*(X-p[2,0])+(p[2,0]-p[1,0])*(Y-p[2,1]))/dd
        l1=((p[2,1]-p[0,1])*(X-p[2,0])+(p[0,0]-p[2,0])*(Y-p[2,1]))/dd
        l2=1-l0-l1
        m=(l0>=-1e-6)&(l1>=-1e-6)&(l2>=-1e-6)
        if not m.any(): continue
        L=np.stack([l0[m],l1[m],l2[m]],1)
        Pp=(L@g.v[g.tri[k]]).astype(np.float32); Np=(L@nn[g.tri[k]]).astype(np.float32)
        fac=Np[:,1]*cy-Np[:,2]*sy
        w=se.sm(fac,fac_lo,fac_hi)
        if not (w>1e-4).any(): continue
        x,y,_=se._px(yaw,Pp,box,1254)
        c=se._samp(gen,x.reshape(1,-1),y.reshape(1,-1)).reshape(-1,3).astype(np.float32)
        msk=se._samp(mask.astype(np.float32),x.reshape(1,-1),y.reshape(1,-1)).reshape(-1)
        w=w*msk
        ok=w>1e-4
        if not ok.any(): continue
        h,ww=(y1-y0+1,x1-x0+1)
        vm=np.zeros((h,ww),bool); vm[m]=ok
        ra=acc[y0:y1+1,x0:x1+1]; rc=wsum[y0:y1+1,x0:x1+1]
        tmp=np.zeros_like(ra); tmp[vm]=(c*w[:,None])[ok]
        ra+=tmp; acc[y0:y1+1,x0:x1+1]=ra
        tmpw=np.zeros(rc.shape,np.float32); tmpw[vm]=w[ok]
        rc+=tmpw; wsum[y0:y1+1,x0:x1+1]=rc
    return acc,wsum

def islm(ids):
    m=np.zeros((2048,2048),bool)
    for i in ids:
        _,_,M=uvm.raster_first([i]); m|=M
    return m

def combine(ids, viewdefs, feather=10.0, fac_lo=0.05, fac_hi=0.30, fill=False, label='', tri_sel=None):
    if tri_sel is None: tri_sel=np.where(np.isin(g.isl,ids))[0]
    mask=islm(ids)
    at=np.zeros((2048,2048,3),np.float32); wt=np.zeros((2048,2048),np.float32)
    for nm,yaw,box,genpath,vmask in viewdefs:
        gen=load1254(genpath)
        gm=vmask & silof(gen)
        a,w=acc_view(tri_sel,yaw,box,gen,gm,fac_lo,fac_hi)
        at+=a; wt+=w
        print(label,nm,'w>0.1:',int((w>0.1).sum()))
    ok=(wt>1e-3)&mask
    col=np.zeros_like(at); col[ok]=at[ok]/wt[ok][:,None]
    dist=cv2.distanceTransform(ok.astype(np.uint8),cv2.DIST_L2,5)
    al=np.clip(dist/feather,0,1)*np.clip(wt*3.0,0,1)
    canvas[ok]=canvas[ok]*(1-al[ok][:,None])+col[ok]*al[ok][:,None]
    hole=mask&~ok
    print(label,'covered',int(ok.sum()),'of',int(mask.sum()),'holes',int(hole.sum()))
    if fill and hole.any():
        work=canvas.copy(); known=~hole.copy()
        for _ in range(500):
            blur=cv2.blur(work,(5,5))
            near=(cv2.dilate(known.astype(np.uint8),np.ones((3,3),np.uint8))>0)&hole
            if not near.any(): break
            work[near]=blur[near]; known|=near
            if known[hole].all(): break
        canvas[hole]=work[hole]
    return ok

# TORSO
vdefs=[]
for nm,yaw in [('tf',0.0),('tb',np.pi),('tl',-np.pi/2),('tr',np.pi/2)]:
    vdefs.append((nm,yaw,TB,f'{W}/gen_{nm}.png',silof(load1254(f'{W}/{nm}.png'),10)))
combine([1,12,25,28],vdefs,feather=10.0,fill=True,label='TORSO')

# HEAD (all tris with centre up>0.55 except sleeves 20/21 islands)
upc=g.v[g.tri][...,0].mean(1)
head_tri=np.where((upc>0.55)&~np.isin(g.isl,[20,21]))[0]
head_ids=sorted(set(g.isl[head_tri].tolist()))
print('head tris',len(head_tri),'islands',head_ids)
base_hf=load1254(f'{W}/hf.png'); gen_hf=load1254(f'{W}/gen_hf.png')
diff=np.abs(base_hf-gen_hf).max(2)
band=(diff>18).astype(np.uint8)
band=cv2.morphologyEx(band,cv2.MORPH_CLOSE,np.ones((25,25),np.uint8))
n,lab,stats,_=cv2.connectedComponentsWithStats(band,8)
keep=np.zeros_like(band)
for i in range(1,n):
    x,y,w,h,a=stats[i]
    if a>300 and y<0.58*1254 and y+h>0.30*1254 and x<0.75*1254 and x+w>0.25*1254:
        keep[lab==i]=1
keep=cv2.dilate(keep,np.ones((41,41),np.uint8))
hmask=(keep>0)&silof(base_hf,10)
combine(head_ids,[('hf',0.0,HB,f'{W}/gen_hf.png',hmask)],feather=14.0,fac_lo=0.02,fac_hi=0.22,fill=False,label='HEAD',tri_sel=head_tri)

# TROUSERS / SHOES
def recolor(ids,fn,label):
    m=islm(ids)
    d=cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5)
    al=np.clip(d/3.0,0,1)
    src=canvas.copy(); new=fn(src)
    canvas[m]=src[m]*(1-al[m][:,None])+new[m]*al[m][:,None]
    print(label,'texels',int(m.sum()),'mean',[round(float(x),1) for x in src[m].mean(0)],'->',[round(float(x),1) for x in canvas[m].mean(0)])
recolor([0,2,3,4,5,6,7,8,9,10,11,12,40], lambda s: 2.0+0.48*s, 'TROUSERS')
def shoe_fn(s):
    lum=(0.299*s[...,0]+0.587*s[...,1]+0.114*s[...,2])*0.62
    return np.stack([lum*0.97,lum*0.99,lum*1.04],axis=2)
recolor([29,30,50], shoe_fn, 'SHOES')

np.save(f'{W}/canvas_final.npy',canvas)
Image.fromarray(np.clip(canvas,0,255).astype(np.uint8)).save(f'{W}/design_v2.png')
T=np.clip(canvas,0,255).astype(np.uint8)
boxf=(0.0,(g.v[:,0].min()+g.v[:,0].max())/2,(g.v[:,0].max()-g.v[:,0].min())*1.05)
for nm,yaw in [('v3_front',0.0),('v3_back',np.pi),('v3_side',-np.pi/2),('v3_side2',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=900,H=900,box=HB,bg=(128,128,128))).save(f'{W}/v3_hf.png')
Image.fromarray(se.render(g,T,yaw=-np.pi/2,W=900,H=900,box=HB,bg=(128,128,128))).save(f'{W}/v3_hl.png')
print('done')
