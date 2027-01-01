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

W='/tmp/work_285'
g=se.load_geometry(open('/tmp/slim/swat.dff','rb').read())
uvm=se.UVMaps(g); nn=uvm.nn; U=uvm.U; SP=uvm.SP
canvas=np.load(f'{W}/canvas_orig.npy').astype(np.float32)
boxes={'TB':(0.0,0.28,0.85),'LB':(0.0,-0.47,1.08),'HB':(0.0,0.74,0.32),'SB':(0.0,0.32,1.20)}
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

def combine(ids, viewdefs, feather=10.0, fac_lo=0.05, fac_hi=0.30, fill=False, label=''):
    tri_sel=np.where(np.isin(g.isl,ids))[0]
    mask=islm(ids)
    at=np.zeros((2048,2048,3),np.float32); wt=np.zeros((2048,2048),np.float32)
    for nm,yaw,box,genpath,vmask in viewdefs:
        gen=load1254(genpath)
        gm=vmask & silof(gen)
        a,w=acc_view(tri_sel,yaw,box,gen,gm,fac_lo,fac_hi)
        at+=a; wt+=w
        print(label,nm,'w>0.1:',int((w>0.1).sum()),flush=True)
    ok=(wt>1e-3)&mask
    col=np.zeros_like(at); col[ok]=at[ok]/wt[ok][:,None]
    dist=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,5)
    al=np.clip(dist/feather,0,1)*np.clip(wt*3.0,0,1)
    canvas[ok]=canvas[ok]*(1-al[ok][:,None])+col[ok]*al[ok][:,None]
    hole=mask&~ok
    print(label,'covered',int(ok.sum()),'of',int(mask.sum()),'holes',int(hole.sum()),flush=True)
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

HEAD=[12,13,14,15,17,18,19,20,21,22,27,40,45,57,58,59,60]
TORSO=[0,1,4,8,10,11,16,46,47,48,49,52,53,54,55,56,61,62,63,64,67]
ARMS=[23,24,25,26,28,29,30,31,32,33,36,37,38,39,50,51]
LEGS=[2,3,5,6,7,9,34,35,41,42,43,44,65,66]

def osil(nm): return silof(load1254(f'{W}/{nm}.png'),10)
def rectmask(x0,x1,y0,y1):
    m=np.zeros((1254,1254),bool); m[y0:y1,x0:x1]=True; return m

TB=boxes['TB']; LB=boxes['LB']; HB=boxes['HB']; SB=boxes['SB']

# TORSO: front/back only (CIA patches)
combine(TORSO,[('ft',0.0,TB,f'{W}/gen_ft.png',osil('ft')),
               ('bt',np.pi,TB,f'{W}/gen_bt.png',osil('bt'))],feather=10.0,fill=True,label='TORSO')
# LEGS: front/back (plain knee pads, matte trousers/boots)
combine(LEGS,[('fl',0.0,LB,f'{W}/gen_fl.png',osil('fl')),
              ('bl',np.pi,LB,f'{W}/gen_bl.png',osil('bl'))],feather=10.0,fill=True,label='LEGS')
# ARMS: front/back + legs views (hands/gloves) + sides above hands
m_side_arms_l=osil('sl'); m_side_arms_l[850:,:]=False
m_side_arms_r=osil('sr'); m_side_arms_r[850:,:]=False
combine(ARMS,[('ft',0.0,TB,f'{W}/gen_ft.png',osil('ft')),
              ('bt',np.pi,TB,f'{W}/gen_bt.png',osil('bt')),
              ('fl',0.0,LB,f'{W}/gen_fl.png',osil('fl')),
              ('bl',np.pi,LB,f'{W}/gen_bl.png',osil('bl')),
              ('sl2',-np.pi/2,SB,f'{W}/gen_sl2.png',m_side_arms_l),
              ('sr2',np.pi/2,SB,f'{W}/gen_sr2.png',m_side_arms_r)],feather=10.0,fill=True,label='ARMS')
# HEAD: front (goggles down), back (antenna base), left side (earpiece, goggle band excluded), right side below beanie line (earpiece)
m_sl_head=osil('sl'); m_sl_head[50:185,450:]=False
m_sr_head=osil('sr'); m_sr_head[:178,:]=False
combine(HEAD,[('fh',0.0,HB,f'{W}/gen_fh.png',osil('fh')),
              ('bh',np.pi,HB,f'{W}/gen_bh.png',osil('bh')),
              ('sl2',-np.pi/2,SB,f'{W}/gen_sl2.png',m_sl_head),
              ('sr2',np.pi/2,SB,f'{W}/gen_sr2.png',m_sr_head)],feather=12.0,fac_lo=0.02,fac_hi=0.22,fill=True,label='HEAD')
# TORSO collar wire detail from both sides (rects only)
combine(TORSO,[('sl2e',-np.pi/2,SB,f'{W}/gen_sl2.png',rectmask(545,665,195,420)&osil('sl')),
               ('sr2e',np.pi/2,SB,f'{W}/gen_sr2.png',rectmask(575,705,185,415)&osil('sr'))],feather=8.0,fac_lo=0.02,fac_hi=0.22,fill=False,label='EARWIRE')

np.save(f'{W}/canvas285b.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design285b.png')
boxf=(0.0,(g.v[:,0].min()+g.v[:,0].max())/2,(g.v[:,0].max()-g.v[:,0].min())*1.05)
for nm,yaw in [('b_front',0.0),('b_back',np.pi),('b_left',-np.pi/2),('b_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
for nm,yaw in [('bh_front',0.0),('bh_back',np.pi),('bh_left',-np.pi/2),('bh_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=900,H=900,box=HB,bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=900,H=900,box=LB,bg=(128,128,128))).save(f'{W}/a_legs.png')
print('done')
