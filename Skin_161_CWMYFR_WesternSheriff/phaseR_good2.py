import sys
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image
import Skin_Discord_Bot.skinengine as se
se.SW,se.SH=2048,2048
W='/tmp/work_161'; U=f'{W}/u'
g=se.load_geometry(open('/tmp/slim/cwmyfr.dff','rb').read()); uvm=se.UVMaps(g)
FUV=uvm.U[g.tri].astype(np.float64).copy(); mean=FUV.mean(1,keepdims=True); FUV-=np.floor((mean+.5)/2048.)*2048.
FV=g.v[g.tri]; cen=FV.mean(1)
def bary(p0,p1,p2,x,y):
    d=(p1[1]-p2[1])*(p0[0]-p2[0])+(p2[0]-p1[0])*(p0[1]-p2[1])
    if abs(d)<1e-9: return None
    l0=((p1[1]-p2[1])*(x-p2[0])+(p2[0]-p1[0])*(y-p2[1]))/d
    l1=((p2[1]-p0[1])*(x-p2[0])+(p0[0]-p2[0])*(y-p2[1]))/d
    return l0,l1,1-l0-l1
# self-test centroid
p=FUV[686]; c=p.mean(0); r=bary(p[0],p[1],p[2],c[0],c[1])
print('centroid barycentric (expect ~0.333 each):',[round(v,3) for v in r])
r=bary(p[0],p[1],p[2],830,850); print('texel(830,850) in 686:',[round(v,3) for v in r],'inside:',all(v>=-1e-4 for v in r))
def is_FLsafe(f):
    v=FV[f]
    return (v[:,1].min()>0.02 and v[:,2].min()>0.015 and v[:,0].max()<0.52 and v[:,0].min()>0.10)
FLsafe=np.array([is_FLsafe(f) for f in range(len(g.tri))])
flfaces=np.where(FLsafe)[0]
print('FLsafe faces:',flfaces.tolist())
# --- re-verify badge conflict with correct math ---
preg=np.load(f'{W}/canvas161_v33.npy').astype(np.float32)
lum=0.299*preg[...,0]+0.587*preg[...,1]+0.114*preg[...,2]
sel=np.zeros((2048,2048),bool); sub=preg[670:821,720:1018]
sl=(lum[670:821,720:1018]>135)&((sub[...,0]-sub[...,2])>40)&(sub[...,0]>150)
sel[670:821,720:1018]=sl
bys,bxs=np.where(sel)
print('badge texels:',len(bys))
p0,p1,p2=FUV[:,0],FUV[:,1],FUV[:,2]
d=(p1[:,1]-p2[:,1])*(p0[:,0]-p2[:,0])+(p2[:,0]-p1[:,0])*(p0[:,1]-p2[:,1])
valid=np.abs(d)>1e-9
from collections import Counter
cnt=Counter(); nback=0; nfl=0; nfr=0; nnone=0; nflsafe_only=0
for i in range(len(bys)):
    x,y=float(bxs[i]),float(bys[i])
    with np.errstate(divide='ignore',invalid='ignore'):
        l0=((p1[:,1]-p2[:,1])*(x-p2[:,0])+(p2[:,0]-p1[:,0])*(y-p2[:,1]))/d
        l1=((p2[:,1]-p0[:,1])*(x-p2[:,0])+(p0[:,0]-p2[:,0])*(y-p2[:,1]))/d
    l2=1-l0-l1
    inside=np.where(valid&(l0>=-1e-4)&(l1>=-1e-4)&(l2>=-1e-4))[0]
    for f in inside: cnt[int(f)]+=1
    if len(inside)==0: nnone+=1; continue
    if any(cen[f,1]<-0.02 for f in inside): nback+=1
    if any(FLsafe[f] for f in inside): nfl+=1
    if all(FLsafe[f] for f in inside): nflsafe_only+=1
    if any(cen[f,1]>0.02 and cen[f,2]<-0.02 for f in inside): nfr+=1
print('badge texels covered by BACK face:',nback,'by any FLsafe:',nfl,'FLsafe-ONLY:',nflsafe_only,'by FR:',nfr,'uncovered:',nnone)
print('top covering faces:',cnt.most_common(8))
# --- GOOD map with correct math over FLsafe union region (ALL faces tested) ---
mn=FUV[flfaces].reshape(-1,2).min(0); mx=FUV[flfaces].reshape(-1,2).max(0)
RX0,RX1=int(max(0,mn[0]-20)),int(min(2047,mx[0]+20)); RY0,RY1=int(max(0,mn[1]-20)),int(min(2047,mx[1]+20))
print('region x',RX0,RX1,'y',RY0,RY1)
W_=RX1-RX0+1; H_=RY1-RY0+1
good=np.zeros((H_,W_),bool); covered=np.zeros((H_,W_),bool)
ys,xs=np.mgrid[RY0:RY1+1,RX0:RX1+1]
xf=xs.ravel().astype(float); yf=ys.ravel().astype(float)
CH=8000
for s0 in range(0,len(xf),CH):
    x=xf[s0:s0+CH]; y=yf[s0:s0+CH]
    with np.errstate(divide='ignore',invalid='ignore'):
        l0=((p1[:,1]-p2[:,1])[:,None]*(x-p2[:,0][:,None])+(p2[:,0]-p1[:,0])[:,None]*(y-p2[:,1][:,None]))/d[:,None]
        l1=((p2[:,1]-p0[:,1])[:,None]*(x-p2[:,0][:,None])+(p0[:,0]-p2[:,0])[:,None]*(y-p2[:,1][:,None]))/d[:,None]
    l2=1-l0-l1
    inside=valid[:,None]&(l0>=-1e-4)&(l1>=-1e-4)&(l2>=-1e-4)
    anycov=inside.any(0); allfl=(inside&~FLsafe[:,None]).sum(0)==0
    idx=slice(s0,min(s0+CH,len(xf)))
    covered.ravel()[idx]=anycov; good.ravel()[idx]=anycov&allfl
print('covered:',int(covered.sum()),'GOOD:',int(good.sum()))
Full=np.zeros((2048,2048),bool); Full[RY0:RY1+1,RX0:RX1+1]=good
np.save(f'{U}/goodFL_safe2.npy',Full)
n,lab,stats,cents=cv2.connectedComponentsWithStats(good.astype(np.uint8),8)
comps=sorted([(int(stats[i,cv2.CC_STAT_AREA]),i) for i in range(1,n) if stats[i,cv2.CC_STAT_AREA]>=120],reverse=True)
print('GOOD2 components:')
for a,i in comps[:10]:
    print(f' area={a} bbox x[{RX0+stats[i,0]},{RX0+stats[i,0]+stats[i,2]-1}] y[{RY0+stats[i,1]},{RY0+stats[i,1]+stats[i,3]-1}] fill={a/(stats[i,2]*stats[i,3]):.2f}')
canvas=np.load(f'{W}/canvas161_finalv7.npy').astype(np.uint8)
T=canvas.copy()
cols=[(255,0,255),(0,255,255),(255,255,0),(0,255,0)]
for k,(a,i) in enumerate(comps[:4]):
    sub=T[RY0:RY1+1,RX0:RX1+1]; sub[lab==i]=cols[k]
    print('paint comp',k,'area',a,'color',cols[k])
upv=g.v[:,0]; boxf=(0.0,(upv.min()+upv.max())/2,(upv.max()-upv.min())*1.05)
Image.fromarray(se.render(g,T,yaw=0.0,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/r_test_front.png')
Image.fromarray(se.render(g,T,yaw=np.pi,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/r_test_back.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=700,H=700,box=(0.0,0.42,0.85),bg=(128,128,128))).save(f'{W}/r_test_chest.png')
print('DONE')
