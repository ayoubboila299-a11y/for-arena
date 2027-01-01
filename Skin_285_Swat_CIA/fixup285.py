import sys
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
uvm=se.UVMaps(g)
canvas=np.load(f'{W}/canvas285c.npy').astype(np.float32)
def load1254(p):
    im=Image.open(p).convert('RGB')
    if im.size!=(1254,1254): im=im.resize((1254,1254),Image.LANCZOS)
    return np.array(im).astype(np.float32)
HEAD=[12,13,14,15,17,18,19,20,21,22,27,40,45,57,58,59,60]
TORSO=[0,1,4,8,10,11,16,46,47,48,49,52,53,54,55,56,61,62,63,64,67]
ARMS=[23,24,25,26,28,29,30,31,32,33,36,37,38,39,50,51]
TB=(0.0,0.28,0.85); HB=(0.0,0.74,0.32)

def Pmap(ids):
    P,Nn,M=uvm.raster_first(ids)
    up=np.zeros((2048,2048),np.float32); up[M]=P[M,0]
    return P,M,up

def apply_masked(cond, fn, feather, label):
    n=int(cond.sum())
    if n==0: print(label,'none'); return
    dist=cv2.distanceTransform(cond.astype(np.uint8),cv2.DIST_L2,5)
    al=np.clip(dist/feather,0,1)
    new=fn(canvas[cond])
    canvas[cond]=canvas[cond]*(1-al[cond][:,None])+new*al[cond][:,None]
    print(label,'texels',n,flush=True)

# 1) back patch re-rectify, larger bbox
P,M=uvm.raster_first([0])[:1]+uvm.raster_first([0])[1:] if False else (None,None)
P,Nn,M=uvm.raster_first([0])
sx,sy,_=se._px(np.pi,P[M],TB,1254)
inb=(sx>=430)&(sx<=830)&(sy>=235)&(sy<=535)&(P[M,1]<-0.03)
idx=np.where(M)
tgt=np.zeros((2048,2048),bool); tgt[idx[0][inb],idx[1][inb]]=True
gen=load1254(f'{W}/gen_bt.png')
cols=se._samp(gen,sx[inb].reshape(1,-1),sy[inb].reshape(1,-1)).reshape(-1,3).astype(np.float32)
dist=cv2.distanceTransform(tgt.astype(np.uint8),cv2.DIST_L2,5)
al=np.clip(dist/6.0,0,1)
canvas[tgt]=canvas[tgt]*(1-al[tgt][:,None])+cols*al[tgt][:,None]
print('BACK_PATCH2 texels',int(tgt.sum()),flush=True)

R,G,B=canvas[...,0],canvas[...,1],canvas[...,2]
lum=(R+G+B)/3
# 2) head skin blacken (up>0.58, HEAD mask)
Ph,Mh,uph=Pmap(HEAD)
skin=Mh&(R>85)&(R>G+12)&(G>B+3)&(uph>0.58)
apply_masked(skin,lambda c: np.tile(np.array([19,19,21],np.float32),(len(c),1)),3.0,'HEAD_SKIN_BLACK')
# 3) collar band darken (up 0.55-0.72, lum>42, TORSO|HEAD)
Pt,Mt,upt=Pmap(TORSO)
band=((Mt&(upt>0.55)&(upt<0.72))|(Mh&(uph>0.55)&(uph<0.72)))&(lum>42)
apply_masked(band,lambda c: c*0.55,4.0,'COLLAR_DARKEN')
# 4) glove warm fingertips (ARMS, up<0.15)
Pa,Ma,upa=Pmap(ARMS)
warm=Ma&(upa<0.15)&(R>50)&(R>B+16)&(R>=G-2)
apply_masked(warm,lambda c: np.tile(np.array([20,20,22],np.float32),(len(c),1)),3.0,'GLOVE_TIPS')

np.save(f'{W}/canvas285d.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design285d.png')
boxf=(0.0,(g.v[:,0].min()+g.v[:,0].max())/2,(g.v[:,0].max()-g.v[:,0].min())*1.05)
for nm,yaw in [('d_front',0.0),('d_back',np.pi),('d_left',-np.pi/2),('d_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
for nm,yaw in [('dh_front',0.0),('dh_back',np.pi),('dh_left',-np.pi/2),('dh_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=900,H=900,box=HB,bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=900,H=900,box=(0.0,-0.47,1.08),bg=(128,128,128))).save(f'{W}/d_legs.png')
print('done')
