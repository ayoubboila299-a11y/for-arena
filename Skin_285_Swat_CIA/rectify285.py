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
canvas=np.load(f'{W}/canvas285b.npy').astype(np.float32)
def load1254(p):
    im=Image.open(p).convert('RGB')
    if im.size!=(1254,1254): im=im.resize((1254,1254),Image.LANCZOS)
    return np.array(im).astype(np.float32)

HEAD=[12,13,14,15,17,18,19,20,21,22,27,40,45,57,58,59,60]
TORSO=[0,1,4,8,10,11,16,46,47,48,49,52,53,54,55,56,61,62,63,64,67]
ARMS=[23,24,25,26,28,29,30,31,32,33,36,37,38,39,50,51]
TB=(0.0,0.28,0.85); HB=(0.0,0.74,0.32)

def rectify(ids, yaw, box, genpath, bbox, depcond, label, feather=6.0):
    P,Nn,M=uvm.raster_first(ids)
    xs,ys=P[M,2],P[M,0]
    sx,sy,_=se._px(yaw,P[M],box,1254)
    x0,y0,x1,y1=bbox
    inb=(sx>=x0)&(sx<=x1)&(sy>=y0)&(sy<=y1)&depcond(P[M])
    tgt=np.zeros((2048,2048),bool)
    idx=np.where(M)
    tgt[idx[0][inb],idx[1][inb]]=True
    gen=load1254(genpath)
    cols=se._samp(gen,sx[inb].reshape(1,-1),sy[inb].reshape(1,-1)).reshape(-1,3).astype(np.float32)
    dist=cv2.distanceTransform(tgt.astype(np.uint8),cv2.DIST_L2,5)
    al=np.clip(dist/feather,0,1)
    old=canvas[tgt]
    canvas[tgt]=old*(1-al[tgt][:,None])+cols*al[tgt][:,None]
    print(label,'target texels',int(tgt.sum()),'mean al %.2f'%al[tgt].mean(),flush=True)
    return tgt

# front patch (dep>0.03), back patch (dep<-0.03)
rectify([0],0.0,TB,f'{W}/gen_ft.png',(450,280,810,490),lambda P:P[:,1]>0.03,'PATCH_FRONT')
rectify([0],np.pi,TB,f'{W}/gen_bt.png',(450,280,810,490),lambda P:P[:,1]<-0.03,'PATCH_BACK')
# head front: forehead+eyes+brow balaclava (dep>0.01)
rectify(HEAD,0.0,HB,f'{W}/gen_fh.png',(330,180,930,650),lambda P:P[:,1]>0.01,'HEAD_FRONT')

def islm(ids):
    m=np.zeros((2048,2048),bool)
    for i in ids:
        _,_,M=uvm.raster_first([i]); m|=M
    return m

# --- glove skin -> black (ARMS mask) ---
am=islm(ARMS)
R,G,B=canvas[...,0],canvas[...,1],canvas[...,2]
skin=am&(R>90)&(R>G+12)&(G>B+4)
print('glove skin texels',int(skin.sum()))
if skin.any():
    dist=cv2.distanceTransform(skin.astype(np.uint8),cv2.DIST_L2,5)
    al=np.clip(dist/3.0,0,1)
    tgtcol=np.array([22,22,24],np.float32)
    canvas[skin]=canvas[skin]*(1-al[skin][:,None])+tgtcol*al[skin][:,None]

# --- blue collar remnants -> darken (TORSO+HEAD masks) ---
bm=islm(TORSO)|islm(HEAD)
blue=bm&(B>R+16)&(B>G+6)&(((R+G+B)/3)>32)
ys,xs=np.where(blue)
print('blue texels',int(blue.sum()), ('bbox y %d-%d x %d-%d'%(ys.min(),ys.max(),xs.min(),xs.max())) if len(ys) else '')
if blue.any():
    lum=((canvas[...,0]+canvas[...,1]+canvas[...,2])/3)[blue]*0.42
    new=np.stack([lum*0.92,lum*0.97,lum*1.05],1)
    dist=cv2.distanceTransform(blue.astype(np.uint8),cv2.DIST_L2,5)
    al=np.clip(dist/4.0,0,1)
    canvas[blue]=canvas[blue]*(1-al[blue][:,None])+new*al[blue][:,None]

# --- vest side bright letter fragments -> fabric (island 0, patch height band, outside patch screen bboxes) ---
P0,N0,M0=uvm.raster_first([0])
for yaw,depcond,sgn in [(0.0,lambda P:P[:,1]>-0.02,1),(np.pi,lambda P:P[:,1]<0.02,-1)]:
    sx,sy,_=se._px(yaw,P0[M0],TB,1254)
    up=P0[M0,0]; dep=P0[M0,1]
    lum=canvas[M0].mean(1)
    inpatch=(sx>=440)&(sx<=820)&(sy>=270)&(sy<=500)
    frag=(lum>80)&(up>0.30)&(up<0.66)&(~inpatch)&(depcond(P0[M0]))
    idx=np.where(M0)
    tgt=np.zeros((2048,2048),bool); tgt[idx[0][frag],idx[1][frag]]=True
    print('side fragments yaw',yaw,'texels',int(tgt.sum()))
    if tgt.any():
        dist=cv2.distanceTransform(tgt.astype(np.uint8),cv2.DIST_L2,5)
        al=np.clip(dist/3.0,0,1)
        fab=np.array([25,27,33],np.float32)
        canvas[tgt]=canvas[tgt]*(1-al[tgt][:,None])+fab*al[tgt][:,None]

np.save(f'{W}/canvas285c.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design285c.png')
boxf=(0.0,(g.v[:,0].min()+g.v[:,0].max())/2,(g.v[:,0].max()-g.v[:,0].min())*1.05)
for nm,yaw in [('c_front',0.0),('c_back',np.pi),('c_left',-np.pi/2),('c_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
for nm,yaw in [('ch_front',0.0),('ch_back',np.pi),('ch_left',-np.pi/2),('ch_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=900,H=900,box=HB,bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=900,H=900,box=(0.0,-0.47,1.08),bg=(128,128,128))).save(f'{W}/c_legs.png')
print('done')
