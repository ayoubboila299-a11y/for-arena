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
W='/tmp/work_234'
g=se.load_geometry(open('/tmp/slim/swmocd.dff','rb').read())
uvm=se.UVMaps(g)
canvas=np.load(f'{W}/canvas234_finalG.npy').astype(np.float32)
NB=(0.0,0.62,0.50)
def load1254(p):
    im=Image.open(p).convert('RGB')
    if im.size!=(1254,1254): im=im.resize((1254,1254),Image.LANCZOS)
    return np.array(im).astype(np.float32)
P,Nn,M=uvm.raster_first([1,0])
idx=np.where(M); Pv=P[M]
up,dep,lat=Pv[:,0],Pv[:,1],Pv[:,2]
rv=np.sqrt(lat**2+dep**2)
sx,sy,_=se._px(0.0,Pv,NB,1254)
sel=(dep>0.015)&(up>0.450)&(up<0.565)&(rv<0.17)&(sx>=150)&(sx<=1104)&(sy>=200)&(sy<=1150)
gen=load1254(f'{W}/gen_neck_f.png')
cols=se._samp(gen,sx[sel].reshape(1,-1),sy[sel].reshape(1,-1)).reshape(-1,3).astype(np.float32)
lum=0.299*cols[:,0]+0.587*cols[:,1]+0.114*cols[:,2]
sat=cols.max(1)-cols.min(1)
ismask=(lum>140)&(sat<55)
yy,xx=idx[0][sel],idx[1][sel]
chain=np.zeros((2048,2048),bool); chain[yy[ismask],xx[ismask]]=True
print('gen-chain texels',int(chain.sum()))
silver=np.clip(cols[ismask]*1.16+14,0,255)
canvas[yy[ismask],xx[ismask]]=silver
# soften 1px halo: dilated ring at 55% toward silver-grey
dil=cv2.dilate(chain.astype(np.uint8),np.ones((3,3),np.uint8))>0
ring=dil&~chain
grey=np.array([150,155,165],np.float32)
canvas[ring]=canvas[ring]*0.45+grey*0.55
print('halo ring',int(ring.sum()))
np.save(f'{W}/canvas234_finalH.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design234_finalH.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=800,H=800,box=NB,bg=(128,128,128))).save(f'{W}/finH_neckf.png')
up2=g.v[:,0]
boxf=(0.0,(up2.min()+up2.max())/2,(up2.max()-up2.min())*1.02)
Image.fromarray(se.render(g,T,yaw=0.0,W=480,H=960,box=boxf,bg=(70,68,66))).save(f'{W}/finH_bodyf.png')
print('done')
