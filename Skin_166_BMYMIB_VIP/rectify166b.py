import sys
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image, ImageDraw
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
W='/tmp/work_vip'
g=se.load_geometry(open('/tmp/slim/bmymib.dff','rb').read())
uvm=se.UVMaps(g)
parts=se.classify_parts(g)
canvas=np.load(f'{W}/canvas166nc.npy').astype(np.float32)
NB=(0.0,0.62,0.50)
BG=np.array([128,128,128],np.float32)
def load1254(p):
    im=Image.open(p).convert('RGB')
    if im.size!=(1254,1254): im=im.resize((1254,1254),Image.LANCZOS)
    return np.array(im).astype(np.float32)
def silof(img,t=12): return np.abs(img-BG).max(2)>t

P,Nn,M=uvm.raster_first(parts['HEAD']+parts['TORSO'])
Pv=P[M]; upv,depv,latv=Pv[:,0],Pv[:,1],Pv[:,2]
idx=np.where(M)
rv=np.sqrt(latv**2+depv**2)

def rectify(yaw,genpath,origpath,cond,bbox,label,feather=6.0):
    sx,sy,_=se._px(yaw,Pv,NB,1254)
    x0,y0,x1,y1=bbox
    sel=cond(Pv)&(sx>=x0)&(sx<=x1)&(sy>=y0)&(sy<=y1)
    gen=load1254(genpath)
    gm=(silof(load1254(origpath))&silof(gen)).astype(np.float32)
    msk=se._samp(gm,sx[sel].reshape(1,-1),sy[sel].reshape(1,-1)).reshape(-1)
    cols=se._samp(gen,sx[sel].reshape(1,-1),sy[sel].reshape(1,-1)).reshape(-1,3).astype(np.float32)
    tgt=np.zeros((2048,2048),bool)
    tgt[idx[0][sel],idx[1][sel]]=True
    dist=cv2.distanceTransform(tgt.astype(np.uint8),cv2.DIST_L2,5)
    yy,xx=idx[0][sel],idx[1][sel]
    al=np.clip(dist[yy,xx]/feather,0,1)*msk
    old=canvas[yy,xx]
    canvas[yy,xx]=old*(1-al[:,None])+cols*al[:,None]
    print(label,'texels',int(sel.sum()),'mean al %.2f'%al.mean(),flush=True)

rectify(-np.pi/2,f'{W}/gen_neck_l.png',f'{W}/neck_l.png',lambda c:(latv>0.045)&(upv<0.635)&(upv>0.50)&(rv<0.13),(250,350,1004,950),'SIDE_L(lat+)')
rectify(np.pi/2,f'{W}/gen_neck_r.png',f'{W}/neck_r.png',lambda c:(latv<-0.045)&(upv<0.635)&(upv>0.50)&(rv<0.13),(250,350,1004,950),'SIDE_R(lat-)')
rectify(0.0,f'{W}/gen_neck_f.png',f'{W}/neck_f.png',lambda c:(depv>0.015)&(upv<0.64)&(upv>0.48)&(rv<0.17),(300,380,954,980),'FRONT')
rectify(np.pi,f'{W}/gen_neck_b.png',f'{W}/neck_b.png',lambda c:(depv<-0.015)&(upv<0.635)&(upv>0.48)&(rv<0.15),(300,380,954,920),'BACK')

np.save(f'{W}/canvas166_final2.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design166_final2.png')
up=g.v[:,0]
boxf=(0.0,(up.min()+up.max())/2,(up.max()-up.min())*1.05)
for nm,yaw in [('fin2_front',0.0),('fin2_back',np.pi),('fin2_left',-np.pi/2),('fin2_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
for nm,yaw in [('fin2_neckf',0.0),('fin2_neckb',np.pi),('fin2_neckl',-np.pi/2),('fin2_neckr',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=800,H=800,box=NB,bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=800,H=800,box=(0.0,-0.90,0.34),bg=(128,128,128))).save(f'{W}/fin2_feet.png')
M2=Image.new('RGB',(2000,1028),(35,35,35)); dr=ImageDraw.Draw(M2)
for i,nm in enumerate(['fin2_front','fin2_back','fin2_left','fin2_right']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,1000))
    dr.text((i*500+8,6),nm,fill=(255,255,0)); M2.paste(im,(i*500,28))
M2.save(f'{W}/check166final2_body.png')
M3=Image.new('RGB',(2000,528),(35,35,35)); dr3=ImageDraw.Draw(M3)
for i,nm in enumerate(['fin2_neckf','fin2_neckb','fin2_neckl','fin2_neckr']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,500))
    dr3.text((i*500+8,6),nm,fill=(255,255,0)); M3.paste(im,(i*500,28))
M3.save(f'{W}/check166final2_neck.png')
print('done')
