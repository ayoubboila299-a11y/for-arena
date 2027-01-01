import sys
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image, ImageDraw
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
W='/tmp/work_234'
UPL='/tmp/arena-coding-uploads'
g=se.load_geometry(open('/tmp/slim/swmocd.dff','rb').read())
uvm=se.UVMaps(g)
orig=np.load(f'{W}/canvas_orig234.npy').astype(np.float32)
canvas=np.load(f'{W}/canvas234_finalV10.npy').astype(np.float32)
def Pmap(ids):
    P,Nn,M=uvm.raster_first(ids)
    up=np.zeros((2048,2048),np.float32); dep=np.zeros((2048,2048),np.float32); lat=np.zeros((2048,2048),np.float32)
    up[M]=P[M,0]; dep[M]=P[M,1]; lat[M]=P[M,2]
    return M,up,dep,lat
def sm(x,a,b):
    t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def lum_of(c): return (0.299*c[...,0]+0.587*c[...,1]+0.114*c[...,2])
blum9=lum_of(cv2.blur(orig,(9,9)))
blum21=lum_of(cv2.blur(orig,(21,21)))
fold=np.clip(blum9/150.0,0,1)
shade=np.clip((blum21-35)/170.0,0,1)
v=13+30*shade
shirtBlk=np.stack([v*0.95,v*0.98,v*1.09],2)
Mt,ut,dt,lt=Pmap([0])
Ms28,us28,ds28,ls28=Pmap([28])
Mslv,_,_,_=Pmap([15,16])
def samp(img,sx,sy):
    sx=np.asarray(sx).ravel().astype(np.float32); sy=np.asarray(sy).ravel().astype(np.float32)
    out=[]
    for i in range(0,sx.size,20000):
        out.append(se._samp(img,sx[i:i+20000].reshape(1,-1),sy[i:i+20000].reshape(1,-1)).reshape(-1,3))
    return np.concatenate(out,0)
old=Mt&(dt<-0.04)&(lt>-0.005)&(lt<0.115)&(ut>0.09)&(ut<0.47)
canvas[old]=shirtBlk[old]
im36=Image.open(f'{UPL}/image-36.png').convert('RGB')
w36,h36=im36.size
bsC=np.array(im36.crop((int(w36*0.380),int(h36*0.158),int(w36*0.478),int(h36*0.382)))).astype(np.float32)
LO,HI=-0.02,0.22
zone=Mt&(dt<-0.04)&(lt>-0.050)&(lt<0.050)&(ut>LO)&(ut<HI)
vv=((ut[zone]-LO)/(HI-LO)).astype(np.float32)
w=((lt[zone]+0.050)/0.100).astype(np.float32)
sx=(1-w)*(bsC.shape[1]-1); sy=(1-vv)*(bsC.shape[0]-1)
cols=samp(bsC,sx,sy)
lumS=0.299*cols[:,0]+0.587*cols[:,1]+0.114*cols[:,2]
al=(np.clip((lumS-70)/130,0,1)*(0.55+0.45*sm(w,0.0,0.25))*(1-sm(w,0.92,1.0))*sm(vv,0.0,0.06)*(1-sm(vv,0.94,1.0))*0.97).astype(np.float32)
cols=np.clip(cols*(0.90+0.18*fold[zone])[:,None],0,255)
canvas[zone]=canvas[zone]*(1-al[:,None])+cols*al[:,None]
print('script texels',int(zone.sum()),'painted',int((al>0.3).sum()),'bleed bright',int((Mslv&(lum_of(canvas)>72)).sum()))
shoeBlk=np.stack([7+30*fold,7+30*fold,9+32*fold],2).astype(np.float32)
lzone=Ms28&(ds28>0.088)&(us28>-0.880)&(us28<-0.842)&(np.abs(ls28+0.155)<0.038)
canvas[lzone]=shoeBlk[lzone]
dist=cv2.distanceTransform(lzone.astype(np.uint8),cv2.DIST_L2,5)
base=np.clip(dist/2.5,0,1)
al=base*0.97
laceCol=np.stack([208*(0.88+0.14*fold)]*3,2).astype(np.float32)
ph=(ds28*150)%1.0
sep=(ph<0.18)
laceCol[sep&lzone]*=0.30
canvas[lzone]=canvas[lzone]*(1-al[lzone][:,None])+laceCol[lzone]*al[lzone][:,None]
np.save(f'{W}/canvas234_finalV14.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design234_finalV14.png')
up=g.v[:,0]
boxf=(0.0,(up.min()+up.max())/2,(up.max()-up.min())*1.05)
for nm,yaw in [('v14_front',0.0),('v14_back',np.pi),('v14_left',-np.pi/2),('v14_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=700,H=700,box=(0.0,0.33,0.66),bg=(128,128,128))).save(f'{W}/v14_chest.png')
Image.fromarray(se.render(g,T,yaw=np.pi,W=700,H=700,box=(0.0,0.10,0.66),bg=(128,128,128))).save(f'{W}/v14_backclose.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=650,H=650,box=(0.0,-0.88,0.52),bg=(128,128,128))).save(f'{W}/v14_feetf.png')
Image.fromarray(se.render(g,T,yaw=-np.pi/2,W=650,H=650,box=(0.0,-0.88,0.52),bg=(128,128,128))).save(f'{W}/v14_feets.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=500,H=500,box=(-0.28,0.06,0.24),bg=(128,128,128))).save(f'{W}/v14_wristL.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=500,H=500,box=(0.28,0.06,0.24),bg=(128,128,128))).save(f'{W}/v14_wristR.png')
M=Image.new('RGB',(2000,1028),(35,35,35)); dr=ImageDraw.Draw(M)
for i,nm in enumerate(['v14_front','v14_back','v14_left','v14_right']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,1000))
    dr.text((i*500+8,6),nm,fill=(255,255,0)); M.paste(im,(i*500,28))
M.save(f'{W}/checkV14_body.png')
print('done')
