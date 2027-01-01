import sys
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image, ImageDraw
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
W='/tmp/work_234'
g=se.load_geometry(open('/tmp/slim/swmocd.dff','rb').read())
uvm=se.UVMaps(g)
orig=np.load(f'{W}/canvas_orig234.npy').astype(np.float32)
canvas=np.load(f'{W}/canvas234_finalV19.npy').astype(np.float32)
def lum_of(c): return (0.299*c[...,0]+0.587*c[...,1]+0.114*c[...,2])
def Pmap(ids):
    P,Nn,M=uvm.raster_first(ids)
    up=np.zeros((2048,2048),np.float32); dep=np.zeros((2048,2048),np.float32); lat=np.zeros((2048,2048),np.float32)
    up[M]=P[M,0]; dep[M]=P[M,1]; lat[M]=P[M,2]
    return M,up,dep,lat
def sm(x,a,b):
    t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
blum9=lum_of(cv2.blur(orig,(9,9)))
fold=np.clip(blum9/150.0,0,1)
Mt,ut,dt,lt=Pmap([0])
# 1) VIP streak cleanup: median5 on mid-gray texels in front zone
med5=cv2.medianBlur(np.clip(canvas,0,255).astype(np.uint8),5).astype(np.float32)
lum=lum_of(canvas)
fz=Mt&(dt>0.02)&(ut>0.15)&(ut<0.48)&(np.abs(lt)<0.15)
m=fz&(lum>28)&(lum<168)
canvas[m]=med5[m]
print('vip line cleanup',int(m.sum()))
# 2) shoe front leather assign (kill zigzag) dep>0.045, |lat|<0.17, up>-0.90
Msh,ush,dsh,lsh=Pmap([28,29,36,37])
leather=np.stack([(9+26*fold)*(0.92+0.18*sm(dsh,0.02,0.13))]*3,2).astype(np.float32)
leather[...,2]*=1.05
vz=Msh&(dsh>0.045)&(np.abs(lsh)<0.17)&(ush>-0.90)
# feather via distance inside zone
dist=cv2.distanceTransform(vz.astype(np.uint8),cv2.DIST_L2,5)
al=np.clip(dist/3.0,0,1)
canvas[vz]=canvas[vz]*(1-al[vz][:,None])+leather[vz]*al[vz][:,None]
print('vamp leather',int(vz.sum()))
# 3) lace bars redo on clean vamp
Ms28,us28,ds28,ls28=Pmap([28])
shoeBlk=np.stack([7+30*fold,7+30*fold,9+32*fold],2).astype(np.float32)
lzone=Ms28&(ds28>0.088)&(us28>-0.880)&(us28<-0.842)&(np.abs(ls28+0.155)<0.040)
canvas[lzone]=shoeBlk[lzone]
dist=cv2.distanceTransform(lzone.astype(np.uint8),cv2.DIST_L2,5)
base=np.clip(dist/2.5,0,1); al=base*0.97
laceCol=np.stack([214*(0.88+0.14*fold)]*3,2).astype(np.float32)
ph=(ds28*150)%1.0; sep=(ph<0.18)
laceCol[sep&lzone]*=0.30
canvas[lzone]=canvas[lzone]*(1-al[lzone][:,None])+laceCol[lzone]*al[lzone][:,None]
print('laces',int(lzone.sum()))
# toe seam stitch: thin gray dashed line across toe at dep~0.055 (subtle)
seam=Msh&(np.abs(dsh-0.055)<0.0016)&(np.abs(lsh)<0.13)&(ush>-0.885)&(ush<-0.855)
dash=(lsh*260)%1.0<0.55
sm2=seam&dash
canvas[sm2]=canvas[sm2]*0.35+np.array([120,120,122],np.float32)*0.65
print('toe seam',int(sm2.sum()))
np.save(f'{W}/canvas234_finalV20.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design234_finalV20.png')
up=g.v[:,0]
boxf=(0.0,(up.min()+up.max())/2,(up.max()-up.min())*1.05)
for nm,yaw in [('v20_front',0.0),('v20_back',np.pi),('v20_left',-np.pi/2),('v20_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=700,H=700,box=(0.0,0.33,0.66),bg=(128,128,128))).save(f'{W}/v20_chest.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=650,H=650,box=(0.0,-0.88,0.45),bg=(128,128,128))).save(f'{W}/v20_feetf.png')
Image.fromarray(se.render(g,T,yaw=-np.pi/2,W=650,H=650,box=(0.0,-0.88,0.45),bg=(128,128,128))).save(f'{W}/v20_feets.png')
M=Image.new('RGB',(2000,1028),(35,35,35)); dr=ImageDraw.Draw(M)
for i,nm in enumerate(['v20_front','v20_back','v20_left','v20_right']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,1000))
    dr.text((i*500+8,6),nm,fill=(255,255,0)); M.paste(im,(i*500,28))
M.save(f'{W}/checkV20_body.png')
print('done')
