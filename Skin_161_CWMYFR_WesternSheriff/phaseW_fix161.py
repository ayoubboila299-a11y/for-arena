import sys, json
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image, ImageDraw
import Skin_Discord_Bot.skinengine as se
se.SW,se.SH=2048,2048
W='/tmp/work_161'; U=f'{W}/u'
g=se.load_geometry(open('/tmp/slim/cwmyfr.dff','rb').read()); uvm=se.UVMaps(g)
meta=json.load(open(f'{U}/zones.json'))
canvas=np.load(f'{W}/canvas161_finalv10.npy').astype(np.float32)
v8=np.load(f'{W}/canvas161_finalv8.npy').astype(np.float32)
# locate white patch texels via renderer raster (headF box)
yaw=0.0; Wd,Ht,ss=700,700,2; box=(0.0,0.74,0.50)
up,dep,lat=g.v[:,0],g.v[:,1],g.v[:,2]
c,s=np.cos(yaw),np.sin(yaw)
x=lat*c+dep*s; z=-lat*s+dep*c
W2,H2=Wd*ss,Ht*ss; sc=H2/box[2]
P=np.c_[(x-box[0])*sc+W2/2, H2/2-(up-box[1])*sc]
uv,ti,bc=se._raster(P,g.tri,W2,H2,z,g.uv)
x0,x1,y0,y1=333,370,586,620
sub=uv[y0*ss:y1*ss,x0*ss:x1*ss]; subt=ti[y0*ss:y1*ss,x0*ss:x1*ss]
m=subt>=0
us=((sub[...,0][m]%1)*2048-0.5); vs=((sub[...,1][m]%1)*2048-0.5)
xi=np.clip(np.round(us).astype(int),0,2047); yi=np.clip(np.round(vs).astype(int),0,2047)
patch=np.zeros((2048,2048),bool); patch[yi,xi]=True
patch=cv2.dilate(patch.astype(np.uint8),np.ones((3,3),np.uint8))>0
# only revert texels that are currently gray-ish in patch area
L=0.299*canvas[...,0]+0.587*canvas[...,1]+0.114*canvas[...,2]
chroma=canvas.max(2)-canvas.min(2)
rev=patch&(L>95)&(L<175)&(chroma<22)
print('patch texels:',int(patch.sum()),'reverted to v8:',int(rev.sum()))
canvas[rev]=v8[rev]
np.save(f'{W}/canvas161_finalv11.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design161_finalv11.png')
template=open('/home/user/for-arena/Skin_Discord_Bot/template144.bin','rb').read()
img=Image.fromarray(T)
txd=se.pack_txd(img,template,'CWMYFR'); dec=se.decode_txd(txd).astype(np.float32)
print(f'TXD2048 bytes={len(txd)} MAE={np.abs(dec-T.astype(np.float32)).mean():.2f}',flush=True)
img1024=img.resize((1024,1024),Image.LANCZOS)
txd1024=se.pack_txd(img1024,template,'CWMYFR'); dec1024=se.decode_txd(txd1024).astype(np.float32)
print(f'TXD1024 bytes={len(txd1024)} MAE={np.abs(dec1024-np.array(img1024).astype(np.float32)).mean():.2f}',flush=True)
open(f'{W}/txd2048_v11.bin','wb').write(txd); open(f'{W}/txd1024_v11.bin','wb').write(txd1024)
upv=g.v[:,0]; boxf=(0.0,(upv.min()+upv.max())/2,(upv.max()-upv.min())*1.05)
def R(Tx,yaw,Wd,Ht,box,name):
    Image.fromarray(se.render(g,Tx,yaw=yaw,W=Wd,H=Ht,box=box,bg=(128,128,128))).save(f'{W}/{name}.png')
R(T,0.0,640,1280,boxf,'g_front'); R(T,np.pi,640,1280,boxf,'g_back')
R(T,np.pi/2,640,1280,boxf,'g_left'); R(T,-np.pi/2,640,1280,boxf,'g_right')
R(T,0.0,700,700,(0.0,0.74,0.50),'g_headF')
R(T,np.pi/3,700,700,(0.0,0.74,0.50),'g_earL')
R(T,0.0,700,700,(0.0,0.42,0.85),'g_chest')
R(T,-np.pi/2,700,700,(0.0,0.02,0.50),'g_handR')
R(T,0.0,700,700,(0.0,-0.35,0.72),'g_legs')
R(T,0.0,700,700,(0.0,-0.78,0.42),'g_feet')
T256=cv2.resize(T,(256,256),interpolation=cv2.INTER_AREA)
R(T256,0.0,640,1280,boxf,'g_mip256')
R(dec.astype(np.uint8),0.0,640,1280,boxf,'g_dxtfront')
def thumb(name,w,h):
    im=Image.open(f'{W}/{name}.png').convert('RGB'); im.thumbnail((w,h)); return im
labels=[('g_front','FRONT 2048'),('g_back','BACK'),('g_left','LEFT'),('g_right','RIGHT'),
        ('g_headF','FACE/HEAD'),('g_earL','EAR/NECK'),('g_chest','CHEST/BADGE'),('g_handR','HAND'),
        ('g_legs','PANTS'),('g_feet','SHOES'),('g_mip256','FRONT @256 mip'),('g_dxtfront','FRONT DXT1-decoded')]
cw,chh=460,520
sheet=Image.new('RGB',(4*cw,3*chh),(30,30,30)); dr=ImageDraw.Draw(sheet)
for i,(nm,lb) in enumerate(labels):
    im=thumb(nm,cw-14,chh-34)
    x=(i%4)*cw+7; y=(i//4)*chh+26
    dr.text(((i%4)*cw+8,(i//4)*chh+8),lb,fill=(255,255,0))
    sheet.paste(im,(x,y))
sheet.save(f'{W}/preview_qa161_v11.jpg',quality=88)
print('QA sheet v11 saved',flush=True)
print('DONE')
