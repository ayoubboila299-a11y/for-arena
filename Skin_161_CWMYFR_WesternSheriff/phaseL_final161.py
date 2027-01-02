import sys, json
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image, ImageDraw
import Skin_Discord_Bot.skinengine as se
se.SW,se.SH=2048,2048
W='/tmp/work_161'; U=f'{W}/u'
g=se.load_geometry(open('/tmp/slim/cwmyfr.dff','rb').read()); uvm=se.UVMaps(g)
orig=np.load(f'{W}/canvas161nc.npy').astype(np.float32)
canvas=np.load(f'{W}/canvas161_finalv5.npy').astype(np.float32)
def lum_of(c): return (0.299*c[...,0]+0.587*c[...,1]+0.114*c[...,2])
blum=lum_of(cv2.blur(orig,(21,21))); shade=np.clip((blum-35)/170.0,0,1)
v=(30+26*shade).astype(np.float32); shirtD=np.stack([v,v,v*1.02],2)
L=lum_of(canvas)
_,_,M=uvm.raster_first([0,6,7,8,11,12])
ex=np.zeros((2048,2048),bool); ex[840:895,800:935]=True; ex[620:850,440:690]=True
_,_,M8=uvm.raster_first([8]); ex|=M8
gold2=M&(L>115)&((canvas[...,0]-canvas[...,2])>32)&(canvas[...,0]>115)&~ex
print('speck gold texels reverted to shirtD:',int(gold2.sum()),flush=True)
canvas[gold2]=shirtD[gold2]
np.save(f'{W}/canvas161_finalv6.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design161_finalv6.png')
template=open('/home/user/for-arena/Skin_Discord_Bot/template144.bin','rb').read()
img=Image.fromarray(T)
txd=se.pack_txd(img,template,'CWMYFR')
dec=se.decode_txd(txd).astype(np.float32)
print(f'TXD2048 bytes={len(txd)} MAE={np.abs(dec-T.astype(np.float32)).mean():.2f}',flush=True)
img1024=img.resize((1024,1024),Image.LANCZOS)
txd1024=se.pack_txd(img1024,template,'CWMYFR')
dec1024=se.decode_txd(txd1024).astype(np.float32)
print(f'TXD1024 bytes={len(txd1024)} MAE={np.abs(dec1024-np.array(img1024).astype(np.float32)).mean():.2f}',flush=True)
open(f'{W}/txd2048_v6.bin','wb').write(txd); open(f'{W}/txd1024_v6.bin','wb').write(txd1024)
upv=g.v[:,0]; boxf=(0.0,(upv.min()+upv.max())/2,(upv.max()-upv.min())*1.05)
def R(Tx,yaw,Wd,Ht,box,name):
    Image.fromarray(se.render(g,Tx,yaw=yaw,W=Wd,H=Ht,box=box,bg=(128,128,128))).save(f'{W}/{name}.png')
R(T,0.0,640,1280,boxf,'f_front')
R(T,0.0,700,700,(0.0,0.74,0.50),'f_headF')
R(T,0.0,700,700,(0.0,0.42,0.85),'f_chest')
T256=cv2.resize(T,(256,256),interpolation=cv2.INTER_AREA)
R(T256,0.0,640,1280,boxf,'f_mip256')
R(dec.astype(np.uint8),0.0,640,1280,boxf,'f_dxtfront')
def thumb(name,w,h):
    im=Image.open(f'{W}/{name}.png').convert('RGB'); im.thumbnail((w,h)); return im
labels=[('f_front','FRONT 2048'),('f_back','BACK'),('f_left','LEFT'),('f_right','RIGHT'),
        ('f_headF','FACE/HEAD'),('f_earL','EAR/NECK'),('f_chest','CHEST/BADGE'),('f_handR','HAND'),
        ('f_legs','PANTS'),('f_feet','SHOES'),('f_mip256','FRONT @256 mip'),('f_dxtfront','FRONT DXT1-decoded')]
cw,chh=460,520
sheet=Image.new('RGB',(4*cw,3*chh),(30,30,30)); dr=ImageDraw.Draw(sheet)
for i,(nm,lb) in enumerate(labels):
    im=thumb(nm,cw-14,chh-34)
    x=(i%4)*cw+7; y=(i//4)*chh+26
    dr.text(((i%4)*cw+8,(i//4)*chh+8),lb,fill=(255,255,0))
    sheet.paste(im,(x,y))
sheet.save(f'{W}/preview_qa161.jpg',quality=88)
print('QA sheet rebuilt',flush=True)
print('DONE')
