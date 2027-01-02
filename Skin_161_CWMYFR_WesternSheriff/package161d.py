import sys, os, shutil, zipfile
sys.path.insert(0,'/home/user/for-arena')
import numpy as np
from PIL import Image, ImageDraw
import Skin_Discord_Bot.skinengine as se
se.SW,se.SH=2048,2048
W='/tmp/work_161'
OUT='/home/user/for-arena/Skin_161_CWMYFR_WesternSheriff'
g=se.load_geometry(open('/tmp/slim/cwmyfr.dff','rb').read())
canvas=np.load(f'{W}/canvas161_finalv8.npy').astype(np.float32)
T=np.clip(canvas,0,255).astype(np.uint8)
os.makedirs(f'{OUT}/1024',exist_ok=True)
shutil.copy(f'{W}/txd2048_v8.bin',f'{OUT}/cwmyfr.txd')
shutil.copy(f'{W}/txd1024_v8.bin',f'{OUT}/1024/cwmyfr.txd')
Image.fromarray(T).save(f'{OUT}/161_cwmyfr_2048.png')
print('TXD2048',os.path.getsize(f'{OUT}/cwmyfr.txd'),'TXD1024',os.path.getsize(f'{OUT}/1024/cwmyfr.txd'))
upv=g.v[:,0]; boxf=(0.0,(upv.min()+upv.max())/2,(upv.max()-upv.min())*1.05)
def R(Tx,yaw,Wd,Ht,box,name):
    Image.fromarray(se.render(g,Tx,yaw=yaw,W=Wd,H=Ht,box=box,bg=(128,128,128))).save(f'{W}/{name}.png')
R(T,0.0,640,1280,boxf,'f_front'); R(T,np.pi,640,1280,boxf,'f_back')
R(T,np.pi/2,640,1280,boxf,'f_left'); R(T,-np.pi/2,640,1280,boxf,'f_right')
R(T,0.0,700,700,(0.0,0.74,0.50),'f_headF')
R(T,np.pi/3,700,700,(0.0,0.74,0.50),'f_earL')
R(T,0.0,700,700,(0.0,0.42,0.85),'f_chest')
R(T,-np.pi/4,700,700,(0.0,0.30,0.55),'f_handR')
R(T,0.0,700,700,(0.0,0.05,0.62),'f_legs')
R(T,0.0,700,700,(0.0,-0.78,0.42),'f_feet')
T256=cv2.resize(T,(256,256),interpolation=cv2.INTER_AREA) if False else None
import cv2 as _cv2
T256=_cv2.resize(T,(256,256),interpolation=_cv2.INTER_AREA)
R(T256,0.0,640,1280,boxf,'f_mip256')
dec=se.decode_txd(open(f'{W}/txd2048_v8.bin','rb').read()).astype(np.uint8)
R(dec,0.0,640,1280,boxf,'f_dxtfront')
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
sheet.save(f'{OUT}/preview.jpg',quality=88)
print('preview.jpg',sheet.size)
for s in ['phaseJ_final161.py','phaseK_final161.py','phaseL_final161.py','phaseM_final161.py','phaseR_good2.py','phaseS_final161.py','package161d.py']:
    shutil.copy(f'{W}/{s}',f'{OUT}/{s}')
zipname=f'{OUT}/Skin_161_CWMYFR_WesternSheriff.zip'
if os.path.exists(zipname): os.remove(zipname)
with zipfile.ZipFile(zipname,'w',zipfile.ZIP_DEFLATED) as z:
    base='Skin_161_CWMYFR_WesternSheriff'
    for root,dirs,files in os.walk(OUT):
        if '1024' in dirs and root==OUT: pass
        for fn in files:
            if fn.endswith('.zip'): continue
            p=os.path.join(root,fn)
            z.write(p,os.path.join(base,os.path.relpath(p,OUT)))
print('zip',os.path.getsize(zipname))
print('DONE')
