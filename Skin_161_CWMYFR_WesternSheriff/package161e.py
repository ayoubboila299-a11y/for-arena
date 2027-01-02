import sys, os, zipfile
sys.path.insert(0,'/home/user/for-arena')
import numpy as np
from PIL import Image, ImageDraw
import Skin_Discord_Bot.skinengine as se
se.SW,se.SH=2048,2048
W='/tmp/work_161'; OUT='/home/user/for-arena/Skin_161_CWMYFR_WesternSheriff'
g=se.load_geometry(open('/tmp/slim/cwmyfr.dff','rb').read())
canvas=np.load(f'{W}/canvas161_finalv8.npy').astype(np.float32)
T=np.clip(canvas,0,255).astype(np.uint8)
def R(Tx,yaw,Wd,Ht,box,name):
    Image.fromarray(se.render(g,Tx,yaw=yaw,W=Wd,H=Ht,box=box,bg=(128,128,128))).save(f'{W}/{name}.png')
R(T,-np.pi/2,700,700,(0.0,0.02,0.50),'f_handR')
R(T,0.0,700,700,(0.0,-0.35,0.72),'f_legs')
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
zipname=f'{OUT}/Skin_161_CWMYFR_WesternSheriff.zip'
os.remove(zipname)
with zipfile.ZipFile(zipname,'w',zipfile.ZIP_DEFLATED) as z:
    base='Skin_161_CWMYFR_WesternSheriff'
    for root,dirs,files in os.walk(OUT):
        for fn in files:
            if fn.endswith('.zip'): continue
            p=os.path.join(root,fn)
            z.write(p,os.path.join(base,os.path.relpath(p,OUT)))
print('preview+zip rebuilt',os.path.getsize(zipname))
