import sys, os, shutil, zipfile
sys.path.insert(0,'/home/user/for-arena')
import numpy as np
from PIL import Image
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
se.VIEW = 1024
W='/tmp/work_161'
PKG='/home/user/for-arena/Skin_161_CWMYFR_WesternSheriff'
os.makedirs(f'{PKG}/1024',exist_ok=True)
g=se.load_geometry(open('/tmp/slim/cwmyfr.dff','rb').read())
T=np.clip(np.load(f'{W}/canvas161_uv5.npy'),0,255).astype(np.uint8)
img=Image.fromarray(T)
img.save(f'{PKG}/161_cwmyfr_2048.png')
template=open('/home/user/for-arena/Skin_Discord_Bot/template144.bin','rb').read()
txd=se.pack_txd(img,template,'CWMYFR')
open(f'{PKG}/cwmyfr.txd','wb').write(txd)
print('txd2048',len(txd),'(expect 2796384)')
img1024=img.resize((1024,1024),Image.LANCZOS)
txd1024=se.pack_txd(img1024,template,'CWMYFR')
open(f'{PKG}/1024/cwmyfr.txd','wb').write(txd1024)
print('txd1024',len(txd1024),'(expect 699232)')
dec=se.decode_txd(txd)
print('roundtrip',dec.shape if hasattr(dec,'shape') else type(dec))
up=g.v[:,0]
FB=(0.0,(up.min()+up.max())/2,(up.max()-up.min())*1.02)
BG=(70,68,66)
fs=se.render(g,T,0,480,960,FB,ss=2,bg=BG)
bs=se.render(g,T,np.pi,480,960,FB,ss=2,bg=BG)
ss=se.render(g,T,-np.pi/2,480,960,FB,ss=2,bg=BG)
hd=se.render(g,T,0,720,640,(0.0,0.70,0.52),ss=2,bg=BG)
ft=se.render(g,T,0,720,640,(0.0,-0.88,0.52),ss=2,bg=BG)
sheet=np.vstack([np.hstack([fs,bs,ss]),np.hstack([hd,ft])])
Image.fromarray(sheet).save(f'{PKG}/preview.jpg',quality=90)
print('preview',sheet.shape)
for s in ['design161b.py','design161c.py','design161d.py','design161e.py','design161f.py','design161g.py','design161h.py','package161.py','phaseA_uvzones.py','phaseC_composite.py','phaseD_uv2fix.py','phaseE_uv3.py','package161b.py']:
    p=f'{W}/{s}'
    if os.path.exists(p): shutil.copy(p,f'{PKG}/{s}'); print('copied',s)
with zipfile.ZipFile(f'{PKG}/Skin_161_CWMYFR_WesternSheriff.zip','w',zipfile.ZIP_DEFLATED) as z:
    z.write(f'{PKG}/cwmyfr.txd','cwmyfr.txd')
    z.write(f'{PKG}/1024/cwmyfr.txd','1024/cwmyfr.txd')
    z.write(f'{PKG}/161_cwmyfr_2048.png','161_cwmyfr_2048.png')
    z.write(f'{PKG}/preview.jpg','preview.jpg')
print('zip',os.path.getsize(f'{PKG}/Skin_161_CWMYFR_WesternSheriff.zip'))
