import sys, os, shutil, zipfile
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
se.VIEW=1254
W='/tmp/work_285'
PKG='/home/user/for-arena/Skin_285_Swat_CIA'
os.makedirs(f'{PKG}/1024',exist_ok=True)
g=se.load_geometry(open('/tmp/slim/swat.dff','rb').read())
uvm=se.UVMaps(g)
canvas=np.load(f'{W}/canvas285h.npy').astype(np.float32)
# final smoothing on island45 eye band
P,Nn,M=uvm.raster_first([45])
up=np.zeros((2048,2048),np.float32); up[M]=P[M,0]
band=M&(up>0.64)
blur=cv2.blur(canvas,(5,5))
dist=cv2.distanceTransform(band.astype(np.uint8),cv2.DIST_L2,5)
al=(np.clip(dist/3.0,0,1)*0.5)
canvas[band]=canvas[band]*(1-al[band][:,None])+blur[band]*al[band][:,None]
np.save(f'{W}/canvas285_final.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
img=Image.fromarray(T)
img.save(f'{PKG}/285_swat_2048.png')
template=open('/home/user/for-arena/Skin_Discord_Bot/template144.bin','rb').read()
txd=se.pack_txd(img,template,'swat')
open(f'{PKG}/swat.txd','wb').write(txd)
print('txd2048',len(txd),'(expect 2796384)')
img1024=img.resize((1024,1024),Image.LANCZOS)
txd1024=se.pack_txd(img1024,template,'swat')
open(f'{PKG}/1024/swat.txd','wb').write(txd1024)
print('txd1024',len(txd1024),'(expect 699232)')
sheet=se.preview_sheet(g,T)
sheet.save(f'{PKG}/preview.jpg',quality=90)
print('preview',sheet.size)
for s in ['assemble285b.py','rectify285.py','fixup285.py','fixup285b.py','fixup285c.py','fixup285d.py','fixup285e.py','package285.py']:
    p=f'{W}/{s}'
    if os.path.exists(p): shutil.copy(p,f'{PKG}/{s}'); print('copied',s)
with zipfile.ZipFile(f'{PKG}/Skin_285_Swat_CIA.zip','w',zipfile.ZIP_DEFLATED) as z:
    z.write(f'{PKG}/swat.txd','swat.txd')
    z.write(f'{PKG}/1024/swat.txd','1024/swat.txd')
    z.write(f'{PKG}/285_swat_2048.png','285_swat_2048.png')
    z.write(f'{PKG}/preview.jpg','preview.jpg')
print('zip',os.path.getsize(f'{PKG}/Skin_285_Swat_CIA.zip'))
# verify round-trip: decode packed txd and render front
dec=se.decode_txd(open(f'{PKG}/swat.txd','rb').read())
print('decoded packed txd shape',dec.shape if hasattr(dec,'shape') else type(dec))
