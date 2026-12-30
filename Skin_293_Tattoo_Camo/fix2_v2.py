import sys; sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
g=se.load_geometry(open('/tmp/slim/ogloc.dff','rb').read())
uvm=se.UVMaps(g)
canvas=np.load('/tmp/work_293/v2/canvas_final2.npy')
def blacken(M, base=(17.,17.,19.), lo=0.65, hi=260.):
    lum=canvas[M].mean(1)
    canvas[M]=np.array(base)*(lo+lum/hi)[:,None]
# waistband: legs top + pelvis + torso bottom, keep buckle (front center)
for i in [34,35,36,37,41,5]:
    P,N,M=uvm.raster_first([i])
    m=M&(P[...,0]>=-0.03)&(P[...,0]<=0.045)&~((np.abs(P[...,2])<0.050)&(P[...,1]>0.07))
    blacken(m, base=(16.,15.,14.))
    print('waist',i,int(m.sum()))
# sleeve tops on arm islands
for i in [0,11]:
    P,N,M=uvm.raster_first([i])
    uv=P[...,0][M]; thr=uv.min()+0.68*(uv.max()-uv.min())
    m=M&(P[...,0]>thr)
    blacken(m)
    print('sleeve',i,int(m.sum()),'thr',round(float(thr),3))
# torso shoulder sides
P5,N5,M5=uvm.raster_first([5])
m=M5&(np.abs(P5[...,2])>0.125)&(P5[...,0]>0.43)
blacken(m)
print('torso shoulder',int(m.sum()))
np.save('/tmp/work_293/v2/canvas_final2.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
se.preview_sheet(g,T).save('/tmp/work_293/v2/v2_sheet.png')
print('done')
