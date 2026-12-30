import sys; sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
g=se.load_geometry(open('/tmp/slim/ogloc.dff','rb').read())
uvm=se.UVMaps(g)
canvas=np.load('/tmp/work_293/v2/canvas_final2.npy')
base=np.array(Image.open('/home/user/for-arena/Skin_293_Tank_Jeans/293_ogloc_2048.png').convert('RGB')).astype(np.float32)
target=np.zeros((2048,2048),bool)
for i in [0,1,2,3,4,5,6,11,34,35,36,37,41]:
    P,N,M=uvm.raster_first([i]); target|=M
eq=np.all(canvas==base,axis=2)&target
print('uncovered texels:', int(eq.sum()))
for sigma in [1.5,3,6,12,24,48]:
    b=cv2.GaussianBlur(canvas,(0,0),sigma)
    canvas[eq]=b[eq]
# shoulder caps: black fabric where normal points up
for i in [0,11,5]:
    P,N,M=uvm.raster_first([i])
    m=M&(N[...,0]>0.45)&(P[...,0]>0.40)
    lum=canvas[m].mean(1)
    canvas[m]=np.array([17.,17.,19.])*(0.7+lum/300.)[:,None]
    print('shouldercap',i,int(m.sum()))
# shirt hem band over belt
P5,N5,M5=uvm.raster_first([5])
hem=M5&(P5[...,0]>=0.050)&(P5[...,0]<=0.090)
lum=canvas[hem].mean(1)
canvas[hem]=np.array([17.,17.,19.])*(0.65+lum/260.)[:,None]
print('hem',int(hem.sum()))
np.save('/tmp/work_293/v2/canvas_final2.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
se.preview_sheet(g,T).save('/tmp/work_293/v2/v2_sheet.png')
hb=se.part_box(g,[24,25,26,27,28,29,30,31,33,42],pad=1.3)
Image.fromarray(se.render(g,T,yaw=0.0,W=640,H=640,box=hb,bg=(70,68,66))).save('/tmp/work_293/v2/v2_hf.png')
print('done')
