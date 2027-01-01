import sys, json
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
W='/tmp/work_124/v2'
g=se.load_geometry(open('/tmp/slim/vmaff1.dff','rb').read())
uvm=se.UVMaps(g)
canvas=np.load(f'{W}/canvas_final6.npy').astype(np.float32)
fresh=np.load(f'{W}/canvas_final.npy').astype(np.float32)
orig=np.array(Image.open('/home/user/for-arena/Skin_124_Detective/124_vmaff1_2048.png').convert('RGB')).astype(np.float32)
LUM=np.array([0.299,0.587,0.114],np.float32)
Pt,_,Mt=uvm.raster_first([1,12,25,28])
lum=canvas@LUM; tint=canvas[...,0]-canvas[...,2]
flum=fresh@LUM
# restore neckline skin darkened by earlier fixes
restore=Mt&(flum>100)&(lum<75)
print('restore neckline texels',int(restore.sum()))
canvas[restore]=fresh[restore]
lum=canvas@LUM; tint=canvas[...,0]-canvas[...,2]
def masked_fill(bad, known, label):
    work=canvas.copy(); kn=known.copy()
    for _ in range(500):
        kf=kn.astype(np.float32)
        num=cv2.blur(work*kf[...,None],(5,5)); den=cv2.blur(kf,(5,5))
        frontier=bad&~kn&(den>0.03)
        if not frontier.any(): break
        avg=np.zeros_like(work); avg[den>0.03]=num[den>0.03]/den[den>0.03][:,None]
        work[frontier]=avg[frontier]; kn|=frontier
        if kn[bad].all(): break
    canvas[bad]=work[bad]
    print(label,'bad',int(bad.sum()),'filled',int(kn[bad].sum()),'bad tint mean',round(float(tint[bad].mean()),1) if bad.any() else 0)
# UV rects at island1 side edges + tri544/519 bboxes
rect=np.zeros((2048,2048),bool)
rect[950:1155,1035:1075]=True
rect[950:1155,18:48]=True
rect[1035:1175,700:1075]=True
rect[1035:1170,330:545]=True
bad=rect&Mt&(tint>3)&(lum>16)&(lum<110)
masked_fill(bad, Mt&~bad&(lum<62), 'rim-rects')
np.save(f'{W}/canvas_final7.npy',canvas)
Image.fromarray(np.clip(canvas,0,255).astype(np.uint8)).save(f'{W}/design_final.png')
T=np.clip(canvas,0,255).astype(np.uint8)
meta=json.load(open(f'{W}/parts.json')); HB=tuple(meta['HB'])
boxf=(0.0,(g.v[:,0].min()+g.v[:,0].max())/2,(g.v[:,0].max()-g.v[:,0].min())*1.05)
for nm,yaw in [('v15_front',0.0),('v15_back',np.pi),('v15_side',-np.pi/2),('v15_side2',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=900,H=900,box=HB,bg=(128,128,128))).save(f'{W}/v15_hf.png')
print('done')
