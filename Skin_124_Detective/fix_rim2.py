import sys, json
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
W='/tmp/work_124/v2'
g=se.load_geometry(open('/tmp/slim/vmaff1.dff','rb').read())
uvm=se.UVMaps(g)
canvas=np.load(f'{W}/canvas_final3.npy').astype(np.float32)
orig=np.array(Image.open('/home/user/for-arena/Skin_124_Detective/124_vmaff1_2048.png').convert('RGB')).astype(np.float32)
LUM=np.array([0.299,0.587,0.114],np.float32)
Pt,_,Mt=uvm.raster_first([1,12,25,28])
up_c=(g.v[:,0].min()+g.v[:,0].max())/2; size=(g.v[:,0].max()-g.v[:,0].min())*1.05
box=(0.0,up_c,size)
W2,H2=1280,2560; sc=H2/box[2]
lum=canvas@LUM; tint=canvas[...,0]-canvas[...,2]; olum=orig@LUM; otint=orig[...,0]-orig[...,2]
skin_mask=Mt&(olum>100)&(otint>14)
def masked_fill(bad, known, label):
    work=canvas.copy(); kn=known.copy()
    for _ in range(400):
        kf=kn.astype(np.float32)
        num=cv2.blur(work*kf[...,None],(5,5)); den=cv2.blur(kf,(5,5))
        frontier=bad&~kn&(den>0.03)
        if not frontier.any(): break
        avg=np.zeros_like(work); avg[den>0.03]=num[den>0.03]/den[den>0.03][:,None]
        work[frontier]=avg[frontier]; kn|=frontier
        if kn[bad].all(): break
    canvas[bad]=work[bad]
    print(label,'bad',int(bad.sum()),'filled',int(kn[bad].sum()))

def locate(yaw, sx, sy, label):
    c,s=np.cos(yaw),np.sin(yaw)
    xrot=Pt[...,2]*c+Pt[...,1]*s
    SX=(xrot-box[0])*sc+W2/2; SY=H2/2-(Pt[...,0]-box[1])*sc
    hit=Mt&(np.abs(SX-sx)<16)&(np.abs(SY-sy)<34)
    ys,xs=np.where(hit)
    print(label,'texels',len(ys))
    if len(ys):
        print('  canvas mean',[round(float(x),1) for x in canvas[hit].mean(0)],'orig mean',[round(float(x),1) for x in orig[hit].mean(0)])
        print('  uv bbox rows',ys.min(),ys.max(),'cols',xs.min(),xs.max())
        print('  P up range',round(float(Pt[hit][:,0].min()),3),round(float(Pt[hit][:,0].max()),3),'dep',round(float(Pt[hit][:,1].min()),3),round(float(Pt[hit][:,1].max()),3),'lat',round(float(Pt[hit][:,2].min()),3),round(float(Pt[hit][:,2].max()),3))
    return hit

# side1 yaw=-pi/2 sliver at final-img (205,480) -> ss (410,960)
h1=locate(-np.pi/2,410,960,'side1')
# side2 yaw=+pi/2 sliver approx final-img (405,480) -> ss (810,960)
h2=locate(np.pi/2,810,960,'side2')
for hit in (h1,h2):
    if hit.any():
        dil=cv2.dilate(hit.astype(np.uint8),np.ones((31,31),np.uint8))>0
        bad=dil&Mt&(tint>2)&(lum>22)&(lum<115)&~skin_mask
        masked_fill(bad, Mt&~bad&(lum<62), 'rimloc')
        lum=canvas@LUM; tint=canvas[...,0]-canvas[...,2]
np.save(f'{W}/canvas_final4.npy',canvas)
Image.fromarray(np.clip(canvas,0,255).astype(np.uint8)).save(f'{W}/design_final.png')
T=np.clip(canvas,0,255).astype(np.uint8)
meta=json.load(open(f'{W}/parts.json')); HB=tuple(meta['HB'])
boxf=(0.0,(g.v[:,0].min()+g.v[:,0].max())/2,(g.v[:,0].max()-g.v[:,0].min())*1.05)
for nm,yaw in [('v12_front',0.0),('v12_back',np.pi),('v12_side',-np.pi/2),('v12_side2',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=900,H=900,box=HB,bg=(128,128,128))).save(f'{W}/v12_hf.png')
print('done')
