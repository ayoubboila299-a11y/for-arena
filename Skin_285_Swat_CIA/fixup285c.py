import sys
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
W='/tmp/work_285'
g=se.load_geometry(open('/tmp/slim/swat.dff','rb').read())
uvm=se.UVMaps(g)
canvas=np.load(f'{W}/canvas285e.npy').astype(np.float32)
def islm(ids):
    m=np.zeros((2048,2048),bool)
    for i in ids:
        _,_,M=uvm.raster_first([i]); m|=M
    return m
allmask=islm(list(range(68)))
R,G,B=canvas[...,0],canvas[...,1],canvas[...,2]
# 1) loose warm pass
warm=allmask&(R>38)&(R>B+8)&(R>G+2)
print('loose warm texels',int(warm.sum()))
dist=cv2.distanceTransform(warm.astype(np.uint8),cv2.DIST_L2,5)
al=np.clip(dist/2.5,0,1)
tgt=np.array([19,19,21],np.float32)
canvas[warm]=canvas[warm]*(1-al[warm][:,None])+tgt*al[warm][:,None]
# 2) finger footprint paint
cen=g.v[g.tri].mean(1)
hand=set(np.where((cen[:,0]<0.08)&(np.abs(cen[:,2])>0.24))[0].tolist())
finger_isl=[30,31,32,33,36,37,38,39]
for isl in finger_isl:
    hand|=set(np.where(g.isl==isl)[0].tolist())
print('finger tris',len(hand))
pmask=np.zeros((2048,2048),np.uint8)
n=12
bary=[]
for i in range(n+1):
    for j in range(n+1-i):
        bary.append((i/n,j/n,1-i/n-j/n))
bary=np.array(bary,np.float32)
for k in hand:
    uv=g.uv[g.tri[k]]  # 3x2
    pts=bary@uv
    tx=((pts[:,0]%1)*2047).round().astype(int); ty=((pts[:,1]%1)*2047).round().astype(int)
    for x,y in zip(tx,ty):
        cv2.circle(pmask,(int(x),int(y)),4,1,-1)
pm=pmask>0
print('finger paint texels',int(pm.sum()),'mean before',canvas[pm].mean(0).round(1))
dist=cv2.distanceTransform(pm.astype(np.uint8),cv2.DIST_L2,5)
al=np.clip(dist/2.0,0,1)
tgt2=np.array([20,20,22],np.float32)
canvas[pm]=canvas[pm]*(1-al[pm][:,None])+tgt2*al[pm][:,None]
print('mean after',canvas[pm].mean(0).round(1))
# diagnostic: islands with tiny masks
for isl in range(68):
    mm=islm([isl])
    if mm.sum()<300:
        print(f'  tiny island {isl}: {int(mm.sum())} texels, tris={int((g.isl==isl).sum())}')
np.save(f'{W}/canvas285f.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design285f.png')
HB=(0.0,0.74,0.32)
boxf=(0.0,(g.v[:,0].min()+g.v[:,0].max())/2,(g.v[:,0].max()-g.v[:,0].min())*1.05)
for nm,yaw in [('f_front',0.0),('f_back',np.pi),('f_left',-np.pi/2),('f_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
for nm,yaw in [('fh2_front',0.0),('fh2_back',np.pi),('fh2_left',-np.pi/2),('fh2_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=900,H=900,box=HB,bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=900,H=900,box=(0.0,-0.47,1.08),bg=(128,128,128))).save(f'{W}/f_legs.png')
print('done')
