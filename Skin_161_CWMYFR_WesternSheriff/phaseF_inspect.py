import sys, os, json
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image, ImageDraw
import Skin_Discord_Bot.skinengine as se
se.SW,se.SH=2048,2048
W='/tmp/work_161'; U=f'{W}/u'; os.makedirs(U,exist_ok=True)
g=se.load_geometry(open('/tmp/slim/cwmyfr.dff','rb').read()); uvm=se.UVMaps(g)
orig=np.load(f'{W}/canvas161nc.npy').astype(np.float32)
lines=[]
def log(s): print(s,flush=True); lines.append(s)
log(f'DFF cwmyfr: {len(g.v)} verts, {len(g.tri)} faces, materials=1 island count={len(set(g.isl.tolist()))}')
# per-island stats
Pall={}
for i in range(36):
    P,Nn,M=uvm.raster_first([i])
    if M.sum()==0:
        log(f'isl{i}: 0 texels (degenerate UV)'); continue
    pv=P[M]; Pall[i]=M
    log(f'isl{i}: {int((g.isl==i).sum())}f texels={int(M.sum())} up[{pv[:,0].min():.2f},{pv[:,0].max():.2f}] dep[{pv[:,1].min():.2f},{pv[:,1].max():.2f}] lat[{pv[:,2].min():.2f},{pv[:,2].max():.2f}]')
# shared texels (mirrored pairs)
for a,b,nm in [(13,14,'arms'),(22,23,'boots'),(11,12,'sleeves')]:
    if a in Pall and b in Pall:
        log(f'SHARED {nm}: isl{a}∩isl{b} = {int((Pall[a]&Pall[b]).sum())} texels (mirrored UV)')
open(f'{U}/inspect.txt','w').write('\n'.join(lines))
# headAll union crop
def zone(ids,cond):
    P,Nn,M=uvm.raster_first(ids)
    return M & cond(P[...,0],P[...,1],P[...,2])
meta=json.load(open(f'{U}/zones.json'))
def savezone(name,M):
    ys,xs=np.where(M); y0,y1,x0,x1=int(ys.min()),int(ys.max()),int(xs.min()),int(xs.max())
    h,w=y1-y0+1,x1-x0+1; S=max(h,w); py,px=(S-h)//2,(S-w)//2
    crop=np.tile(np.array([125,125,125],np.float32),(S,S,1))
    sub=M[y0:y1+1,x0:x1+1]; crop[py:py+h,px:px+w][sub]=orig[y0:y1+1,x0:x1+1][sub]
    mc=np.zeros((S,S),np.float32); mc[py:py+h,px:px+w]=sub
    Image.fromarray(np.clip(crop,0,255).astype(np.uint8)).save(f'{U}/{name}_crop.png')
    Image.fromarray((mc*255).astype(np.uint8)).save(f'{U}/{name}_mask.png')
    meta[name]={'bbox':[x0,y0,x1,y1],'pad':[px,py],'S':int(S),'texels':int(M.sum())}
    print(name,int(M.sum()),'S',S,flush=True)
savezone('headAll',zone([10,2,21,26],lambda u,d,l:np.ones_like(u,dtype=bool)))
json.dump(meta,open(f'{U}/zones.json','w'),indent=1)
print('inspect done')
