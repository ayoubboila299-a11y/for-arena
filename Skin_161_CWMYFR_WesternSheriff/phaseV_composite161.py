import sys, json, os
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image, ImageDraw
import Skin_Discord_Bot.skinengine as se
se.SW,se.SH=2048,2048
W='/tmp/work_161'; U=f'{W}/u'; U2=f'{W}/u2'
g=se.load_geometry(open('/tmp/slim/cwmyfr.dff','rb').read()); uvm=se.UVMaps(g)
meta=json.load(open(f'{U}/zones.json'))
v8=np.load(f'{W}/canvas161_finalv8.npy').astype(np.float32)
v7=np.load(f'{W}/canvas161_finalv7.npy').astype(np.float32)
canvas=v8.copy()
def lum_of(c): return (0.299*c[...,0]+0.587*c[...,1]+0.114*c[...,2])
def zone_mask(name):
    m=meta[name]; x0,y0,x1,y1=m['bbox']; px,py=m['pad']; h,w=y1-y0+1,x1-x0+1
    mm=np.array(Image.open(f'{U}/{name}_mask.png'))>127
    M=np.zeros((2048,2048),bool); M[y0:y1+1,x0:x1+1]=mm[py:py+h,px:px+w]
    return M,m
def composite(name,genpath):
    M,m=zone_mask(name); x0,y0,x1,y1=m['bbox']; px,py=m['pad']; S=m['S']
    gen=np.array(Image.open(genpath).convert('RGB')).astype(np.float32)
    if gen.shape[0]!=S: gen=cv2.resize(gen,(S,S),interpolation=cv2.INTER_LANCZOS4)
    piece=gen[py:py+(y1-y0+1),px:px+(x1-x0+1)]
    sub=canvas[y0:y1+1,x0:x1+1]; zm=M[y0:y1+1,x0:x1+1]
    sub[zm]=piece[zm]; canvas[y0:y1+1,x0:x1+1]=sub
    print(f'composited {name} from {os.path.basename(genpath)} texels={int(zm.sum())}',flush=True)
    return M
# choices set after QC of gen2 files
CHOICE={
 'headAll': f'{U2}/gen2_headAll.png' if os.path.exists(f'{U2}/gen2_headAll.png') else f'{U2}/gen_headAll.png',
 'torsoF':  f'{U2}/gen2_torsoF.png'  if os.path.exists(f'{U2}/gen2_torsoF.png')  else f'{U2}/gen_torsoF.png',
 'torsoB':  f'{U2}/gen2_torsoB.png'  if os.path.exists(f'{U2}/gen2_torsoB.png')  else None,
 'sleeveL': f'{U2}/gen_sleeveL.png',
 'armL':    f'{U2}/gen2_armL.png'    if os.path.exists(f'{U2}/gen2_armL.png')    else None,
 'jeansAll':f'{U2}/gen2_jeansAll.png'if os.path.exists(f'{U2}/gen2_jeansAll.png')else None,
 'hat':     f'{U2}/gen_hat.png',
 'bootL':   f'{U2}/gen2_bootL.png'   if os.path.exists(f'{U2}/gen2_bootL.png')   else None,
}
BOUNDED={'hat'}  # restore 2px boundary from v8 (fringe)
for name,path in CHOICE.items():
    if path is None: print(f'skip {name} (no accepted gen yet)'); continue
    M=composite(name,path)
    if name in BOUNDED:
        er=cv2.erode(M.astype(np.uint8),np.ones((5,5),np.uint8))>0
        bnd=M&~er; canvas[bnd]=v8[bnd]
        print(f' {name}: boundary {int(bnd.sum())} texels restored from v8')
    if name=='headAll':
        # restore tiny top islands (isl21 mouth, isl2, isl26) from v8
        for isl in (21,2,26):
            _,_,Mi=uvm.raster_first([isl]); canvas[Mi]=v8[Mi]
        print(' headAll top islands restored from v8')
    if name=='torsoF':
        # plaid-chroma revert inside torsoF zone: magenta-ish gen texels -> v8
        sub=canvas.copy()
        plaid=M&(canvas[...,0]-canvas[...,1]>35)&(canvas[...,2]-canvas[...,1]>15)&(canvas[...,0]>80)
        canvas[plaid]=v8[plaid]
        print(f' torsoF plaid-reverted texels: {int(plaid.sum())}')
# --- restore pocket bbox + chain region from v7, then paste fresh AI badge/chain ---
canvas[675:766,740:931]=v7[675:766,740:931]
MF,_=zone_mask('torsoF')
chainreg=np.zeros((2048,2048),bool); chainreg[620:851,440:691]=True
cmask0=chainreg&MF
canvas[cmask0]=v7[cmask0]
SAFE=np.load(f'{U}/safeFL.npy')
# badge sprite
bg=np.array(Image.open(f'{U2}/gen_badge.png').convert('RGB')).astype(np.float32)
bL=lum_of(bg); bsel=(bL>120)&((bg[...,0]-bg[...,2])>40)
bys,bxs=np.where(bsel)
sprite=bg[bys.min():bys.max()+1,bxs.min():bxs.max()+1]; sm=bsel[bys.min():bys.max()+1,bxs.min():bxs.max()+1]
TX0,TX1,TY0,TY1=753,917,687,753; tw,th=TX1-TX0+1,TY1-TY0+1
sprite_r=cv2.resize(np.clip(sprite,0,255),(tw,th),interpolation=cv2.INTER_LANCZOS4)
sm_r=cv2.resize(sm.astype(np.uint8),(tw,th),interpolation=cv2.INTER_NEAREST)>0
tgt=SAFE[TY0:TY1+1,TX0:TX1+1]; paste=sm_r&tgt
sub=canvas[TY0:TY1+1,TX0:TX1+1]; sub[paste]=sprite_r[paste]
dil=cv2.dilate(paste.astype(np.uint8),np.ones((5,5),np.uint8))>0
ring=dil&tgt&~paste; sub[ring]=np.array([70.,54.,22.])
canvas[TY0:TY1+1,TX0:TX1+1]=sub
print(f'badge pasted {int(paste.sum())} ring {int(ring.sum())}',flush=True)
# chain: old gold mask from uv4 in chain region; sample gen_chain with nearest-gold fill
L7c=lum_of(v7)
oldchain=chainreg&MF&(L7c>105)&((v7[...,0]-v7[...,2])>28)&(v7[...,0]>105)
print('old chain mask texels:',int(oldchain.sum()))
cg=np.array(Image.open(f'{U2}/gen_chain.png').convert('RGB')).astype(np.float32)
cL=lum_of(cg); gsel=(cL>120)&((cg[...,0]-cg[...,2])>40)
cys,cxs=np.where(gsel)
cx0,cx1,cy0,cy1=cxs.min(),cxs.max(),cys.min(),cys.max()
gsub=gsel[cy0:cy1+1,cx0:cx1+1]; img_sub=cg[cy0:cy1+1,cx0:cx1+1]
import scipy.ndimage as ni
idx=ni.distance_transform_edt(~gsub,return_indices=True)[1]
filled=img_sub.copy()
ysg,xsg=np.where(~gsub)
filled[ysg,xsg]=img_sub[idx[0][ysg,xsg],idx[1][ysg,xsg]]
oys,oxs=np.where(oldchain)
hx0,hx1,hy0,hy1=oxs.min(),oxs.max(),oys.min(),oys.max()
rw,rh=hx1-hx0+1,hy1-hy0+1
filled_r=cv2.resize(np.clip(filled,0,255),(rw,rh),interpolation=cv2.INTER_LANCZOS4)
canvas[hy0:hy1+1,hx0:hx1+1][oldchain[hy0:hy1+1,hx0:hx1+1]]=filled_r[oldchain[hy0:hy1+1,hx0:hx1+1]]
print(f'chain pasted onto {int(oldchain.sum())} texels, bbox x[{hx0},{hx1}] y[{hy0},{hy1}]',flush=True)
# --- tone check: head skin vs arm skin via 3D-gated texels ---
def zmask_flat(name):
    return zone_mask(name)[0]
MH=zmask_flat('headAll'); MA=zmask_flat('armL')
_,P_h,_m = uvm.raster_first([10,2,21,26])
Lum=lum_of(canvas)
face=MH&(P_h[...,0]>0.60)&(P_h[...,0]<0.80)&(P_h[...,1]>0.03)
neck=MH&(P_h[...,0]>0.50)&(P_h[...,0]<0.62)&(P_h[...,1]>0.0)
_,P_a,_m2 = uvm.raster_first([13,14])
arm=MA&(P_a[...,0]>-0.10)&(P_a[...,0]<0.30)
def meanlum(m): return float(Lum[m].mean()) if m.sum()>50 else float('nan')
print('tone means: face',round(meanlum(face),1),'neck',round(meanlum(neck),1),'armHand',round(meanlum(arm),1),flush=True)
# save + pack + renders
np.save(f'{W}/canvas161_finalv10.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design161_finalv10.png')
template=open('/home/user/for-arena/Skin_Discord_Bot/template144.bin','rb').read()
img=Image.fromarray(T)
txd=se.pack_txd(img,template,'CWMYFR'); dec=se.decode_txd(txd).astype(np.float32)
print(f'TXD2048 bytes={len(txd)} MAE={np.abs(dec-T.astype(np.float32)).mean():.2f}',flush=True)
img1024=img.resize((1024,1024),Image.LANCZOS)
txd1024=se.pack_txd(img1024,template,'CWMYFR'); dec1024=se.decode_txd(txd1024).astype(np.float32)
print(f'TXD1024 bytes={len(txd1024)} MAE={np.abs(dec1024-np.array(img1024).astype(np.float32)).mean():.2f}',flush=True)
open(f'{W}/txd2048_v10.bin','wb').write(txd); open(f'{W}/txd1024_v10.bin','wb').write(txd1024)
upv=g.v[:,0]; boxf=(0.0,(upv.min()+upv.max())/2,(upv.max()-upv.min())*1.05)
def R(Tx,yaw,Wd,Ht,box,name):
    Image.fromarray(se.render(g,Tx,yaw=yaw,W=Wd,H=Ht,box=box,bg=(128,128,128))).save(f'{W}/{name}.png')
R(T,0.0,640,1280,boxf,'g_front'); R(T,np.pi,640,1280,boxf,'g_back')
R(T,np.pi/2,640,1280,boxf,'g_left'); R(T,-np.pi/2,640,1280,boxf,'g_right')
R(T,0.0,700,700,(0.0,0.74,0.50),'g_headF')
R(T,np.pi/3,700,700,(0.0,0.74,0.50),'g_earL')
R(T,0.0,700,700,(0.0,0.42,0.85),'g_chest')
R(T,-np.pi/2,700,700,(0.0,0.02,0.50),'g_handR')
R(T,0.0,700,700,(0.0,-0.35,0.72),'g_legs')
R(T,0.0,700,700,(0.0,-0.78,0.42),'g_feet')
T256=cv2.resize(T,(256,256),interpolation=cv2.INTER_AREA)
R(T256,0.0,640,1280,boxf,'g_mip256')
R(dec.astype(np.uint8),0.0,640,1280,boxf,'g_dxtfront')
def thumb(name,w,h):
    im=Image.open(f'{W}/{name}.png').convert('RGB'); im.thumbnail((w,h)); return im
labels=[('g_front','FRONT 2048'),('g_back','BACK'),('g_left','LEFT'),('g_right','RIGHT'),
        ('g_headF','FACE/HEAD'),('g_earL','EAR/NECK'),('g_chest','CHEST/BADGE'),('g_handR','HAND'),
        ('g_legs','PANTS'),('g_feet','SHOES'),('g_mip256','FRONT @256 mip'),('g_dxtfront','FRONT DXT1-decoded')]
cw,chh=460,520
sheet=Image.new('RGB',(4*cw,3*chh),(30,30,30)); dr=ImageDraw.Draw(sheet)
for i,(nm,lb) in enumerate(labels):
    im=thumb(nm,cw-14,chh-34)
    x=(i%4)*cw+7; y=(i//4)*chh+26
    dr.text(((i%4)*cw+8,(i//4)*chh+8),lb,fill=(255,255,0))
    sheet.paste(im,(x,y))
sheet.save(f'{W}/preview_qa161_v10.jpg',quality=88)
print('QA sheet v10 saved',flush=True)
print('DONE')
