import sys, json
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image, ImageDraw
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
se.VIEW = 1024
W='/tmp/work_vip'
g=se.load_geometry(open('/tmp/slim/bmymib.dff','rb').read())
uvm=se.UVMaps(g)
parts=se.classify_parts(g)
orig=np.load(f'{W}/canvas_orig166.npy').astype(np.float32)
canvas=orig.copy()
def Pmap(ids):
    P,Nn,M=uvm.raster_first(ids)
    up=np.zeros((2048,2048),np.float32); dep=np.zeros((2048,2048),np.float32); lat=np.zeros((2048,2048),np.float32)
    up[M]=P[M,0]; dep[M]=P[M,1]; lat[M]=P[M,2]
    return M,up,dep,lat
def sm(x,a,b):
    t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def lum_of(c): return (0.299*c[...,0]+0.587*c[...,1]+0.114*c[...,2])
def sat_of(c): return c.max(2)-c.min(2)
Mh,uh,dh,lh=Pmap(parts['HEAD'])
Mt,ut,dt,lt=Pmap(parts['TORSO'])
Ma,ua,da,la=Pmap(parts['ARMS'])
Ml,ul,dl,ll=Pmap(parts['LEGS'])
# 1) deepen suit blacks
clothing=Mt|Ma|Ml
lum=lum_of(canvas); sat=sat_of(canvas)
sel=clothing&(lum<75)&(sat<28)
canvas[sel]*=0.85
print('deepened',int(sel.sum()))
# 2) whiten shirt
lum=lum_of(canvas); sat=sat_of(canvas)
sel=Mt&(lum>145)&(sat<32)
canvas[sel]=canvas[sel]+(255-canvas[sel])*0.5
print('shirt whitened',int(sel.sum()))
# 3) white socks on trouser bottom edge (isl1), up -0.940..-0.898
M1,u1,d1,l1=Pmap([1])
blur=cv2.blur(canvas,(9,9)); blum=lum_of(blur)
a=sm(u1,-0.942,-0.930)*(1-sm(u1,-0.908,-0.898))
sock=M1&(u1>-0.945)&(u1<-0.893)
fold=np.clip(blum/55.0,0,1)
white=np.stack([242*(0.84+0.16*fold)]*3,2); white[...,2]*=1.01
canvas[sock]=canvas[sock]*(1-a[sock][:,None])+white[sock]*a[sock][:,None]
print('socks',int(sock.sum()))
# 4) loafers
Ms,us,ds,ls=Pmap([15,16,17,18,38,39,40,41])
shade=np.clip(blum/180.0,0,1)
loaf=np.stack([8+36*shade,8+36*shade,12+38*shade],2)
shine=sm(ds,0.10,0.18)*sm(us,-0.960,-0.905)*(1-sm(us,-0.900,-0.880))
loaf=loaf+shine[...,None]*np.array([22,22,24],np.float32)
dist=cv2.distanceTransform(Ms.astype(np.uint8),cv2.DIST_L2,5)
al=np.clip(dist/3.0,0,1)
canvas[Ms]=canvas[Ms]*(1-al[Ms][:,None])+loaf[Ms]*al[Ms][:,None]
print('loafers',int(Ms.sum()))
# 5) white pocket square: lat center +0.115, up 0.43-0.48, dep>0.03
dx=np.abs(lt-0.115); halfw=0.008+(ut-0.430)*0.28
inside=(dx<halfw)&(ut>0.425)&(ut<0.485)&(dt>0.03)&Mt
al=np.clip((halfw-dx)/0.006,0,1)*sm(ut,0.430,0.442)*(1-sm(ut,0.466,0.480))
pq=np.array([240,240,243],np.float32)
canvas[inside]=canvas[inside]*(1-al[inside][:,None])+pq*al[inside][:,None]
print('pocket square',int(inside.sum()))
# 6) silver chain, lower + thinner
Mht,upt,dpt,lpt=Pmap(parts['HEAD']+parts['TORSO'])
r=np.sqrt(lpt**2+dpt**2)
theta=np.arctan2(lpt,dpt)
cos_t=np.where(r>1e-6,dpt/np.maximum(r,1e-6),0)
upc=0.618-0.038*(np.maximum(cos_t,0)**1.5)
d=upt-upc
chain=Mht&(r>0.033)&(r<0.17)&(np.abs(d)<0.014)
link=0.84+0.16*np.abs(np.sin(theta*52))
hi=np.clip(1-np.abs(d)/0.008,0,1)
silver=np.stack([(150+38*hi)*link,(158+38*hi)*link,(172+38*hi)*link],2)
alc=np.clip((0.011-np.abs(d))/0.0035,0,1)
canvas[chain]=canvas[chain]*(1-alc[chain][:,None])+silver[chain]*alc[chain][:,None]
edge=Mht&(r>0.033)&(r<0.17)&(np.abs(d)>=0.011)&(np.abs(d)<0.019)
ale=np.clip((0.019-np.abs(d))/0.005,0,1)*0.4
canvas[edge]*=(1-ale[edge][:,None]*0.4)
print('chain',int(chain.sum()),'edge',int(edge.sum()))
np.save(f'{W}/canvas166v2.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design166v2.png')
up=g.v[:,0]
boxf=(0.0,(up.min()+up.max())/2,(up.max()-up.min())*1.05)
for nm,yaw in [('2_front',0.0),('2_back',np.pi),('2_left',-np.pi/2),('2_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
for nm,yaw,box in [('2_neckf',0.0,(0.0,0.66,0.44)),('2_neckb',np.pi,(0.0,0.66,0.44)),('2_feetf',0.0,(0.0,-0.90,0.34)),('2_feets',-np.pi/2,(0.0,-0.90,0.34))]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=800,H=800,box=box,bg=(128,128,128))).save(f'{W}/{nm}.png')
M=Image.new('RGB',(2000,1028),(35,35,35)); dr=ImageDraw.Draw(M)
for i,nm in enumerate(['2_front','2_back','2_left','2_right']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,1000))
    dr.text((i*500+8,6),nm,fill=(255,255,0)); M.paste(im,(i*500,28))
M.save(f'{W}/check166_body2.png')
M2=Image.new('RGB',(2000,528),(35,35,35)); dr2=ImageDraw.Draw(M2)
for i,nm in enumerate(['2_neckf','2_neckb','2_feetf','2_feets']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,500))
    dr2.text((i*500+8,6),nm,fill=(255,255,0)); M2.paste(im,(i*500,28))
M2.save(f'{W}/check166_close2.png')
print('done')
