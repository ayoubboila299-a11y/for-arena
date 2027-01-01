import sys
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image, ImageDraw
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
W='/tmp/work_234'
g=se.load_geometry(open('/tmp/slim/swmocd.dff','rb').read())
uvm=se.UVMaps(g)
orig=np.load(f'{W}/canvas_orig234.npy').astype(np.float32)
canvas=np.load(f'{W}/canvas234_finalV17.npy').astype(np.float32)
def Pmap(ids):
    P,Nn,M=uvm.raster_first(ids)
    up=np.zeros((2048,2048),np.float32); dep=np.zeros((2048,2048),np.float32); lat=np.zeros((2048,2048),np.float32)
    up[M]=P[M,0]; dep[M]=P[M,1]; lat[M]=P[M,2]
    return M,up,dep,lat
def lum_of(c): return (0.299*c[...,0]+0.587*c[...,1]+0.114*c[...,2])
blum21=lum_of(cv2.blur(orig,(21,21)))
shade=np.clip((blum21-35)/170.0,0,1)
v=(13+30*shade).astype(np.float32)
shirtBlk=np.stack([v,v,v*1.01],2)
Mt,ut,dt,lt=Pmap([0])
lum=lum_of(canvas)
mid=(lum>35)&(lum<120)
zones={
 'front_lines': Mt&(dt>0.02)&(ut>0.20)&(ut<0.42)&(np.abs(lt)<0.14),
 'back_diamond': Mt&(dt<-0.03)&(ut>0.0)&(ut<0.18)&(np.abs(lt)<0.09),
 'back_hem': Mt&(dt<-0.03)&(ut>-0.06)&(ut<0.045),
 'back_mid': Mt&(dt<-0.085)&(ut>0.045)&(ut<0.30)&(np.abs(lt)<0.065),
}
for nm,z in zones.items():
    m=z&mid
    canvas[m]=shirtBlk[m]
    print(nm,int(m.sum()))
# collar white band (outside chain)
mc=Mt&(ut>0.503)&(np.abs(lt)>0.10)&(lum>125)
canvas[mc]=shirtBlk[mc]
print('collar band',int(mc.sum()))
np.save(f'{W}/canvas234_finalV18.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design234_finalV18.png')
up=g.v[:,0]
boxf=(0.0,(up.min()+up.max())/2,(up.max()-up.min())*1.05)
for nm,yaw in [('v18_front',0.0),('v18_back',np.pi),('v18_left',-np.pi/2),('v18_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=700,H=700,box=(0.0,0.33,0.66),bg=(128,128,128))).save(f'{W}/v18_chest.png')
Image.fromarray(se.render(g,T,yaw=np.pi,W=700,H=700,box=(0.0,0.30,0.66),bg=(128,128,128))).save(f'{W}/v18_backclose.png')
Image.fromarray(se.render(g,T,yaw=0.0,W=650,H=650,box=(0.0,-0.88,0.45),bg=(128,128,128))).save(f'{W}/v18_feetf.png')
Image.fromarray(se.render(g,T,yaw=-np.pi/2,W=650,H=650,box=(0.0,-0.88,0.45),bg=(128,128,128))).save(f'{W}/v18_feets.png')
M=Image.new('RGB',(2000,1028),(35,35,35)); dr=ImageDraw.Draw(M)
for i,nm in enumerate(['v18_front','v18_back','v18_left','v18_right']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,1000))
    dr.text((i*500+8,6),nm,fill=(255,255,0)); M.paste(im,(i*500,28))
M.save(f'{W}/checkV18_body.png')
print('done')
