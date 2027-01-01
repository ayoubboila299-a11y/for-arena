import sys
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image, ImageDraw
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
W='/tmp/work_vip'
g=se.load_geometry(open('/tmp/slim/bmymib.dff','rb').read())
canvas=np.load(f'{W}/canvas166_final2.npy').astype(np.float32)
nc=np.load(f'{W}/canvas166nc.npy').astype(np.float32)
NB=(0.0,0.62,0.50)
def timap(yaw,Wd,Ht):
    u,d,l=g.v[:,0],g.v[:,1],g.v[:,2]
    c,s=np.cos(yaw),np.sin(yaw)
    x=l*c+d*s; z=-l*s+d*c
    sc=Ht/NB[2]
    P=np.c_[(x-NB[0])*sc+Wd/2, Ht/2-(u-NB[1])*sc]
    uv,ti,bc=se._raster(P,g.tri,Wd,Ht,z,g.uv)
    return uv,ti
restore=np.zeros((2048,2048),bool)
for nm,yaw in [('neckf',0.0),('neckl',-np.pi/2),('neckr',np.pi/2)]:
    fin=np.array(Image.open(f'{W}/fin2_{nm}.png').convert('RGB')).astype(np.float32)
    ref=np.array(Image.open(f'{W}/nc_{nm}.png').convert('RGB')).astype(np.float32)
    diff=(np.abs(fin-ref).max(2)>25).astype(np.uint8)
    n,lab,stats,_=cv2.connectedComponentsWithStats(diff,8)
    uv,ti=timap(yaw,800,800)
    for i in range(1,n):
        x,y,w,h,ar=stats[i]
        if ar<25: continue
        if nm=='neckf':
            keep = x>=280  # main chain + collar bits keep; lapel smudge x<280 restore
        else:
            keep = y>580   # low front-collar chain bits keep; neck/side artifacts restore
        if keep: continue
        m=(lab==i)&(ti>=0)
        tx=((uv[m][:,0]%1)*2048).round().astype(int); ty=((uv[m][:,1]%1)*2048).round().astype(int)
        restore[ty,tx]=True
        print(nm,'restore comp',i,'area',ar,'bbox',x,y,w,h,'texels',int(m.sum()))
restore=cv2.dilate(restore.astype(np.uint8),np.ones((3,3),np.uint8),iterations=2)>0
print('total restore texels',int(restore.sum()))
canvas[restore]=nc[restore]
np.save(f'{W}/canvas166_final5.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design166_final5.png')
up=g.v[:,0]
boxf=(0.0,(up.min()+up.max())/2,(up.max()-up.min())*1.05)
for nm,yaw in [('fin5_front',0.0),('fin5_back',np.pi),('fin5_left',-np.pi/2),('fin5_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
for nm,yaw in [('fin5_neckf',0.0),('fin5_neckb',np.pi),('fin5_neckl',-np.pi/2),('fin5_neckr',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=800,H=800,box=NB,bg=(128,128,128))).save(f'{W}/{nm}.png')
M2=Image.new('RGB',(2000,1028),(35,35,35)); dr=ImageDraw.Draw(M2)
for i,nm in enumerate(['fin5_front','fin5_back','fin5_left','fin5_right']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,1000))
    dr.text((i*500+8,6),nm,fill=(255,255,0)); M2.paste(im,(i*500,28))
M2.save(f'{W}/check166final5_body.png')
M3=Image.new('RGB',(2000,528),(35,35,35)); dr3=ImageDraw.Draw(M3)
for i,nm in enumerate(['fin5_neckf','fin5_neckb','fin5_neckl','fin5_neckr']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,500))
    dr3.text((i*500+8,6),nm,fill=(255,255,0)); M3.paste(im,(i*500,28))
M3.save(f'{W}/check166final5_neck.png')
print('done')
