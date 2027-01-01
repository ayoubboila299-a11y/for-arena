import sys
sys.path.insert(0,'/home/user/for-arena')
import numpy as np, cv2
from PIL import Image, ImageDraw
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
se.VIEW = 1024
W='/tmp/work_234'
g=se.load_geometry(open('/tmp/slim/swmocd.dff','rb').read())
uvm=se.UVMaps(g)
orig=np.load(f'{W}/canvas_orig234.npy').astype(np.float32)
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
lum=lum_of(canvas); sat=sat_of(canvas)
blur9=cv2.blur(canvas,(9,9)); blum=lum_of(blur9)
blur21=cv2.blur(canvas,(21,21)); blum21=lum_of(blur21)

Mh,uh,dh,lh=Pmap([1])
Mt,ut,dt,lt=Pmap([0,12,14,17])
Mt0,ut0,dt0,lt0=Pmap([0])
Msl,usl,dsl,lsl=Pmap([15,16])
Ml,ul,dl,ll=Pmap([2,3])
Msh,ush,dsh,lsh=Pmap([28,29,36,37])

def apply(mask, color):
    canvas[mask]=color[mask] if color.ndim==3 else color

# 1) SHIRT -> black street tee (keep soft fold shading, kill pattern colors)
shade=np.clip((blum21-35)/170.0,0,1)
v=(13+30*shade)
shirt=np.stack([v*0.95,v*0.98,v*1.09],2)
m=Mt|Msl
canvas[m]=shirt[m]
print('shirt black',int(m.sum()))

# white shading factor from original folds
fold=np.clip(blum/150.0,0,1)
white_shade=(0.84+0.16*fold)
def paint_white(mask, alpha, scale=1.0):
    w=np.stack([238*white_shade*scale]*3,2).astype(np.float32)
    w[...,2]=np.minimum(255,w[...,2]*1.01)
    a=alpha[mask][:,None]
    canvas[mask]=canvas[mask]*(1-a)+w[mask]*a

# 2) FRONT chest design: diamond emblem + thick band + double thin stripes
front=Mt0&(dt0>0.055)
# circular emblem center (0,0.400)
rr=np.sqrt((lt0/0.082)**2+((ut0-0.400)/0.062)**2)
ring=(rr<1.0)&(rr>0.62)&front
a_ring=np.clip((1.0-rr)/0.12,0,1)*np.clip((rr-0.62)/0.12,0,1)
paint_white(ring, a_ring)
dot=(rr<=0.30)&front
paint_white(dot, np.clip((0.30-rr)/0.08,0,1)*0.95)
for sgn in (-1,1):
    tk=front&(sgn*lt0>0.098)&(sgn*lt0<0.132)&(ut0>0.390)&(ut0<0.410)
    a_tk=np.clip((sgn*lt0-0.098)/0.006,0,1)*np.clip((0.132-sgn*lt0)/0.006,0,1)*sm(ut0,0.392,0.396)*(1-sm(ut0,0.404,0.408))
    paint_white(tk,a_tk)
# thick band up .295-.332
band=front&(ut0>0.282)&(ut0<0.344)&(np.abs(lt0)<0.175)
a_band=sm(ut0,0.290,0.304)*(1-sm(ut0,0.322,0.336))*np.clip((0.175-np.abs(lt0))/0.018,0,1)
paint_white(band, a_band)
for c0 in (0.262,0.240):
    st=front&(np.abs(ut0-c0)<0.010)&(np.abs(lt0)<0.165)
    a_st=(1-np.clip((np.abs(ut0-c0)-0.004)/0.006,0,1))*np.clip((0.165-np.abs(lt0))/0.015,0,1)
    paint_white(st, a_st)
# chevron across upper chest
chev_line=ut0-(0.478-0.55*np.abs(lt0))
chev=front&(np.abs(chev_line)<0.013)&(np.abs(lt0)<0.155)
a_ch=(1-np.clip((np.abs(chev_line)-0.005)/0.008,0,1))*np.clip((0.155-np.abs(lt0))/0.015,0,1)
paint_white(chev,a_ch)
# three logo bars right chest
for b0,b1 in [(0.452,0.460),(0.438,0.446),(0.424,0.432)]:
    bar=front&(lt0>0.085)&(lt0<0.135)&(ut0>b0)&(ut0<b1)
    a_bar=np.clip((lt0-0.085)/0.005,0,1)*np.clip((0.135-lt0)/0.005,0,1)*sm(ut0,b0,b0+0.003)*(1-sm(ut0,b1-0.003,b1))
    paint_white(bar,a_bar,0.9)
print('front design band/ring texels',int(band.sum()),int(ring.sum()))

# 3) BACK design: matching band wrap + larger ring diamond
back=Mt0&(dt0<-0.045)
bandb=back&(((ut0>0.436)&(ut0<0.470))|((ut0>0.476)&(ut0<0.496)))&(np.abs(lt0)<0.170)
a_bandb=(sm(ut0,0.440,0.448)*(1-sm(ut0,0.460,0.468))+sm(ut0,0.478,0.484)*(1-sm(ut0,0.488,0.494)))*np.clip((0.170-np.abs(lt0))/0.018,0,1)
paint_white(bandb, np.clip(a_bandb,0,1))
dnb=np.abs(lt0)/0.078+np.abs(ut0-0.085)/0.058
ringb=back&(dnb<1.0)&(dnb>0.55)
a_ringb=np.clip((1.0-dnb)/0.12,0,1)*np.clip((dnb-0.55)/0.12,0,1)
paint_white(ringb, a_ringb)
dotb=back&(dnb<=0.32)
paint_white(dotb, np.clip((0.32-dnb)/0.08,0,1)*0.95)
for c0 in (0.012,-0.010):
    hl=back&(np.abs(ut0-c0)<0.006)&(np.abs(lt0)<0.150)
    a_hl=(1-np.clip((np.abs(ut0-c0)-0.002)/0.004,0,1))*np.clip((0.150-np.abs(lt0))/0.012,0,1)
    paint_white(hl,a_hl,0.9)
print('back design',int(bandb.sum()),int(ringb.sum()))

# 4) collar trim white band up .512-.534 (all around, isl0)
col=Mt0&(ut0>0.510)&(ut0<0.538)
a_col=sm(ut0,0.514,0.522)*(1-sm(ut0,0.530,0.538))
paint_white(col, a_col)
print('collar',int(col.sum()))

# 5) sleeve cuff white band + thin stripe above
print('sleeve cuff/stripe skipped (UV overlap)')

# 6) JEANS -> black denim
vJ=np.clip(9+0.135*(blum-15),7,44)
jeans=np.stack([vJ*0.90,vJ*0.97,vJ*1.12],2)
canvas[Ml]=jeans[Ml]
print('jeans black',int(Ml.sum()))

# white side stripes
M2l,u2l,d2l,l2l=Pmap([2])
bins=np.arange(-0.90,0.041,0.06)
bc=[];cc=[];cdc=[];rl=[];rd=[]
for i in range(len(bins)-1):
    m=M2l&(u2l>=bins[i])&(u2l<bins[i+1])&(l2l<-0.04)
    if m.sum()<50: continue
    bc.append((bins[i]+bins[i+1])/2); cc.append(float(l2l[m].mean())); cdc.append(float(d2l[m].mean()))
    rl.append(float((l2l[m].max()-l2l[m].min())/2)); rd.append(float((d2l[m].max()-d2l[m].min())/2))
bc=np.array(bc);cc=np.array(cc);cdc=np.array(cdc);rl=np.array(rl);rd=np.array(rd)
cL=np.interp(ul,bc,cc); cdL=np.interp(ul,bc,cdc); rL=np.interp(ul,bc,rl); rD=np.interp(ul,bc,rd)
xn=(ll-cL)/np.maximum(rL,1e-4); yn=(dl-cdL)/np.maximum(rD,1e-4)
sideL=Ml&(xn<-0.85)&(np.abs(yn)<0.24)&(ul>-0.845)&(ul<-0.02)
a_sideL=np.clip((-xn-0.85)/0.12,0,1)*np.clip((0.24-np.abs(yn))/0.12,0,1)*sm(ul,-0.845,-0.82)*0.85
paint_white(sideL,a_sideL,0.82)
print('side stripe bins',len(bc),'texels',int(sideL.sum()))
pk=Ml&(dl>0.015)&(ll>-0.190)&(ll<-0.108)&(ul>-0.170)&(ul<-0.040)
inr=(ll>-0.185)&(ll<-0.113)&(ul>-0.164)&(ul<-0.046)&(dl>0.015)
pm=pk&~inr
distp=cv2.distanceTransform(pm.astype(np.uint8),cv2.DIST_L2,5)
a_pk=np.clip(distp/2.5,0,1)*0.85
paint_white(pm,a_pk,0.78)
print('pocket outline',int(pm.sum()))
# white cuff band at jeans hem
print('jeans cuff skipped')
# white thigh tag patch (right leg front)
tag=Ml&(ll>0.115)&(ll<0.155)&(dl>0.042)&(ul>-0.305)&(ul<-0.235)
a_tag=np.clip((ll-0.115)/0.006,0,1)*np.clip((0.155-ll)/0.006,0,1)*sm(ul,-0.305,-0.295)*(1-sm(ul,-0.245,-0.235))
paint_white(tag, a_tag)
print('thigh tag',int(tag.sum()))

# 7) SHOES/SLIPPERS -> black matte with strap sheen + dark sole edge
sh=np.clip(blum/175.0,0,1)
shoe=np.stack([7+30*sh,7+30*sh,9+32*sh],2)
strap=sm(dsh,0.055,0.095)*sm(ush,-0.882,-0.862)*(1-sm(ush,-0.852,-0.838))
shoe=shoe+strap[...,None]*np.array([20,20,22],np.float32)
sole=1-sm(ush,-0.912,-0.902)
shoe=shoe*(1-sole[...,None]*0.82)+np.array([30,30,33],np.float32)*sole[...,None]*0.82
canvas[Msh]=shoe[Msh]
dil=cv2.dilate(Msh.astype(np.uint8),np.ones((15,15),np.uint8))>0
ring=dil&~Msh
canvas[ring]=canvas[ring]*0.3+shoe[ring]*0.7
print('shoe seam ring',int(ring.sum()))
print('slippers',int(Msh.sum()))

# 8) HAIR gray -> black (bright gray strands + top/side/back zones)
hair=Mh&(lum>150)&(sat<30)&(uh>0.615)
canvas[hair]*=0.22
hair2=Mh&(((uh>0.69))|((uh>0.635)&(dh<0.0))|((uh>0.645)&(np.abs(lh)>0.05)))&(sat<42)&(lum>88)
canvas[hair2]*=0.38
print('hair darkened',int(hair.sum()),int(hair2.sum()))

hair3=Mh&(uh>0.60)&(dh<-0.02)&(sat<48)&(lum>70)
canvas[hair3]*=0.32
print('hair nape',int(hair3.sum()))
for (px,py) in [(1515,410),(1515,430)]:
    cv2.circle(canvas,(px,py),4,(12,12,14),-1)
np.save(f'{W}/canvas234nc.npy',canvas)
T=np.clip(canvas,0,255).astype(np.uint8)
Image.fromarray(T).save(f'{W}/design234nc.png')
up=g.v[:,0]
boxf=(0.0,(up.min()+up.max())/2,(up.max()-up.min())*1.05)
NB=(0.0,0.62,0.50); FB=(0.0,-0.90,0.36)
for nm,yaw in [('g_front',0.0),('g_back',np.pi),('g_left',-np.pi/2),('g_right',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=640,H=1280,box=boxf,bg=(128,128,128))).save(f'{W}/{nm}.png')
for nm,yaw in [('g_neckf',0.0),('g_neckb',np.pi),('g_neckl',-np.pi/2),('g_neckr',np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=800,H=800,box=NB,bg=(128,128,128))).save(f'{W}/{nm}.png')
for nm,yaw in [('g_feetf',0.0),('g_feetb',np.pi),('g_feets',-np.pi/2)]:
    Image.fromarray(se.render(g,T,yaw=yaw,W=600,H=600,box=FB,bg=(128,128,128))).save(f'{W}/{nm}.png')
M=Image.new('RGB',(2000,1028),(35,35,35)); dr=ImageDraw.Draw(M)
for i,nm in enumerate(['g_front','g_back','g_left','g_right']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,1000))
    dr.text((i*500+8,6),nm,fill=(255,255,0)); M.paste(im,(i*500,28))
M.save(f'{W}/check234d_body.png')
M2=Image.new('RGB',(2000,528),(35,35,35)); dr2=ImageDraw.Draw(M2)
for i,nm in enumerate(['g_neckf','g_neckb','g_neckl','g_neckr']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((500,500))
    dr2.text((i*500+8,6),nm,fill=(255,255,0)); M2.paste(im,(i*500,28))
M2.save(f'{W}/check234d_neck.png')
M3=Image.new('RGB',(1800,628),(35,35,35)); dr3=ImageDraw.Draw(M3)
for i,nm in enumerate(['g_feetf','g_feetb','g_feets']):
    im=Image.open(f'{W}/{nm}.png').convert('RGB').resize((600,600))
    dr3.text((i*600+8,6),nm,fill=(255,255,0)); M3.paste(im,(i*600,28))
M3.save(f'{W}/check234d_feet.png')
print('done')
