import sys, json
sys.path.insert(0,'/home/user/for-arena')
import numpy as np
from PIL import Image
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048
W='/tmp/work_124/v2'
g=se.load_geometry(open('/tmp/slim/vmaff1.dff','rb').read())
T=np.array(Image.open('/home/user/for-arena/Skin_124_Detective/124_vmaff1_2048.png').convert('RGB'))
up=g.v[g.tri][...,0].mean(1)
HEAD_ACC=[16,17,18,19,22,24,26,31,32,33,34,35,36,37,49]
TORSO_ACC=[1,12,25,28]
LEGS_ACC=[0,2,11,12]
SHOES_ACC=[29,30,3,4,5,6,7,9,10,13,14,40,50]
def sel_isl(ids): return np.isin(g.isl, ids)
tor_sel = sel_isl([1]) | ((up>.56) & ~np.isin(g.isl,[20,21]))
hd_sel = (up>.55) & ~np.isin(g.isl,[20,21])
TB=(0.0,0.40,0.60); HB=(0.0,0.715,0.36); PB=(0.0,-0.40,1.18)
SB=tuple(float(x) for x in se.part_box(g,SHOES_ACC,pad=1.2))
print('shoebox',SB)
def R(nm,yaw,box,sel):
    im,_=se.render_sel(g,T,yaw=yaw,W=1254,H=1254,box=box,sel=sel,bg=(128,128,128))
    Image.fromarray(im).save(f'{W}/{nm}.png'); print(nm,'ok')
for nm,yaw in [('tf',0.0),('tb',np.pi),('tl',-np.pi/2),('tr',np.pi/2)]:
    R(nm,yaw,TB,tor_sel)
for nm,yaw in [('hf',0.0),('hl',-np.pi/2),('hb',np.pi)]:
    R(nm,yaw,HB,hd_sel)
leg_sel=sel_isl(LEGS_ACC+SHOES_ACC)
for nm,yaw in [('pf',0.0),('pb',np.pi)]:
    R(nm,yaw,PB,leg_sel)
sh_sel=sel_isl(SHOES_ACC)
for nm,yaw in [('shf',0.0),('shl',-np.pi/2),('shb',np.pi)]:
    R(nm,yaw,SB,sh_sel)
json.dump({'HEAD_ACC':HEAD_ACC,'TORSO_ACC':TORSO_ACC,'LEGS_ACC':LEGS_ACC,'SHOES_ACC':SHOES_ACC,'TB':TB,'HB':HB,'PB':PB,'SB':SB},open(f'{W}/parts.json','w'),indent=1)
print('all')
