import sys, json, os
sys.path.insert(0,'/home/user/for-arena')
import numpy as np
from PIL import Image
import Skin_Discord_Bot.skinengine as se
se.SW,se.SH=2048,2048
W='/tmp/work_161'; U=f'{W}/u'; U2=f'{W}/u2'
os.makedirs(U2,exist_ok=True)
meta=json.load(open(f'{U}/zones.json'))
print('zones:',list(meta.keys()))
canvas=np.load(f'{W}/canvas161_finalv8.npy').astype(np.uint8)
want=['headAll','torsoF','torsoB','sleeveL','armL','jeansAll','hat','bootL']
for name in want:
    if name not in meta: print('MISSING',name); continue
    m=meta[name]; x0,y0,x1,y1=m['bbox']; px,py=m['pad']; S=m['S']
    crop=np.full((S,S,3),125,np.uint8)
    crop[py:py+(y1-y0+1), px:px+(x1-x0+1)]=canvas[y0:y1+1,x0:x1+1]
    Image.fromarray(crop).save(f'{U2}/crop_{name}.png')
    print(name,'S=',S,'bbox',m['bbox'],'pad',m['pad'])
print('DONE')
