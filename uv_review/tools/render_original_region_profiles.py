"""Render two orthogonal profile views for selected repair parts.

Software preview only, not a replacement for in-game testing.
"""
from pathlib import Path
import argparse,sys,importlib.util,zipfile,json
import numpy as np
from PIL import Image,ImageDraw
parser=argparse.ArgumentParser()
parser.add_argument('--dragonff',type=Path,required=True)
parser.add_argument('--originals',type=Path,required=True)
parser.add_argument('--archives',type=Path,default=Path('new_archives'))
parser.add_argument('--out',type=Path,default=Path('uv_review/original-region-repairs'))
parser.add_argument('--parts',type=int,nargs='+',default=[3,4])
args=parser.parse_args()
sys.path.insert(0,str(args.dragonff))
from gtaLib import dff,txd
spec=importlib.util.spec_from_file_location('s',Path(__file__).with_name('smart_uv.py'));s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
orig=args.originals/'public/skins';out=args.out
idx={}
for p in args.archives.glob('GTA-SA-Peds-OriginalNames-*.zip'):
 with zipfile.ZipFile(p) as z:
  for x in json.loads(z.read('manifest.json')): idx[x['id']]=(p,x)
for part in args.parts:
 with zipfile.ZipFile(out/f'Original-region-repairs-{part:02}.zip') as zz:
  for r in json.loads(zz.read('manifest.json')):
   i=r['id'];p,meta=idx[i];model=Path(meta['filename']).stem;name=meta['texture'].lower()
   m=dff.dff();m.load_file(str(orig/f'{model}.dff')); old=txd.txd();old.load_file(str(orig/f'{model}.txd'))
   base=txd.txd()
   with zipfile.ZipFile(p) as bz:base.load_memory(bz.read('txd/'+meta['filename']))
   repaired=txd.txd();repaired.load_memory(zz.read('txd/'+meta['filename']))
   def rgba(t):return np.frombuffer(bytes(t.to_rgba()),np.uint8).reshape(t.height,t.width,4).copy()
   oldtex={t.name.lower():rgba(t) for t in old.native_textures}
   variants=[oldtex[name],rgba(next(t for t in base.native_textures if t.name.lower()==name)),rgba(next(t for t in repaired.native_textures if t.name.lower()==name))]
   g=next(g for c in m.clumps for g in c.geometry_list if g.vertices and g.triangles and g.uv_layers)
   groups=[]
   for k,mat in enumerate(g.materials):
    tris=np.array([[t.a,t.b,t.c] for t in g.triangles if t.material==k],dtype=np.int64).reshape(-1,3)
    if not len(tris):continue
    names=[r.name.lower() for r in mat.textures if r.name.lower() in oldtex]
    if len(names)!=1:raise ValueError('missing texture')
    groups.append((names[0],tris))
   vv=np.array(g.vertices,dtype=np.float64);uv=np.array(g.uv_layers[0],dtype=np.float64);lo=vv.min(0);hi=vv.max(0);extent=hi-lo;depth,horiz,vertical=np.argsort(extent)
   # For profile view use the usual depth axis as horizontal, and horizontal axis as depth.
   width,height=240,360; scale=min((width-20)/extent[depth],(height-20)/extent[vertical]);v=np.empty((len(vv),3),dtype=np.float64)
   v[:,0]=width/2+(vv[:,depth]-(hi[depth]+lo[depth])/2)*scale;v[:,1]=height/2-(vv[:,vertical]-(hi[vertical]+lo[vertical])/2)*scale;v[:,2]=vv[:,horiz]
   page=Image.new('RGB',(width*6,height+40),'white');draw=ImageDraw.Draw(page)
   for mode,tex in enumerate(variants):
    textures=dict(oldtex);textures[name]=tex
    for side in (0,1):
     img=np.full((height,width,3),230,np.uint8);dep=np.full((height,width),-1e10,np.float64)
     for nm,tris in groups:s.raster(v,uv,tris,textures[nm],img,dep,1 if side==0 else -1)
     x=width*(mode*2+side);draw.text((x+5,8),f"{['Original','Enhanced','Proposal'][mode]} profile {side+1}",fill='black');page.paste(Image.fromarray(img),(x,40))
   page.save(out/f'profile-{i}.jpg',quality=90)
   print(i,flush=True)
