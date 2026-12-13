#!/usr/bin/env python3
"""Create a single image-only archive of the previously delivered face textures.
JPEG copies preserve resolution, not losslessness; transparent overlays stay PNG.
"""
from pathlib import Path
from PIL import Image
from io import BytesIO
from zipfile import ZipFile, ZIP_STORED
from collections import Counter
import re, hashlib

root=Path(__file__).resolve().parents[1]
out=root/'All_Face_Images_Complete.zip'
groups=[('Men_Original_001-110','textures_1024','*_head_diff_*.png',110),('Women_Natural_01-10','Female_Faces/textures_1024','*.png',10),('Women_Glamour_01-20','Glamour_Faces/textures_1024','*.png',20),('Women_Cute_Glamour_01-10','Cute_Glamour_Faces/textures_1024','*.png',10),('Women_Reference_Cute_01-20','Reference_Cute_Faces/textures_1024','*.png',20),('Men_Buzz_Fade_01-20','Men_Buzz_Fade_Faces/textures_1024','*.png',20),('MTA_Face_Designs_Full','Texture_Design_Pack/faces','*_full.png',5),('MTA_Face_Designs_Transparent','Texture_Design_Pack/faces','*_overlay.png',5)]
items=[]
for label,path,pattern,expected in groups:
 found=sorted((root/path).glob(pattern)); assert len(found)==expected,(label,len(found))
 if label=='Men_Original_001-110': assert sorted(int(re.match(r'(\d+)_',p.name).group(1)) for p in found)==list(range(1,111))
 items.extend((label,p) for p in found)
for label,path in [('Famous/sisi','El_Sisi_Face_Texture/sisi_face_1024.png'),('Famous/saddam','Saddam_Hussein_Face_Texture/saddam_face_1024.png'),('Famous/trump','Donald_Trump_Face_Texture/trump_face_1024.png'),('OMOST_Streetwear/01','OMOST_Streetwear_Designs/urban_01/texture_preview.png'),('OMOST_Streetwear/02','OMOST_Streetwear_Designs/urban_02/texture_preview.png')]: items.append((label,root/path))
assert len(items)==205
with ZipFile(out,'w',compression=ZIP_STORED) as z:
 for label,p in items:
  with Image.open(p) as im:
   im.load();assert im.size==(1024,1024),(p,im.size)
   if 'A' in im.getbands() and im.getchannel('A').getextrema() != (255,255):
    ext='.png'; data=p.read_bytes()
   else:
    ext='.jpg';stream=BytesIO();im.convert('RGB').save(stream,'JPEG',quality=95,subsampling=0,optimize=True);data=stream.getvalue()
  z.writestr(f'{label}/{p.stem}{ext}',data)
with ZipFile(out) as z:
 assert z.testzip() is None
 names=z.namelist();assert len(names)==205==len(set(names))
 for info in z.infolist():
  assert info.filename.lower().endswith(('.png','.jpg'))
  with Image.open(BytesIO(z.read(info))) as im:
   assert im.size==(1024,1024);im.verify()
 print('total',len(names),'groups',dict(Counter(n.split('/')[0] for n in names)))
 print('file size',out.stat().st_size,'sha256',hashlib.sha256(out.read_bytes()).hexdigest())
 assert out.stat().st_size < 99_000_000
