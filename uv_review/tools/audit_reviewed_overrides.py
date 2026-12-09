#!/usr/bin/env python3
"""Verify previous 25 reviewed overrides against manifests and image sources.

Does not establish visual correctness or in-game compatibility.
"""
import argparse
import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

p=argparse.ArgumentParser()
p.add_argument('--dragonff',type=Path,required=True)
p.add_argument('--skins',type=Path,required=True)
p.add_argument('--originals',type=Path,required=True)
p.add_argument('--review',type=Path,default=Path('uv_review'))
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
sys.path.insert(0,str(a.dragonff))
from gtaLib import txd
rows=[]
for part in (1,2):
    with zipfile.ZipFile(a.review/f'Reviewed-overrides-{part:02d}.zip') as z:
        if z.testzip(): raise ValueError('archive CRC failure')
        for item in json.loads(z.read('manifest.json')):
            ident, filename=item['id'],item['filename']
            row=dict(id=ident,filename=filename,part=part,sha256_match='',pixels_match='',additional_textures_unchanged='',status='error',notes='')
            try:
                data=z.read(filename)
                row['sha256_match']=hashlib.sha256(data).hexdigest()==item['sha256']
                before=txd.txd(); before.load_file(str(a.originals/'public/skins'/filename))
                after=txd.txd(); after.load_memory(data)
                if len(before.native_textures)!=len(after.native_textures): raise ValueError('native count differs')
                raw=Image.open(a.skins/f'SkinID{ident}.png').convert('RGBA')
                enhanced=Image.open(a.skins/'Authentic_Peds_Remaster'/f'SkinID{ident}.png').convert('RGBA')
                candidates=[]
                for t in before.native_textures:
                    if (t.width,t.height)==raw.size:
                        rgb=np.frombuffer(bytes(t.to_rgba()),np.uint8).reshape(t.height,t.width,4)[:,:,:3]
                        if np.abs(rgb.astype(np.int16)-np.asarray(raw)[:,:,:3].astype(np.int16)).mean()<1: candidates.append(t)
                if len(candidates)!=1: raise ValueError('original texture not uniquely matched')
                target=candidates[0].name
                others=[t for t in after.native_textures if t.name.lower()==target.lower()]
                if len(others)!=1 or (others[0].width,others[0].height)!=enhanced.size: raise ValueError('output texture not unique or wrong size')
                mask=Image.new('L',enhanced.size)
                for x1,y1,x2,y2 in item['original_restored_rectangles_px']:
                    ImageDraw.Draw(mask).rectangle((x1,y1,x2-1,y2-1),fill=255)
                expected=Image.composite(raw.resize(enhanced.size,Image.Resampling.LANCZOS),enhanced,mask)
                row['pixels_match']=bytes(others[0].to_rgba())==expected.tobytes()
                other_ok=True
                for t in before.native_textures:
                    if t.name.lower()!=target.lower():
                        matches=[x for x in after.native_textures if x.name==t.name]
                        other_ok &= len(matches)==1 and t.to_mem()==matches[0].to_mem()
                row['additional_textures_unchanged']=other_ok
                if not all((row['sha256_match'],row['pixels_match'],other_ok)): raise ValueError('verification mismatch')
                row['status']='ok'
            except Exception as e: row['notes']=str(e)
            rows.append(row)
            print(ident,row['status'],row['notes'],flush=True)
a.output.parent.mkdir(parents=True,exist_ok=True)
with a.output.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
print('TOTAL',len(rows),'OK',sum(r['status']=='ok' for r in rows),'ERROR',sum(r['status']=='error' for r in rows))
if any(r['status']=='error' for r in rows):sys.exit(1)
