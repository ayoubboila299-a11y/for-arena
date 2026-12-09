#!/usr/bin/env python3
"""Build reversible 1024px upscaled-original fallbacks for reported IDs.

These sacrifice the entire enhanced atlas and are NOT HD UV repairs.
Do not overwrite inputs. The fallback is not tested in-game.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import tempfile
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

p=argparse.ArgumentParser()
p.add_argument('--dragonff',type=Path,required=True)
p.add_argument('--skins',type=Path,required=True)
p.add_argument('--originals',type=Path,required=True)
p.add_argument('--archives',type=Path,default=Path('new_archives'))
p.add_argument('--output',type=Path,default=Path('uv_review/reported-ids'))
a=p.parse_args()
sys.path.insert(0,str(a.dragonff))
from gtaLib import dff,txd
spec=importlib.util.spec_from_file_location('smart_uv',Path(__file__).with_name('smart_uv.py'))
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
ids=[11,13,14,15,23,24,26,28,32,35,36,38,41,47,52,62,66,67,71,78,93,105,110,111,113,114,115,116,117,122,126,141,147,154,162,174,175,180,183,185,186,187,196,198,220,232,241,249,257,261,265,266,267,278,281,282,283,286,288,291,292,294,295]
if len(ids)!=len(set(ids)) or len(ids)!=63: raise ValueError('unexpected ID list')
index={}
for part in range(1,10):
    path=a.archives/f'GTA-SA-Peds-OriginalNames-{part:02d}.zip'
    with zipfile.ZipFile(path) as z:
        for row in json.loads(z.read('manifest.json')):
            if row['id'] in index: raise ValueError('duplicate manifest ID')
            index[row['id']]=(part,row)
if any(i not in index or not index[i][1]['enhanced'] for i in ids): raise ValueError('missing or unenhanced ID')
a.output.mkdir(parents=True,exist_ok=True)
all_rows=[]
for part, selected in enumerate((ids[:32],ids[32:]),1):
    path=a.output/f'Reported-IDs-original-upscaled-{part:02d}.zip'
    rows=[]; pages=[]
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as output:
        for ident in selected:
            basepart,row=index[ident]
            filename,target=row['filename'],row['texture']
            if Path(filename).name!=filename: raise ValueError('unsafe filename')
            source_path=a.originals/'public/skins'/filename
            native=txd.txd();native.load_file(str(source_path))
            matches=[t for t in native.native_textures if t.name.lower()==target.lower()]
            if len(matches)!=1: raise ValueError(f'{filename}: reference texture not unique')
            original_tex=matches[0]
            reference=Image.frombytes('RGBA',(original_tex.width,original_tex.height),bytes(original_tex.to_rgba()))
            if reference.getchannel('A').getextrema()!=(255,255): raise ValueError(f'{filename}: unsupported alpha')
            source_png=Image.open(a.skins/f'SkinID{ident}.png').convert('RGBA')
            if source_png.size!=reference.size: raise ValueError(f'{filename}: source dimensions mismatch')
            err=float(np.abs(np.asarray(reference)[:,:,:3].astype(np.int16)-np.asarray(source_png)[:,:,:3].astype(np.int16)).mean())
            if err>=1: raise ValueError(f'{filename}: reference does not match source PNG')
            fallback=reference.resize((1024,1024),Image.Resampling.LANCZOS)
            enhanced=Image.open(a.skins/'Authentic_Peds_Remaster'/f'SkinID{ident}.png').convert('RGBA')
            if enhanced.size!=(1024,1024) or enhanced.getchannel('A').getextrema()!=(255,255): raise ValueError('unexpected enhanced image')
            with zipfile.ZipFile(a.archives/f'GTA-SA-Peds-OriginalNames-{basepart:02d}.zip') as z: baseline=z.read('txd/'+filename)
            before=txd.txd();before.load_memory(baseline)
            match=[t for t in before.native_textures if t.name.lower()==target.lower()]
            if len(match)!=1 or (match[0].width,match[0].height)!=(1024,1024) or bytes(match[0].to_rgba())!=enhanced.tobytes():
                raise ValueError(f'{filename}: baseline texture mismatch')
            out=s.replace_texture(baseline,target,fallback)
            after=txd.txd();after.load_memory(out)
            match=[t for t in after.native_textures if t.name.lower()==target.lower()]
            if len(match)!=1 or (match[0].width,match[0].height)!=(1024,1024) or bytes(match[0].to_rgba())!=fallback.tobytes():
                raise ValueError(f'{filename}: output verification failed')
            if [t.name for t in before.native_textures]!=[t.name for t in after.native_textures]: raise ValueError('native count or order changed')
            for before_tex,after_tex in zip(before.native_textures,after.native_textures):
                if before_tex.name.lower()!=target.lower() and before_tex.to_mem()!=after_tex.to_mem(): raise ValueError('extra texture changed')
            mesh=dff.dff();mesh.load_file(str(a.originals/'public/skins'/f'{Path(filename).stem}.dff'))
            uv,tri=s.coverage(mesh,target)
            previewdir=Path(tmp)/str(ident);previewdir.mkdir()
            missing=s.model_preview(mesh,native,target,reference,enhanced,fallback,previewdir)
            if missing: raise ValueError(f'{filename}: preview missing textures {missing}')
            image=Image.open(previewdir/'model-preview.jpg').convert('RGB')
            draw=ImageDraw.Draw(image)
            draw.text((4,24),f'ID {ident} / {filename} - output restores ENTIRE original atlas; preview not in game',fill='black')
            pages.append(image)
            output.writestr('txd/'+filename,out)
            rec={'id':ident,'filename':filename,'texture':target,'original_texture_size':[reference.width,reference.height],
                 'fallback_size':[1024,1024],'original_png_mean_rgb_error':round(err,4),
                 'restored_atlas_percent':100.0,'sha256':hashlib.sha256(out).hexdigest(),
                 'base_archive':basepart,'mapped_triangles':len(tri),'preview_missing_textures':missing}
            rows.append(rec);all_rows.append(rec)
            print(ident,filename,'checked',flush=True)
        output.writestr('manifest.json',json.dumps(rows,indent=2)+'\n')
        output.writestr('README.txt','OPTIONAL ORIGINAL-UPSCALED FALLBACKS, NOT HD REPAIRS. The entire main atlas is replaced with the original texture resized to 1024x1024. This discards all enhanced detail. Other native textures are preserved from the delivered base archive. No in-game tests. Back up gta3.img and test individually. Install after the base archives and any previous overrides; it overwrites earlier changes for these filenames. See accompanying README and previews.\n')
    with zipfile.ZipFile(path) as z:
        if z.testzip(): raise ValueError('output archive CRC failed')
        for rec in rows:
            if hashlib.sha256(z.read('txd/'+rec['filename'])).hexdigest()!=rec['sha256']: raise ValueError('output hash mismatch')
    pages[0].save(a.output/f'Reported-IDs-comparison-{part:02d}.pdf',save_all=True,append_images=pages[1:],resolution=125,quality=85)
    print(path,'SHA256',hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
(a.output/'manifest-all.json').write_text(json.dumps(all_rows,indent=2)+'\n')
