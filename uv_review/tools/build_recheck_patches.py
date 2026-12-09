#!/usr/bin/env python3
"""Build four experimental atlas restorations from pinned upstream sources.

They are not tested in-game and do not constitute a complete UV fix.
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

p = argparse.ArgumentParser()
p.add_argument('--dragonff', type=Path, required=True)
p.add_argument('--skins', type=Path, required=True)
p.add_argument('--originals', type=Path, required=True)
p.add_argument('--archives', type=Path, default=Path('new_archives'))
p.add_argument('--out', type=Path, default=Path('uv_review/recheck'))
a = p.parse_args()
sys.path.insert(0, str(a.dragonff))
from gtaLib import dff, txd
spec = importlib.util.spec_from_file_location('smart_uv', Path(__file__).with_name('smart_uv.py'))
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)

# Rectangles are half-open pixel coordinates on the 1024x1024 atlas.
entries = [
    (76, 'wfystew', 'wfystew', 2, [(704,384,832,448)], 'restore shirt inset where an added face was visible'),
    (97, 'wmylg', 'wmylg', 3, [(365,490,880,1024)], 'restore torso shared by front/back to reduce chest details visible on back'),
    (177, 'wmybar', 'WMYBAR', 5, [(0,768,128,896),(0,896,64,960)], 'restore hand area instead of black gloves'),
    (204, 'wmykara', 'WMYkart', 6, [(0,760,360,1024)], 'restore bare foot area instead of added shoe'),
]
a.out.mkdir(parents=True, exist_ok=True)
rows = []
archive_path = a.out / 'UV-recheck-extra-01.zip'
with tempfile.TemporaryDirectory() as temp, zipfile.ZipFile(archive_path, 'w', zipfile.ZIP_DEFLATED, compresslevel=7) as archive:
    for ident, model, name, part, rects, reason in entries:
        raw = Image.open(a.skins / f'SkinID{ident}.png').convert('RGBA')
        enhanced = Image.open(a.skins / 'Authentic_Peds_Remaster' / f'SkinID{ident}.png').convert('RGBA')
        if enhanced.size != (1024, 1024) or raw.getchannel('A').getextrema() != (255,255) or enhanced.getchannel('A').getextrema() != (255,255):
            raise ValueError('unsupported image format')
        original = raw.resize(enhanced.size, Image.Resampling.LANCZOS)
        mask = Image.new('L', enhanced.size)
        draw = ImageDraw.Draw(mask)
        for x1,y1,x2,y2 in rects:
            draw.rectangle((x1,y1,x2-1,y2-1), fill=255)
        fixed = Image.composite(original, enhanced, mask)
        m = np.asarray(mask) > 0
        if not np.array_equal(np.asarray(fixed)[m], np.asarray(original)[m]) or not np.array_equal(np.asarray(fixed)[~m], np.asarray(enhanced)[~m]):
            raise ValueError('proposal pixel verification failed')
        source = (a.originals/'public/skins'/f'{model}.txd').read_bytes()
        old = txd.txd()
        old.load_memory(source)
        matching = [t for t in old.native_textures if t.name.lower() == name.lower()]
        if len(matching) != 1 or (matching[0].width,matching[0].height) != raw.size:
            raise ValueError('original texture not unique or wrong size')
        original_pixels = np.frombuffer(bytes(matching[0].to_rgba()),np.uint8).reshape(raw.height,raw.width,4)
        if np.abs(original_pixels[:,:,:3].astype(np.int16)-np.asarray(raw)[:,:,:3].astype(np.int16)).mean() >= 1:
            raise ValueError('original image mismatch')
        with zipfile.ZipFile(a.archives/f'GTA-SA-Peds-OriginalNames-{part:02d}.zip') as z:
            base = txd.txd()
            base.load_memory(z.read('txd/'+model+'.txd'))
            tex = [t for t in base.native_textures if t.name.lower() == name.lower()]
            if len(tex) != 1 or bytes(tex[0].to_rgba()) != enhanced.tobytes():
                raise ValueError('baseline package does not match source enhanced image')
        result = s.replace_texture(source, name, fixed)
        new = txd.txd()
        new.load_memory(result)
        tex = [t for t in new.native_textures if t.name.lower() == name.lower()]
        if len(tex) != 1 or bytes(tex[0].to_rgba()) != fixed.tobytes() or len(new.native_textures) != len(old.native_textures):
            raise ValueError('output texture verification failed')
        for t in old.native_textures:
            if t.name.lower() != name.lower():
                other = [x for x in new.native_textures if x.name == t.name]
                if len(other) != 1 or t.to_mem() != other[0].to_mem():
                    raise ValueError('additional texture changed')
        mesh = dff.dff()
        mesh.load_file(str(a.originals/'public/skins'/f'{model}.dff'))
        uv, triangles = s.coverage(mesh, name)
        smallmask = np.asarray(mask.resize((s.SIZE,s.SIZE), Image.Resampling.NEAREST), dtype=bool)
        crossings = s.triangle_crossings(triangles, smallmask)
        tmp = Path(temp)/str(ident)
        tmp.mkdir()
        missing = s.model_preview(mesh, old, name, original, enhanced, fixed, tmp)
        if missing:
            raise ValueError('preview missing texture: '+str(missing))
        (a.out/f'preview-{ident}.jpg').write_bytes((tmp/'model-preview.jpg').read_bytes())
        filename = model+'.txd'
        archive.writestr('txd/'+filename,result)
        rows.append({'id': ident, 'filename':filename, 'texture':name, 'reason':reason,
                     'rectangles_half_open_px':rects, 'restored_atlas_percent':round(float(m.mean())*100,2),
                     'approx_uv_triangles_crossing_boundary':crossings, 'sha256':hashlib.sha256(result).hexdigest()})
    archive.writestr('manifest.json',json.dumps(rows,indent=2)+'\n')
    archive.writestr('README.txt','Optional experimental extra fixes. Back up gta3.img. Install after the base package and the previous reviewed overrides. The four restored regions use the upscaled original, not new HD detail; seams or colour differences can occur. Previews are simplified and these files have not been tested in game. No claim of complete UV repair. See manifest.json.\n')
with zipfile.ZipFile(archive_path) as archive:
    if archive.testzip() is not None:
        raise ValueError('ZIP CRC failure')
    for row in rows:
        if hashlib.sha256(archive.read('txd/'+row['filename'])).hexdigest()!=row['sha256']:
            raise ValueError('ZIP content hash mismatch')
print(json.dumps(rows,indent=2))
print('ZIP SHA256',hashlib.sha256(archive_path.read_bytes()).hexdigest())
