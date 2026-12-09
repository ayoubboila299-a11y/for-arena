#!/usr/bin/env python3
"""Restore explicitly selected regions from the same model's original TXD.

No generation, cross-character donors, geometric warping, or feathering.
The original full atlas is resized once to match the enhanced atlas, preserving
normalized UV coordinates. Rectangles are half-open pixel coordinates.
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
p.add_argument('--originals', type=Path, required=True, help='sa-skins checkout root')
p.add_argument('--archives', type=Path, default=Path('new_archives'))
p.add_argument('--out', type=Path, default=Path('uv_review/original-region-repairs'))
p.add_argument('--part', type=int, choices=[1,2,3,4,5,6,7,8,9], default=1)
a = p.parse_args()
sys.path.insert(0, str(a.dragonff))
from gtaLib import dff, txd
spec = importlib.util.spec_from_file_location('renderer', Path(__file__).with_name('smart_uv.py'))
renderer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)

# Rectangles are only tentative, selected from the previous visual review.
# A whole offending region is replaced; the unaffected remainder stays enhanced.
parts = {1: {
    35: [(0,770,1024,1024), (455,590,911,770)],
    154: [(666,338,1024,563), (0,563,1024,1024), (410,180,1024,338), (0,0,360,145)],
    198: [(640,471,1024,691), (0,691,1024,1024)],
}, 2: {
    47: [(545,338,1024,686)],
    114: [(553,0,1024,686)],
    147: [(455,638,592,725)],
    174: [(545,307,1024,686)],
    241: [(430,685,749,899), (750,685,1024,776)],
    261: [(870,315,1024,414)],
}, 3: {
    26: [(368,490,640,660)],
    52: [(356,0,1024,500)],
    71: [(640,120,1024,320)],
    116: [(550,0,1024,686)],
    232: [(640,420,1024,720)],
    278: [(512,760,910,975)],
}, 4: {
    66: [(0,450,512,590)],
    180: [(685,0,855,155)],
    249: [(440,750,1024,1024)],
}, 5: {
    28: [(0,620,85,805)],
    185: [(0,540,420,880)],
    186: [(350,250,1024,390)],
    187: [(540,440,800,640)],
    257: [(512,0,1024,235)],
    36: [(580,500,745,600)],
}, 6: {
    32: [(370,295,750,385)],
    62: [(0,0,530,625), (530,120,750,450)],
    105: [(530,120,780,460)],
    141: [(0,0,480,510)],
    265: [(810,155,870,245), (440,850,560,945)],
    288: [(440,680,660,760)],
}, 7: {
    14: [(490,245,1024,525)],
    15: [(550,360,800,640)],
    38: [(500,765,1024,1024), (700,445,1024,665)],
    41: [(0,635,400,1024)],
    78: [(210,270,370,590)],
    93: [(620,0,1024,455)],
    111: [(0,0,520,330)],
    115: [(0,245,520,525)],
    117: [(120,0,450,325)],
    122: [(0,480,515,720)],
    162: [(500,0,1024,100)],
    196: [(865,470,1024,735)],
    220: [(0,710,445,1024)],
    282: [(0,0,600,255)],
    295: [(820,0,1024,380)],
}, 8: {
    67: [(0,0,530,240), (160,225,375,355)],
    126: [(170,130,390,245)],
    175: [(830,365,1024,575), (530,475,810,650)],
    267: [(0,375,380,800)],
    286: [(160,230,355,385)],
}, 9: {
    # Revision: retain part 02 arm repair and restore the same skin bandana.
    174: [(545,307,1024,686), (520,0,1024,120), (970,680,1024,750), (0,50,180,185)],
}}
regions = parts[a.part]
index = {}
for path in sorted(a.archives.glob('GTA-SA-Peds-OriginalNames-*.zip')):
    with zipfile.ZipFile(path) as z:
        for row in json.loads(z.read('manifest.json')):
            index[row['id']] = (path, row)
a.out.mkdir(parents=True, exist_ok=True)
rows = []
zip_path = a.out / f'Original-region-repairs-{a.part:02}.zip'
with tempfile.TemporaryDirectory() as temp, zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED, compresslevel=7) as z:
    for ident, boxes in regions.items():
        basepath, meta = index[ident]
        model, target = Path(meta['filename']).stem, meta['texture']
        assert meta['enhanced']
        with zipfile.ZipFile(basepath) as basezip:
            basebytes = basezip.read('txd/' + meta['filename'])
        base = txd.txd(); base.load_memory(basebytes)
        matched = [t for t in base.native_textures if t.name.lower() == target.lower()]
        if len(matched) != 1: raise ValueError('base texture not unique')
        t = matched[0]
        enhanced = Image.frombytes('RGBA', (t.width, t.height), bytes(t.to_rgba()))
        if enhanced.size != (1024, 1024) or enhanced.getchannel('A').getextrema() != (255, 255):
            raise ValueError('unexpected base dimensions or alpha')
        old = txd.txd(); old.load_file(str(a.originals/'public/skins'/f'{model}.txd'))
        matched = [t for t in old.native_textures if t.name.lower() == target.lower()]
        if len(matched) != 1: raise ValueError('original texture not unique')
        t = matched[0]
        original = Image.frombytes('RGBA', (t.width, t.height), bytes(t.to_rgba()))
        if original.getchannel('A').getextrema() != (255,255): raise ValueError('unexpected original alpha')
        resized = original.resize(enhanced.size, Image.Resampling.LANCZOS)
        mask = Image.new('L', enhanced.size, 0); draw = ImageDraw.Draw(mask)
        for x0,y0,x1,y1 in boxes:
            if not (0 <= x0 < x1 <= 1024 and 0 <= y0 < y1 <= 1024): raise ValueError('bad rectangle')
            draw.rectangle((x0,y0,x1-1,y1-1), fill=255)
        fixed = Image.composite(resized, enhanced, mask)
        m = np.asarray(mask) > 0
        f, e, o = np.asarray(fixed), np.asarray(enhanced), np.asarray(resized)
        if not np.array_equal(f[~m], e[~m]) or not np.array_equal(f[m], o[m]):
            raise ValueError('pixel provenance check failed')
        result = renderer.replace_texture(basebytes, target, fixed)
        out = txd.txd(); out.load_memory(result)
        mt = [t for t in out.native_textures if t.name.lower() == target.lower()]
        if len(mt)!=1 or (mt[0].width, mt[0].height)!=enhanced.size or bytes(mt[0].to_rgba()) != fixed.tobytes():
            raise ValueError('output texture mismatch')
        if len(base.native_textures) != len(out.native_textures): raise ValueError('texture count changed')
        for t in base.native_textures:
            if t.name.lower() != target.lower():
                others = [x for x in out.native_textures if x.name == t.name]
                if len(others)!=1 or others[0].to_mem()!=t.to_mem(): raise ValueError('other texture changed')
        mesh = dff.dff(); mesh.load_file(str(a.originals/'public/skins'/f'{model}.dff'))
        preview = Path(temp)/str(ident); preview.mkdir()
        missing = renderer.model_preview(mesh, old, target, original, enhanced, fixed, preview)
        if missing: raise ValueError(f'missing model textures: {missing}')
        (a.out/f'preview-{ident}.jpg').write_bytes((preview/'model-preview.jpg').read_bytes())
        # Show the exact hard-edged mask for inspection.
        mask.save(a.out/f'mask-{ident}.png')
        z.writestr('txd/'+meta['filename'], result)
        rows.append({'id':ident,'filename':meta['filename'],'texture':target,
            'original_dimensions':list(original.size),'enhanced_dimensions':list(enhanced.size),
            'rectangles_xyxy_exclusive':boxes,'replaced_atlas_percent':round(float(m.mean())*100,2),
            'source_original_txd_sha256':hashlib.sha256((a.originals/'public/skins'/f'{model}.txd').read_bytes()).hexdigest(),
            'sha256':hashlib.sha256(result).hexdigest()})
    z.writestr('manifest.json', json.dumps(rows,indent=2)+'\n')
    z.writestr('README.txt', 'Experimental partial original-region replacements. No AI generation or other character donors. Install these TXDs after the base pack and after any older overrides, replacing the same names. Back up first. Inspect previews and test in game. Original patches have lower source detail; unchanged areas stay enhanced. See uv_review/original-region-repairs/README.md.\n')
with zipfile.ZipFile(zip_path) as z:
    if z.testzip(): raise ValueError('zip CRC failed')
    for row in rows:
        if hashlib.sha256(z.read('txd/'+row['filename'])).hexdigest()!=row['sha256']: raise ValueError('zip hash failed')
(a.out/f'manifest-{a.part:02}.json').write_text(json.dumps(rows,indent=2)+'\n')
print(json.dumps(rows,indent=2))
