#!/usr/bin/env python3
"""Independently audit delivered TXDs, texture pixels, extra textures, and DFF bindings.

This is not a semantic UV or in-game test. See uv_review/recheck/README.md.
"""
import argparse
import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument('--dragonff', type=Path, required=True)
p.add_argument('--skins', type=Path, required=True)
p.add_argument('--originals', type=Path, required=True)
p.add_argument('--archives', type=Path, default=Path('new_archives'))
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
sys.path.insert(0, str(a.dragonff))
from gtaLib import txd, dff

rows = []
seen = set()
for part in range(1, 10):
    path = a.archives / f'GTA-SA-Peds-OriginalNames-{part:02d}.zip'
    with zipfile.ZipFile(path) as z:
        bad = z.testzip()
        if bad:
            raise ValueError(f'{path}: CRC error in {bad}')
        items = json.loads(z.read('manifest.json'))
        for item in items:
            ident, filename, target = item['id'], item['filename'], item['texture']
            if ident in seen or Path(filename).name != filename:
                raise ValueError(f'duplicate ID or invalid name: {item}')
            seen.add(ident)
            row = dict(id=ident, filename=filename, archive=part, enhanced=item['enhanced'], texture=target,
                       crc='ok', original_unchanged='', pixels_match='', other_textures_unchanged='',
                       dff_target_triangles='', missing_material_textures='', uv_range='', status='error', notes='')
            try:
                data = z.read('txd/' + filename)
                original_bytes = (a.originals / 'public/skins' / filename).read_bytes()
                row['sha256'] = hashlib.sha256(data).hexdigest()
                before, after = txd.txd(), txd.txd()
                before.load_memory(original_bytes)
                after.load_memory(data)
                original_names = [t.name.lower() for t in before.native_textures]
                names = [t.name.lower() for t in after.native_textures]
                if names != original_names or names.count(target.lower()) != 1:
                    raise ValueError('texture names/order changed or target is not unique')
                byname = dict(zip(names, after.native_textures))
                row['other_textures_unchanged'] = all(t.to_mem() == byname[t.name.lower()].to_mem() for t in before.native_textures if t.name.lower() != target.lower())
                if not row['other_textures_unchanged']:
                    raise ValueError('extra native textures changed')
                if item['enhanced']:
                    tex = byname[target.lower()]
                    image = Image.open(a.skins / 'Authentic_Peds_Remaster' / f'SkinID{ident}.png').convert('RGBA')
                    if (tex.width, tex.height) != image.size:
                        raise ValueError('enhanced texture size mismatch')
                    actual = np.frombuffer(bytes(tex.to_rgba()), dtype=np.uint8).reshape(tex.height, tex.width, 4)
                    expected = np.asarray(image)
                    row['pixels_match'] = bool(np.array_equal(actual, expected))
                    if not row['pixels_match']:
                        raise ValueError('enhanced pixel mismatch')
                else:
                    row['original_unchanged'] = (data == original_bytes)
                    if not row['original_unchanged']:
                        raise ValueError('non-enhanced TXD differs from original')
                model = Path(filename).stem
                mesh = dff.dff()
                mesh.load_file(str(a.originals / 'public/skins' / f'{model}.dff'))
                missing = set()
                count = 0
                coords = []
                for clump in mesh.clumps:
                    for g in clump.geometry_list:
                        if not g.uv_layers:
                            continue
                        for tri in g.triangles:
                            mat = g.materials[tri.material]
                            refs = [ref.name.lower() for ref in mat.textures]
                            missing.update(ref for ref in refs if ref not in byname)
                            if target.lower() in refs:
                                count += 1
                                for n in (tri.a, tri.b, tri.c):
                                    coords.extend((g.uv_layers[0][n].u, g.uv_layers[0][n].v))
                if not count or not np.isfinite(coords).all():
                    raise ValueError('target has no triangles or non-finite UV coordinates')
                row['dff_target_triangles'] = count
                row['uv_range'] = f'{min(coords):.3f}..{max(coords):.3f}'
                row['missing_material_textures'] = ','.join(sorted(missing))
                row['status'] = 'partial' if missing else 'ok'
            except Exception as e:
                row['notes'] = f'{type(e).__name__}: {e}'
            rows.append(row)
            print(ident, filename, row['status'], row['notes'], flush=True)
keys = ['id','filename','archive','enhanced','texture','crc','original_unchanged','pixels_match','other_textures_unchanged','dff_target_triangles','missing_material_textures','uv_range','status','notes','sha256']
a.output.parent.mkdir(parents=True, exist_ok=True)
with a.output.open('w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=keys, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
print('TOTAL', len(rows), 'OK', sum(r['status'] == 'ok' for r in rows), 'PARTIAL', sum(r['status'] == 'partial' for r in rows), 'ERROR', sum(r['status'] == 'error' for r in rows))
if any(r['status'] == 'error' for r in rows):
    sys.exit(1)
