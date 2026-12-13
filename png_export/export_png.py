#!/usr/bin/env python3
"""Export the mapped main TXD texture as lossless ID.png; see README.md."""
import argparse
import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dragonff', type=Path, required=True, help='DragonFF checkout root')
    args = parser.parse_args()
    sys.path.insert(0, str(args.dragonff.resolve()))
    from gtaLib import txd

    mapping = {}
    for part in range(1, 10):
        with zipfile.ZipFile(ROOT / 'new_archives' / f'GTA-SA-Peds-OriginalNames-{part:02}.zip') as z:
            for row in json.loads(z.read('manifest.json')):
                if row['id'] in mapping:
                    raise ValueError('Duplicate ID in source mapping')
                mapping[row['id']] = row
    with (ROOT / 'fp_bot' / 'manifest.csv').open(encoding='utf-8', newline='') as f:
        files = list(csv.DictReader(f))
    if len(files) != 298 or {int(r['id']) for r in files} != set(mapping):
        raise ValueError('ID mismatch between source manifests')

    out = ROOT / 'MTA Skin Textures PNG'
    out.mkdir(exist_ok=True)
    expected = {f'{r["id"]}.png' for r in files}
    extras = {p.name for p in out.glob('*.png')} - expected
    if extras:
        raise ValueError(f'Unexpected PNGs already present: {sorted(extras)}')
    report = []
    extras_report = []
    extra_keys = set()
    for row in sorted(files, key=lambda r: int(r['id'])):
        ident = int(row['id'])
        meta = mapping[ident]
        if meta['filename'] != row['filename'] or Path(row['filename']).name != row['filename']:
            raise ValueError(f'Inconsistent filename for ID {ident}')
        data = (ROOT / 'remasted skins for FP Bot' / row['filename']).read_bytes()
        if hashlib.sha256(data).hexdigest() != row['sha256']:
            raise ValueError(f'TXD hash mismatch for ID {ident}')
        native = txd.txd()
        native.load_memory(data)
        matches = [t for t in native.native_textures if t.name.lower() == meta['texture'].lower()]
        if len(matches) != 1:
            raise ValueError(f'Expected one {meta["texture"]} texture for {ident}, found {len(matches)}')
        t = matches[0]
        pixels = bytes(t.to_rgba())
        im = Image.frombytes('RGBA', (t.width, t.height), pixels)
        path = out / f'{ident}.png'
        im.save(path, format='PNG')
        with Image.open(path) as check:
            if check.size != (t.width, t.height) or check.convert('RGBA').tobytes() != pixels:
                raise ValueError(f'PNG pixel mismatch for {ident}')
        for extra in native.native_textures:
            if extra is t:
                continue
            texture = extra.name
            if not texture or Path(texture).name != texture or texture in ('.', '..') or '\\' in texture:
                raise ValueError(f'Unsafe texture name: {texture!r}')
            extra_path = out / 'extra textures' / texture.lower() / f'{ident}.png'
            if extra_path in extra_keys:
                raise ValueError(f'Duplicate extra texture for {ident}: {texture}')
            extra_keys.add(extra_path)
            extra_path.parent.mkdir(parents=True, exist_ok=True)
            extra_pixels = bytes(extra.to_rgba())
            Image.frombytes('RGBA', (extra.width, extra.height), extra_pixels).save(extra_path, format='PNG')
            with Image.open(extra_path) as check:
                if check.size != (extra.width, extra.height) or check.convert('RGBA').tobytes() != extra_pixels:
                    raise ValueError(f'Extra PNG pixel mismatch for {ident}: {texture}')
            extras_report.append({'id': ident, 'png': str(extra_path.relative_to(out)), 'txd': row['filename'],
                                  'texture': texture, 'width': extra.width, 'height': extra.height,
                                  'png_sha256': hashlib.sha256(extra_path.read_bytes()).hexdigest()})
        report.append({'id': ident, 'png': path.name, 'txd': row['filename'], 'texture': t.name,
                       'width': t.width, 'height': t.height, 'enhanced': row['enhanced'],
                       'txd_source': row['source'], 'png_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                       'other_txd_textures': ';'.join(x.name for x in native.native_textures if x is not t)})
        print(f'{ident}: {row["filename"]} / {t.name} {t.width}x{t.height}', flush=True)
    with (ROOT / 'png_export' / 'manifest.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(report[0]))
        w.writeheader()
        w.writerows(report)
    extra_dir = out / 'extra textures'
    unexpected = set(extra_dir.rglob('*.png')) - extra_keys if extra_dir.exists() else set()
    if unexpected:
        raise ValueError(f'Unexpected extra PNGs already present: {sorted(unexpected)}')
    with (ROOT / 'png_export' / 'extra-textures-manifest.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'png', 'txd', 'texture', 'width', 'height', 'png_sha256'])
        w.writeheader()
        w.writerows(extras_report)
    print(f'Exported and verified {len(report)} main PNGs and {len(extras_report)} extra PNGs')


if __name__ == '__main__':
    main()
