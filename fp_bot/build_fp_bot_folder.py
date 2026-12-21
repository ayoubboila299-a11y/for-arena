#!/usr/bin/env python3
"""Assemble the FP Bot TXD folder from the committed packs.

Archives 01-08 contain the selected same-skin partial repairs; revision 09
supersedes the ID 174 TXD from 02. Nothing is synthesized for unmapped IDs.
"""
import csv
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / 'new_archives'
REPAIRS = ROOT / 'uv_review' / 'original-region-repairs'
OUTPUT = ROOT / 'remasted skins for FP Bot'
REPORT = ROOT / 'fp_bot' / 'manifest.csv'


def safe_txd_name(name):
    if Path(name).name != name or not name.lower().endswith('.txd'):
        raise ValueError(f'Unexpected TXD name: {name!r}')
    return name


def read_zip(path, indexed=True):
    with zipfile.ZipFile(path) as z:
        bad = z.testzip()
        if bad is not None:
            raise ValueError(f'{path}: invalid CRC for {bad}')
        rows = json.loads(z.read('manifest.json'))
        result = []
        for row in rows:
            name = safe_txd_name(row['filename'])
            data = z.read('txd/' + name)
            if 'sha256' in row and hashlib.sha256(data).hexdigest() != row['sha256']:
                raise ValueError(f'{path}: hash mismatch for {name}')
            result.append((row, data))
        return result


def build():
    selected = {}
    for part in range(1, 10):
        path = BASE / f'GTA-SA-Peds-OriginalNames-{part:02}.zip'
        for row, data in read_zip(path):
            ident = row['id']
            if ident in selected:
                raise ValueError(f'Duplicate ID {ident} in base packs')
            selected[ident] = {'id': ident, 'filename': row['filename'],
                               'enhanced': bool(row['enhanced']), 'data': data,
                               'source': path.name}
    if len(selected) != 298:
        raise ValueError(f'Expected 298 source IDs, got {len(selected)}')
    if len({r['filename'].lower() for r in selected.values()}) != len(selected):
        raise ValueError('Colliding TXD filenames')

    for part in range(1, 9):
        path = REPAIRS / f'Original-region-repairs-{part:02}.zip'
        for row, data in read_zip(path):
            ident = row['id']
            if ident not in selected or row['filename'] != selected[ident]['filename']:
                raise ValueError(f'{path}: repair does not match base for ID {ident}')
            if not selected[ident]['enhanced']:
                raise ValueError(f'{path}: repair would change an original-only skin')
            selected[ident]['data'] = data
            selected[ident]['source'] = path.name

    revision = REPAIRS / 'revision-174' / 'Original-region-repairs-09.zip'
    items = read_zip(revision)
    if len(items) != 1 or items[0][0]['id'] != 174 or items[0][0]['filename'] != selected[174]['filename']:
        raise ValueError('Unexpected revision 09 manifest')
    selected[174]['data'] = items[0][1]
    selected[174]['source'] = 'revision-174/' + revision.name

    OUTPUT.mkdir(exist_ok=True)
    expected = {row['filename'] for row in selected.values()}
    existing = {p.name for p in OUTPUT.iterdir() if p.is_file() and p.suffix.lower() == '.txd'}
    if existing - expected:
        raise ValueError(f'Unexpected TXDs already in output: {sorted(existing - expected)}')
    for row in selected.values():
        (OUTPUT / row['filename']).write_bytes(row['data'])

    with REPORT.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['id', 'filename', 'enhanced', 'source', 'sha256'])
        writer.writeheader()
        for row in sorted(selected.values(), key=lambda r: r['id']):
            data = (OUTPUT / row['filename']).read_bytes()
            if data != row['data']:
                raise ValueError(f'Output mismatch: {row["filename"]}')
            writer.writerow({'id': row['id'], 'filename': row['filename'],
                             'enhanced': str(row['enhanced']).lower(), 'source': row['source'],
                             'sha256': hashlib.sha256(data).hexdigest()})
    missing = sorted(set(range(1, 313)) - selected.keys())
    print(f'Wrote {len(selected)} TXDs to {OUTPUT}')
    print(f'Enhanced: {sum(r["enhanced"] for r in selected.values())}; original: {sum(not r["enhanced"] for r in selected.values())}')
    print('Unmapped IDs in source:', ', '.join(map(str, missing)))
    print(f'Manifest: {REPORT}')


if __name__ == '__main__':
    build()
