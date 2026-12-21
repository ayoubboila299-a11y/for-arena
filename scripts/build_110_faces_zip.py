#!/usr/bin/env python3
"""Build the combined 110-face ZIP for GitHub and Drive (Pillow required)."""
from pathlib import Path
from collections import Counter
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile
import hashlib, json, re
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'Faces_001-110_Complete.zip'
LIMIT = 99_000_000  # below GitHub's 100 MB per file and Drive upload limits
FOLDERS = ('textures_1024_jpg', 'textures_512', 'dds_512', 'normals_512_webp', 'specular_512_webp')

def numbered(folder):
    result = {}
    for p in (ROOT / folder).iterdir():
        if not p.is_file(): continue
        m = re.match(r'^(\d+)_head_', p.name)
        if not m: continue
        i = int(m.group(1))
        if i in result: raise ValueError(f'duplicate #{i} in {folder}')
        result[i] = p
    if set(result) != set(range(1,111)):
        raise ValueError(f'{folder} missing/extra ids: {sorted(set(range(1,111)) ^ set(result))}')
    return result

def image_bytes(path, size, fmt, **options):
    with Image.open(path) as source:
        if source.size != size: raise ValueError(f'bad size {path}: {source.size}')
        image = source.convert('RGB'); stream=BytesIO(); image.save(stream,fmt,**options)
    return stream.getvalue()

def main():
    source = {name:numbered(name) for name in ('textures_1024','textures_512','dds_512','normals_512','specular_512')}
    # Native lossless PNG 512 remains intact. High-resolution JPEG and auxiliary
    # WebP maps are lossy so all sets fit in a single, uploadable archive.
    manifest=[]
    sheet=Image.new('RGB',(1280, 45+22*280),(17,20,25)); draw=ImageDraw.Draw(sheet)
    draw.text((12,15),'110 FACE TEXTURES - 001-110',fill='white')
    with ZipFile(OUT,'w',ZIP_DEFLATED,compresslevel=4) as z:
        for i in range(1,111):
            original=source['textures_1024'][i]
            with Image.open(original) as im:
                if im.size!=(1024,1024):raise ValueError(original)
                thumb=im.convert('RGB').resize((256,256),Image.Resampling.LANCZOS)
                x,y=((i-1)%5)*256,45+((i-1)//5)*280;sheet.paste(thumb,(x,y));draw.text((x+6,y+258),f'#{i:03}',fill='white')
            entries={
             'textures_1024_jpg':(source['textures_1024'][i], image_bytes(source['textures_1024'][i],(1024,1024),'JPEG',quality=88,subsampling=0,optimize=True), '.jpg'),
             'textures_512':(source['textures_512'][i], source['textures_512'][i].read_bytes(), '.png'),
             'dds_512':(source['dds_512'][i], source['dds_512'][i].read_bytes(), '.dds'),
             'normals_512_webp':(source['normals_512'][i], image_bytes(source['normals_512'][i],(512,512),'WEBP',quality=88,method=4), '.webp'),
             'specular_512_webp':(source['specular_512'][i], image_bytes(source['specular_512'][i],(512,512),'WEBP',quality=88,method=4), '.webp')}
            record={'id':i,'files':{},'sha256':{}}
            for folder,(src,data,ext) in entries.items():
                arc=f'{folder}/{src.stem}{ext}';z.writestr(arc,data);record['files'][folder]=arc;record['sha256'][folder]=hashlib.sha256(data).hexdigest()
            manifest.append(record)
        for p in sorted((ROOT/'templates').glob('*')):
            if p.is_file(): z.write(p, f'templates/{p.name}')
        b=BytesIO();sheet.save(b,'JPEG',quality=88,optimize=True);z.writestr('catalog_001-110.jpg',b.getvalue())
        z.writestr('manifest_001-110.json',json.dumps(manifest,ensure_ascii=False,indent=2))
        z.writestr('READ_ME_AR.txt', '''حزمة خامات الوجوه 001–110\n\n110 خامات وجه مرقمة، وليست سكنات DFF/TXD مكتملة. بعض الوجوه 11–20 هي تنويعات معدلة من وجوه سابقة، وليست شخصيات مستقلة بالكامل.\n\nالمحتويات: diffuse ‏1024 بصيغة JPEG جودة 88؛ diffuse ‏512 بصيغة PNG الأصلية بدون فقد؛ DDS ‏512 كما هو؛ خرائط normal وspecular التقريبية ‏512 بصيغة WebP جودة 88 (ضغط بفقد). يتضمن الملف قوالب وكتالوج وفهرس. تغيير الصيغ حتى تظل الحزمة ملفاً واحداً أقل من حد GitHub وDrive. الصور الأصلية بدون فقد لجميع الملفات، بما فيها PNG ‏1024 والخرائط المساعدة، متاحة في مجلدات المستودع الأصلية وعلى دفعات ZIP السابقة. يمكن تحويل WebP لبرنامجك المناسب قبل الاستيراد، ولكن الضغط بفقد لا يمكن التراجع عنه.\n\nخرائط الوجه بأسلوب GTA IV وقد تحتاج تعديل UV حتى تتوافق مع DFF المطلوب في MTA:SA. يجب مطابقة اسم الخامة مع مادة DFF عند إدخالها في TXD، وتجربتها داخل اللعبة. خرائط normal وspecular مشتقة تقريبياً من diffuse وليست خرائط أصلية.\n''')
    with ZipFile(OUT) as z:
        assert z.testzip() is None
        counts=Counter(x.split('/')[0] for x in z.namelist())
        for folder in FOLDERS: assert counts[folder]==110,(folder,counts[folder])
        assert len(z.namelist())==len(set(z.namelist()))
        for rec in manifest:
            for folder,path in rec['files'].items():assert hashlib.sha256(z.read(path)).hexdigest()==rec['sha256'][folder]
    size=OUT.stat().st_size
    print('validated counts:',{k:counts[k] for k in FOLDERS},'bytes:',size,'MiB:',round(size/1048576,1))
    if size>=LIMIT: raise RuntimeError('Archive exceeds upload limit; adjust encoding before upload')

if __name__=='__main__': main()
