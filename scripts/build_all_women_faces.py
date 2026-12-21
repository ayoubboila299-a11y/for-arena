#!/usr/bin/env python3
"""Collect the existing women's face collections in one GitHub-sized ZIP."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from collections import Counter
from hashlib import sha256
import json, re, struct

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'All_Women_Faces_60.zip'
COLLECTIONS = (
    ('Natural_01-10', 'Female_Faces', 'female', 10, 'catalog_01-10.jpg'),
    ('Glamour_01-20', 'Glamour_Faces', 'glamour', 20, 'catalog_01-20.jpg'),
    ('Cute_Glamour_01-10', 'Cute_Glamour_Faces', 'cute_glamour', 10, 'catalog_01-10.jpg'),
    ('Reference_Cute_01-20', 'Reference_Cute_Faces', 'ref_cute', 20, 'catalog_01-20.jpg'),
)
README = '''كل خامات الوجوه النسائية — 60 خامة\n\nالمجموع: الطبيعية 01–10 (10)، الغلام 01–20 (20)، نسخ كيوت الغلام 01–10 (10)، والكيوت المستوحى من الصور المرجعية 01–20 (20). بعض هذه الصور نسخ معدلة من وجوه سابقة وليست كلها شخصيات مستقلة تماماً.\n\nلكل وجه: صورة PNG أصلية بدون فقد بدقة 1024×1024 وصورة DDS بدقة 512. توجد معاينات وفهرس بكل الملفات وقوالب UV. الوجوه داخل الحزمة عيونها مفتوحة في منطقة الوجه.\n\nلإبقاء الملف تحت حد GitHub وDrive، لا يحتوي هذا الملف على PNG 512 أو خرائط normal/specular؛ تلك الملفات متاحة ضمن مجموعات الدفعات الفردية ومجلدات المجموعات في المستودع. لم يتم تقليل جودة صور PNG 1024 في هذه الحزمة.\n\nالخامات بأسلوب GTA IV وليست سكنات DFF/TXD جاهزة، وقد تحتاج ضبط UV لموديلك في MTA:SA ومطابقة اسم الخامة داخل TXD مع مادة DFF. لم تُختبر في اللعبة. الشعر الطويل يتطلب موديل شعر مجسّم؛ الخامة وحدها لا تصنعه.\n'''

def build():
    manifest=[]
    with ZipFile(OUTPUT,'w',ZIP_DEFLATED,compresslevel=4) as z:
        for folder,dirname,prefix,count,catalog in COLLECTIONS:
            root=ROOT/dirname
            for kind,ext in (('textures_1024','png'),('dds_512','dds')):
                found=sorted((root/kind).glob(f'{prefix}_*_head_diff_000.{ext}'))
                indices=[int(re.search(r'_(\d+)_head_',p.name).group(1)) for p in found]
                assert sorted(indices)==list(range(1,count+1)),(dirname,kind,indices)
            for i in range(1,count+1):
                files={}
                for kind,ext in (('textures_1024','png'),('dds_512','dds')):
                    p=root/kind/f'{prefix}_{i:02}_head_diff_000.{ext}'
                    data=p.read_bytes()
                    if ext=='png':
                        assert data[:8]==b'\x89PNG\r\n\x1a\n' and struct.unpack('>II',data[16:24])==(1024,1024),p
                    else: assert data[:4]==b'DDS ',p
                    arc=f'{folder}/{kind}/{p.name}';z.writestr(arc,data);files[kind]={'path':arc,'sha256':sha256(data).hexdigest()}
                manifest.append({'collection':folder,'id':i,'files':files})
            z.write(root/catalog,f'{folder}/catalog.jpg')
        for name in ('gta4_uv_wireframe_1024.png','gta4_uv_wireframe_512.png'):
            z.write(ROOT/'templates'/name,'templates/'+name)
        z.writestr('manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
        z.writestr('اقرأني.txt',README)
    with ZipFile(OUTPUT) as z:
        assert z.testzip() is None
        assert len(manifest)==60
        assert Counter(m['collection'] for m in manifest)=={x[0]:x[3] for x in COLLECTIONS}
        hashes=[]
        for m in manifest:
            for kind,item in m['files'].items():
                data=z.read(item['path']);assert sha256(data).hexdigest()==item['sha256']
                if kind=='textures_1024':hashes.append(item['sha256'])
        assert len(set(hashes))==60
        assert len(z.namelist())==len(set(z.namelist()))
    size=OUTPUT.stat().st_size
    if size>=99_000_000:raise RuntimeError(f'Archive is too large for GitHub: {size}')
    print('Verified',len(manifest),'sets,',len(hashes),'unique PNGs, 60 DDS,',size,'bytes')
if __name__=='__main__':build()
