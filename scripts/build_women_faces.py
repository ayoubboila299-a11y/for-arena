#!/usr/bin/env python3
"""Create derivatives and a batch ZIP from female face atlases. Requires Pillow, NumPy, SciPy, ImageMagick."""
import sys, json, subprocess, zipfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from build_pack_pipeline import generate_normal_and_spec

root = Path(__file__).resolve().parents[1]
dest = root/'Female_Faces'

def build(start,end):
    for d in ('textures_512','normals_512','specular_512','dds_512'):
        (dest/d).mkdir(parents=True,exist_ok=True)
    rows=(end-start+5)//5
    sheet=Image.new('RGB',(1280,rows*280+45),(19,23,29));d=ImageDraw.Draw(sheet);d.text((12,16),f'FEMALE FACE TEXTURES {start:02}-{end:02}',fill='white')
    manifest=[];files=[]
    for n in range(start,end+1):
        name=f'female_{n:02}_head_diff_000.png';src=dest/'textures_1024'/name
        with Image.open(src) as im:
            if im.size!=(1024,1024):raise ValueError(f'Invalid dimensions: {src}')
            img=im.convert('RGB')
        small=img.resize((512,512),Image.Resampling.LANCZOS);png=dest/'textures_512'/name;small.save(png,optimize=True)
        normal,spec=generate_normal_and_spec(np.asarray(small,dtype=np.float32))
        norm=dest/'normals_512'/name.replace('head_diff','head_normal');sp=dest/'specular_512'/name.replace('head_diff','head_spec')
        Image.fromarray(normal).save(norm,optimize=True);Image.fromarray(spec).save(sp,optimize=True)
        dds=dest/'dds_512'/name.replace('.png','.dds');subprocess.run(['convert',str(png),'-define','dds:compression=dxt1','-define','dds:mipmaps=9',str(dds)],check=True)
        batch=[src,png,norm,sp,dds];files.extend(batch);manifest.append({'id':n,'files':[p.relative_to(dest).as_posix() for p in batch]})
        x=(n-start)%5*256;y=45+(n-start)//5*280;sheet.paste(img.resize((256,256),Image.Resampling.LANCZOS),(x,y));d.text((x+8,y+258),f'#{n:02}',fill='white')
    catalog=dest/f'catalog_{start:02}-{end:02}.jpg';sheet.save(catalog,quality=91)
    target=root/f'Female_Faces_{start:02}-{end:02}.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in files:z.write(p,p.relative_to(dest))
        z.write(catalog,'catalog.jpg')
        for name in ['gta4_uv_wireframe_1024.png','gta4_uv_wireframe_512.png']:
            z.write(root/'templates'/name, 'templates/'+name)
        z.writestr('manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
        z.writestr('اقرأني.txt',f'''خامات وجوه نسائية لشخصيات بالغة: {start:02}–{end:02}\n\nملفات PNG كاملة بدقة 1024 و512؛ DDS بدقة 512؛ خرائط normal وspecular تقريبية مشتقة من اللون؛ قوالب شبكة UV ومعاينة. العيون في جزء الوجه مفتوحة.\n\nهذه خامات وجه وليست سكنات DFF/TXD جاهزة، وهي مستوحاة من تخطيط GTA IV ولا يُضمن تطابقها مع أي موديل. لتستخدمها في MTA:SA اضبط UV على الموديل المستهدف، واستورد الصورة إلى TXD باسم المادة المطابق للـDFF. لم يتم اختبارها داخل اللعبة.\n''')
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        for name in ('textures_1024','textures_512','normals_512','specular_512','dds_512'):
            assert sum(x.startswith(name+'/') for x in z.namelist())==end-start+1
    print('Validated',target.name,'faces:',end-start+1,'bytes:',target.stat().st_size)
if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('usage: python scripts/build_women_faces.py FIRST LAST')
    build(int(sys.argv[1]),int(sys.argv[2]))
