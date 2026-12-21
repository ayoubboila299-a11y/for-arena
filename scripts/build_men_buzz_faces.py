#!/usr/bin/env python3
"""Build a batch ZIP and derived files from adult male buzz-fade face maps."""
import sys,json,subprocess,zipfile
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from build_pack_pipeline import generate_normal_and_spec
ROOT=Path(__file__).resolve().parents[1];DEST=ROOT/'Men_Buzz_Fade_Faces'
def build(start,end):
 for d in ('textures_512','normals_512','specular_512','dds_512'):(DEST/d).mkdir(parents=True,exist_ok=True)
 sheet=Image.new('RGB',(1280,((end-start+5)//5)*280+45),(19,23,29));draw=ImageDraw.Draw(sheet);draw.text((12,16),f'BUZZ FADE MEN FACE TEXTURES {start:02}-{end:02}',fill='white');manifest=[];files=[]
 for n in range(start,end+1):
  name=f'fade_male_{n:02}_head_diff_000.png';src=DEST/'textures_1024'/name
  with Image.open(src) as im:
   if im.size!=(1024,1024):raise ValueError(src)
   img=im.convert('RGB')
  small=img.resize((512,512),Image.Resampling.LANCZOS);png=DEST/'textures_512'/name;small.save(png,optimize=True)
  normal,spec=generate_normal_and_spec(np.asarray(small,dtype=np.float32));norm=DEST/'normals_512'/name.replace('head_diff','head_normal');sp=DEST/'specular_512'/name.replace('head_diff','head_spec');Image.fromarray(normal).save(norm,optimize=True);Image.fromarray(spec).save(sp,optimize=True)
  dds=DEST/'dds_512'/name.replace('.png','.dds');subprocess.run(['convert',str(png),'-define','dds:compression=dxt1','-define','dds:mipmaps=9',str(dds)],check=True)
  batch=[src,png,norm,sp,dds];files+=batch;manifest.append({'id':n,'files':[p.relative_to(DEST).as_posix() for p in batch]})
  x=(n-start)%5*256;y=45+(n-start)//5*280;sheet.paste(img.resize((256,256),Image.Resampling.LANCZOS),(x,y));draw.text((x+8,y+258),f'#{n:02}',fill='white')
 catalog=DEST/f'catalog_{start:02}-{end:02}.jpg';sheet.save(catalog,quality=91);target=ROOT/f'Men_Buzz_Fade_Faces_{start:02}-{end:02}.zip'
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
  for p in files:z.write(p,p.relative_to(DEST))
  z.write(catalog,'catalog.jpg')
  for name in ('gta4_uv_wireframe_1024.png','gta4_uv_wireframe_512.png'):z.write(ROOT/'templates'/name,'templates/'+name)
  z.writestr('manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
  z.writestr('اقرأني.txt',f'''وجوه رجالية لشخصيات بالغة بقصات قصيرة مستوحاة من الصور المرجعية: {start:02}–{end:02}\n\nPNG ‏1024 و512، DDS ‏512، خرائط normal وspecular تقريبية مشتقة من اللون، شبكة UV وكتالوج. تم الإبقاء على العيون مفتوحة في موضع الوجه. رقم 09 يشترك مع 08 في مناطق خارج الوجه، ورقعتا العين المنفصلتان في 15 و16 مأخوذتان من خامات أخرى بعد إصلاحهما.\n\nهذه خامات تصميم وليست سكنات DFF/TXD. التخطيط مستوحى من GTA IV ولا يُضمن تطابقه مع أي موديل؛ اضبط UV للرأس، واستورد الخامة في TXD بالاسم المطابق لمادة DFF، واختبر النتيجة في MTA. لم يتم اختبارها داخل اللعبة أو على موديل محدد. خرائط normal وspecular تقريبية.\n''')
 with zipfile.ZipFile(target) as z:
  assert z.testzip() is None
  for n in ('textures_1024','textures_512','normals_512','specular_512','dds_512'):assert sum(p.startswith(n+'/') for p in z.namelist())==end-start+1
 print('Validated',target.name,'sets:',end-start+1,'bytes:',target.stat().st_size)
if __name__=='__main__':
 if len(sys.argv)!=3:raise SystemExit('usage: build_men_buzz_faces.py FIRST LAST')
 build(int(sys.argv[1]),int(sys.argv[2]))
