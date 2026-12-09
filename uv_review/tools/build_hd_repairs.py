#!/usr/bin/env python3
"""Build manually reviewed experimental HD atlas repairs; not an automatic UV tool."""
import argparse, hashlib, importlib.util, json, sys, tempfile, zipfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance

p = argparse.ArgumentParser()
p.add_argument('--dragonff', type=Path, required=True)
p.add_argument('--skins', type=Path, required=True, help='PF_Skins root')
p.add_argument('--originals', type=Path, required=True, help='sa-skins root')
p.add_argument('--archives', type=Path, default=Path('new_archives'))
p.add_argument('--out', type=Path, default=Path('uv_review/hd-repairs'))
p.add_argument('--parts', type=int, nargs='+', choices=[1,2,3,4,5,6], default=[1,2,3,4,5,6])
a = p.parse_args()
sys.path.insert(0, str(a.dragonff))
from gtaLib import dff, txd
# Only the existing TXD writer and model renderer are used; no automatic UV proposal.
spec = importlib.util.spec_from_file_location('renderer', Path(__file__).with_name('smart_uv.py'))
s = importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
entries = {
 35: ('hmogar','hmogar','rebuild face, legs and hands with matching atlas layout',36),
 47: ('hmycr','HMYCR','replace objects in hand region',110),
 114: ('vla1','vla1','replace shoe and extra hand details with bandana and skin',110),
 147: ('wmybu','wmybu','replace eye in ear island with ear',147),
 154: ('wmybe','WMYBE','rebuild hands, feet and shoulder skin',154),
 174: ('sfr2','SFR2','replace objects in hand region',110),
 198: ('cwfyfr1','CWFYFR1','rebuild face, arms, hands and hat',93),
 241: ('smyst','SMYST','replace symbols on head with curly hair',241),
 261: ('wmycd1','WMYCD1','replace misplaced chin detail in ear island',261),
 278: ('lvfd1','LVFD1','regenerate turnout fabric and remove flag from hat patch',278),
 14: ('bmori','bmori','skin replaces white forearm area',14),
 15: ('bmost','bmost','jeans replaces shoe graphics on lower legs',15),
 93: ('wfyst','wfyst','dark fabric replaces bare upper torso',122),
 115: ('vla2','vla2','jacket fabric replaces exposed upper back',115),
 117: ('triada','TRIADA','suit fabric replaces mismapped back detail',117),
 122: ('dnb2','DNB2','shirt fabric replaces bare front and shoulders',122),
 295: ('torino','torino','jacket fabric replaces exposed upper arms',295),
 41: ('hfyst','HFYST','hands replace shoe sole in hand region',93),
 175: ('sfr3','sfr3','enhanced tattoo and hands replace objects on arms and hands',110),
 38: ('hfori','hfori','shirt fabric and skin replace shoe and black arm areas',38),
 78: ('wmotr1','tramp1','shirt fabric replaces face on torso',14),
 162: ('cwmyhb1','CWMYHB1','skin replaces black hand areas',162),
 196: ('cwfofr','CWFOFR','skin replaces black forearm areas',196),
 220: ('sbmocd','SBMOCD','skin replaces trouser fabric on legs',220),
 282: ('lvpd1','lvpd1','shirt fabric replaces black upper back',288),
}

def make(ident):
    e=Image.open(a.skins/'Authentic_Peds_Remaster'/f'SkinID{ident}.png').convert('RGBA')
    assert e.size == (1024,1024) and e.getchannel('A').getextrema() == (255,255)
    if ident in (35,47,114,147,154,174,198,241,261,278):
        return make_third(ident,e)
    if ident in (38,41,78,162,175,196,220,282):
        return make_next(ident,e)
    mask=Image.new('L',e.size); d=ImageDraw.Draw(mask)
    if ident == 14:
        box=(495,252,1024,532); donor=e.crop((10,100,380,420)).resize((529,280),Image.Resampling.LANCZOS)
        d.polygon([(496,326),(553,304),(614,254),(720,314),(1022,349),(1023,509),(500,531)],fill=255)
    elif ident == 15:
        box=(548,376,786,626); donor=e.crop((308,376,546,626)); d.rectangle((565,382,784,621),fill=255)
    elif ident == 93:
        box=(632,0,1024,330)
        donor=Image.open(a.skins/'Authentic_Peds_Remaster'/'SkinID122.png').convert('RGBA').crop((470,550,700,690)).resize((392,330),Image.Resampling.LANCZOS)
        d.rectangle((632,0,1023,325),fill=255)
    elif ident == 115:
        box=(0,240,166,530); donor=e.crop((240,240,406,530)); d.polygon([(0,250),(166,280),(166,508),(0,529)],fill=255)
    elif ident == 117:
        box=(180,0,440,310); donor=e.crop((0,690,260,1000)).resize((260,310),Image.Resampling.LANCZOS); d.rectangle((180,0,439,309),fill=255)
    elif ident == 122:
        box=(0,500,416,712); donor=e.crop((440,525,700,702)).resize((416,212),Image.Resampling.LANCZOS); d.rectangle((0,505,414,709),fill=255)
    elif ident == 295:
        box=(835,0,1024,360); donor=e.crop((0,10,189,370)); d.rectangle((838,0,1023,349),fill=255)
    layer=e.copy(); layer.paste(donor,box[:2]); blend=mask.filter(ImageFilter.GaussianBlur(2))
    fixed=Image.composite(layer,e,blend)
    if not np.array_equal(np.asarray(fixed)[np.asarray(blend)==0],np.asarray(e)[np.asarray(blend)==0]):
        raise ValueError('pixels changed outside edited area')
    return e, fixed, float((np.asarray(blend)>0).mean()*100)

def make_next(ident,e):
    # Each operation has explicit, hand-reviewed destination and enhanced donor.
    m=Image.new('L',e.size);d=ImageDraw.Draw(m);layer=e.copy()
    def put(box,donor,rect):
        layer.paste(donor,box[:2]);d.rectangle(rect,fill=255)
    if ident==38:
        put((500,790,1024,1024),e.crop((0,790,500,1024)).resize((524,234),Image.Resampling.LANCZOS),(500,790,1023,1023))
        put((688,455,850,650),e.crop((850,460,1012,655)),(692,460,849,645))
    elif ident==41:
        donor=Image.open(a.skins/'Authentic_Peds_Remaster'/'SkinID93.png').convert('RGBA').crop((0,492,408,1024)).resize((408,354),Image.Resampling.LANCZOS)
        put((0,670,408,1024),donor,(0,670,407,1023))
    elif ident==175:
        box=(545,233,1024,680);donor=Image.open(a.skins/'Authentic_Peds_Remaster'/'SkinID110.png').convert('RGBA').crop(box)
        put(box,donor,(545,233,1023,679))
    elif ident==78:
        donor=Image.open(a.skins/'Authentic_Peds_Remaster'/'SkinID14.png').convert('RGBA').crop((560,335,835,475)).resize((142,290),Image.Resampling.LANCZOS)
        put((218,290,360,580),ImageEnhance.Brightness(donor).enhance(.68),(220,300,357,574))
    elif ident==162:
        put((440,0,1024,80),e.crop((0,120,350,200)).resize((584,80),Image.Resampling.LANCZOS),(440,0,1023,77))
    elif ident==196:
        put((880,450,1024,700),e.crop((0,168,288,250)).resize((144,250),Image.Resampling.LANCZOS),(882,450,1023,695))
    elif ident==220:
        put((0,780,450,1024),e.crop((540,290,810,490)).resize((450,244),Image.Resampling.LANCZOS),(0,780,445,1023))
    elif ident==282:
        box=(0,0,590,255);donor=Image.open(a.skins/'Authentic_Peds_Remaster'/'SkinID288.png').convert('RGBA').crop(box)
        put(box,donor,(0,0,580,245))
    blend=m.filter(ImageFilter.GaussianBlur(2));fixed=Image.composite(layer,e,blend)
    if not np.array_equal(np.asarray(fixed)[np.asarray(blend)==0],np.asarray(e)[np.asarray(blend)==0]): raise ValueError('pixels changed outside edited area')
    return e,fixed,float((np.asarray(blend)>0).mean()*100)

def make_third(ident,e):
    # Explicit hand-designed transfers; model-generated inputs are saved in the repo.
    fixed=e.copy(); changed=np.zeros((1024,1024),dtype=bool)
    def enhanced(i):
        return Image.open(a.skins/'Authentic_Peds_Remaster'/f'SkinID{i}.png').convert('RGBA')
    def apply(source,rects):
        nonlocal fixed,changed
        mask=Image.new('L',e.size);draw=ImageDraw.Draw(mask)
        for rect in rects: draw.rectangle(rect,fill=255)
        blend=mask.filter(ImageFilter.GaussianBlur(2));changed |= np.asarray(blend)>0
        fixed=Image.composite(source,fixed,blend)
    def patch(box,donor,rects):
        layer=fixed.copy();layer.paste(donor,box[:2]);apply(layer,rects)
    if ident==35:
        other=enhanced(36)
        apply(other,[(0,770,1023,1023),(455,590,910,770)])
    elif ident==47:
        apply(enhanced(110),[(545,338,1023,685)])
    elif ident==114:
        apply(enhanced(175),[(553,0,1023,231)])
        apply(enhanced(110),[(553,232,1023,685)])
    elif ident==147:
        box=(455,638,592,725);donor=e.crop((636,819,740,900)).resize((137,87),Image.Resampling.LANCZOS)
        patch(box,donor,[(455,638,591,724)])
    elif ident==154:
        gen=Image.open(a.out/'generated-inputs'/'regenerated-154.png').convert('RGBA')
        if gen.size != e.size: raise ValueError('generated size mismatch')
        apply(gen,[(666,338,1023,563),(410,180,1023,338),(0,0,360,145),(730,560,1023,1023)])
    elif ident==174:
        apply(enhanced(110),[(545,307,1023,685)])
    elif ident==198:
        gen=Image.open(a.out/'generated-inputs'/'regenerated-198.png').convert('RGBA')
        if gen.size != e.size: raise ValueError('generated size mismatch')
        apply(gen,[(0,680,639,1023)])
        source=enhanced(93);donor=source.crop((0,492,408,1024)).resize((384,344),Image.Resampling.LANCZOS)
        skin=source.crop((650,260,1000,450)).resize((384,344),Image.Resampling.LANCZOS)
        arr=np.array(donor);dark=arr[:,:,:3].max(axis=2)<55;arr[dark]=np.array(skin)[dark]
        patch((640,680,1024,1024),Image.fromarray(arr),[(640,680,1023,1023)])
        donor=e.crop((50,505,185,610)).resize((384,175),Image.Resampling.LANCZOS)
        patch((640,480,1024,655),donor,[(640,485,1023,654)])
    elif ident==241:
        donor=e.crop((0,0,170,90)).resize((594,215),Image.Resampling.LANCZOS)
        patch((430,685,1024,900),donor,[(430,685,748,898),(750,685,1023,775)])
    elif ident==261:
        donor=e.crop((580,790,700,875)).resize((154,99),Image.Resampling.LANCZOS)
        patch((870,315,1024,414),donor,[(870,315,1023,413)])
    elif ident==278:
        gen=Image.open(a.out/'generated-inputs'/'regenerated-278.png').convert('RGBA')
        if gen.size != e.size: raise ValueError('generated size mismatch')
        apply(gen,[(0,385,1023,1023),(0,0,247,252),(512,264,1023,384)])
    if not np.array_equal(np.asarray(fixed)[~changed],np.asarray(e)[~changed]): raise ValueError('pixels changed outside blended masks')
    return e,fixed,float(changed.mean()*100)

a.out.mkdir(parents=True,exist_ok=True)
index={}
for path in sorted(a.archives.glob('GTA-SA-Peds-OriginalNames-*.zip')):
    with zipfile.ZipFile(path) as z:
        for r in json.loads(z.read('manifest.json')): index[r['id']]=(path,r)
allrows=[]
for part,ids in [(1,[14,15,93,115]),(2,[117,122,295]),(3,[38,41,78,162]),(4,[175,196,220,282]),(5,[35,47,114,147,154]),(6,[174,198,241,261,278])]:
    if part not in a.parts: continue
    path=a.out/f'HD-repairs-experimental-{part:02}.zip'
    rows=[]
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for ident in ids:
            model,target,description,donor_id=entries[ident]
            basepath,meta=index[ident]
            if meta['filename'] != model+'.txd' or meta['texture'].lower()!=target.lower() or not meta['enhanced']: raise ValueError('manifest mismatch')
            enhanced,fixed,area=make(ident)
            with zipfile.ZipFile(basepath) as basezip: source=basezip.read('txd/'+meta['filename'])
            base=txd.txd();base.load_memory(source)
            match=[t for t in base.native_textures if t.name.lower()==target.lower()]
            if len(match)!=1 or bytes(match[0].to_rgba())!=enhanced.tobytes(): raise ValueError('enhanced baseline mismatch')
            result=s.replace_texture(source,target,fixed)
            output=txd.txd();output.load_memory(result)
            outtex=[t for t in output.native_textures if t.name.lower()==target.lower()]
            if len(outtex)!=1 or bytes(outtex[0].to_rgba())!=fixed.tobytes() or len(base.native_textures)!=len(output.native_textures): raise ValueError('output mismatch')
            for t in base.native_textures:
                if t.name.lower()!=target.lower():
                    others=[x for x in output.native_textures if x.name==t.name]
                    if len(others)!=1 or others[0].to_mem()!=t.to_mem(): raise ValueError('additional texture changed')
            original=Image.open(a.skins/f'SkinID{ident}.png').convert('RGBA')
            mesh=dff.dff();mesh.load_file(str(a.originals/'public/skins'/f'{model}.dff'))
            old=txd.txd();old.load_file(str(a.originals/'public/skins'/f'{model}.txd'))
            preview=Path(tmp)/str(ident);preview.mkdir()
            missing=s.model_preview(mesh,old,target,original,enhanced,fixed,preview)
            if missing: raise ValueError(f'missing preview textures: {missing}')
            (a.out/f'preview-{ident}.jpg').write_bytes((preview/'model-preview.jpg').read_bytes())
            z.writestr('txd/'+meta['filename'],result)
            row={'id':ident,'filename':meta['filename'],'texture':target,'description':description,'enhanced_donor_id':donor_id,'edited_atlas_percent_including_blend':round(area,2),'sha256':hashlib.sha256(result).hexdigest()}
            if ident==114: row['additional_enhanced_donor_ids']=[175]
            if ident in (154,198,278):
                gp=a.out/'generated-inputs'/f'regenerated-{ident}.png'
                row['generated_input']=gp.name
                row['generated_input_sha256']=hashlib.sha256(gp.read_bytes()).hexdigest()
            rows.append(row)
        z.writestr('manifest.json',json.dumps(rows,indent=2)+'\n')
        z.writestr('README.txt','EXPERIMENTAL partial HD repairs only; no in-game testing. Back up gta3.img. Install base first, then these TXDs last. Original gta3.img filenames, not numeric IDs. Details and previews: uv_review/hd-repairs/README.md.\n')
    with zipfile.ZipFile(path) as z:
        if z.testzip(): raise ValueError('CRC error')
        for r in rows:
            if hashlib.sha256(z.read('txd/'+r['filename'])).hexdigest()!=r['sha256']: raise ValueError('ZIP mismatch')
    allrows.extend(rows)
# Rebuild the combined manifest from all parts present, including untouched parts.
combined=[]
for part in range(1,7):
    path=a.out/f'HD-repairs-experimental-{part:02}.zip'
    if path.exists():
        with zipfile.ZipFile(path) as z: combined.extend(json.loads(z.read('manifest.json')))
(a.out/'manifest-all.json').write_text(json.dumps(combined,indent=2)+'\n')
print(json.dumps(allrows,indent=2))
