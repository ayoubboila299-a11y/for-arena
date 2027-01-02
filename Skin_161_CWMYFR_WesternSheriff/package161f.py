import os, shutil, zipfile
W='/tmp/work_161'; OUT='/home/user/for-arena/Skin_161_CWMYFR_WesternSheriff'
shutil.copy(f'{W}/txd2048_v12.bin',f'{OUT}/cwmyfr.txd')
shutil.copy(f'{W}/txd1024_v12.bin',f'{OUT}/1024/cwmyfr.txd')
shutil.copy(f'{W}/design161_finalv12.png',f'{OUT}/161_cwmyfr_2048.png')
shutil.copy(f'{W}/preview_qa161_v12.jpg',f'{OUT}/preview.jpg')
print('TXD2048',os.path.getsize(f'{OUT}/cwmyfr.txd'),'TXD1024',os.path.getsize(f'{OUT}/1024/cwmyfr.txd'))
for s in ['phaseU_crops161.py','phaseV_composite161.py','phaseW_fix161.py','package161f.py']:
    shutil.copy(f'{W}/{s}',f'{OUT}/{s}')
zipname=f'{OUT}/Skin_161_CWMYFR_WesternSheriff.zip'
if os.path.exists(zipname): os.remove(zipname)
with zipfile.ZipFile(zipname,'w',zipfile.ZIP_DEFLATED) as z:
    base='Skin_161_CWMYFR_WesternSheriff'
    for root,dirs,files in os.walk(OUT):
        for fn in files:
            if fn.endswith('.zip'): continue
            p=os.path.join(root,fn)
            z.write(p,os.path.join(base,os.path.relpath(p,OUT)))
print('zip',os.path.getsize(zipname))
print('DONE')
