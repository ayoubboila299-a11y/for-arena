"""Subprocess-only RenderWare DFF reader and orthographic z-buffer renderer."""
import os
# Limits supplement file and geometry caps; this is not an OS security sandbox.
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (25, 26))
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024**2, 16 * 1024**2))
except (ImportError, OSError, ValueError):
    pass
import base64
import io
import json
import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'vendor'))
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from gtaLib import dff

MAX_VERTICES = 15000
MAX_TRIANGLES = 20000


def png(image):
    data = io.BytesIO()
    image.save(data, format='PNG', optimize=True)
    return base64.b64encode(data.getvalue()).decode('ascii')


def parse_model(data):
    if not (12 <= len(data) <= 4 * 1024 * 1024):
        raise ValueError('حجم DFF غير صالح')
    # Require a conventional top-level clump; reject other variants conservatively.
    if int.from_bytes(data[0:4], 'little') != 0x10:
        raise ValueError('DFF غير مدعوم: المطلوب ملف شخصية RenderWare عادي')
    declared = int.from_bytes(data[4:8], 'little')
    end = declared + 12
    if end > len(data) or any(data[end:]):
        raise ValueError('حجم مقطع DFF غير متطابق أو يحتوي مقاطع إضافية')
    obj = dff.dff()
    obj.load_memory(data[:end])
    if len(obj.clumps) != 1:
        raise ValueError('المعاينة تدعم clump واحد فقط')
    clump = obj.clumps[0]
    if len(clump.geometry_list) != 1 or len(clump.atomic_list) != 1:
        raise ValueError('المعاينة تدعم مجسّمًا واحدًا فقط؛ هذا الملف متعدد المجسمات')
    g = clump.geometry_list[0]
    if len(g.materials) != 1 or len(g.materials[0].textures) != 1:
        raise ValueError('المعاينة تدعم خامة واحدة فقط؛ الملف متعدد الخامات أو بدون خامة')
    if len(g.uv_layers) != 1:
        raise ValueError('المعاينة تحتاج طبقة UV واحدة بالضبط')
    if not (3 <= len(g.vertices) <= MAX_VERTICES and 1 <= len(g.triangles) <= MAX_TRIANGLES):
        raise ValueError('عدد الرؤوس أو المثلثات خارج الحدود المسموحة')
    v = np.asarray(g.vertices, dtype=np.float64)
    uv = np.asarray(g.uv_layers[0], dtype=np.float64)
    tris = np.asarray([(t.a, t.b, t.c) for t in g.triangles], dtype=np.int32)
    if uv.shape != (len(v), 2) or v.shape[1:] != (3,) or not np.isfinite(v).all() or not np.isfinite(uv).all():
        raise ValueError('بيانات الرؤوس أو UV غير سليمة')
    if tris.min() < 0 or tris.max() >= len(v) or any(t.material != 0 for t in g.triangles):
        raise ValueError('فهارس المثلثات أو المواد غير سليمة')
    if np.abs(uv).max() > 8 or np.ptp(uv[tris], axis=1).max() > 2:
        raise ValueError('إحداثيات UV خارج نطاق المعاينة المدعوم')
    span = np.ptp(v, axis=0)
    if span[0] < 1e-5 or not all(1e-6 < x < 1e5 for x in span):
        raise ValueError('أبعاد المجسم غير صالحة')
    name = str(g.materials[0].textures[0].name)[:100]
    return v, uv, tris, name


def render(v, uv, tris, tex):
    """Simple static orthographic rasterizer, no skin animation or game lighting."""
    tex = np.asarray(tex.convert('RGBA'))
    h, w = tex.shape[:2]
    cw, ch = 380, 620
    img = Image.new('RGB', (cw * 4, ch + 34), (23, 30, 36))
    draw = ImageDraw.Draw(img)
    # GTA SA ped bind coordinates used here: X=vertical, Z=horizontal, Y=depth.
    # Orthographic camera angles and lack of lighting make seams easier to inspect.
    X, Y, Z = v[:, 0], v[:, 1], v[:, 2]
    for k, (hor, dep, label) in enumerate(((Z,Y,'FRONT'),(-Z,-Y,'BACK'),(Y,-Z,'LEFT'),(-Y,Z,'RIGHT'))):
        spanx = max(float(np.ptp(hor)), .01); spany = max(float(np.ptp(X)), .01)
        scale = min((cw-48)/spanx, (ch-30)/spany)
        xp = (hor-(hor.max()+hor.min())/2)*scale+cw/2
        yp = ((X.max()+X.min())/2-X)*scale+ch/2
        buf = np.full((ch,cw,3),(31,39,46),dtype=np.uint8)
        depth = np.full((ch,cw), -np.inf)
        for ids in tris:
            x, y = xp[ids], yp[ids]
            x0=max(0,math.floor(x.min())); x1=min(cw-1,math.ceil(x.max()))
            y0=max(0,math.floor(y.min())); y1=min(ch-1,math.ceil(y.max()))
            if x0>=x1 or y0>=y1: continue
            den=(y[1]-y[2])*(x[0]-x[2])+(x[2]-x[1])*(y[0]-y[2])
            if abs(den)<1e-7: continue
            xx, yy = np.meshgrid(np.arange(x0,x1+1)+.5, np.arange(y0,y1+1)+.5)
            a=((y[1]-y[2])*(xx-x[2])+(x[2]-x[1])*(yy-y[2]))/den
            b=((y[2]-y[0])*(xx-x[2])+(x[0]-x[2])*(yy-y[2]))/den
            c=1-a-b; z=a*dep[ids[0]]+b*dep[ids[1]]+c*dep[ids[2]]
            zd=depth[y0:y1+1,x0:x1+1]
            mask=(a>=-1e-6)&(b>=-1e-6)&(c>=-1e-6)&(z>zd)
            if not mask.any(): continue
            coords=uv[ids]
            tx=np.floor((a*coords[0,0]+b*coords[1,0]+c*coords[2,0])*w).astype(np.int64)%w
            ty=np.floor((a*coords[0,1]+b*coords[1,1]+c*coords[2,1])*h).astype(np.int64)%h
            pixels=tex[ty,tx];mask &= pixels[:,:,3] >= 128
            target=buf[y0:y1+1,x0:x1+1];target[mask]=pixels[mask,:3];zd[mask]=z[mask]
        img.paste(Image.fromarray(buf),(k*cw,34))
        draw.text((k*cw+12,9),label,fill=(240,240,240))
    return img


def uv_overlay(uv, tris, texture):
    # Overlay the original atlas: view only, never modify the texture itself.
    img=texture.convert('RGBA').resize((768,768),Image.Resampling.LANCZOS).convert('RGB')
    d=ImageDraw.Draw(img,'RGBA')
    for t in tris:
        coords=uv[t]
        # Draw translated triangle edges into the 0..1 tile, matching the
        # repeat sampler used by render(). This handles e.g. GTA skin 124
        # whose V coordinates are predominantly between 1 and 2.
        lo=np.floor(coords.min(axis=0)).astype(int)
        hi=np.floor(coords.max(axis=0)).astype(int)
        for sx in range(lo[0], hi[0]+1):
            for sy in range(lo[1], hi[1]+1):
                pts=[(int((x-sx)*767),int((y-sy)*767)) for x,y in coords]
                d.line(pts+[pts[0]],fill=(0,255,130,125),width=1)
    return img


def run(payload):
    data = base64.b64decode(payload['dff'],validate=True)
    raw = base64.b64decode(payload['texture'],validate=True)
    if not raw or len(raw)>12*1024*1024: raise ValueError('حجم الصورة غير صالح')
    im=Image.open(io.BytesIO(raw))
    if getattr(im,'n_frames',1)!=1 or im.width*im.height > 16777216: raise ValueError('الصورة متحركة أو كبيرة جدًا')
    im.load()
    v,uv,tris,name=parse_model(data)
    outside=np.logical_or(uv < 0, uv > 1).any(axis=1)
    report={'vertices':len(v),'triangles':len(tris),'texture':name,'uv_layers':1,
            'uv_outside_vertices':int(outside.sum()),'image_width':im.width,'image_height':im.height}
    return {'ok':True,'report':report,'views':png(render(v,uv,tris,im)), 'uv':png(uv_overlay(uv,tris,im))}


def main():
    try:
        payload=json.load(sys.stdin)
        print(json.dumps(run(payload)))
    except Exception as exc:
        # Never print raw parser errors or user-controlled input.
        message=str(exc) if isinstance(exc,ValueError) and len(str(exc))<180 else 'تعذر قراءة DFF أو الصورة؛ الملف تالف أو غير مدعوم'
        print(json.dumps({'ok':False,'error':message}))

if __name__=='__main__': main()
