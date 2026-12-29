#!/usr/bin/env python
"""Face transplant onto triboss head (ID120 Sisi) using the supplied bots' method:
MediaPipe FaceLandmarker (468 pts) on the photo and on a STOCK-texture render of
the model head (natural proportions), Delaunay triangle warp of the photo into
render space (bot2), then bot1-style inverse UV sampling (LinearNDInterpolator:
every island texel samples the warped face at its own render position) with
mirrored-half guard, LAB skin-tone unification, neck smoothing, side-hair
recolor and a broad distance-feather blend."""
import sys, struct
sys.path.insert(0, '/home/user/for-arena/Skin_Discord_Bot')
import numpy as np, cv2
from PIL import Image
import skinengine as se
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
from scipy.interpolate import LinearNDInterpolator

MODEL = 'triboss'
PHOTO_PATH = '/tmp/sisi_ref1.jpg'
DESIGN = f'/tmp/work_sisi/out/{MODEL}_sisi_2048.png'
HEAD_R = 2048
LM_MODEL = '/tmp/bot2/face_landmarker.task'
HAIR_MODEL = '/tmp/bot2/hair_segmenter.tflite'
_buf = open(LM_MODEL, 'rb').read()

# ---------------------------------------------------------------- landmarks
def _detector(nfaces, conf):
    return vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=_buf),
        num_faces=nfaces, min_face_detection_confidence=conf,
        min_face_presence_confidence=conf)

def landmarks_photo(rgb):
    with vision.FaceLandmarker.create_from_options(_detector(1, 0.2)) as fm:
        r = fm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not r.face_landmarks:
        return None
    h, w = rgb.shape[:2]
    return np.float32([(p.x * w, p.y * h) for p in r.face_landmarks[0][:468]])

def _plausible(pts, size):
    eyes = np.array([pts[[33, 133]].mean(0), pts[[362, 263]].mean(0)])
    ed = float(np.linalg.norm(eyes[0] - eyes[1]))
    if ed < max(14.0, 0.045 * size):
        return False
    roll = abs(float(np.degrees(np.arctan2(eyes[1][1] - eyes[0][1], eyes[1][0] - eyes[0][0]))))
    if roll > 28:
        return False
    if pts[152, 1] - eyes[:, 1].mean() < 1.2 * ed:
        return False
    if abs(pts[1, 0] - eyes[:, 0].mean()) > 0.7 * ed:
        return False
    return True

def landmarks_model(im_pil):
    """Robust detection on a rendered head (bot1 variants + plausibility)."""
    base = np.ascontiguousarray(np.array(im_pil.convert('RGB')))
    h0, w0 = base.shape[:2]
    size = max(h0, w0)
    def clahe(a):
        lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB)
        lab[..., 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[..., 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    def gamma_lift(a, g=1.35):
        lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** (1.0 / g)) * 255.0, 0, 255).astype(np.uint8)
        return lut[a]
    def padded(a):
        p = int(.3 * max(a.shape[:2]))
        bg = tuple(int(x) for x in a[2, 2])
        return cv2.copyMakeBorder(a, p, p, p, p, cv2.BORDER_CONSTANT, value=bg), p
    variants = [(base, 0), padded(base), (clahe(base), 0), padded(clahe(base)), padded(gamma_lift(base))]
    best = None
    for arr, off in variants:
        h, w = arr.shape[:2]
        det = arr
        if max(h, w) > 544:
            sc = 544.0 / max(h, w)
            det = cv2.resize(arr, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
        dh, dw = det.shape[:2]
        with vision.FaceLandmarker.create_from_options(_detector(4, 0.06)) as fm:
            r = fm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(det)))
        for face in r.face_landmarks:
            pts = np.array([[p.x * dw, p.y * dh] for p in face[:468]], dtype=float)
            pts = pts * (np.array([w, h], float) / np.array([dw, dh], float)) - off
            if not _plausible(pts, size):
                continue
            area = float((pts[:, 0].max() - pts[:, 0].min()) * (pts[:, 1].max() - pts[:, 1].min()))
            if best is None or area > best[0]:
                best = (area, pts)
        if best is not None:
            break
    return None if best is None else np.float32(best[1])

# ---------------------------------------------------------------- warp chain (bot2)
def warp(src, sp, dp, size):
    out = np.zeros((size[1], size[0], 3), np.uint8)
    sub = cv2.Subdiv2D((0, 0, size[0], size[1]))
    pts = np.clip(dp, 0, [size[0] - 1, size[1] - 1]).astype(np.float32)
    for p in pts:
        sub.insert((float(p[0]), float(p[1])))
    for t in sub.getTriangleList().reshape(-1, 3, 2):
        ids = [int(((pts - v) ** 2).sum(1).argmin()) for v in t]
        d, s = pts[ids], sp[ids]
        x, y, bw, bh = cv2.boundingRect(d)
        if x < 0 or y < 0 or x + bw > size[0] or y + bh > size[1]:
            continue
        m = cv2.getAffineTransform(np.float32(s), np.float32(d - [x, y]))
        patch = cv2.warpAffine(src, m, (bw, bh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        mask = np.zeros((bh, bw), np.uint8)
        cv2.fillConvexPoly(mask, np.int32(d - [x, y]), 255)
        out[y:y + bh, x:x + bw][mask > 0] = patch[mask > 0]
    return out

def blend(base, face, mask):
    """Feather relative to the painted region's own size (bot2 uses 4.5% of
    texture width; triboss's face island is small, so scale by max distance)."""
    dist = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    feather = max(0.30 * float(dist.max()), 3.0)
    soft = np.clip(dist / feather, 0, 1)
    soft = (soft * soft * (3 - 2 * soft))[..., None]
    return (face * soft + base * (1 - soft)).astype(np.uint8)

def lab(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

def skin_tone(pixels):
    lo, hi = np.percentile(pixels[:, 0], [50, 85])
    return np.median(pixels[(pixels[:, 0] >= lo) & (pixels[:, 0] <= hi)], axis=0)

def recolor(rgb, old, new):
    a = lab(rgb)
    skin = ((np.hypot(a[..., 1] - old[1], a[..., 2] - old[2]) < 14)
            & (a[..., 1] - 128 > 0.65 * (old[1] - 128))
            & (np.abs(a[..., 0] - old[0]) < 80) & (a[..., 0] > 30)).astype(np.uint8)
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    shade = (a[..., 1] - 128 > 0.3 * (old[1] - 128)) & (a[..., 2] > 130) & (a[..., 0] > 12) & (a[..., 0] < old[0])
    for _ in range(3):
        skin |= (cv2.dilate(skin, np.ones((5, 5), np.uint8)) > 0) & shade
    soft = cv2.GaussianBlur(skin.astype(np.float32), (7, 7), 0)[..., None]
    target = new + (a - old) * [0.5, 1, 1]
    count, regions = cv2.connectedComponents(skin)
    for i in range(1, count):
        m = regions == i
        if m.sum() > 400:
            target[m] = new + (a[m] - np.median(a[m], axis=0)) * [0.5, 1, 1]
    a = np.clip(a + (target - a) * soft, 0, 255).astype(np.uint8)
    return cv2.cvtColor(a, cv2.COLOR_LAB2RGB)

def skin_like(rgb):
    return cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb), (40, 135, 80), (255, 180, 127)) > 0

def hair_color(rgb):
    try:
        opts = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_buffer=open(HAIR_MODEL, 'rb').read()),
            output_category_mask=True)
        with vision.ImageSegmenter.create_from_options(opts) as seg:
            r = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
            mask = np.squeeze(r.category_mask.numpy_view()) == 1
        if mask.mean() < .01:
            return None
        inner = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        return np.median(lab(rgb)[inner if inner.sum() > 100 else mask], axis=0)
    except Exception as e:
        print('hair segmenter unavailable:', e)
        return None

def recolor_hair(tex, original, head, crown, new):
    o = lab(original)
    top = crown & ~skin_like(original)
    if new is None or top.sum() < 0.3 * max(crown.sum(), 1):
        return tex, np.zeros(head.shape, bool)
    old = np.median(o[top], axis=0)
    hair = (head & (np.hypot(o[..., 1] - old[1], o[..., 2] - old[2]) < 14)
            & (np.abs(o[..., 0] - old[0]) < 40)
            & ~(skin_like(original) & (o[..., 0] > old[0] + 18)))
    soft = cv2.GaussianBlur(hair.astype(np.float32), (5, 5), 0)[..., None]
    a = lab(tex)
    target = new + (a - old) * [0.8, 0.5, 0.5]
    a = np.clip(a + (target - a) * soft, 0, 255).astype(np.uint8)
    return cv2.cvtColor(a, cv2.COLOR_LAB2RGB), hair

def smooth_skin(tex, mask, new):
    if mask.sum() < 50:
        return tex
    a = lab(tex)
    m = mask.astype(np.float32)
    shade = np.where(mask, a[..., 0] - np.median(a[..., 0][mask]), 0).astype(np.float32)
    sigma = max(tex.shape[1] / 90, 2)
    shade = cv2.GaussianBlur(shade, (0, 0), sigma) / np.maximum(cv2.GaussianBlur(m, (0, 0), sigma), 1e-3)
    target = np.empty_like(a)
    target[..., 0] = new[0] + np.clip(shade * .45, -25, 15)
    target[..., 1:] = new[1:]
    soft = cv2.GaussianBlur(m, (7, 7), 0)[..., None]
    a = np.clip(a + (target - a) * soft, 0, 255).astype(np.uint8)
    return cv2.cvtColor(a, cv2.COLOR_LAB2RGB)

# ---------------------------------------------------------------- geometry
g = se.load_geometry(open(f'/tmp/slim/{MODEL}.dff', 'rb').read())
parts = se.classify_parts(g)
tri_head = np.isin(g.isl, parts['HEAD'])
hv = np.zeros(len(g.v), bool)
hv[np.unique(g.tri[tri_head].ravel())] = True

design_pil = Image.open(DESIGN).convert('RGB')
big = np.array(design_pil)
h, w = big.shape[:2]
print('design', w, h)

# front head raster at HEAD_R with UV map (same projection as se.render yaw=0)
hb = se.part_box(g, parts['HEAD'])
print('head box', hb)
up, dep, lat = g.v[:, 0], g.v[:, 1], g.v[:, 2]
sc = HEAD_R / hb[2]
P = np.c_[(lat - hb[0]) * sc + HEAD_R / 2, HEAD_R / 2 - (up - hb[1]) * sc]
uvmap, ti, bc = se._raster(P, g.tri, HEAD_R, HEAD_R, dep, g.uv)
on_head = (ti >= 0) & tri_head[np.maximum(ti, 0)]

# detection render: STOCK kewka texture (natural proportions), fallback design
def decode_kewka(path):
    d = open(path, 'rb').read()
    ww, hh = struct.unpack_from('<HH', d, 132)
    pix = np.frombuffer(d, dtype=np.uint8, count=ww * hh * 4, offset=144).reshape(hh, ww, 4)
    return pix[..., :3][:, :, ::-1].copy()  # BGRA -> RGB
stock = decode_kewka(f'/tmp/slim/{MODEL}.txd')
print('stock tex', stock.shape)
stock_big = cv2.resize(stock, (1024, 512), interpolation=cv2.INTER_LANCZOS4)
shot_stock = se.render(g, stock_big, 0.0, HEAD_R, HEAD_R, hb, ss=1, bg=(128, 128, 128))
Image.fromarray(shot_stock).save('/tmp/work_sisi/diag_shot_stock.png')
dp = landmarks_model(Image.fromarray(shot_stock))
shot_shaded = se.render(g, big, 0.0, HEAD_R, HEAD_R, hb, ss=1, bg=(128, 128, 128))
Image.fromarray(shot_shaded).save('/tmp/work_sisi/diag_shot.png')
if dp is None:
    print('WARNING: stock landmarks failed, falling back to design render')
    dp = landmarks_model(Image.fromarray(shot_shaded))
print('dp:', None if dp is None else dp.shape)
if dp is None:
    raise SystemExit('no face landmarks on model render')

# photo landmarks
src = np.array(Image.open(PHOTO_PATH).convert('RGB'))
sp = landmarks_photo(src)
print('sp:', None if sp is None else sp.shape, 'photo', src.shape)
if sp is None:
    raise SystemExit('no face landmarks on photo')

# midline alignment (bot2)
middle = [10, 168, 1, 0, 152]
dp = np.float32(dp)
mcx = HEAD_R / 2 - hb[0] * (HEAD_R / hb[2])   # mesh symmetry axis column (lat=0)
dp[:, 0] += mcx - dp[middle, 0].mean()
print('mesh centerline col', round(float(mcx), 1))

# forehead extension: lift top landmarks up the dome (photo hairline higher)
dome_top = float(np.nonzero(on_head)[0].min())
chin_y = float(dp[152, 1]); brow_y = float(dp[[107, 336]].mean(0)[1]); ftop_y = float(dp[10, 1])
desired = dome_top + 0.20 * (chin_y - dome_top)
shift = ftop_y - desired
print('dome_top', dome_top, 'dp10y', ftop_y, 'browy', brow_y, 'chiny', chin_y, 'shift', round(shift, 1))
if shift > 0:
    span = max(brow_y - ftop_y, 1.0)
    ramp = np.clip((brow_y - dp[:, 1]) / span, 0, 1)
    dp[:, 1] -= (shift * ramp).astype(np.float32)

# widen lower hull (bot2) so beard/chin transfer fully
hull = cv2.convexHull(sp.astype(np.float32), returnPoints=False).ravel()
def widen(p):
    c = p.mean(0)
    k = np.where(sp[hull, 1:2] > sp.mean(0)[1], 1.08, 1.03)
    return np.float32(np.vstack([p, c + (p[hull] - c) * k]))
sw, dw = widen(sp), widen(dp)

ov = shot_shaded.copy()
for p in dp[::12]:
    cv2.circle(ov, (int(p[0]), int(p[1])), 8, (255, 0, 0), -1)
Image.fromarray(ov).save('/tmp/work_sisi/diag_overlay.png')

mask = np.zeros((HEAD_R, HEAD_R), np.uint8)
cv2.fillConvexPoly(mask, cv2.convexHull(dw.astype(np.int32)), 255)
# (mask dilation removed: Delaunay edge extrapolation smears photo hair)
face = warp(src, sw, dw, (HEAD_R, HEAD_R))
valid = (mask > 0) & on_head & (face.sum(2) > 0)
print('valid pixels', int(valid.sum()))

comp = shot_shaded.copy()
comp[valid] = face[valid]
Image.fromarray(comp).save('/tmp/work_sisi/diag_warp.png')

# mirrored-half detection (bot2), then INVERSE UV sampling (bot1):
# for every island texel, interpolate its render position from the uvmap
# samples and sample the warped face there. Hole-free, smooth at the seam.
uvv = uvmap[valid] % 1.0
pi = (uvv * [w - 1, h - 1]).astype(int)
right = np.nonzero(valid)[1] >= mcx - 1
other = np.zeros((h, w), np.uint8)
other[pi[right, 1], pi[right, 0]] = 1
other = cv2.dilate(other, np.ones((9, 9), np.uint8))
frac = float(other[pi[~right, 1], pi[~right, 0]].mean()) if (~right).any() else 0.0
print('mirror-half overlap frac:', round(frac, 3), 'right px', int(right.sum()), 'left px', int((~right).sum()))
sel = valid.copy()
if right.any() and (~right).any() and frac > .6:
    sel = valid & (np.arange(HEAD_R)[None, :] >= mcx - 1)
    print('MIRRORED HALF detected -> sample from right half only')

ys_s, xs_s = np.nonzero(sel)
suv = uvmap[sel] % 1.0
med = np.median(suv, axis=0)
def unwrap(a, med):
    a = a.copy()
    for k in (0, 1):
        a[..., k] = np.where(a[..., k] < med[k] - 0.5, a[..., k] + 1.0,
                             np.where(a[..., k] > med[k] + 0.5, a[..., k] - 1.0, a[..., k]))
    return a
suv_adj = unwrap(suv, med)
print('building interpolators over', len(suv_adj), 'samples; uv med', med.round(3))
ixs = LinearNDInterpolator(suv_adj, xs_s.astype(float), fill_value=np.nan)
iys = LinearNDInterpolator(suv_adj, ys_s.astype(float), fill_value=np.nan)
c0 = max(int(np.floor(suv_adj[:, 0].min() * (w - 1))), 0); c1 = min(int(np.ceil(suv_adj[:, 0].max() * (w - 1))), w - 1)
r0 = max(int(np.floor(suv_adj[:, 1].min() * (h - 1))), 0); r1 = min(int(np.ceil(suv_adj[:, 1].max() * (h - 1))), h - 1)
# texels whose unwrapped u falls in [c0..c1] mod 1: handle wrapped sliver by also querying +1 frame
cols = np.arange(c0, c1 + 1)
rows = np.arange(r0, r1 + 1)
UU, VV = np.meshgrid(cols / (w - 1), rows / (h - 1))
qq = unwrap(np.stack([UU, VV], -1), med)
qx = ixs(qq[..., 0], qq[..., 1]).astype(np.float32)
qy = iys(qq[..., 0], qq[..., 1]).astype(np.float32)
inside = np.isfinite(qx) & np.isfinite(qy)
sampled_b = cv2.remap(face, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
# fold-band symmetrisation: near the mesh axis, average right-half warp
# samples with left-half samples (same island texels) so both sides agree
# exactly at the mirror fold -> seam melts.
left_sel = valid & (np.arange(HEAD_R)[None, :] < mcx - 1)
ys_l, xs_l = np.nonzero(left_sel)
if len(ys_l) > 1000:
    suv_l = unwrap(uvmap[left_sel] % 1.0, med)
    ilxs = LinearNDInterpolator(suv_l, xs_l.astype(float), fill_value=np.nan)
    ilys = LinearNDInterpolator(suv_l, ys_l.astype(float), fill_value=np.nan)
    lx = ilxs(qq[..., 0], qq[..., 1]).astype(np.float32)
    ly = ilys(qq[..., 0], qq[..., 1]).astype(np.float32)
    inside_l = np.isfinite(lx) & np.isfinite(ly)
    sampled_l = cv2.remap(face, lx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    foldw = (np.clip(1.0 - np.abs(qx.astype(np.float32) - mcx) / 12.0, 0, 1)
             * inside * inside_l).astype(np.float32)
    if (foldw > 0).any():
        sb = sampled_b.astype(np.float32); sl = sampled_l.astype(np.float32)
        combo = (1 - foldw[..., None]) * sb + foldw[..., None] * 0.5 * (sb + sl)
        sampled_b = combo.astype(np.uint8)
        print('fold-band symmetrised texels', int((foldw > 0).sum()))
mask_b = np.zeros((h, w), bool)
sampled = np.zeros((h, w, 3), np.uint8)
sub_m = mask_b[r0:r1 + 1, c0:c1 + 1]
sub_m[inside] = True
mask_b[r0:r1 + 1, c0:c1 + 1] = sub_m
sub_s = sampled[r0:r1 + 1, c0:c1 + 1]
sub_s[inside] = sampled_b[inside]
sampled[r0:r1 + 1, c0:c1 + 1] = sub_s
# wrapped sliver: texels just left of col0 whose +1-frame position is inside
if med[0] > 0.5:
    vmax_u = float(g.uv[g.tri[tri_head]].reshape(-1, 2)[:, 0].max())
    nsliver = int(np.ceil((vmax_u - 1.0) * (w - 1))) + 2
    cols2 = np.arange(0, max(nsliver, 1))
    print('wrap sliver cols', len(cols2), 'vmax_u', round(vmax_u, 4))
    if len(cols2):
        UU2, VV2 = np.meshgrid(cols2 / (w - 1), rows / (h - 1))
        qq2 = unwrap(np.stack([UU2 + 1.0, VV2], -1), med)
        qx2 = ixs(qq2[..., 0], qq2[..., 1]).astype(np.float32)
        qy2 = iys(qq2[..., 0], qq2[..., 1]).astype(np.float32)
        inside2 = np.isfinite(qx2) & np.isfinite(qy2)
        sampled2 = cv2.remap(face, qx2, qy2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        sub_m2 = mask_b[r0:r1 + 1, cols2[0]:cols2[-1] + 1]
        sub_m2[inside2] = True
        mask_b[r0:r1 + 1, cols2[0]:cols2[-1] + 1] = sub_m2
        sub_s2 = sampled[r0:r1 + 1, cols2[0]:cols2[-1] + 1]
        sub_s2[inside2] = sampled2[inside2]
        sampled[r0:r1 + 1, cols2[0]:cols2[-1] + 1] = sub_s2
# restrict to the true face island: forward-splat hit set (front-view samples)
# dilated slightly; foreign islands inside the interp hull stay untouched.
ff = np.zeros((h, w), np.uint8)
_sc = (uvmap[sel] % 1.0 * [w - 1, h - 1]).astype(int)
ff[_sc[:, 1], _sc[:, 0]] = 1
ff_d = cv2.dilate(ff, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
painted_mask = mask_b & (ff_d > 0)
if med[0] > 0.5:
    painted_mask[:, :len(cols2)] |= mask_b[:, :len(cols2)]
area = cv2.morphologyEx(painted_mask.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
print('inverse-sampled texels', int(mask_b.sum()), 'painted island texels', int(painted_mask.sum()), 'area', int((area > 0).sum()))

# skin tones
src_mask = np.zeros(src.shape[:2], np.uint8)
cv2.fillConvexPoly(src_mask, cv2.convexHull(sp.astype(np.int32)), 255)
new_skin = skin_tone(lab(src)[src_mask > 0])
old_skin = skin_tone(lab(big)[area > 0])
print('new_skin LAB', new_skin.round(1), 'old_skin LAB', old_skin.round(1))

# head & crown texel masks (bot2 style, from head tris)
head_m = np.zeros((h, w), np.uint8)
crown_m = np.zeros((h, w), np.uint8)
top_up = g.v[hv, 0].max()
head_h = np.ptp(g.v[hv, 0])
for t in np.nonzero(tri_head)[0]:
    tri = g.tri[t]
    q = np.int32((g.uv[tri] - np.floor(g.uv[tri].mean(0))) * [w - 1, h - 1])
    cv2.fillConvexPoly(head_m, q, 1)
    if g.v[tri, 0].min() > top_up - 0.30 * head_h:
        cv2.fillConvexPoly(crown_m, q, 1)
head_b = head_m > 0

plain = big.copy()
hair_lab = hair_color(src)
print('photo hair LAB', None if hair_lab is None else hair_lab.round(1))
base, hair = recolor_hair(recolor(big, old_skin, new_skin), plain, head_b, crown_m > 0, hair_lab)
print('hair texels', int(hair.sum()))

# neck / under-chin band (bot2) + widened head-skin net for the bright dome
lower = np.zeros((h, w), np.uint8)
chin, tall = dp[152], np.ptp(dp[:, 1])
ys, xs = np.nonzero(on_head)
under = (ys > chin[1] - tall * .03) & (ys < chin[1] + tall * .14) & (np.abs(xs - chin[0]) < tall * .3)
qq = (uvmap[ys[under], xs[under]] % 1.0 * [w - 1, h - 1]).astype(int)
lower[qq[:, 1], qq[:, 0]] = 1
lower = cv2.morphologyEx(lower, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0
l = lab(plain)
cloth = (l[..., 0] > 140) & (np.hypot(l[..., 1] - 128, l[..., 2] - 128) < 10)
grow = (head_b & (np.hypot(l[..., 1] - old_skin[1], l[..., 2] - old_skin[2]) < 30)
        & (l[..., 0] > old_skin[0] - 30) & (l[..., 0] < old_skin[0] + 70))
neck = (head_b & skin_like(plain) & ~hair) | (grow & ~hair) | (lower & ~cloth)
print('neck/head skin texels', int(neck.sum()))
base = smooth_skin(base, neck, new_skin)

painted = base.copy()
painted[painted_mask] = sampled[painted_mask]
holes = (area > 0) & (~painted_mask)
if holes.any():
    filled = se.fillfrom(painted, painted_mask)
    painted[holes] = filled[holes]
    print('nearest-filled hole texels', int(holes.sum()))
# outer-band revert: island-edge texels magnify photo hair into dark wedges
# on temples/ears; fade the outer band (except the fold) back to the design.
dist_in = cv2.distanceTransform(painted_mask.astype(np.uint8), cv2.DIST_L2, 5)
band = np.clip(1.0 - dist_in / 20.0, 0, 1).astype(np.float32)
qb = np.abs(qx.astype(np.float32) - mcx)
cf = np.clip((qb - 15.0) / 30.0, 0, 1) * inside
fac = np.zeros((h, w), np.float32)
fac[r0:r1 + 1, c0:c1 + 1] = band[r0:r1 + 1, c0:c1 + 1] * cf
if (fac > 0).any():
    painted = (painted * (1 - fac[..., None]) + base * fac[..., None]).astype(np.uint8)
    print('outer-band reverted texels', int((fac > 0.5).sum()))
painted = cv2.bilateralFilter(painted, 5, 18, 4)
painted = cv2.addWeighted(painted, 1.25, cv2.GaussianBlur(painted, (0, 0), 1.2), -0.25, 0)

out = blend(base, painted, area)

# side/back hair: shift dark design hair toward the photo's greying hair LAB
if hair_lab is not None:
    lp = lab(plain); lo = lab(out)
    hairpix = (head_b & (area == 0) & (lp[..., 0] < 100)
               & (np.hypot(lp[..., 1] - 128, lp[..., 2] - 128) < 18)
               & (np.hypot(lp[..., 1] - old_skin[1], lp[..., 2] - old_skin[2]) > 25))
    if hairpix.sum() > 200:
        oldm = np.median(lp[hairpix], axis=0)
        soft = cv2.GaussianBlur(hairpix.astype(np.float32), (5, 5), 0)[..., None]
        tgt = hair_lab + (lo - oldm) * [0.8, 0.5, 0.5]
        lo = np.clip(lo + (tgt - lo) * soft, 0, 255).astype(np.uint8)
        out = cv2.cvtColor(lo, cv2.COLOR_LAB2RGB)
        print('side hair texels lightened', int(hairpix.sum()), 'old med', oldm.round(1))

# fold softening: melt any residual mirror-fold discontinuity along the axis
qx_full = np.full((h, w), 1e9, np.float32)
qx_full[r0:r1 + 1, c0:c1 + 1] = np.nan_to_num(qx, nan=1e9)
fb = np.clip(1.0 - np.abs(qx_full - mcx) / 35.0, 0, 1) * painted_mask
if (fb > 0).any():
    blurred = cv2.GaussianBlur(out, (0, 0), 1.2)
    wgt = (fb * 0.7)[..., None]
    out = (out * (1 - wgt) + blurred * wgt).astype(np.uint8)
    print('fold softened texels', int((fb > 0).sum()))

Image.fromarray(out).save(DESIGN)
print('saved', DESIGN)

# verification close-ups
im = se.render(g, out, 0.0, 1536, 1536, hb, ss=1, bg=(128, 128, 128))
Image.fromarray(im).save('/tmp/work_sisi/head_front_v4.png')
im2 = se.render(g, out, -np.pi / 2, 1536, 1536, hb, ss=1, bg=(128, 128, 128))
Image.fromarray(im2).save('/tmp/work_sisi/head_side_v4.png')
print('done')
