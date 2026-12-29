import sys
sys.path.insert(0, '/home/user/for-arena')
import numpy as np, cv2
from PIL import Image, ImageDraw
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048

W = '/tmp/work_293'
g = se.load_geometry(open('/tmp/slim/ogloc.dff', 'rb').read())
canvas = np.load(f'{W}/canvas_body.npy')
uvm = se.UVMaps(g)
lum_body_saved = canvas.mean(2).copy()
HEAD_FACE = [24, 25, 26, 27, 28, 29, 30, 31, 33, 42]

fm = np.array(Image.open(f'{W}/face_map.png').convert('RGB')).astype(np.float32)
fw = fm.shape[1]
thirds = [fm[:, :fw // 3], fm[:, fw // 3:2 * fw // 3], fm[:, 2 * fw // 3:]]

def bg_mask(img):
    mx = img.max(2); mn = img.min(2)
    return ((mx - mn) < 16) & (img.mean(2) > 82) & (img.mean(2) < 185)

def tight(img):
    m = ~bg_mask(img)
    ys, xs = np.where(m)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1], m[ys.min():ys.max() + 1, xs.min():xs.max() + 1], (xs.min(), ys.min())

# ---------------- renders ----------------
hb = se.part_box(g, HEAD_FACE, pad=1.18)
print('headbox', hb)
BG = (70, 68, 66)
renders = {}
for nm, yaw in [('hf', 0.0), ('hb', np.pi), ('hl', -np.pi / 2)]:
    renders[nm] = se.render(g, canvas.astype(np.uint8), yaw=yaw, W=1024, H=1024, box=hb, bg=BG).astype(np.float32)
    Image.fromarray(renders[nm].astype(np.uint8)).save(f'{W}/paint_base_{nm}.png')

def sil_mask(r):
    return np.abs(r - np.array(BG, np.float32)).max(2) > 10

def sil_bbox(r):
    m = sil_mask(r)
    ys, xs = np.where(m)
    return xs.min(), ys.min(), xs.max(), ys.max(), m

def affine_composite(base_r, crop_img):
    """Stretch crop (tight) onto render silhouette bbox, feathered."""
    x0, y0, x1, y1, m = sil_bbox(base_r)
    tw, th = x1 - x0 + 1, y1 - y0 + 1
    cimg, cmask, _ = tight(crop_img)
    alpha = (cmask.astype(np.float32) * 255)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 3)
    rgba = np.dstack([cimg, alpha])
    resized = cv2.resize(rgba, (tw, th), interpolation=cv2.INTER_LINEAR)
    out = base_r.copy()
    a = (resized[..., 3:4] / 255.0)
    a = cv2.GaussianBlur(a, (0, 0), 2.5)
    if a.ndim == 2: a = a[..., None]
    reg = out[y0:y1 + 1, x0:x1 + 1]
    out[y0:y1 + 1, x0:x1 + 1] = reg * (1 - a) + resized[..., :3] * a
    return out

# ---------------- landmarks ----------------
def detect(img_rgb):
    import mediapipe as mp
    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path='/tmp/bot2/face_landmarker.task'),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=1, min_face_detection_confidence=0.3)
    det = mp.tasks.vision.FaceLandmarker.create_from_options(opts)
    im = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.clip(img_rgb, 0, 255).astype(np.uint8))
    r = det.detect(im); det.close()
    if not r.face_landmarks: return None
    h, w = img_rgb.shape[:2]
    return np.array([[p.x * w, p.y * h] for p in r.face_landmarks[0]], np.float32)

front_crop = thirds[0]
lp = detect(front_crop)
lr = detect(renders['hf'])
print('landmarks photo', None if lp is None else lp.shape, 'render', None if lr is None else lr.shape)
if lr is None:
    # bbox-affine fallback from photo landmarks
    cx0, cy0, cx1, cy1, _ = sil_bbox(renders['hf'])
    tc, tcm, off = tight(front_crop)
    ox, oy = off
    sx = (cx1 - cx0) / max(tc.shape[1], 1); sy = (cy1 - cy0) / max(tc.shape[0], 1)
    lr = lp.copy()
    lr[:, 0] = cx0 + (lp[:, 0] - ox) * sx
    lr[:, 1] = cy0 + (lp[:, 1] - oy) * sy * 0.92
    print('fallback landmarks used')

# ---------------- Delaunay warp photo -> render ----------------
def expand_pts(pts, fac=1.22):
    hull = cv2.convexHull(pts.astype(np.float32))
    hp = hull.reshape(-1, 2)
    c = pts.mean(0)
    return c + (hp - c) * fac, hp

def warp_all(src_rgb, valid, spts, dpts, out_hw):
    src4 = np.dstack([src_rgb, valid * 255.0]).astype(np.float32)
    out = np.zeros((out_hw[0], out_hw[1], 4), np.float32)
    subdiv = cv2.Subdiv2D((0, 0, src_rgb.shape[1], src_rgb.shape[0]))
    for p in spts:
        subdiv.insert((float(np.clip(p[0], 1, src_rgb.shape[1] - 2)), float(np.clip(p[1], 1, src_rgb.shape[0] - 2))))
    tris = subdiv.getTriangleList().reshape(-1, 3, 2).astype(np.float32)
    def nearest(p):
        d = ((spts - p) ** 2).sum(1)
        return int(np.argmin(d))
    for t1 in tris:
        idx = [nearest(p) for p in t1]
        if len(set(idx)) < 3: continue
        t2 = dpts[idx].astype(np.float32)
        r1 = cv2.boundingRect(t1.astype(np.int32)); r2 = cv2.boundingRect(t2.astype(np.int32))
        if r1[2] < 1 or r1[3] < 1 or r2[2] < 1 or r2[3] < 1: continue
        t1s = (t1 - np.array([r1[0], r1[1]], np.float32)).astype(np.float32)
        t2s = (t2 - np.array([r2[0], r2[1]], np.float32)).astype(np.float32)
        M = cv2.getAffineTransform(t1s, t2s)
        patch = cv2.warpAffine(src4, M, (r1[2], r1[3]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # patch currently in r1 coords warped into r2-size canvas:
        canvas_p = cv2.warpAffine(src4[r1[1]:r1[1] + r1[3], r1[0]:r1[0] + r1[2]], M, (r2[2], r2[3]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mask = np.zeros((r2[3], r2[2]), np.float32)
        cv2.fillConvexPoly(mask, t2s.astype(np.int32), 1.0)
        y0c, x0c = max(r2[1], 0), max(r2[0], 0)
        y1c, x1c = min(r2[1] + r2[3], out_hw[0]), min(r2[0] + r2[2], out_hw[1])
        if y1c <= y0c or x1c <= x0c: continue
        sy0, sx0 = y0c - r2[1], x0c - r2[0]
        msub = mask[sy0:sy0 + (y1c - y0c), sx0:sx0 + (x1c - x0c)]
        out[y0c:y1c, x0c:x1c] = np.where(msub[..., None] > 0.5, canvas_p[sy0:sy0 + (y1c - y0c), sx0:sx0 + (x1c - x0c)], out[y0c:y1c, x0c:x1c])
    return out

hs, _ = expand_pts(lp)
hd_, _ = expand_pts(lr)
shp = np.clip(hs, [2, 2], [front_crop.shape[1] - 3, front_crop.shape[0] - 3])
dhp = np.clip(hd_, [2, 2], [1022, 1022])
spts = np.vstack([lp, shp]).astype(np.float32)
dpts = np.vstack([lr, dhp]).astype(np.float32)
valid = (~bg_mask(front_crop)).astype(np.float32)
warped = warp_all(front_crop, valid, spts, dpts, (1024, 1024))

# hull mask in render space
hullmask = np.zeros((1024, 1024), np.float32)
cv2.fillConvexPoly(hullmask, cv2.convexHull(dhp.astype(np.int32)).reshape(-1, 2), 1.0)
alpha = (warped[..., 3] / 255.0) * hullmask
alpha = cv2.GaussianBlur(alpha, (0, 0), 6)
paint_hf = renders['hf'] * (1 - alpha[..., None]) + warped[..., :3] * alpha[..., None]
Image.fromarray(np.clip(paint_hf, 0, 255).astype(np.uint8)).save(f'{W}/paint_hf_warped.png')

# ---------------- sunglasses (drawn straight on the warped painting) ----------------
RE = [33, 7, 163, 144, 145, 153, 154, 155, 133]
LE = [263, 466, 388, 387, 386, 385, 384, 398, 362]
lp2 = detect(paint_hf)
if lp2 is None: lp2 = lr
ec_r = lp2[RE].mean(0); ec_l = lp2[LE].mean(0)
def eye_corners(a, b):
    return (a, b) if a[0] < b[0] else (b, a)
o_r, i_r = eye_corners(lp2[33], lp2[133])
i_l, o_l = eye_corners(lp2[362], lp2[263])
eye_w = float(np.linalg.norm(o_r - i_r))
img = Image.fromarray(np.clip(paint_hf, 0, 255).astype(np.uint8))
dr = ImageDraw.Draw(img, 'RGBA')
lens_h = 0.98 * eye_w
def lens_rect(outer, ec, out_dir):
    lw = 1.60 * eye_w
    cy = ec[1] - 0.10 * eye_w
    x0 = outer[0] - 0.42 * lw if out_dir < 0 else outer[0] - 0.58 * lw
    return [x0, cy - lens_h / 2, x0 + lw, cy + lens_h / 2], cy
rect_r, cyr = lens_rect(o_r, ec_r, -1)
rect_l, cyl = lens_rect(o_l, ec_l, +1)
# lenses painted later in texture space (solid, no averaging washout)
paint_hf = np.array(img).astype(np.float32)
paint_hf = cv2.GaussianBlur(paint_hf, (0, 0), 0.7)
img.save(f'{W}/paint_hf_final.png')
eye_y = float((ec_r[1] + ec_l[1]) / 2)
print('sunglasses eye_y', eye_y, 'eye_w', eye_w)

# ---------------- side & back paintings ----------------
paint_hl = affine_composite(renders['hl'], thirds[1])
# temple arm band at eye height on the profile painting
x0, y0, x1, y1, ms = sil_bbox(renders['hl'])
img = Image.fromarray(np.clip(paint_hl, 0, 255).astype(np.uint8))
dr = ImageDraw.Draw(img)
ar_h = max(14, int((y1 - y0) * 0.038))
# temple band removed (averaged into a translucent pill; lens edge reads as the arm in profile)
paint_hl = np.array(img).astype(np.float32)
img.save(f'{W}/paint_hl_final.png')

paint_hb = affine_composite(renders['hb'], thirds[2])
Image.fromarray(np.clip(paint_hb, 0, 255).astype(np.uint8)).save(f'{W}/paint_hb_final.png')

# ---------------- back-project onto head islands ----------------
views = [('hf', 0.0, hb, 'f'), ('hb', np.pi, hb, 'b'), ('hl', -np.pi / 2, hb, 's')]
paintings = {
    'hf': (paint_hf, sil_mask(renders['hf'])),
    'hb': (paint_hb, sil_mask(renders['hb'])),
    'hl': (paint_hl, sil_mask(renders['hl'])),
}
acc, cnt = se.part_accumulate(g, uvm, HEAD_FACE, views, paintings)
headcol = np.zeros_like(acc)
ok = cnt > 1e-4
headcol[ok] = acc[ok] / cnt[ok][:, None]
dist = cv2.distanceTransform(ok.astype(np.uint8), cv2.DIST_L2, 5)
al = np.clip(dist / 12.0, 0, 1)
sel = ok
canvas[sel] = canvas[sel] * (1 - al[sel][:, None]) + headcol[sel] * al[sel][:, None]


# ---------------- hair cap + hairline + seam/ear fixes ----------------
PH, NH, MH = uvm.raster_first(HEAD_FACE)
P27h, N27h, M27h = uvm.raster_first([27])
PH[M27h] = P27h[M27h]; NH[M27h] = N27h[M27h]; MH[M27h] = True
def pattern_sample(mask, img, tx, ty):
    out = np.zeros_like(canvas)
    ys, xs = np.where(mask)
    if len(xs) == 0: return out
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
    u = ((gx - x0) / max(x1 - x0, 1) * tx) % 1.0
    v = ((gy - y0) / max(y1 - y0, 1) * ty) % 1.0
    sx = (u * (img.shape[1] - 1)).astype(np.float32); sy = (v * (img.shape[0] - 1)).astype(np.float32)
    out[y0:y1 + 1, x0:x1 + 1] = cv2.remap(img, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    return out
hrng = np.random.default_rng(3)
hair_src = np.zeros((1024, 1024, 3), np.float32); hair_src[:] = (24., 19., 16.)
for _ in range(2600):
    cx, cy = hrng.integers(0, 1024, 2); r = int(hrng.integers(5, 15))
    col = [(12., 10., 9.), (38., 30., 24.), (66., 54., 44.)][int(hrng.integers(0, 3))]
    cv2.ellipse(hair_src, (int(cx), int(cy)), (r, r), float(hrng.integers(0, 180)), float(hrng.integers(0, 200)), float(hrng.integers(200, 340)), col, 2, cv2.LINE_AA)
for _ in range(700):
    cx, cy = hrng.integers(0, 1024, 2); r = int(hrng.integers(4, 10))
    cv2.ellipse(hair_src, (int(cx), int(cy)), (r, r), float(hrng.integers(0, 180)), 0, 180, (84., 70., 58.), 1, cv2.LINE_AA)
hair_src = cv2.GaussianBlur(hair_src, (0, 0), 0.8)
cheekm0 = MH & (PH[..., 1] > 0.07) & (PH[..., 0] > 0.60) & (PH[..., 0] < 0.67)
face_skin0 = np.median(canvas[cheekm0], axis=0) if cheekm0.sum() > 100 else np.array([180., 135., 110.])
sbmask = MH & (np.abs(PH[..., 2]) > 0.055) & (PH[..., 0] > 0.615) & (PH[..., 0] < 0.730) & (PH[..., 1] < 0.050)
lb2 = lum_body_saved[sbmask]; med2 = np.median(lb2)
shade2 = np.clip(0.75 + 0.35 * lb2 / max(med2, 1), 0.62, 1.12)
canvas[sbmask] = np.clip(face_skin0[None, :] * shade2[:, None], 0, 255)
capmask = MH & (NH[..., 0] > 0.30) & (PH[..., 0] > 0.70)
hs = pattern_sample(capmask, hair_src, 3.0, 3.0)
canvas[capmask] = hs[capmask]
hlmask = MH & (PH[..., 1] > 0.05) & (PH[..., 0] > 0.690) & (NH[..., 0] <= 0.55)
hs2 = pattern_sample(hlmask, hair_src, 2.0, 2.0)
a_hl = np.clip((PH[..., 0] - 0.690) / 0.045, 0, 1); a_hl = a_hl * a_hl * (3 - 2 * a_hl) * 0.9
canvas[hlmask] = canvas[hlmask] * (1 - a_hl[hlmask][:, None]) + hs2[hlmask] * a_hl[hlmask][:, None]
sfmask = MH & (np.abs(NH[..., 2]) > 0.45) & (PH[..., 0] > 0.705)
hs3 = pattern_sample(sfmask, hair_src, 2.0, 2.0)
a_sf = np.clip((PH[..., 0] - 0.705) / 0.05, 0, 1); a_sf = a_sf * a_sf * (3 - 2 * a_sf) * 0.55
canvas[sfmask] = canvas[sfmask] * (1 - a_sf[sfmask][:, None]) + hs3[sfmask] * a_sf[sfmask][:, None]
bfmask = MH & (PH[..., 1] < -0.02) & (np.abs(NH[..., 2]) > 0.35) & (PH[..., 0] > 0.675)
hs4 = pattern_sample(bfmask, hair_src, 2.0, 2.0)
a_bf = np.clip((PH[..., 0] - 0.675) / 0.04, 0, 1); a_bf = a_bf * a_bf * (3 - 2 * a_bf) * 0.75
canvas[bfmask] = canvas[bfmask] * (1 - a_bf[bfmask][:, None]) + hs4[bfmask] * a_bf[bfmask][:, None]
for _ in range(2):
    blur = cv2.GaussianBlur(canvas, (0, 0), 1.6)
    band = MH & (np.abs(PH[..., 2]) < 0.006) & (PH[..., 1] > 0.04) & (PH[..., 0] > 0.685) & (PH[..., 0] < 0.76)
    canvas[band] = blur[band]
lumh = canvas.mean(2)
cheek = MH & (PH[..., 1] > 0.07) & (PH[..., 0] > 0.60) & (PH[..., 0] < 0.67) & (lumh > 70)
if cheek.sum() > 100:
    face_med = np.median(canvas[cheek], axis=0)
    side = MH & (np.abs(NH[..., 2]) > 0.45) & (PH[..., 0] < 0.705) & (lumh > 60)
    if side.sum() > 100:
        medl = np.median(lumh[side])
        target = face_med[None, :] * (lumh[side][:, None] / max(medl, 1))
        canvas[side] = np.clip(canvas[side] * 0.25 + target * 0.75, 0, 255)
        print('ear unify done')



# ear islands: flat skin from face tone (kills ghost ear in profile)
cheekm = MH & (PH[..., 1] > 0.07) & (PH[..., 0] > 0.60) & (PH[..., 0] < 0.67)
face_skin = np.median(canvas[cheekm], axis=0) if cheekm.sum() > 100 else np.array([180., 135., 110.])
for ei in [24, 25, 26]:
    Pe, Ne, Me = uvm.raster_first([ei])
    if Me.sum() < 50: continue
    lb = lum_body_saved[Me]; med = np.median(lb)
    shade_e = np.clip(0.72 + 0.38 * lb / max(med, 1), 0.60, 1.15)
    canvas[Me] = np.clip(face_skin[None, :] * shade_e[:, None], 0, 255)



# ---------------- texture-space sunglasses: overwrite from painting rects ----------------
s_ = 1024.0 / hb[2]
tpx = (PH[..., 2] - hb[0]) * s_ + 512
tpy = 512 - (PH[..., 0] - hb[1]) * s_
def rect_d(px, py, x0, y0, x1, y1, r):
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hw, hh = (x1 - x0) / 2, (y1 - y0) / 2
    qx = np.abs(px - cx) - (hw - r); qy = np.abs(py - cy) - (hh - r)
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r
black = np.array([9., 9., 12.])
for (o_, i_, ec) in [(o_r, i_r, ec_r), (o_l, i_l, ec_l)]:
    lw = 1.60 * eye_w; lh = 0.94 * eye_w; cy = ec[1] - 0.08 * eye_w
    x0 = o_[0] - 0.42 * lw if o_[0] < i_[0] else o_[0] - 0.58 * lw
    d = rect_d(tpx, tpy, x0, cy - lh / 2, x0 + lw, cy + lh / 2, lh * 0.16)
    a = np.clip(1 - d / 1.5, 0, 1) * M27h * (PH[..., 1] > 0.045)
    canvas = canvas * (1 - a[..., None]) + black[None, None, :] * a[..., None]
lh = 0.98 * eye_w; cyb = (ec_r[1] + ec_l[1]) / 2 - 0.10 * eye_w
d = rect_d(tpx, tpy, i_r[0] - 4, cyb - lh * 0.28, i_l[0] + 4, cyb - lh * 0.06, lh * 0.08)
a = np.clip(1 - d / 1.5, 0, 1) * M27h * (PH[..., 1] > 0.045)
canvas = canvas * (1 - a[..., None]) + black[None, None, :] * a[..., None]
print('texture sunglasses done (overwrite)')

# ---------------- neck tattoos (island 6, clean repainted skin) ----------------
P6, N6, M6 = uvm.raster_first([6])
up, dep, lat = P6[..., 0], P6[..., 1], P6[..., 2]
ink = np.array([36., 26., 26.])
def tat_blend(mask, a):
    global canvas
    a = np.clip(a, 0, 1) * 0.72
    canvas[mask] = canvas[mask] * (1 - a[mask][:, None]) + ink[None, :] * a[mask][:, None]
# front center ornament
frontn = M6 & (dep > 0.02) & (up > 0.495) & (up < 0.585) & (np.abs(lat) < 0.085)
dl = np.sqrt((lat / 0.008) ** 2 + ((up - 0.545) / 0.012) ** 2)
tat_blend(frontn, np.clip(1.15 - dl, 0, 1) * 0.30)
# front side scripts
for sgn in [1, -1]:
    side = frontn & (lat * sgn > 0.036) & (lat * sgn < 0.078)
    uc = 0.572 - 0.55 * (np.abs(lat) - 0.036) + np.sin(np.abs(lat) * 640) * 0.0022
    tat_blend(side, np.clip(1 - np.abs(up - uc) / 0.0034, 0, 1) * 0.8)
# side-neck scripts (visible in profile)
siden = M6 & (np.abs(lat) > 0.056) & (np.abs(lat) < 0.090) & (up > 0.528) & (up < 0.582) & (np.abs(dep) < 0.045)
for base_u, ph in [(0.550, 0.0), (0.565, 1.3)]:
    uc = base_u + np.sin(dep * 620 + ph) * 0.0030
    tat_blend(siden, np.clip(1 - np.abs(up - uc) / 0.0028, 0, 1) * 0.9)
# back-neck small ornament
backn = M6 & (dep < -0.02) & (up > 0.53) & (up < 0.575) & (np.abs(lat) < 0.022)
dl2 = np.sqrt((lat / 0.010) ** 2 + ((up - 0.552) / 0.016) ** 2)
tat_blend(backn, np.clip(1.1 - dl2, 0, 1))

np.save(f'{W}/canvas_final.npy', canvas)
Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8)).save(f'{W}/design_final.png')
print('face done')
