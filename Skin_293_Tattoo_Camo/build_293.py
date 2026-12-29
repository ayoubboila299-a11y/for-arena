import sys, os
sys.path.insert(0, '/home/user/for-arena')
import numpy as np, cv2
from PIL import Image, ImageDraw
import Skin_Discord_Bot.skinengine as se
se.SW, se.SH = 2048, 2048  # square canvas, matches stock 1024x1024 UV x2

W = '/tmp/work_293'
g = se.load_geometry(open('/tmp/slim/ogloc.dff', 'rb').read())
base = np.array(Image.open('/home/user/for-arena/Skin_293_Tank_Jeans/293_ogloc_2048.png').convert('RGB')).astype(np.float32)
canvas = base.copy()
H, Wd = canvas.shape[:2]
uvm = se.UVMaps(g)
lum = base.mean(2)
lum_u8 = np.clip(lum, 0, 255).astype(np.uint8)
lum_blur = cv2.medianBlur(lum_u8, 15).astype(np.float32)

def pm(i):
    P, N, M = uvm.raster_first([i])
    return P, N, M

def sample_pattern(canvas, M, imgfx, tx, ty, shade, flip=False):
    ys, xs = np.where(M)
    if len(xs) == 0: return
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
    u = ((gx - x0) / max(x1 - x0, 1) * tx) % 1.0
    v = ((gy - y0) / max(y1 - y0, 1) * ty) % 1.0
    if flip: u = 1 - u
    sx = (u * (imgfx.shape[1] - 1)).astype(np.float32)
    sy = (v * (imgfx.shape[0] - 1)).astype(np.float32)
    samp = cv2.remap(imgfx, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    sub = M[y0:y1 + 1, x0:x1 + 1]
    reg = canvas[y0:y1 + 1, x0:x1 + 1]
    sh = shade[y0:y1 + 1, x0:x1 + 1][..., None]
    reg[sub] = (samp * sh)[sub]
    canvas[y0:y1 + 1, x0:x1 + 1] = reg

# ---------------- skin tone from neck island 6 ----------------
P6, N6, M6 = pm(6)
skin_col = np.median(base[M6 & (lum > 70) & (lum < 225)], axis=0)
print('skin_col', skin_col)
lum_g = cv2.GaussianBlur(lum_blur, (0, 0), 14)
skin_shade = np.clip(0.78 + 0.30 * lum_g / max(np.median(lum_g[M6]), 1), 0.72, 1.08)
skin_paint = skin_col[None, None, :] * skin_shade[..., None]

# ---------------- torso: black tee (island 5) ----------------
P5, N5, M5 = pm(5)
up5, dep5, lat5 = P5[..., 0], P5[..., 1], P5[..., 2]
skin_keep = M5 & (((up5 > 0.52) & (np.abs(lat5) < 0.050) & (dep5 > -0.02)) |
                  ((up5 > 0.52) & (dep5 < -0.03)))
canvas[skin_keep] = skin_paint[skin_keep]  # clean skin, erases old 187 print
tee = M5 & ~skin_keep
tee_shade = np.clip(0.30 + lum_blur / 260.0, 0.30, 1.10)
canvas[tee] = (np.array([17., 17., 19.]) * tee_shade[..., None])[tee]

# painted double silver chains on chest (front of island 5)
front5 = tee & (dep5 > 0.05)
def chain_alpha(P, M):
    up, dep, lat = P[..., 0], P[..., 1], P[..., 2]
    a = np.zeros(up.shape, np.float32)
    out = np.zeros(up.shape, np.float32)
    for (top, bot, halfw) in [(0.490, 0.408, 0.098), (0.472, 0.382, 0.110)]:
        uc = top - (top - bot) * (1 - (lat / halfw) ** 2)
        d = np.abs(up - uc)
        sel = M & (np.abs(lat) <= halfw)
        a[sel] = np.maximum(a[sel], np.clip(1 - d[sel] / 0.0060, 0, 1))
        out[sel] = np.maximum(out[sel], np.clip(1 - (d[sel] - 0.004) / 0.005, 0, 1) * (d[sel] > 0.004))
    return a, out
ca, co = chain_alpha(P5, front5)
link = 0.78 + 0.22 * np.sin(lat5 * 850.0)
silver = np.array([208., 212., 222.])[None, None, :] * link[..., None]
canvas[front5] = canvas[front5] * (1 - co[front5][..., None] * 0.75) * (1 - ca[front5][..., None]) + silver[front5] * ca[front5][..., None] + canvas[front5] * (1 - co[front5][..., None] * 0.75) * ca[front5][..., None] * 0.0
# simpler correct blend redo:
canvas[front5] = canvas[front5] * (1 - ca[front5][..., None]) + silver[front5] * ca[front5][..., None]

# ---------------- neck island 6: clean skin ----------------
canvas[M6] = skin_paint[M6]

# ---------------- arms: black short sleeve + tattoo sleeves ----------------
tat = np.array(Image.open(f'{W}/tattoo_sleeve.png').convert('RGB')).astype(np.float32)
th, tw = tat.shape[:2]
tat_c = tat[int(th * .14):int(th * .86), int(tw * .14):int(tw * .86)]
tat_c = tat_c * 0.88 + 16
arm_shade = np.clip(0.55 + lum_blur / 300.0, 0.55, 1.12)
for isl, flip in [(0, False), (11, True)]:
    P, N, M = pm(isl)
    up = P[..., 0]
    uvals = up[M]
    thr = uvals.min() + 0.60 * (uvals.max() - uvals.min())
    sleeve = M & (up > thr)
    canvas[sleeve] = (np.array([17., 17., 19.]) * tee_shade[..., None])[sleeve]
    rest = M & ~sleeve
    sample_pattern(canvas, rest, tat_c, 1.6, 2.2, arm_shade, flip)
for isl, flip in [(1, False), (2, True)]:
    P, N, M = pm(isl)
    sample_pattern(canvas, M, tat_c, 1.6, 2.4, arm_shade, flip)
for isl in [3, 4]:
    P, N, M = pm(isl)
    sample_pattern(canvas, M, tat_c, 2.2, 2.2, arm_shade * 0.92)
    canvas[M] = canvas[M] * np.array([1.06, 0.82, 0.78])  # reddish hand ink tint

# ---------------- legs: camo cargos (34,35 + pelvis bits) ----------------
camo = np.array(Image.open(f'{W}/camo_tile.png').convert('RGB')).astype(np.float32)
camo_shade = np.clip(0.48 + lum_blur / 230.0, 0.48, 1.12)
legP = {}
for isl in [34, 35, 36, 37, 41]:
    P, N, M = pm(isl)
    legP[isl] = (P, M)
    sample_pattern(canvas, M, camo, 2.0, 3.2, camo_shade, flip=(isl == 35))

# ---------------- shoes: clean white ----------------
shoe_shade = np.clip(0.55 + lum_blur / 240.0, 0.55, 1.05)
for isl in [7, 8, 9, 10]:
    P, N, M = pm(isl)
    canvas[M] = np.clip(canvas[M] * 1.06, 0, 255)

# ---------------- chain ribbon (12-21): steel link pattern ----------------
pat = np.full((512, 512, 3), (118., 124., 138.), np.float32)
for ry in range(4):
    for rx in range(6):
        cx = rx * 86 + (30 if ry % 2 else 0); cy = ry * 128 + 64
        axes = (24, 42) if (rx + ry) % 2 == 0 else (42, 24)
        cv2.ellipse(pat, (cx, cy), axes, 0, 0, 360, (182., 188., 200.), 13, cv2.LINE_AA)
        cv2.ellipse(pat, (cx, cy), axes, 0, 190, 360, (66., 72., 86.), 5, cv2.LINE_AA)
pat = cv2.GaussianBlur(pat, (0, 0), 1.0)
chainmask = np.zeros((H, Wd), bool)
for isl in range(12, 22):
    P, N, M = pm(isl)
    chainmask |= M
sample_pattern(canvas, chainmask, pat, 1.2, 1.2, np.clip(0.5 + lum_blur / 280., 0.5, 0.95))
# islands 22,23,32 are NECK skin bands, not chain: repaint skin
for isl in [22, 23, 32]:
    P, N, M = pm(isl)
    if M.any(): canvas[M] = skin_paint[M]
canvas[skin_keep] = skin_paint[skin_keep]  # restore skin over chain-pattern overlap sliver

# ---------------- belt + buckle ----------------
belt_mask = np.zeros((H, Wd), bool)
beltP = None
for isl in [5, 34, 35, 36, 37, 41]:
    P, M = (P5, M5) if isl == 5 else legP[isl]
    belt_mask |= M & (P[..., 0] >= -0.015) & (P[..., 0] <= 0.060)
canvas[belt_mask] = np.array([20., 18., 17.]) * np.clip(0.6 + lum_blur[belt_mask] / 300., .6, 1.1)[:, None]
# buckle: front center
for isl in [5, 34, 35]:
    P, M = (P5, M5) if isl == 5 else legP[isl]
    up, dep, lat = P[..., 0], P[..., 1], P[..., 2]
    bk = M & (dep > 0.07) & (np.abs(lat) < 0.036) & (up >= 0.006) & (up <= 0.052)
    canvas[bk] = np.array([158., 160., 166.])
    inner = bk & (np.abs(lat) < 0.023) & (up >= 0.015) & (up <= 0.043)
    canvas[inner] = np.array([28., 28., 32.])

# ---------------- thigh patches ----------------
def apply_patch(isl, lat_range, up_range, img_path, mirror=False):
    P, M = legP[isl]
    up, dep, lat = P[..., 0], P[..., 1], P[..., 2]
    sel = M & (dep > 0.05) & (lat >= lat_range[0]) & (lat <= lat_range[1]) & (up >= up_range[0]) & (up <= up_range[1])
    if not sel.any():
        print('patch empty', isl); return
    ys, xs = np.where(sel)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    img = np.array(Image.open(img_path).convert('RGB')).astype(np.float32)
    u = (lat[y0:y1 + 1, x0:x1 + 1] - lat_range[0]) / (lat_range[1] - lat_range[0])
    if mirror: u = 1 - u
    v = 1 - (up[y0:y1 + 1, x0:x1 + 1] - up_range[0]) / (up_range[1] - up_range[0])
    sx = (np.clip(u, 0, 1) * (img.shape[1] - 1)).astype(np.float32)
    sy = (np.clip(v, 0, 1) * (img.shape[0] - 1)).astype(np.float32)
    samp = cv2.remap(img, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # rounded-rect alpha in patch space
    uu = np.clip(u, 0, 1); vv = np.clip(v, 0, 1)
    dx = np.minimum(uu, 1 - uu); dy = np.minimum(vv, 1 - vv)
    al = np.clip(np.minimum(dx, dy) / 0.045, 0, 1)
    al = al * al * (3 - 2 * al)
    sub = sel[y0:y1 + 1, x0:x1 + 1]
    reg = canvas[y0:y1 + 1, x0:x1 + 1]
    sh = (0.72 + 0.38 * lum_blur[y0:y1 + 1, x0:x1 + 1] / 210.)[..., None]
    samp = samp * sh
    reg[sub] = reg[sub] * (1 - al[sub][:, None]) + samp[sub] * al[sub][:, None]
    canvas[y0:y1 + 1, x0:x1 + 1] = reg
    print('patch', isl, int(sel.sum()))

apply_patch(34, (0.065, 0.205), (-0.335, -0.200), f'{W}/patch_cartoon.png')
apply_patch(35, (-0.205, -0.065), (-0.545, -0.410), f'{W}/patch_eye.png', mirror=True)

np.save('/tmp/work_293/canvas_body.npy', canvas)
Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8)).save(f'{W}/design_body.png')
print('body done')
