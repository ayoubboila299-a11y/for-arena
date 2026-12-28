"""
Skin engine for the Discord skin bot.

Pipeline (same method used for the hand-made skins):
  1. Parse the original DFF, segment UV islands.
  2. Classify islands into parts (head / torso / arms / legs) from 3D position.
  3. Render each part front/back(/side) on a flat grey background using the
     model's ORIGINAL texture (brightened so the AI painter can see the form).
  4. Repaint every view with an AI backend (img2img), strictly inside the
     silhouette (exact outline/size/background are kept by prompt + cleanup).
  5. Back-project the paintings onto the original UV layout: every triangle
     contributes its own samples (overlap-safe averaging), blended by
     normal-direction weights; head side view is mirrored for the far side.
  6. Fill uncovered texels from nearest valid colour, pack a DXT1 TXD with a
     full mip chain, and render preview images / a turntable GIF.
"""
import io
import struct
import numpy as np
import cv2
from PIL import Image
from scipy import ndimage as ni
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components as cc

SW, SH = 2048, 1024          # design canvas (UV space)
VIEW = 1024                  # per-part render size
EXT = bytes.fromhex('0300000000000000ffff0318')


# ---------------------------------------------------------------- DFF parsing
class Geo:
    pass


def _chunks(b, o, e):
    while o + 12 <= e:
        t, l, v = struct.unpack_from('<III', b, o)
        yield t, o + 12, o + 12 + l, v
        o += 12 + l


def _geometry(b, o, ver):
    g = Geo()
    fl, nuv, nat, nt, nv, nm = struct.unpack_from('<HBBIII', b, o)
    o += 16
    if (((ver >> 14) & 0x3ff00) + 0x30000 | (ver >> 16) & 0x3f) < 0x34000 and ver & 0xffff0000:
        o += 12
    if fl & 8:
        o += 4 * nv
    n = nuv or (2 if fl & 0x80 else 1 if fl & 4 else 0)
    for k in range(n):
        u = np.frombuffer(b, '<f4', nv * 2, o).reshape(-1, 2)
        o += 8 * nv
        if k == 0:
            g.uv = u.astype(float)
    t = np.frombuffer(b, '<u2', nt * 4, o).reshape(-1, 4)
    o += 8 * nt
    g.tri = t[:, [1, 0, 3]].astype(int)
    g.mat = t[:, 2].astype(int)
    hv, hn = struct.unpack_from('<II', b, o + 16)
    o += 24
    # stored vertex order is (up, depth, lateral, ...) -> world (lat, up, dep) handled below
    g.vraw = np.frombuffer(b, '<f4', nv * 3, o).reshape(-1, 3).astype(float)
    o += 12 * nv
    g.nraw = np.frombuffer(b, '<f4', nv * 3, o).reshape(-1, 3).astype(float) if hn else None
    return g


def load_geometry(dff_bytes):
    """Parse a .dff and return the largest geometry with world-space arrays:
    v / n in (up, depth, lateral) order (same layout the renderer expects)."""
    b = dff_bytes
    found = []

    def walk(o, e):
        for t, s, f, v in _chunks(b, o, e):
            if t in (0x10, 0x1A):
                walk(s, f)
            elif t == 0xF:
                st = next(_chunks(b, s, f))
                found.append(_geometry(b, st[1], st[3]))

    walk(0, len(b))
    if not found:
        raise ValueError('No geometry chunk found in DFF')
    g = max(found, key=lambda x: len(x.tri))
    # raw stored as (up, depth, lateral) already in that order for SA skins;
    # our engine historically uses (up, dep, lat) directly.
    g.v = g.vraw.copy()
    g.n = g.nraw.copy() if g.nraw is not None else np.tile([1.0, 0, 0], (len(g.v), 1))
    # UV normalisation fix applied by the original hand-made skins
    for ax in (0, 1):
        while g.uv[:, ax].min() > 0.5:
            g.uv[:, ax] -= 1.0
        while g.uv[:, ax].max() < 0.5:
            g.uv[:, ax] += 1.0
    # islands: connected components over welded vertices (uv+pos)
    key = np.c_[g.uv.round(4), g.v.round(4)]
    _, q = np.unique(key, axis=0, return_inverse=True)
    q = q.ravel()
    t = q[g.tri]
    n = q.max() + 1
    r = np.r_[t[:, 0], t[:, 1]]
    c = np.r_[t[:, 1], t[:, 2]]
    _, lab = cc(coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)), directed=False)
    g.isl = lab[t[:, 0]]
    return g


# ---------------------------------------------------------------- TXD decoding
def _dxt_color(c0, c1, bits, alpha_pal=None):
    def e5(v):
        r = (v >> 11) & 31
        gg = (v >> 5) & 31
        bb = v & 31
        return np.array([(r << 3) | (r >> 2), (gg << 3) | (gg >> 2), (bb << 3) | (bb >> 2)], np.float32)
    P0, P1 = e5(c0), e5(c1)
    if c0 > c1:
        pal = [P0, P1, (2 * P0 + P1) / 3, (P0 + 2 * P1) / 3]
    else:
        pal = [P0, P1, (P0 + P1) / 2, np.zeros(3, np.float32)]
    out = np.zeros((16, 3), np.float32)
    for i in range(16):
        out[i] = pal[(bits >> (2 * i)) & 3]
    return out


def decode_txd(data):
    """Decode a SA .txd (mip level 0) to an RGB uint8 array (h, w, 3).
    Supports DXT1/DXT3/DXT5 and uncompressed 32/16bpp. Falls back to a
    mid-grey texture if the format is not recognised."""
    try:
        w, h = struct.unpack_from('<HH', data, 132)
        m0 = struct.unpack_from('<I', data, 140)[0]
        raw = data[144:144 + m0]
        sig = data[128:132]
        if w == 0 or h == 0 or len(raw) == 0:
            raise ValueError('bad txd header')
        if sig in (b'DXT1', b'DXT3', b'DXT5'):
            fmt = sig.decode()
            out = np.zeros((h, w, 3), np.float32)
            bw, bh = max(1, w // 4), max(1, h // 4)
            boff = 0
            for by in range(bh):
                for bx in range(bw):
                    if fmt == 'DXT1':
                        c0, c1, bits = struct.unpack_from('<HHI', raw, boff); boff += 8
                        blk = _dxt_color(c0, c1, bits)
                    elif fmt == 'DXT3':
                        a8 = struct.unpack_from('<Q', raw, boff)[0]; boff += 8
                        c0, c1, bits = struct.unpack_from('<HHI', raw, boff); boff += 8
                        blk = _dxt_color(c0, c1, bits)
                    else:  # DXT5
                        a0, a1 = raw[boff], raw[boff + 1]
                        abits = int.from_bytes(raw[boff + 2:boff + 8], 'little'); boff += 8
                        c0, c1, bits = struct.unpack_from('<HHI', raw, boff); boff += 8
                        blk = _dxt_color(c0, c1, bits)
                    for i in range(16):
                        yy, xx = by * 4 + i // 4, bx * 4 + i % 4
                        if yy < h and xx < w:
                            out[yy, xx] = blk[i]
            return np.clip(out, 0, 255).astype(np.uint8)
        if m0 >= w * h * 4:  # uncompressed BGRA32
            a = np.frombuffer(raw[:w * h * 4], dtype=np.uint8).reshape(h, w, 4)
            return a[..., [2, 1, 0]].copy()
        if m0 >= w * h * 2:  # 16bpp, assume RGB565
            a = np.frombuffer(raw[:w * h * 2], dtype='<u2').reshape(h, w).astype(np.float32)
            r = ((a >> 11) & 31) * 255 / 31
            gg = ((a >> 5) & 31) * 255 / 31
            bb = (a & 31) * 255 / 31
            return np.stack([r, gg, bb], -1).astype(np.uint8)
    except Exception:
        pass
    return np.full((max(h, 1) if 'h' in dir() else 256, max(w, 1) if 'w' in dir() else 256, 3), 128, np.uint8)


# ---------------------------------------------------------------- rasterizer
def _raster(P, tri, W, H, z, attr):
    zb = np.full((H, W), -1e9)
    ti = np.full((H, W), -1, int)
    bc = np.zeros((H, W, 3))
    for k, (a, b, c) in enumerate(tri):
        p = P[[a, b, c]]
        x0, y0 = np.maximum(np.floor(p.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(p.max(0)).astype(int), [W - 1, H - 1])
        if x1 < x0 or y1 < y0:
            continue
        d = (p[1, 1] - p[2, 1]) * (p[0, 0] - p[2, 0]) + (p[2, 0] - p[1, 0]) * (p[0, 1] - p[2, 1])
        if abs(d) < 1e-9:
            continue
        X, Y = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        l0 = ((p[1, 1] - p[2, 1]) * (X - p[2, 0]) + (p[2, 0] - p[1, 0]) * (Y - p[2, 1])) / d
        l1 = ((p[2, 1] - p[0, 1]) * (X - p[2, 0]) + (p[0, 0] - p[2, 0]) * (Y - p[2, 1])) / d
        l2 = 1 - l0 - l1
        q = l0 * z[a] + l1 * z[b] + l2 * z[c]
        s = np.s_[y0:y1 + 1, x0:x1 + 1]
        m = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6) & (q > zb[s])
        zb[s][m] = q[m]
        ti[s][m] = k
        bc[s][m] = np.stack([l0, l1, l2], -1)[m]
    A = attr[tri[np.maximum(ti, 0)]]
    return (A * bc[..., None]).sum(2), ti, bc


def render(g, T, yaw=0.0, W=300, H=600, box=None, ss=2, bg=(128, 128, 128)):
    """Simple lambert render from yaw. T is an (h,w,3) RGB texture array."""
    up, dep, lat = g.v[:, 0], g.v[:, 1], g.v[:, 2]
    c, s = np.cos(yaw), np.sin(yaw)
    x = lat * c + dep * s
    z = -lat * s + dep * c
    W2, H2 = W * ss, H * ss
    sc = H2 / box[2]
    P = np.c_[(x - box[0]) * sc + W2 / 2, H2 / 2 - (up - box[1]) * sc]
    uv, ti, bc = _raster(P, g.tri, W2, H2, z, g.uv)
    h, w = T.shape[:2]
    im = cv2.remap(T, ((uv[..., 0] % 1) * w - .5).astype(np.float32),
                   ((uv[..., 1] % 1) * h - .5).astype(np.float32),
                   cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(float)
    nn = g.n / np.maximum(np.linalg.norm(g.n, axis=1, keepdims=True), 1e-6)
    nz = (-nn[:, 2] * s + nn[:, 1] * c)
    t = g.tri[np.maximum(ti, 0)]
    lam = (nz[t] * bc).sum(-1) * .33 + (nn[:, 0][t] * bc).sum(-1) * .10 + .74
    im *= np.clip(lam, .4, 1.15)[..., None]
    im[ti < 0] = bg
    return cv2.resize(np.clip(im, 0, 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_AREA)


def render_sel(g, T, yaw, W, H, box, sel, ss=2, bg=(128, 128, 128)):
    """Render only triangles whose island is in sel, on flat bg."""
    t0 = g.tri
    g.tri = g.tri[sel]
    im = render(g, T, yaw, W, H, box, ss)
    white = np.full((8, 8, 3), 255, np.uint8)
    wm = render(g, white, yaw, W, H, box, ss, bg=(0, 0, 0))
    g.tri = t0
    im[wm.min(2) < 90] = bg
    return im, (wm.min(2) > 90)


# ------------------------------------------------------------------- helpers
def sm(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def fillfrom(a, src):
    """Nearest-source fill: every pixel takes colour of nearest src pixel."""
    idx = ni.distance_transform_edt(~src, return_distances=False, return_indices=True)
    return a[idx[0], idx[1]]


def _grad_corr(a, b, mask):
    """Correlation of gradient magnitudes inside the mask. Low-fidelity
    editors (e.g. 4-step distilled models fed a 512px input) drift facial
    features; that shows up as low gradient correlation vs the render."""
    ga = np.abs(np.diff(a.astype(np.float32), axis=0)).mean(2)
    gb = np.abs(np.diff(b.astype(np.float32), axis=0)).mean(2)
    m = mask[:-1] & mask[1:]
    if int(m.sum()) < 200:
        return 1.0
    x, y = ga[m], gb[m]
    if x.std() < 1e-6 or y.std() < 1e-6:
        return 1.0
    c = np.corrcoef(x, y)[0, 1]
    return 0.0 if not np.isfinite(c) else float(c)


def bgm(a):
    med = np.median(a[:30].reshape(-1, 3), 0)
    L = np.abs(a.astype(int) - med).max(2) < 20
    l, _ = ni.label(L)
    k = set(np.unique(np.r_[l[0], l[:, 0], l[:, -1], l[-1]])) - {0}
    return np.isin(l, list(k)) if k else np.zeros_like(L)


def rowfit(a, tm, sig=6):
    """Warp painted silhouette rows onto the exact model silhouette edges."""
    f32 = np.float32
    s = ~bgm(a)
    s = ni.binary_opening(s, iterations=2)
    H, W = s.shape
    c = W // 2
    mx = np.tile(np.arange(W, dtype=f32), (H, 1))
    for sd in (0, 1):
        E = []
        for m in (s, tm):
            h = m[:, c:] if sd else m[:, :c][:, ::-1]
            ok = h.any(1)
            i = h.argmax(1).astype(float)
            o = (h.shape[1] - 1 - h[:, ::-1].argmax(1)).astype(float)
            i[~ok] = np.nan
            o[~ok] = np.nan
            E += [i, o]
        y = np.arange(H)

        def cl(e):
            k = ~np.isnan(e)
            e = np.interp(y, y[k], e[k])
            return ni.gaussian_filter1d(ni.median_filter(e, 15), sig)

        si, so, ti2, to = map(cl, E)
        x = np.arange(c)[None].astype(float)
        r = (x - ti2[:, None]) / np.maximum(to - ti2, 8)[:, None]
        sx = si[:, None] + r * (so - si)[:, None]
        sx = np.clip(sx, (si + 3)[:, None], (so - 5)[:, None])
        if sd:
            mx[:, c:] = c + sx[:, :W - c]
        else:
            mx[:, :c] = (c - 1 - sx)[:, ::-1]
    return cv2.remap(a, mx.astype(f32),
                     np.tile(np.arange(H, dtype=f32)[:, None], (1, W)),
                     cv2.INTER_LANCZOS4)


# -------------------------------------------------------------- UV raster maps
class UVMaps:
    def __init__(self, g):
        self.g = g
        self.nn = g.n / np.maximum(np.linalg.norm(g.n, axis=1, keepdims=True), 1e-6)
        self.U = np.c_[g.uv[:, 0] * SW - .5, g.uv[:, 1] * SH - .5]
        self.SP = np.array([SW, SH], float)

    def raster_first(self, ids, mir=False, z0=0.0):
        """First-wins texel -> (position, normal, mask) for the given islands."""
        g = self.g
        P = np.zeros((SH, SW, 3), np.float32)
        Nn = np.zeros((SH, SW, 3), np.float32)
        M = np.zeros((SH, SW), bool)
        q = np.where(np.isin(g.isl, ids))[0]
        zc = g.v[g.tri][..., 2].mean(1)
        if mir:
            q = np.r_[q[zc[q] >= z0], q[zc[q] < z0]]
        for k in q:
            p = self.U[g.tri[k]].copy()
            p -= np.floor((p.mean(0) + .5) / self.SP) * self.SP
            x0, y0 = np.maximum(np.floor(p.min(0)).astype(int), 0)
            x1, y1 = np.minimum(np.ceil(p.max(0)).astype(int), [SW - 1, SH - 1])
            d = (p[1, 1] - p[2, 1]) * (p[0, 0] - p[2, 0]) + (p[2, 0] - p[1, 0]) * (p[0, 1] - p[2, 1])
            if x1 < x0 or y1 < y0 or abs(d) < 1e-9:
                continue
            X, Y = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
            l0 = ((p[1, 1] - p[2, 1]) * (X - p[2, 0]) + (p[2, 0] - p[1, 0]) * (Y - p[2, 1])) / d
            l1 = ((p[2, 1] - p[0, 1]) * (X - p[2, 0]) + (p[0, 0] - p[2, 0]) * (Y - p[2, 1])) / d
            l2 = 1 - l0 - l1
            sl = np.s_[y0:y1 + 1, x0:x1 + 1]
            m = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6) & ~M[sl]
            if not m.any():
                continue
            L = np.stack([l0[m], l1[m], l2[m]], 1)
            a = L @ g.v[g.tri[k]]
            b = L @ self.nn[g.tri[k]]
            if mir and zc[k] < z0:
                a[:, 2] = 2 * z0 - a[:, 2]
                b[:, 2] *= -1
            P[sl][m] = a
            Nn[sl][m] = b
            M[sl][m] = True
        return P, Nn, M


def _px(yaw, P, box, Z):
    c_, s_ = np.cos(yaw), np.sin(yaw)
    s = Z / box[2]
    lat, dep, up = P[..., 2], P[..., 1], P[..., 0]
    x = lat * c_ + dep * s_
    z = -lat * s_ + dep * c_
    return (x - box[0]) * s + Z / 2, Z / 2 - (up - box[1]) * s, z


def _samp(a, x, y):
    return cv2.remap(a, x.astype(np.float32), y.astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# ------------------------------------------------------------ part classifying
def classify_parts(g):
    up = g.v[:, 0]
    umin, umax = up.min(), up.max()
    latmax = np.abs(g.v[:, 2]).max()
    head_t = umin + 0.84 * (umax - umin)
    leg_t = umin + 0.36 * (umax - umin)
    arm_lat = 0.48 * latmax
    parts = {'HEAD': [], 'TORSO': [], 'ARMS': [], 'LEGS': []}
    for i in range(g.isl.max() + 1):
        q = g.isl == i
        if q.sum() < 1:
            continue
        cen = g.v[g.tri[q]].reshape(-1, 3).mean(0)
        if cen[0] >= head_t:
            parts['HEAD'].append(i)
        elif abs(cen[2]) > arm_lat:
            parts['ARMS'].append(i)
        elif cen[0] <= leg_t:
            parts['LEGS'].append(i)
        else:
            parts['TORSO'].append(i)
    # safety: every part must be non-empty; steal nearest islands if needed
    cents = {}
    for i in range(g.isl.max() + 1):
        q = g.isl == i
        if q.sum():
            cents[i] = g.v[g.tri[q]].reshape(-1, 3).mean(0)
    def steal(key, score):
        if parts[key]:
            return
        cand = max(cents.items(), key=lambda kv: score(kv[1]))
        for v in parts.values():
            if cand[0] in v:
                v.remove(cand[0])
        parts[key].append(cand[0])
    steal('HEAD', lambda c: c[0])
    steal('TORSO', lambda c: -abs(c[0] - (umin + umax) / 2))
    steal('LEGS', lambda c: -c[0])
    steal('ARMS', lambda c: abs(c[2]))
    return parts


def part_box(g, ids, pad=1.15):
    q = np.isin(g.isl, ids)
    v = g.v[g.tri[q]].reshape(-1, 3)
    up_c = (v[:, 0].min() + v[:, 0].max()) / 2
    lat_c = (v[:, 2].min() + v[:, 2].max()) / 2
    size = max(v[:, 0].max() - v[:, 0].min(), v[:, 2].max() - v[:, 2].min(),
               v[:, 1].max() - v[:, 1].min()) * pad
    return (lat_c, up_c, size)


VIEWS_DEF = {
    'TORSO': [('tf', 0.0, 'f'), ('tb', np.pi, 'b')],
    'HEAD': [('hf', 0.0, 'f'), ('hb', np.pi, 'b'), ('hl', -np.pi / 2, 's')],
    'ARMS': [('af', 0.0, 'f'), ('ab', np.pi, 'b')],
    'LEGS': [('pf', 0.0, 'f'), ('pb', np.pi, 'b')],
}


def part_accumulate(g, uvmaps, ids, views, paintings, mir=False, z0=0.0):
    """Accumulated (overlap-safe) back-projection of one part.
    paintings: {view_name: (img_rgb_float, mask_bool)} at VIEW size."""
    acc = np.zeros((SH, SW, 3), np.float32)
    cnt = np.zeros((SH, SW), np.float32)
    nn = uvmaps.nn
    U, SP = uvmaps.U, uvmaps.SP
    q = np.where(np.isin(g.isl, ids))[0]
    for k in q:
        p = U[g.tri[k]].copy()
        p -= np.floor((p.mean(0) + .5) / SP) * SP
        x0, y0 = np.maximum(np.floor(p.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(p.max(0)).astype(int), [SW - 1, SH - 1])
        if x1 < x0 or y1 < y0:
            continue
        dd = (p[1, 1] - p[2, 1]) * (p[0, 0] - p[2, 0]) + (p[2, 0] - p[1, 0]) * (p[0, 1] - p[2, 1])
        if abs(dd) < 1e-9:
            continue
        X, Y = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        l0 = ((p[1, 1] - p[2, 1]) * (X - p[2, 0]) + (p[2, 0] - p[1, 0]) * (Y - p[2, 1])) / dd
        l1 = ((p[2, 1] - p[0, 1]) * (X - p[2, 0]) + (p[0, 0] - p[2, 0]) * (Y - p[2, 1])) / dd
        l2 = 1 - l0 - l1
        m = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
        if not m.any():
            continue
        L = np.stack([l0[m], l1[m], l2[m]], 1)
        Pp = (L @ g.v[g.tri[k]]).astype(np.float32)
        Np = (L @ nn[g.tri[k]]).astype(np.float32)
        if mir and g.v[g.tri[k]][:, 2].mean() < z0:
            Pp[:, 2] = 2 * z0 - Pp[:, 2]
            Np[:, 2] *= -1
        col = np.zeros((len(Pp), 3), np.float32)
        ws = np.zeros(len(Pp), np.float32)
        for name, yaw, box, kind in views:
            img, mk = paintings[name]
            x, y, _ = _px(yaw, Pp, box, VIEW)
            c = _samp(img, x.reshape(1, -1), y.reshape(1, -1)).reshape(-1, 3).astype(np.float32)
            msk = _samp(mk.astype(np.float32), x.reshape(1, -1), y.reshape(1, -1)).reshape(-1)
            if kind == 'f':
                w = sm(Np[:, 1], 0.04, 0.22)
            elif kind == 'b':
                w = sm(-Np[:, 1], 0.04, 0.22)
            else:
                w = sm(Np[:, 2], 0.04, 0.22)
            w = w * msk + 0.02 * (msk > 0.4)
            col += c * w[:, None]
            ws += w
        ok = ws > 1e-4
        if not ok.any():
            continue
        avg = np.zeros_like(col)
        avg[ok] = col[ok] / ws[ok, None]
        h, w_ = (y1 - y0 + 1, x1 - x0 + 1)
        vm = np.zeros((h, w_), bool)
        vm[m] = ok
        ra = acc[y0:y1 + 1, x0:x1 + 1]
        rc = cnt[y0:y1 + 1, x0:x1 + 1]
        ra[vm] += avg[ok]
        rc[vm] += 1
        acc[y0:y1 + 1, x0:x1 + 1] = ra
        cnt[y0:y1 + 1, x0:x1 + 1] = rc
    return acc, cnt


# ------------------------------------------------------------------ TXD pack
def _rgb565(c):
    return ((int(c[0]) >> 3) << 11) | ((int(c[1]) >> 3) << 5) | (int(c[2]) >> 3)


def _exp565(v):
    r = (v >> 11) & 31
    gg = (v >> 5) & 31
    b = v & 31
    return np.array([(r << 3) | (r >> 2), (gg << 3) | (gg >> 2), (b << 3) | (b >> 2)], np.float32)


def _enc_block(px):
    cmin = px.min(axis=0)
    cmax = px.max(axis=0)
    rng = (cmax - cmin) // 8
    hi = cmax - rng
    lo = cmin + rng
    c0 = _rgb565(hi)
    c1 = _rgb565(lo)
    if c0 <= c1:
        c0, c1 = c1, c0
        if c0 == c1:
            c1 = max(0, c1 - 1)
    P0 = _exp565(c0)
    P1 = _exp565(c1)
    pal = np.stack([P0, P1, (2 * P0 + P1) / 3, (P0 + 2 * P1) / 3])
    d = ((px[:, None, :] - pal[None, :, :]) ** 2).sum(axis=2)
    idx = np.argmin(d, axis=1)
    bits = 0
    for i, v in enumerate(idx):
        bits |= int(v) << (2 * i)
    return struct.pack('<HHI', c0, c1, bits)


def _enc_level(im_pil):
    a = np.array(im_pil).astype(np.float32)
    h, w = a.shape[:2]
    ph, pw = max(4, h), max(4, w)
    if (ph, pw) != (h, w):
        a = np.pad(a, ((0, ph - h), (0, pw - w), (0, 0)), mode='edge')
    out = bytearray()
    for by in range(0, ph, 4):
        for bx in range(0, pw, 4):
            out += _enc_block(a[by:by + 4, bx:bx + 4].reshape(16, 3))
    return bytes(out)


def pack_txd(pil_img, template144, name):
    """Pack a PIL RGB image into a SA TXD (DXT1, full mip chain)."""
    levels = []
    im = pil_img.copy()
    while True:
        levels.append(_enc_level(im))
        w, h = im.size
        if max(w, h) <= 1:
            break
        im = im.resize((max(1, w // 2), max(1, h // 2)), Image.LANCZOS)
    raster = b''.join(levels)
    R = len(raster)
    hdr = bytearray(template144[:144])
    nm = name.encode()[:31]
    hdr[60:92] = nm + b'\x00' * (32 - len(nm))
    struct.pack_into('<I', hdr, 4, R + 156)
    struct.pack_into('<I', hdr, 32, R + 116)
    struct.pack_into('<I', hdr, 44, R + 92)
    struct.pack_into('<HH', hdr, 132, pil_img.size[0], pil_img.size[1])
    struct.pack_into('<I', hdr, 140, len(levels[0]))
    return bytes(hdr) + raster + EXT + EXT


# ------------------------------------------------------------------ belt stamp
def stamp_belt(g, uvmaps, canvas, torso_ids, leg_ids):
    """Unanimous-vote belt + buckle stamp (safe under UV overlap)."""
    U, SP = uvmaps.U, uvmaps.SP
    Vb = np.zeros((SH, SW), np.int32)
    Vk = np.zeros((SH, SW), np.int32)
    Vi = np.zeros((SH, SW), np.int32)
    T = np.zeros((SH, SW), np.int32)
    q = np.where(np.isin(g.isl, list(torso_ids) + list(leg_ids)))[0]
    for k in q:
        p = U[g.tri[k]].copy()
        p -= np.floor((p.mean(0) + .5) / SP) * SP
        x0, y0 = np.maximum(np.floor(p.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(p.max(0)).astype(int), [SW - 1, SH - 1])
        if x1 < x0 or y1 < y0:
            continue
        dd = (p[1, 1] - p[2, 1]) * (p[0, 0] - p[2, 0]) + (p[2, 0] - p[1, 0]) * (p[0, 1] - p[2, 1])
        if abs(dd) < 1e-9:
            continue
        X, Y = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        l0 = ((p[1, 1] - p[2, 1]) * (X - p[2, 0]) + (p[2, 0] - p[1, 0]) * (Y - p[2, 1])) / dd
        l1 = ((p[2, 1] - p[0, 1]) * (X - p[2, 0]) + (p[0, 0] - p[2, 0]) * (Y - p[2, 1])) / dd
        l2 = 1 - l0 - l1
        m = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
        if not m.any():
            continue
        L = np.stack([l0[m], l1[m], l2[m]], 1)
        Pp = L @ g.v[g.tri[k]]
        up, dep, lat = Pp[:, 0], Pp[:, 1], Pp[:, 2]
        zb = (up >= 0.150) & (up <= 0.210)
        zk = zb & (np.abs(lat) < 0.042) & (dep > 0.085)
        zi = zk & (np.abs(lat) < 0.024) & (up >= 0.168) & (up <= 0.192)
        h, w_ = (y1 - y0 + 1, x1 - x0 + 1)
        for Vv, zz in ((Vb, zb), (Vk, zk), (Vi, zi)):
            zm = np.zeros((h, w_), bool)
            zm[m] = zz
            Vv[y0:y1 + 1, x0:x1 + 1] += zm
        tm = np.zeros((h, w_), bool)
        tm[m] = True
        T[y0:y1 + 1, x0:x1 + 1] += tm
    belt = (T > 0) & (Vb == T)
    buck = (T > 0) & (Vk == T)
    inner = (T > 0) & (Vi == T)
    canvas[belt] = (60, 39, 21)
    canvas[buck] = (152, 130, 92)
    canvas[inner] = (22, 32, 40)
    return canvas


# NOTE: there is deliberately NO concept-image splat fallback. Mapping a
# generated character picture onto the UV by 3D position shreds across UV
# seams (proven failure). If every img2img backend fails, build_skin aborts
# with the real errors instead of emitting a destroyed texture.

# ------------------------------------------------------------------- previews
def preview_sheet(g, canvas_rgb):
    FB = (0.0, (g.v[:, 0].min() + g.v[:, 0].max()) / 2,
          (g.v[:, 0].max() - g.v[:, 0].min()) * 1.02)
    fs = render(g, canvas_rgb, 0, 480, 960, FB, ss=2, bg=(70, 68, 66))
    bs = render(g, canvas_rgb, np.pi, 480, 960, FB, ss=2, bg=(70, 68, 66))
    ss = render(g, canvas_rgb, -np.pi / 2, 480, 960, FB, ss=2, bg=(70, 68, 66))
    head_ids = classify_parts(g)['HEAD']
    hb = part_box(g, head_ids)
    hd = render(g, canvas_rgb, 0, 640, 640, hb, ss=2, bg=(70, 68, 66))
    top = np.hstack([fs, bs, ss])                       # (960, 1440, 3)
    botrow = np.zeros((640, top.shape[1], 3), np.uint8)
    botrow[:, :640] = hd
    sheet = np.vstack([top, botrow])
    return Image.fromarray(sheet)


def turntable_gif(g, canvas_rgb, frames=14):
    FB = (0.0, (g.v[:, 0].min() + g.v[:, 0].max()) / 2,
          (g.v[:, 0].max() - g.v[:, 0].min()) * 1.05)
    imgs = []
    for i in range(frames):
        im = render(g, canvas_rgb, i * 2 * np.pi / frames, 280, 560, FB, ss=2, bg=(70, 68, 66))
        imgs.append(Image.fromarray(im))
    buf = io.BytesIO()
    imgs[0].save(buf, format='GIF', save_all=True, append_images=imgs[1:],
                 duration=110, loop=0, optimize=True)
    return buf.getvalue()


# ----------------------------------------------------------------- main build
def build_skin(dff_bytes, txd_bytes, backend, user_prompt='', ref_image=None,
               template144=None, progress=None, want_belt=None, model_name='skin'):
    """Full pipeline. backend must provide edit_image(pil, prompt)->pil and
    optionally gen_image(prompt)->pil. Returns dict with txd bytes, PILs, gif."""
    def log(m):
        if progress:
            try:
                progress(m)
            except Exception:
                pass
        print('[skin]', m, flush=True)

    log('Parsing model geometry…')
    g = load_geometry(dff_bytes)
    uvmaps = UVMaps(g)
    parts = classify_parts(g)
    log(f"Parts: " + ', '.join(f"{k}={len(v)}" for k, v in parts.items()))

    log('Decoding original texture…')
    base = decode_txd(txd_bytes)
    base_canvas = cv2.resize(base, (SW, SH), interpolation=cv2.INTER_CUBIC)
    bright = np.clip(base_canvas.astype(float) * 1.45 + 14, 0, 255).astype(np.uint8)

    # optional caption of a user-supplied reference image
    outfit = (user_prompt or '').strip()
    if ref_image is not None and hasattr(backend, 'caption'):
        try:
            cap = backend.caption(ref_image)
            if cap:
                outfit = (outfit + ' ' + cap).strip()
        except Exception:
            pass
    if not outfit:
        outfit = 'stylish modern street outfit, premium fabric detail'

    wants_cover = any(k in outfit.lower() for k in
                      ('mask', 'balaclava', 'veil', 'قناع', 'برقع', 'كمامة', 'لثام'))
    # ---- render part views and repaint them
    paintings = {}
    edits_ok = 0
    edits_tot = 0
    edit_errors = []
    for part, vdefs in VIEWS_DEF.items():
        ids = parts.get(part, [])
        if not ids:
            continue
        sel = np.isin(g.isl, ids)
        box = part_box(g, ids)
        for vname, yaw, kind in vdefs:
            edits_tot += 1
            log(f'Rendering part {part} ({vname})…')
            view, mask = render_sel(g, bright, yaw, VIEW, VIEW, box, sel)
            prompt = part_prompt(part, vname, outfit)
            repainted = False
            try:
                edited = backend.edit_image(Image.fromarray(view), prompt)
                edited = edited.convert('RGB').resize((VIEW, VIEW), Image.LANCZOS)
                arr = np.array(edited)
                if part == 'HEAD' and not wants_cover:
                    gc = _grad_corr(view, arr, mask)
                    if gc < 0.35:
                        raise RuntimeError(
                            f'head edit drifted (gradient corr {gc:.2f}) — keeping original head')
                edits_ok += 1
                repainted = True
            except Exception as e:
                msg = f'  edit failed ({vname}): {e} — keeping original view for this part'
                log(msg)
                if len(edit_errors) < 4:
                    edit_errors.append(str(e)[:400])
                arr = view.copy()
            # repaint strictly inside the silhouette: clean outside + rowfit
            md = cv2.dilate(mask.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
            arr[~md] = 128
            try:
                arr = rowfit(arr, mask)
            except Exception:
                pass
            bg = bgm(arr)
            holes = mask & bg
            if holes.any():
                src = mask & ~bg
                if src.any():
                    arr[holes] = fillfrom(arr, src)[holes]
            band = (cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & ~mask
            if band.any():
                arr[band] = fillfrom(arr, mask)[band]
            paintings[vname] = (arr.astype(np.float32), mask)
            if repainted:
                log(f'  repainted {vname} ✓')
            else:
                log(f'  kept original {vname} ⚠ (AI edit failed)')

    mode = 'img2img'
    if edits_ok == 0:
        # Abort honestly: no design was painted. NEVER splat a concept image
        # onto the UV (it shreds across seams). Surface the backend errors so
        # the user can fix keys/network instead of receiving a broken TXD.
        raise RuntimeError(
            'كل باك-إندات الرسم فشلت — مفيش تصميم اتعمل. الأسباب: ' +
            ' | '.join(edit_errors[:1]) +
            ' — جرّب تاني بعدين، أو راجع HF_TOKEN (محتاج صلاحية '
            '"Make calls to Inference Providers") وإعدادات Cloudflare.')
    if edits_ok < edits_tot:
        log(f'⚠ {edits_tot - edits_ok}/{edits_tot} views kept original (AI edit failed for them)')
    log('Back-projecting paintings onto UV…')
    G = np.zeros((SH, SW, 3), np.float32)
    GC = np.zeros((SH, SW), np.float32)
    z0_head = float(np.median(g.v[:, 2]))
    for part, vdefs in VIEWS_DEF.items():
        ids = parts.get(part, [])
        if not ids:
            continue
        views = []
        for vname, yaw, kind in vdefs:
            if vname in paintings:
                box = part_box(g, ids)
                views.append((vname, yaw, box, kind))
        if not views:
            continue
        acc, cnt = part_accumulate(g, uvmaps, ids, views, paintings,
                                   mir=(part == 'HEAD'), z0=z0_head)
        hit = cnt > 0
        G[hit] += acc[hit] / cnt[hit][..., None]
        GC[hit] += 1
    V = GC > 0
    canvas = np.full((SH, SW, 3), 16, np.float32)
    canvas[V] = G[V] / GC[V][..., None]
    # union fill for uncovered texels inside islands
    _, _, Mu = uvmaps.raster_first(list(range(g.isl.max() + 1)))
    inv = Mu & ~V
    if inv.any() and V.any():
        canvas[inv] = fillfrom(np.clip(canvas, 0, 255), V)[inv]
    canvas = np.clip(canvas, 0, 255).astype(np.uint8)
    # Grey-background leaks: texels whose only painting samples fell on the
    # flat 128-grey background (face-centre seam, torso sides) get refilled
    # from the nearest real texel instead of showing a grey stripe.
    grey = Mu & (np.abs(canvas.astype(np.int16) - 128).max(2) <= 14)
    valid = Mu & ~grey
    if grey.any() and valid.any():
        canvas[grey] = fillfrom(canvas, valid)[grey]
        log(f'  cleaned {int(grey.sum())} grey-leak texels')
    # Dilate island colours a few px into unused UV so dark slivers do not
    # bleed at island borders (armpits etc.) under minification.
    ring = (cv2.dilate(Mu.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~Mu
    if ring.any():
        canvas[ring] = fillfrom(canvas, Mu)[ring]
    canvas[~Mu & ~ring] = (16, 15, 14)

    # optional belt (only when asked)
    belt_kw = ('belt' in outfit.lower()) or ('حزام' in outfit) or ('belts' in outfit.lower())
    if want_belt is None:
        want_belt = belt_kw
    if want_belt:
        log('Stamping belt + buckle…')
        stamp_belt(g, uvmaps, canvas, parts.get('TORSO', []), parts.get('LEGS', []))

    design_pil = Image.fromarray(canvas)
    log('Packing TXD…')
    if template144 is None:
        raise ValueError('template144 bytes required')
    txd_2048 = pack_txd(design_pil, template144, model_name.upper()[:31])
    txd_1024 = pack_txd(design_pil.resize((1024, 512), Image.LANCZOS), template144, model_name.upper()[:31])

    log('Rendering previews…')
    sheet = preview_sheet(g, canvas)
    gif = turntable_gif(g, canvas)
    return {
        'txd': txd_2048,
        'txd_1024': txd_1024,
        'design': design_pil,
        'preview_sheet': sheet,
        'preview_gif': gif,
        'mode': mode,
        'edits_ok': edits_ok,
        'edits_tot': edits_tot,
        'parts': {k: len(v) for k, v in parts.items()},
    }


def part_prompt(part, vname, outfit):
    side = {'f': 'front view', 'b': 'back view', 's': 'side profile view'}.get(vname[-1], 'view')
    head_extra = ''
    if part == 'HEAD':
        low = outfit.lower()
        wants_cover = any(k in low for k in
                          ('mask', 'balaclava', 'veil', 'قناع', 'برقع', 'كمامة', 'لثام'))
        if wants_cover:
            head_extra = (' Cover the whole head as described; keep both eyes natural and visible '
                          'exactly where they are in the original.')
        else:
            head_extra = (' Keep the bare natural face exactly as in the original: same skin, '
                          'eyes, eyebrows, nose, mouth and ears — do NOT add any mask, '
                          'balaclava or face covering. Keep natural hair.')
    part_extra = {
        'ARMS': (' Change only the sleeves/clothing on the arms. Keep hands and '
                 'forearms skin natural; do not apply trousers/jeans material to the arms.'),
        'LEGS': (' Change only the trousers/shorts on the legs. Legs end at the '
                 'ankles; keep shoes and feet in their original colors.'),
        'TORSO': ' Change only the upper garment on the torso.',
    }.get(part, '')
    return (f'Edit the first image ({side} of a game character {part.lower()}). '
            f'Repaint ONLY inside the existing silhouette as: {outfit}.{head_extra}{part_extra} '
            'Keep the exact same silhouette outline, size, position and the same flat grey '
            'background. Photorealistic game texture painting, soft even studio lighting, '
            'sharp fabric detail. Do not change the background colour.')
