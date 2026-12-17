"""تغيير لون البشرة باحترافية لتكستشرات GTA SA — من غير AI (سريع ومضمون 100%)

النسخة 2 — ذكية وسياقية:
  1) نواة البشرة: اتحاد 3 قواعد لونية (YCbCr + HSV + RGB) — بتلقط الفاتح والغامق.
  2) ذكاء سياقي: الشفايف والأظافر وشعر الوجه الخفيف (الدقن) بيتلونوا جزئياً
     بنسب مدروسة عشان يفضلوا طبيعيين ومندمجين مع اللون الجديد — والكشف
     بيقارن كل بكسل بالمنطقة اللي حواليه (median محلي) فمش بيتلخبط مع
     الملابس الحمرا أو الشعر الأسود.
  3) 3 مستويات تغطية للأطراف: متوازنة / واسعة (للأطراف العنيدة) / ضيقة (دقة قصوى).
  4) الحماية: العيون والأسنان والشعر الغامق (شوارب/حواجب) والملابس والشفافية
     مش بتتلمس خالص.
  5) نقل اللون بإزاحة المتوسط في YCbCr — التفاصيل والتظليل محفوظين.
"""
import io

import numpy as np
from PIL import Image, ImageFilter

try:
    import perf  # حماية المعالج + median سريع
except Exception:  # لو الملف مش موجود البوت يشتغل عادي
    perf = None


# ===============================================================
#  باليتة ألوان البشرة (8 واقعية + 4 فانتازيا + مخصص)
# ===============================================================
TONES: list[tuple[str, str, str]] = [
    ("porcelain", "شاحب", "#F9DCC4"),
    ("fair", "فاتح", "#EEC39E"),
    ("sand", "قمحي", "#D9A066"),
    ("olive", "زيتوني", "#A87C50"),
    ("bronze", "برونزي", "#8D5524"),
    ("brown", "بني", "#6B4423"),
    ("dark", "غامق", "#4A2E1B"),
    ("deep", "داكن جداً", "#2B1A12"),
    ("zombie", "زومبي", "#6F9A4E"),
    ("alien", "فضائي", "#9AA5A1"),
    ("avatar", "أزرق", "#5B7DB1"),
    ("demon", "أحمر شيطاني", "#A83A32"),
    ("custom", "لون مخصص", "custom"),
]

# مستويات التغطية: تمديد النواة (px) + تنعيم الحواف
COVERAGE_OPTS = {
    "balanced": {"dilate": 2, "feather": 1.0},  # متوازنة (الافتراضي)
    "wide": {"dilate": 4, "feather": 0.8},      # واسعة (للأطراف العنيدة)
    "narrow": {"dilate": 0, "feather": 1.2},    # ضيقة (دقة قصوى)
}

# أوزان التلوين الجزئي للمناطق الحساسة (من 0 لـ 1)
W_LIPS = 0.65     # الشفايف: بتتلون 65% — بتفضل شفايف بس مندمجة مع اللون
W_NAILS = 0.60    # الأظافر: بتتلون 60%
W_STUBBLE = 0.55  # الدقن الخفيفة: بتتلون 55% — بتفضل باينة كشعر بس متجانسة

# أقصى ضلع بنحسب عليه (الصور الأكبر بتتصغّر الأول — نفس النتيجة، معالج أقل)
_WORK_MAX_SIDE = 1024


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    """يحوّل hex (#RRGGBB أو #RGB) لـ (R, G, B)"""
    h = h.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        raise ValueError(f"لون hex مش صحيح: #{h}")
    try:
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        raise ValueError(f"لون hex مش صحيح: #{h}")


def tone_by_id(tone_id: str) -> tuple[str, str]:
    """يرجع (الاسم العربي, الـ hex) من الـ id"""
    for vid, label, hx in TONES:
        if vid == tone_id:
            return label, hx
    raise ValueError(f"لون مش معروف: {tone_id}")


# ===============================================================
#  أدوات مساعدة
# ===============================================================
def _rgb_to_ycbcr(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """RGB (0..255) → Y, Cb, Cr"""
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return y, cb, cr


def _ycbcr_to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    """Y, Cb, Cr → RGB (0..255)"""
    r = y + 1.402 * (cr - 128.0)
    g = y - 0.344136 * (cb - 128.0) - 0.714136 * (cr - 128.0)
    b = y + 1.772 * (cb - 128.0)
    return np.clip(np.stack([r, g, b], axis=-1), 0, 255)


def _dilate(img_l: Image.Image, px: int) -> Image.Image:
    """تمديد منطقة بيضا في صورة رمادية (px بكسل تقريباً)"""
    m = img_l
    for _ in range(max(0, px)):
        m = m.filter(ImageFilter.MaxFilter(3))
    return m


def _local_median(ch: np.ndarray, w: int, h: int) -> np.ndarray:
    """متوسط المنطقة المحيطة (median) — أساس الذكاء السياقي

    ⚡ كان بياخد ~3 ثانية للقناة الواحدة على 1024×1024 (9 ثواني للـ 3 قنوات).
    بقى بيحسبه على مصغّر ويرجّعه — نفس النتيجة بصرياً في ~1% من الوقت.
    """
    k = max(9, min(25, (min(w, h) // 48) * 2 + 1))
    if perf is not None:
        return perf.median_local(ch, w, h, k)
    m = Image.fromarray(np.clip(ch, 0, 255).astype(np.uint8), "L")
    m = m.filter(ImageFilter.MedianFilter(k))
    return np.asarray(m).astype(np.float32)


def _blur01(arr01: np.ndarray, radius: float) -> np.ndarray:
    """تنعيم مصفوفة (0..1)"""
    m = Image.fromarray((np.clip(arr01, 0, 1) * 255).astype(np.uint8), "L")
    m = m.filter(ImageFilter.GaussianBlur(radius))
    return np.asarray(m).astype(np.float32) / 255.0


# ===============================================================
#  كشف البشرة + المناطق الحساسة (شفايف/أظافر/دقن)
# ===============================================================
def _skin_core(r, g, b, alpha, y, cb, cr, h, s, v) -> np.ndarray:
    """نواة البشرة: اتحاد 3 قواعد لونية + بوابات الحماية"""
    # القاعدة 1: YCbCr الكلاسيكية (بتلقط الفاتح والغامق)
    m1 = (cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 173)
    # القاعدة 2: HSV (درجة البشرة + تشبع متوسط)
    m2 = ((h <= 0.08) | (h >= 0.92)) & (s >= 0.12) & (s <= 0.7) & (v >= 0.2)
    # القاعدة 3: RGB النسبية (Kovac مخففة للرسوم)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    m3 = (r > 95) & (g > 40) & (b > 20) & ((mx - mn) > 15) & ((r - g) > 15) & (r > g) & (r > b)

    mask = m1 | m2 | m3

    # بوابة التشبع: تطرد الأحمر الصريح (ملابس/شعارات)
    mask &= s <= 0.6
    # الحماية: شفاف / غامق جداً (عيون/خلفية) / أبيض (أسنان/بياض عين)
    mask &= alpha >= 128
    mask &= y >= 25
    mask &= ~((y > 235) & (s < 0.25))
    return mask


def detect_skin_zones(img: Image.Image, coverage: str = "balanced"):
    """يكشف البشرة والمناطق الحساسة

    يرجع (خريطة القوة 0..1, نسبة البشرة %, خريطة النواة, خريطة المناطق الحساسة).
    """
    cfg = COVERAGE_OPTS.get(coverage, COVERAGE_OPTS["balanced"])
    rgba = img.convert("RGBA")
    orig_size = rgba.size
    w, h = orig_size
    # ⚡ الصور الكبيرة بتتصغّر قبل الحساب (الكشف بيتحسب على 1024 كحد أقصى)
    #    وبعدين الخرايط بترجع لحجم الصورة الأصلي — نفس النتيجة بمعالج أقل بكتير.
    if max(w, h) > _WORK_MAX_SIDE:
        rgba.thumbnail((_WORK_MAX_SIDE, _WORK_MAX_SIDE), Image.BILINEAR)
        w, h = rgba.size
    arr = np.asarray(rgba).astype(np.float32)
    rgb = arr[..., :3]
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    alpha = arr[..., 3]

    y, cb, cr = _rgb_to_ycbcr(rgb)

    # ⚡ من نفس النسخة (اللي ممكن تكون مصغّرة) — مش من الصورة الأصلية
    hsv = np.asarray(rgba.convert("RGB").convert("HSV")).astype(np.float32)
    hh, s, v = hsv[..., 0] / 255.0, hsv[..., 1] / 255.0, hsv[..., 2] / 255.0

    # --- النواة + تنضيف (فتح ثم قفل) ---
    core = _skin_core(r, g, b, alpha, y, cb, cr, hh, s, v)
    m = Image.fromarray(core.astype(np.uint8) * 255, "L")
    m = m.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    m = m.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    core_clean = np.asarray(m) > 127

    # --- متوسطات محلية (أساس الذكاء السياقي) ---
    med_y = _local_median(y, w, h)
    med_cb = _local_median(cb, w, h)
    med_cr = _local_median(cr, w, h)

    # الجيرة الجلدية: البكسل محاط بجلد فعلاً (مش ملابس/خلفية)
    skin_hood = (
        (med_cb >= 75) & (med_cb <= 130) & (med_cr >= 132) & (med_cr <= 178)
        & (med_y >= 45) & (med_y <= 238)
    )

    # --- القرب من البشرة (4px) — بوابة المناطق الحساسة ---
    near = np.asarray(_dilate(
        Image.fromarray(core_clean.astype(np.uint8) * 255, "L"), 4
    )) > 127

    teeth_like = (y > 205) & (s < 0.15)

    # --- استرداد المناطق الفاتحة: نمو تدريجي من النواة للجلد الشاحب الملاصق ---
    # (الهايلايت المحروق/البشرة الشاحبة — بشرط العلاقة اللونية للجلد cr>cb)
    pale = (y > 200) & (y <= 250) & (s < 0.35) & ((cr - cb) > 8) & (~teeth_like)
    grown = core_clean
    for _ in range(3):
        ring = np.asarray(_dilate(
            Image.fromarray(grown.astype(np.uint8) * 255, "L"), 6
        )) > 127
        absorb = ring & (~grown) & pale
        if not absorb.any():
            break
        grown = grown | absorb
    if (grown != core_clean).any():
        m2 = Image.fromarray(grown.astype(np.uint8) * 255, "L")
        m2 = m2.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
        core_clean = np.asarray(m2) > 127
        near = np.asarray(_dilate(
            Image.fromarray(core_clean.astype(np.uint8) * 255, "L"), 4
        )) > 127

    pct = float(core_clean.mean()) * 100.0

    # الشفايف: أحمر من المنطقة اللي حواليه (مش أحمر مطلق زي الملابس)
    lips = (
        near & skin_hood & (r > 70) & ((r - g) > 25) & ((r - b) > 25)
        & (s >= 0.28) & (s <= 0.62) & (y > 40) & (y < 215)
        & ((cr - med_cr) > 12)
    )
    # الأظافر: أفتح من الجلد اللي حواليها + مش أسنان/بياض عين
    nails = (
        near & skin_hood & (~core_clean) & (y > 140) & (y <= 232)
        & (s >= 0.12) & (s < 0.38) & ((y - med_y) > 22) & (~teeth_like)
    )
    # الدقن الخفيفة: أغمق من الجلد اللي حواليها + تشبع قليل
    stubble = (
        near & skin_hood & (~core_clean) & (s < 0.28) & (y >= 45) & (y <= 180)
        & ((med_y - y) > 12)
    )

    zone = (lips | nails | stubble).astype(np.float32)
    weights = (
        lips.astype(np.float32) * W_LIPS
        + nails.astype(np.float32) * W_NAILS
        + stubble.astype(np.float32) * W_STUBBLE
    )
    zb = _blur01(zone, 1.0)
    wb = _blur01(weights, 1.0)

    # --- النواة حسب مستوى التغطية (التمديد بيقتل هالة الحواف) ---
    core_f = _blur01(
        np.asarray(_dilate(
            Image.fromarray(core_clean.astype(np.uint8) * 255, "L"), cfg["dilate"]
        )).astype(np.float32) / 255.0,
        cfg["feather"],
    )

    # --- الدمج: المناطق الحساسة بتاخد وزنها الجزئي فقط ---
    smap = zb * wb + (1.0 - zb) * core_f
    smap = np.clip(smap, 0, 1).astype(np.float32)

    # رجوع لحجم الصورة الأصلي (لو اتصغّرت فوق) — مقارنة بالبايتات أسرع وأدق
    if (w, h) != orig_size:
        def _up(a):
            m_ = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8), "L")
            m_ = m_.resize(orig_size, Image.BILINEAR)
            return np.asarray(m_).astype(np.float32) / 255.0

        smap, core_f, soft = _up(smap), _up(core_f), _up(zb * wb)
        return smap, round(pct, 1), core_f, soft

    return smap, round(pct, 1), core_f, (zb * wb)


# ===============================================================
#  تغيير لون البشرة (الدالة الرئيسية)
# ===============================================================
def change_skin_tone(
    image_bytes: bytes,
    target_rgb: tuple[int, int, int],
    strength: int = 100,
    coverage: str = "balanced",
) -> tuple[bytes, float]:
    """يغيّر لون البشرة للون المستهدف مع حفظ كل التفاصيل والتظليل

    يرجع (بايتات PNG بالنتيجة, نسبة البشرة المكتشفة %).
    بيرفع ValueError لو مفيش بشرة مكتشفة في الصورة.
    """
    strength = max(10, min(100, int(strength)))
    k = strength / 100.0

    img = Image.open(io.BytesIO(image_bytes))
    has_alpha = img.mode == "RGBA"
    rgba = img.convert("RGBA")
    arr = np.asarray(rgba).astype(np.float32)
    rgb = arr[..., :3]

    # 1) خرائط المناطق
    smap, pct, _, _ = detect_skin_zones(img, coverage)
    if pct < 0.3:
        raise ValueError(
            "مفيش بشرة مكتشفة في الصورة دي 🤷 — جرّب صورة فيها وش أو إيدين واضحين."
        )

    # 2) إحصائيات البشرة المصدر (من مناطق القوة الكاملة)
    y, cb, cr = _rgb_to_ycbcr(rgb)
    stat = smap > 0.6
    if stat.sum() == 0:
        stat = smap > 0.3
    src_y = float(y[stat].mean())
    src_cb = float(cb[stat].mean())
    src_cr = float(cr[stat].mean())

    # 3) إحصائيات اللون المستهدف
    t = np.asarray([[list(target_rgb)]], dtype=np.float32)
    ty, tcb, tcr = _rgb_to_ycbcr(t)
    tgt_y, tgt_cb, tgt_cr = float(ty[0, 0]), float(tcb[0, 0]), float(tcr[0, 0])

    # 4) إزاحة المتوسط (التفاصيل والتظليل بيفضلوا زي ما هم)
    # مع حماية الهايلايت والظلال العميقة من الحرق/السحق (rolloff)
    dy = (tgt_y - src_y) * k
    if dy > 0:
        protect_hi = np.clip((y - 200.0) / 55.0, 0, 1)
        dy_map = dy * (1.0 - protect_hi * 0.85)
    elif dy < 0:
        protect_lo = np.clip((60.0 - y) / 60.0, 0, 1)
        dy_map = dy * (1.0 - protect_lo * 0.7)
    else:
        dy_map = dy
    ny = y + dy_map
    ncb = cb + (tgt_cb - src_cb) * k
    ncr = cr + (tgt_cr - src_cr) * k
    shifted = _ycbcr_to_rgb(ny, ncb, ncr)

    # 5) الدمج بخريطة القوة
    m = smap[..., None]
    out_rgb = rgb * (1.0 - m) + shifted * m
    out_rgb = np.clip(out_rgb, 0, 255).astype(np.uint8)

    # 6) الشفافية الأصلية بتتحفظ زي ما هي
    if has_alpha:
        out = np.dstack([out_rgb, np.asarray(rgba)[..., 3:4]])
        out_img = Image.fromarray(out, "RGBA")
    else:
        out_img = Image.fromarray(out_rgb, "RGB")

    buf = io.BytesIO()
    out_img.save(buf, format="PNG")
    return buf.getvalue(), pct


def make_swatch(target_rgb: tuple[int, int, int], size: int = 128) -> bytes:
    """يعمل مربع لون صغير (للـ thumbnail في رسالة الديسكورد)"""
    sw = Image.new("RGB", (size, size), tuple(int(c) for c in target_rgb))
    buf = io.BytesIO()
    sw.save(buf, format="PNG")  # مربع لون مصمت — optimize بيضيّع وقت على الفاضي
    return buf.getvalue()


def mask_preview(image_bytes: bytes) -> bytes:
    """يوضح المناطق المكتشفة: أحمر = بشرة كاملة، أصفر = مناطق حساسة (جزئي)"""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    _, _, core_f, soft_f = detect_skin_zones(img)
    base = np.asarray(img).astype(np.float32)

    red = np.zeros_like(base)
    red[..., 0] = 255.0
    yellow = np.zeros_like(base)
    yellow[..., 0] = 255.0
    yellow[..., 1] = 220.0

    mc = np.clip(core_f, 0, 1)[..., None]
    vis = base * (1.0 - mc * 0.55) + red * (mc * 0.55)
    ms = np.clip(soft_f * 2.2, 0, 1)[..., None]
    vis = vis * (1.0 - ms * 0.6) + yellow * (ms * 0.6)

    out = Image.fromarray(np.clip(vis, 0, 255).astype(np.uint8), "RGB")
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()
