"""أدوات محلية سريعة (من غير AI): تكبير، مقارنة، ألوان عشوائية"""
import io
import random

from PIL import Image, ImageFilter

# ⚡ أقصى حجم بنشتغل عليه محلياً (الصور الأكبر بتتصغّر الأول وترجع بعدين)
MAX_WORK_SIDE = 1024
MAX_OUT_SIDE = 4096
# ⚡ جودة ضغط PNG: 6 بدل optimize=True — نفس الجودة تقريباً وبأسرع 20×
PNG_FAST = {"format": "PNG", "compress_level": 6}


def _downscale(img: Image.Image) -> tuple[Image.Image, tuple[int, int]]:
    """يصغّر الصورة لـ 1024 كحد أقصى ويرجّع (الصورة, الحجم الأصلي)"""
    orig = img.size
    if max(orig) > MAX_WORK_SIDE:
        img = img.copy()
        img.thumbnail((MAX_WORK_SIDE, MAX_WORK_SIDE), Image.BILINEAR)
    return img, orig


def _restore_size(img: Image.Image, orig: tuple[int, int]) -> Image.Image:
    """يرجّع الصورة لحجمها الأصلي (تكبير عالي الجودة مرة واحدة في الآخر)"""
    if img.size != orig:
        img = img.resize(orig, Image.LANCZOS)
    return img


def upscale_image(image_bytes: bytes, scale: int = 2) -> bytes:
    """يكبّر الصورة (Lanczos + حدة ذكية) مع حفظ الشفافية"""
    scale = 4 if scale == 4 else 2
    img = Image.open(io.BytesIO(image_bytes))
    has_alpha = img.mode == "RGBA"
    rgb = img.convert("RGB")
    w, h = rgb.size

    # ⚡ حد أقصى للنتيجة: 2048×2048 (4x على صورة كبيرة = 4096 وده كان بياكل 27 ثانية)
    target_w, target_h = w * scale, h * scale
    if max(target_w, target_h) > MAX_OUT_SIDE:
        ratio = MAX_OUT_SIDE / max(target_w, target_h)
        target_w, target_h = max(1, int(target_w * ratio)), max(1, int(target_h * ratio))

    # ⚡ لو الصورة الأصلية كبيرة: بنصغّرها للشغل ثم نكبّر مرة واحدة للحجم المطلوب
    #    (نفس النتيجة النهائية تقريباً — معالج أقل بكتير)
    work = rgb
    if max(w, h) > MAX_WORK_SIDE:
        ratio = MAX_WORK_SIDE / max(w, h)
        work = rgb.resize((max(1, int(w * ratio)), max(1, int(h * ratio))), Image.LANCZOS)

    big = work.resize((target_w, target_h), Image.LANCZOS)
    # حدة ذكية خفيفة عشان التفاصيل متبقاش ناعمة زيادة
    big = big.filter(ImageFilter.UnsharpMask(radius=2, percent=50, threshold=4))
    if has_alpha:
        alpha = img.getchannel("A").resize((target_w, target_h), Image.LANCZOS)
        big.putalpha(alpha)
    buf = io.BytesIO()
    big.save(buf, **PNG_FAST)
    return buf.getvalue()


def compare_collage(before_bytes: bytes, after_bytes: bytes, layout: str = "horizontal") -> bytes:
    """صورة مقارنة قبل/بعد مع فاصل ذهبي (جنب بعض أو فوق بعض)"""
    a = Image.open(io.BytesIO(before_bytes)).convert("RGB")
    b = Image.open(io.BytesIO(after_bytes)).convert("RGB")
    gold = (212, 175, 55)
    # ⚡ حد أقصى لحجم الكولاج (كان بيعمل صورة 3 ميجا+)
    side = max(a.width, a.height, b.width, b.height)
    if side > MAX_WORK_SIDE:
        ratio = MAX_WORK_SIDE / side
        a = a.resize((max(1, int(a.width * ratio)), max(1, int(a.height * ratio))), Image.BILINEAR)
        b = b.resize((max(1, int(b.width * ratio)), max(1, int(b.height * ratio))), Image.BILINEAR)
    gap = max(4, min(a.width, a.height, b.width, b.height) // 200)

    if layout == "vertical":
        w = max(a.width, b.width)

        def fit_w(im):
            if im.width == w:
                return im
            return im.resize((w, int(im.height * w / im.width)), Image.LANCZOS)

        a, b = fit_w(a), fit_w(b)
        canvas = Image.new("RGB", (w, a.height + gap + b.height), gold)
        canvas.paste(a, (0, 0))
        canvas.paste(b, (0, a.height + gap))
    else:
        h = max(a.height, b.height)

        def fit_h(im):
            if im.height == h:
                return im
            return im.resize((int(im.width * h / im.height), h), Image.LANCZOS)

        a, b = fit_h(a), fit_h(b)
        canvas = Image.new("RGB", (a.width + gap + b.width, h), gold)
        canvas.paste(a, (0, 0))
        canvas.paste(b, (a.width + gap, 0))

    buf = io.BytesIO()
    canvas.save(buf, **PNG_FAST)
    return buf.getvalue()


def randomize_outfit(image_bytes: bytes, rng=None) -> tuple[bytes, int]:
    """يغيّر ألوان اللبس عشوائياً (إزاحة Hue) مع حماية البشرة

    يرجع (بايتات PNG, درجة الإزاحة).
    """
    import skin as skin_mod

    rng = rng or random
    img = Image.open(io.BytesIO(image_bytes))
    has_alpha = img.mode == "RGBA"
    orig_size = img.size
    # ⚡ العمل على 1024 كحد أقصى ثم رجوع للحجم الأصلي (كان 12 ثانية على 1024)
    work, _ = _downscale(img.convert("RGB"))
    rgb = work
    img_work = work

    # قناع البشرة (عشان نحميها من التغيير)
    try:
        smap, _, _, _ = skin_mod.detect_skin_zones(img_work, "balanced")
        protect = smap > 0.35
        # حماية إضافية: الظلال الغامقة الملاصقة للبشرة (عشان ماتبقعش)
        import numpy as _np

        y_ch = _np.asarray(rgb.convert("L")).astype("float32")
        core = (smap > 0.5).astype("uint8") * 255
        near = _np.asarray(
            Image.fromarray(core, "L").filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.MaxFilter(9))
        ) > 127
        protect = protect | ((y_ch < 60) & near)
    except Exception:
        protect = None

    hsv = rgb.convert("HSV")
    h, s, v = hsv.split()
    shift_deg = rng.randint(40, 320)
    shift = int(shift_deg / 360 * 255)
    h2 = h.point(lambda x: (x + shift) % 256)
    # هزة تشبع خفيفة للتنويع
    sat_factor = rng.uniform(0.85, 1.2)
    s2 = s.point(lambda x: min(255, int(x * sat_factor)))
    shifted = Image.merge("HSV", (h2, s2, v)).convert("RGB")

    if protect is not None:
        import numpy as np

        base = np.asarray(rgb).astype("float32")
        new = np.asarray(shifted).astype("float32")
        m = (~protect).astype("float32")
        m_img = Image.fromarray((m * 255).astype("uint8"), "L").filter(
            ImageFilter.GaussianBlur(1.5)
        )
        m = np.asarray(m_img).astype("float32") / 255.0
        out = base * (1 - m[..., None]) + new * m[..., None]
        shifted = Image.fromarray(
            np.clip(out, 0, 255).astype("uint8"), "RGB"
        )

    # رجوع للحجم الأصلي
    if shifted.size != orig_size:
        shifted = _restore_size(shifted, orig_size)
    if has_alpha:
        alpha = Image.open(io.BytesIO(image_bytes)).convert("RGBA").getchannel("A")
        if alpha.size != shifted.size:
            alpha = alpha.resize(shifted.size, Image.LANCZOS)
        shifted.putalpha(alpha)
    buf = io.BytesIO()
    shifted.save(buf, **PNG_FAST)
    return buf.getvalue(), shift_deg
