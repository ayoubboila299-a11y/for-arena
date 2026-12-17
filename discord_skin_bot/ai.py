"""وحدة التصميم بالذكاء الاصطناعي — بوت "المصمم"

سلسلة مزوّدات بتتعوّض عن بعض تلقائياً (Fallback Chain):
  1) Pollinations MAI Image 2.5  (جودة ممتازة — محتاج pollen)
  2) Hugging Face Spaces (Flux حقيقي — عبر gradio_client، مجاني بس مش مستقر)
  3) Cloudflare FLUX.2 klein    (مجاني — تعديل بصري)

مميزات:
  - أي صورة بتتسوى مربعة وبتتصعّد/تتصغّر لـ 1024×1024 قبل ما تتبعت للـ AI،
    وبعدها بنرجعها لأبعادها الأصلية (عشان الموديلات ما تمددش أو تعمل كادر أسود).
  - `/edit` بيولّد من كل الموديلات ويرجع كل النتائج الناجحة (من غير أسماء).
"""
import io
import base64
import time
from concurrent.futures import ThreadPoolExecutor, wait as _fwait

from PIL import Image

import config

try:
    import perf  # حماية المعالج (سقف الاستهلاك + تسلسل العمليات التقيلة)
except Exception:  # لو الملف مش موجود البوت يشتغل عادي
    perf = None


# الموديلات
EDIT_MODEL = config.EDIT_MODEL  # Pollinations MAI
POLLINATIONS_EDIT_URL = "https://gen.pollinations.ai/v1/images/edits"
CLOUDFLARE_EDIT_MODEL = config.CLOUDFLARE_EDIT_MODEL  # flux-2-klein-4b
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

# كل الصور بتتسوى مربعة على الحجم ده قبل الإرسال (upscale لو أصغر، downscale لو أكبر)
MAX_AI_SIDE = 1024


# ===============================================================
#  بروتوكول تحرير الـ UV — نسخة قصيرة مركّزة
#  (الترتيب المهم: UV ثابت → الوجه ثابت → التصميم يتطبق → نفس الدقة)
# ===============================================================
UV_EDIT_RULES = (
    "Edit the first image: it is a GTA San Andreas character UV texture atlas. "
    "Return a single flat texture, never a character render, collage or diagram. "
    "Keep the canvas and every UV island in its exact original location, shape, "
    "orientation and scale. Preserve unrequested features and all seams. "
    "Only modify areas requested by the user. Follow explicit requests to change "
    "the face, skin, hair, tattoos or clothing; otherwise preserve them. "
    "Respect exclusions (for example, no logo or belt) exactly. "
    "If a reference is available, use it for visual appearance, not UV layout. "
    "Do not add text, backgrounds, extra islands, or rearrange anatomy."
)



def _enhance_spec(user_prompt: str, ref_bytes: bytes | None = None) -> tuple[str, bool, str]:
    """يستخدم Gemini لتحسين الوصف: يحوّله لإنجليزي احترافي + يوصف الصورة المرجعية

    يرجع (الوصف المحسّن, هل نجح التحسين, سبب الخطأ أو ""). لو فشل بيرجع الوصف الأصلي.
    """
    import requests

    if not config.GEMINI_API_KEY:
        return user_prompt, False, "GEMINI_API_KEY مش موجودة في الـ env"

    system_instruction = (
        "You are an expert texture editor for GTA San Andreas character skins. "
        "Rewrite the user's editing request into a clear, detailed ENGLISH instruction "
        "for an AI image-to-image editor. Focus ONLY on clothing, colors, materials, "
        "fabric, patterns, logos, accessories, face, eyes, skin tone, hair and tattoos. "
        "Rules: (1) This is a SAFE-FOR-WORK game texture. Never describe nudity, "
        "exposed skin, underwear, or anything that could trip a content-moderation "
        "filter; describe skin changes only as a neutral 'skin tone' with no anatomical "
        "detail. (2) Keep the result under 250 words. (3) If a reference image is "
        "provided, describe the outfit in it precisely (garment type, color, material, "
        "logos, patterns) and turn it into an editing instruction. (4) Output ONLY the "
        "final instruction text, no preamble, no quotes."
    )

    parts = [{"text": system_instruction + "\n\nUser request: " + user_prompt}]
    if ref_bytes is not None:
        parts.append({
            "inline_data": {
                "mime_type": "image/png",
                "data": base64.b64encode(ref_bytes).decode(),
            }
        })

    body = {
        "contents": [{"parts": parts}],
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 700},
    }

    # نجرب كل الموديلات بالترتيب لحد ما واحد يشتغل (موديلات 2.5 اتقفلت للجدد)
    errors = []
    for model in config.get_gemini_models():
        url = GEMINI_URL.format(model=model) + f"?key={config.GEMINI_API_KEY}"
        try:
            r = requests.post(url, json=body, timeout=60)
            if r.status_code != 200:
                errors.append(f"{model}: كود {r.status_code} ({r.text[:100]})")
                continue
            data = r.json()
            candidates = data.get("candidates") or []
            if not candidates:
                errors.append(f"{model}: مفيش candidates")
                continue
            text = (
                candidates[0].get("content", {}).get("parts", [{}])[0].get("text", "")
                or ""
            ).strip()
            if text:
                return text, True, ""
            errors.append(f"{model}: رد فاضي")
        except Exception as e:
            errors.append(f"{model}: تعذر الاتصال ({type(e).__name__})")

    return user_prompt, False, ("؛ ".join(errors) if errors else "كل الموديلات فشلت")


def _build_prompt(user_prompt: str, ref_bytes: bytes | None = None) -> tuple[str, bool, str]:
    """يجمع البروتوكول + مواصفات التصميم (المحسّنة عبر Gemini لو متاحة)

    يرجع (البرومبت الكامل, هل اتحسّن الوصف, سبب خطأ التحسين أو "").
    """
    spec, enhanced, gemini_err = _enhance_spec(user_prompt, ref_bytes)
    return (
        UV_EDIT_RULES
        + "\n\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        + "ORIGINAL USER REQUEST (authoritative; retain all exclusions):\n"
        + user_prompt
        + "\n\nADDITIONAL DESIGN SPECIFICATION:\n"
        + spec
        + "\n\nEND OF INSTRUCTIONS."
    ), enhanced, gemini_err


# ===============================================================
#  تسوية الصورة (مربع + تصعيد/تصغير لـ 1024) — دائماً مربعة
# ===============================================================
def _edge_color(img: Image.Image) -> tuple[int, int, int]:
    """يحسب لون متوسط لحواف الصورة (عشان نستخدمه في الـ padding)"""
    w, h = img.size
    px = img.load()
    samples = []
    for x in range(0, w, max(1, w // 20)):
        samples.append(px[x, 0])
        samples.append(px[x, h - 1])
    for y in range(0, h, max(1, h // 20)):
        samples.append(px[0, y])
        samples.append(px[w - 1, y])
    n = len(samples) or 1
    r = sum(s[0] for s in samples) // n
    g = sum(s[1] for s in samples) // n
    b = sum(s[2] for s in samples) // n
    return (r, g, b)


MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_777_216


def _open_image(data: bytes) -> Image.Image:
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise ValueError("الصورة فارغة أو أكبر من 12MB")
    try:
        im = Image.open(io.BytesIO(data))
        if im.width < 1 or im.height < 1 or im.width * im.height > MAX_IMAGE_PIXELS:
            raise ValueError("أبعاد الصورة أكبر من الحد المسموح")
        if getattr(im, "n_frames", 1) != 1:
            raise ValueError("الصور المتحركة غير مدعومة")
        im.load()
        return im
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("ملف الصورة غير صالح") from exc


def _finish_image(result: bytes, original: bytes, orig_size: tuple[int, int],
                  mask_bytes: bytes | None = None) -> bytes:
    """Restore exact canvas, original alpha and optionally composite editable pixels.

    Mask is white=edit, black=keep; intermediate gray is blended. It must have
    the exact original dimensions, so accidental masks are never silently stretched.
    """
    out = _open_image(_restore(result, orig_size)).convert("RGB")
    source = _open_image(original).convert("RGBA")
    if mask_bytes is not None:
        mask = _open_image(mask_bytes)
        if mask.size != orig_size:
            raise ValueError("أبعاد الماسك لازم تطابق أبعاد السكن")
        mask = mask.convert("L")
        if mask.getextrema() == (0, 0):
            raise ValueError("الماسك أسود بالكامل: لا توجد منطقة تعديل")
        out = Image.composite(out, source.convert("RGB"), mask)
    out = out.convert("RGBA")
    out.putalpha(source.getchannel("A"))
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()


def _prepare(image_bytes: bytes) -> tuple[bytes, tuple[int, int]]:
    """يسوّي الصورة مربعة ويصعّدها/يقلّصها لـ 1024×1024 (upscale لو أصغر)

    يرجع (بايتات جاهزة للإرسال, الأبعاد الأصلية للرجوع لها).
    """
    img = _open_image(image_bytes).convert("RGB")
    w, h = img.size
    orig_size = (w, h)

    # مربعة دايماً (padding بلون الحواف من غير تمديد)
    if w != h:
        side = max(w, h)
        bg = _edge_color(img)
        canvas = Image.new("RGB", (side, side), bg)
        canvas.paste(img, ((side - w) // 2, (side - h) // 2))
        img = canvas

    # تصعيد لو أصغر من 1024، تصغير لو أكبر — دايماً 1024×1024
    if img.size != (MAX_AI_SIDE, MAX_AI_SIDE):
        img = img.resize((MAX_AI_SIDE, MAX_AI_SIDE), Image.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), orig_size


def _fit_ref(image_bytes: bytes) -> bytes:
    """يصغّر الصورة المرجعية لأقصى ضلع 1024 (من غير تمديد)"""
    img = _open_image(image_bytes).convert("RGB")
    if img.width > MAX_AI_SIDE or img.height > MAX_AI_SIDE:
        img.thumbnail((MAX_AI_SIDE, MAX_AI_SIDE), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _restore(result_bytes: bytes, orig_size: tuple[int, int]) -> bytes:
    """يرجّع النتيجة لأبعادها الأصلية (تكبير/تصغير + قص من المنتصف)"""
    w, h = orig_size
    orig_side = max(w, h)

    img = _open_image(result_bytes).convert("RGB")
    if (img.width, img.height) != (orig_side, orig_side):
        img = img.resize((orig_side, orig_side), Image.LANCZOS)

    if (w, h) != (orig_side, orig_side):
        left = (orig_side - w) // 2
        top = (orig_side - h) // 2
        img = img.crop((left, top, left + w, top + h))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ===============================================================
# ===============================================================
#  حارس التشابه (ضد الـ Redraw)
#  لو الموديل تجاهل الصورة ورسم واحدة جديدة من الصفر، النتيجة
#  بتترفض تلقائياً والسلسلة بتكمل على المزوّد اللي بعده.
#  (معايرة حقيقية: redraw حقيقي = 0.00 / تعديل حقيقي = 0.99)
# ===============================================================
REDRAW_THRESHOLD = 0.45

def similarity_score(a_bytes: bytes, b_bytes: bytes) -> float:
    # معامل ارتباط بيرسون على نسخة 32×32 رمادية: 1.0 متطابقتان، ~0.0 لا علاقة
    try:
        from PIL import Image as _I
        import io as _io
        import math
        va = list(_I.open(_io.BytesIO(a_bytes)).convert("L").resize((32, 32), _I.BILINEAR).tobytes())
        vb = list(_I.open(_io.BytesIO(b_bytes)).convert("L").resize((32, 32), _I.BILINEAR).tobytes())
        n = len(va) or 1
        ma = sum(va) / n
        mb = sum(vb) / n
        cov = sum((x - ma) * (y - mb) for x, y in zip(va, vb))
        sa = math.sqrt(sum((x - ma) ** 2 for x in va))
        sb = math.sqrt(sum((y - mb) ** 2 for y in vb))
        if sa == 0 or sb == 0:
            return 1.0 if va == vb else 0.0
        return max(0.0, min(1.0, cov / (sa * sb)))
    except Exception:
        return 0.0  # Fail closed on invalid images.


def _reject_redraw(data: bytes, prepared: bytes) -> float:
    # This is a rough sanity check, NOT a guarantee of UV correctness.
    candidate = _open_image(data)
    if candidate.width != candidate.height:
        raise ValueError("المزوّد رجّع صورة غير مربعة؛ لا يمكن استعادة UV بأمان")
    score = similarity_score(prepared, data)
    if score < REDRAW_THRESHOLD:
        raise RuntimeError(f"رسم صورة جديدة بدل التعديل (تشابه {score:.2f}) — اترفضت تلقائياً")
    return score


#  الدالة الرئيسية: سلسلة المزوّدات (ترجع أول نتيجة ناجحة)
# ===============================================================
def generate_edit(
    prompt: str,
    image_bytes: bytes,
    ref_image_bytes: bytes | None = None,
    seed: int | None = None,
    mask_bytes: bytes | None = None,
) -> tuple[bytes, str, list[str]]:
    """يحاول التوليد عبر المزوّدات بالترتيب (فالورث تلقائي)

    يرجع (بايتات الصورة, اسم المزوّد الناجح, سجل المحاولات للـ log).
    """
    import random

    if seed is None:
        seed = random.randint(0, 2**31 - 1)

    prepared, orig_size = _prepare(image_bytes)
    ref_prepared = _fit_ref(ref_image_bytes) if ref_image_bytes is not None else None
    if mask_bytes is not None:
        mask = _open_image(mask_bytes)
        if mask.size != orig_size or mask.convert("L").getextrema() == (0, 0):
            raise ValueError("الماسك لازم يطابق أبعاد السكن ويحتوي منطقة بيضاء")
    full_prompt, enhanced, gemini_err = _build_prompt(prompt, ref_prepared)
    log_lines = []
    if enhanced:
        log_lines.append("Gemini ✓ حوّل الوصف لصياغة محسّنة")
    elif gemini_err:
        log_lines.append(f"Gemini (تحسين) ✗: {gemini_err}")

    # 1) Pollinations MAI
    if config.get_pollinations_keys():
        try:
            data, used_key = _generate_pollinations(full_prompt, prepared, ref_prepared, seed)
            _sim = _reject_redraw(data, prepared)
            log_lines.append(f"Pollinations(MAI) ✓ (مفتاح ...{used_key[-4:]}، تشابه {_sim:.2f})")
            return _finish_image(data, image_bytes, orig_size, mask_bytes), "MAI Image", log_lines
        except Exception as e:
            log_lines.append(f"Pollinations ✗: {str(e)[:150]}")

    # 2) Cloudflare flux-2-dev (مجاني متجدد — تعديل حقيقي مجرب)
    if config.CLOUDFLARE_API_TOKEN and config.CLOUDFLARE_ACCOUNT_ID:
        try:
            data = _generate_cloudflare(full_prompt, prepared, ref_prepared, seed)
            _sim = _reject_redraw(data, prepared)
            log_lines.append(f"Cloudflare(dev) ✓ (تشابه {_sim:.2f})")
            return _finish_image(data, image_bytes, orig_size, mask_bytes), "FLUX.2 dev", log_lines
        except Exception as e:
            log_lines.append(f"Cloudflare(dev) ✗: {str(e)[:150]}")

    # 3) Hugging Face Spaces (Flux حقيقي مجاني)
    if config.get_hf_spaces() and (ref_prepared is None or enhanced):
        try:
            data = _generate_hf(full_prompt, prepared, seed)
            _sim = _reject_redraw(data, prepared)
            log_lines.append(f"HuggingFace(Flux) ✓ (تشابه {_sim:.2f})")
            return _finish_image(data, image_bytes, orig_size, mask_bytes), "HF Flux", log_lines
        except Exception as e:
            log_lines.append(f"HuggingFace ✗: {str(e)[:150]}")

    # 4) Leonardo (هدية $5 — img2img)
    if config.LEONARDO_API_KEY and (ref_prepared is None or enhanced):
        try:
            data = _generate_leonardo(full_prompt, prepared, seed)
            _sim = _reject_redraw(data, prepared)
            log_lines.append(f"Leonardo ✓ (تشابه {_sim:.2f})")
            return _finish_image(data, image_bytes, orig_size, mask_bytes), "Leonardo", log_lines
        except Exception as e:
            log_lines.append(f"Leonardo ✗: {str(e)[:150]}")

    # 5) Together Kontext Pro (هدية — ملك التعديل)
    if config.TOGETHER_API_KEY and (ref_prepared is None or enhanced):
        try:
            data = _generate_together(full_prompt, prepared, seed)
            _sim = _reject_redraw(data, prepared)
            log_lines.append(f"Together(Kontext) ✓ (تشابه {_sim:.2f})")
            return _finish_image(data, image_bytes, orig_size, mask_bytes), "Kontext Pro", log_lines
        except Exception as e:
            log_lines.append(f"Together ✗: {str(e)[:150]}")

    # 6) WaveSpeed Seedream (هدية $1 — أقوى تعديل)
    if config.WAVESPEED_API_KEY and (ref_prepared is None or enhanced):
        try:
            data = _generate_wavespeed(full_prompt, prepared, seed)
            _sim = _reject_redraw(data, prepared)
            log_lines.append(f"WaveSpeed(Seedream) ✓ (تشابه {_sim:.2f})")
            return _finish_image(data, image_bytes, orig_size, mask_bytes), "Seedream", log_lines
        except Exception as e:
            log_lines.append(f"WaveSpeed ✗: {str(e)[:150]}")

    # 7) Cloudflare klein (آخر حاجة — بي redraw أحياناً والحارس بيحمي)
    if config.CLOUDFLARE_API_TOKEN and config.CLOUDFLARE_ACCOUNT_ID:
        try:
            data = _generate_cloudflare(full_prompt, prepared, ref_prepared, seed, model=CLOUDFLARE_KLEIN_MODEL)
            _sim = _reject_redraw(data, prepared)
            log_lines.append(f"Cloudflare(klein) ✓ (تشابه {_sim:.2f})")
            return _finish_image(data, image_bytes, orig_size, mask_bytes), "FLUX.2 klein", log_lines
        except Exception as e:
            log_lines.append(f"Cloudflare(klein) ✗: {str(e)[:150]}")

    raise RuntimeError("كل المزوّدات فشلت:\n" + "\n".join(log_lines))


# ===============================================================
#  توليد من كل الموديلات (للـ /edit — كل النتائج الناجحة)
# ===============================================================
def generate_all_models(
    prompt: str,
    image_bytes: bytes,
    ref_image_bytes: bytes | None = None,
    seed: int | None = None,
    mask_bytes: bytes | None = None,
) -> tuple[list[tuple[str, bytes | None, str]], bool, str]:
    """يولّد من كل الموديلات المتاحة

    يرجع (لستة من (اسم الموديل, بايتات الصورة أو None, خطأ أو ""), هل اتحسّن الوصف, سبب خطأ التحسين).
    """
    import random

    if seed is None:
        seed = random.randint(0, 2**31 - 1)

    prepared, orig_size = _prepare(image_bytes)
    ref_prepared = _fit_ref(ref_image_bytes) if ref_image_bytes is not None else None
    if mask_bytes is not None:
        mask = _open_image(mask_bytes)
        if mask.size != orig_size or mask.convert("L").getextrema() == (0, 0):
            raise ValueError("الماسك لازم يطابق أبعاد السكن ويحتوي منطقة بيضاء")
    full_prompt, enhanced, gemini_err = _build_prompt(prompt, ref_prepared)
    results = []
    skipped = []
    if ref_prepared is not None and not enhanced:
        skipped.append(("مزوّدات الصورة الواحدة", None, "تم تخطيها: لا تستقبل المرجع، وتعذر وصفه تلقائياً"))

    # (الاسم, دالة التوليد) — بالترتيب. المزوّد اللي مفتاحه فاضي بيتخطى تلقائياً.
    slots = []
    if config.get_pollinations_keys():
        slots.append(("MAI Image", lambda: _generate_pollinations(full_prompt, prepared, ref_prepared, seed)))
    if config.CLOUDFLARE_API_TOKEN and config.CLOUDFLARE_ACCOUNT_ID:
        slots.append(("FLUX.2 dev", lambda: _generate_cloudflare(full_prompt, prepared, ref_prepared, seed)))
    if config.get_hf_spaces() and (ref_prepared is None or enhanced):
        slots.append(("HF Flux", lambda: _generate_hf(full_prompt, prepared, seed)))
    if config.LEONARDO_API_KEY and (ref_prepared is None or enhanced):
        slots.append(("Leonardo", lambda: _generate_leonardo(full_prompt, prepared, seed)))
    if config.TOGETHER_API_KEY and (ref_prepared is None or enhanced):
        slots.append(("Kontext Pro", lambda: _generate_together(full_prompt, prepared, seed)))
    if config.WAVESPEED_API_KEY and (ref_prepared is None or enhanced):
        slots.append(("Seedream", lambda: _generate_wavespeed(full_prompt, prepared, seed)))
    if config.CLOUDFLARE_API_TOKEN and config.CLOUDFLARE_ACCOUNT_ID:
        slots.append(("FLUX.2 klein", lambda: _generate_cloudflare(full_prompt, prepared, ref_prepared, seed, model=CLOUDFLARE_KLEIN_MODEL)))

    def _run(slot):
        name, call = slot
        # Pollinations بيرجع (بايتات, مفتاح) والباقي بيرجع بايتات بس
        try:
            out = call()
            data = out[0] if isinstance(out, tuple) else out
            _reject_redraw(data, prepared)
            return (name, _finish_image(data, image_bytes, orig_size, mask_bytes), "")
        except Exception as e:
            return (name, None, str(e)[:200])

    # ⚡ كان: 7 مزوّدين في نفس اللحظة = انفجار معالج (7 توليد صور متزامن على استضافة
    #    مجانية → البوت بيتقفل). بقى: AI_PARALLEL_WORKERS (2) بالتوازي كحد أقصى،
    #    وميزانية وقت، والمزوّدين اللي لسه ماخلصوش بيتسابوا — النتائج الجاهزة بتوصل.
    results: list[tuple[str, bytes | None, str]] = []
    if slots:
        workers = 2
        budget = 210.0
        if perf is not None:
            workers = min(perf.AI_PARALLEL_WORKERS, len(slots))
            budget = perf.AI_TIME_BUDGET
        pool = ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="ai")
        futures = {pool.submit(_run, slot): slot[0] for slot in slots}
        done, pending = _fwait(futures.keys(), timeout=budget)
        for f in done:
            try:
                results.append(f.result())
            except Exception as e:  # احتياطي — _run بتمسك الأخطاء أصلاً
                results.append((futures[f], None, str(e)[:200]))
        for f in pending:
            f.cancel()
            results.append((futures[f], None, "اتخطّى: الوقت خلص (حماية المعالج)"))
        pool.shutdown(wait=False, cancel_futures=True)
        # نرجّع الترتيب الأصلي (الأفضلية زي ما هي)
        order = {slot[0]: i for i, slot in enumerate(slots)}
        results.sort(key=lambda r: order.get(r[0], 99))

    return results + skipped, enhanced, gemini_err


# ===============================================================
#  مزوّد 1: Pollinations MAI
# ===============================================================
def _generate_pollinations(prompt: str, image_bytes: bytes, ref_bytes: bytes | None, seed: int) -> tuple[bytes, str]:
    import requests

    keys = config.get_pollinations_keys()
    if not keys:
        raise RuntimeError("مفيش مفاتيح Pollinations")

    errors = []
    for key in keys:
        headers = {"Authorization": f"Bearer {key}"}
        try:
            # نعمل BytesIO جديد لكل محاولة (مش مرة واحدة برة الحلقة)
            files = {"image": ("texture.png", io.BytesIO(image_bytes), "image/png")}
            if ref_bytes is not None:
                files["reference"] = ("reference.png", io.BytesIO(ref_bytes), "image/png")

            data = {"prompt": prompt, "model": config.EDIT_MODEL, "seed": seed}

            r = requests.post(
                POLLINATIONS_EDIT_URL, headers=headers, files=files, data=data, timeout=180
            )
            if r.status_code == 200:
                resp = r.json()
                items = resp.get("data") or []
                if not items:
                    raise RuntimeError("مفيش صورة")
                item = items[0]
                if item.get("b64_json"):
                    return base64.b64decode(item["b64_json"]), key
                if item.get("url"):
                    import urllib.request
                    with urllib.request.urlopen(item["url"], timeout=60) as u:
                        return u.read(), key
                raise RuntimeError("صيغة رد مش مفهومة")
            else:
                if r.status_code == 402:
                    reason = "رصيد خلصان (402)"
                elif r.status_code == 429:
                    reason = "زحمة (429)"
                elif r.status_code in (401, 403):
                    reason = "مفتاح مرفوض"
                else:
                    reason = f"كود {r.status_code} ({r.text[:60]})"
                errors.append(f"مفتاح ...{key[-4:]}: {reason}")
        except Exception as e:
            errors.append(f"مفتاح ...{key[-4:]}: {str(e)[:80]}")

    # بنعرض كل أخطاء المفاتيح عشان نعرف لو كلهم فاضيين ولا مفتاح واحد
    raise RuntimeError("\n".join(errors) or "كل مفاتيح Pollinations فشلت")


# ===============================================================
#  مزوّد 2: Hugging Face Spaces (عبر gradio_client)
# ===============================================================
def _make_hf_client(space: str, token: str | None):
    """ينشئ Client بطريقة شغالة على كل إصدارات gradio_client (قديم وجديد)

    الإصدارات الجديدة (1.x/2.x) بتستخدم token= والقديمة (0.x) بتستخدم hf_token=
    """
    from gradio_client import Client

    if not token:
        return Client(space)

    # الإصدارات الجديدة (1.x/2.x)
    try:
        return Client(space, token=token)
    except TypeError:
        pass
    # الإصدارات القديمة (0.x)
    try:
        return Client(space, hf_token=token)
    except TypeError:
        pass
    # آخر حل: نحقن التوكن في الهيدرز يدوياً
    client = Client(space)
    try:
        client.headers["x-hf-authorization"] = f"Bearer {token}"
        client.headers["authorization"] = f"Bearer {token}"
    except Exception:
        pass
    return client


def _generate_hf(prompt: str, image_bytes: bytes, seed: int = 0) -> bytes:
    """يولّد عبر Space مجاني على Hugging Face (Flux img2img حقيقي)

    المساحة الافتراضية مجرّبة والتوقيع الصح ليها:
      predict(image, prompt, strength, seed, inference_step) -> مسار ملف
      api_name = "/process_images"
    بنكتشف اسم الدالة تلقائياً وبنعرض الخطأ الحقيقي لو فشل.
    """
    from gradio_client import handle_file
    import tempfile
    import os

    spaces = config.get_hf_spaces()
    errors = []

    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    tmp.write(image_bytes)
    tmp.close()

    # ترتيب أسماء الباراميترات اللي بنفضّلها — من الأدق للأقل
    _PREFERRED = (
        "process_images", "infer", "process", "generate", "predict",
        "edit", "run", "generate_image", "image_edit",
    )

    def _pick_endpoint(eps):
        """يختار الـ endpoint الصح من بين كل الـ endpoints اللي الـ Space بيقدمها

        ⚡ كان بياخد **أول** endpoint (اللي غالباً /on_lora_change أو /lambda بلا
        باراميترات) فيفشل. دلوقتي بيدوّر على اللي بياخد صورة + وصف.
        """
        scored = []
        for name, ep in eps.items():
            params = [p.get("parameter_name") or p.get("label") for p in ep.get("parameters", [])]
            params = [str(x) for x in params if x]
            if not params:
                continue
            low = [x.lower() for x in params]
            has_img = any(("image" in x) or x in ("source", "hint") for x in low)
            has_prompt = any("prompt" in x for x in low)
            if not has_prompt:
                continue
            score = 0
            if has_img:
                score += 10
            for i, pref in enumerate(_PREFERRED):
                if pref in name.lower():
                    score += (len(_PREFERRED) - i) * 2
                    break
            # باراميترات زيادة (خطوات/seed/أبعاد) = محرك تعديل حقيقي
            extras = sum(1 for x in low if any(k in x for k in ("seed", "step", "height", "width", "guidance")))
            score += min(extras, 6)
            scored.append((score, name, params))
        if not scored:
            return None
        scored.sort(key=lambda t: t[0], reverse=True)
        _, name, params = scored[0]
        return name, params

    def _endpoint_shape(client):
        """يكتشف (api_name, [أسماء الباراميترات]) — شغال على كل إصدارات gradio_client"""
        import contextlib
        import io as _io
        import re
        try:
            buf = _io.StringIO()
            with contextlib.redirect_stdout(buf):
                ret = client.view_api()
            out = buf.getvalue()
        except Exception:
            return None
        # gradio_client القديم (0.x): بيرجع object فيه كل الـ endpoints
        try:
            eps = getattr(ret, "named_endpoints", None) or {}
            picked = _pick_endpoint(eps) if eps else None
            if picked:
                return picked
        except Exception:
            pass
        # gradio_client الجديد (1.x/2.x): بيطبع الـ usage — نجمع كل الـ endpoints
        found = {}
        for m in re.finditer(r"predict\((.*?)\)\s*->", out, flags=re.S):
            inside = m.group(1)
            am = re.search(r'api_name\s*=\s*"([^"]+)"', inside)
            name = am.group(1) if am else "predict"
            params = []
            for part in inside.split(","):
                part = part.strip()
                if not part or part.startswith("api_name"):
                    continue
                pname = re.split(r"[:=]", part)[0].strip()
                if pname:
                    params.append(pname)
            if params:
                found[name] = {"parameters": [{"parameter_name": p} for p in params]}
        return _pick_endpoint(found) if found else None

    def _attempt(space: str, token: str | None) -> bytes:
        client = _make_hf_client(space, token)

        # نكتشف شكل الـ API (كل Space ليه توقيع مختلف: Qwen/Kontext/schnell)
        parsed = _endpoint_shape(client)
        if parsed:
            api_name, params = parsed
        else:
            api_name, params = "/process_images", ["image", "prompt", "strength", "seed", "inference_step"]

        # نبني الأرجومنت حسب أسماء الباراميترات
        v_seed = int(seed % 2**20)
        values = {
            "image": handle_file(tmp.name),
            "input_image": handle_file(tmp.name),
            "prompt": prompt,
            "strength": 0.55,  # 0.75 كانت بتمسح التخطيط الأصلي (شبه رسم جديد) — 0.55 تعديل حقيقي
            "seed": v_seed,
            "randomize_seed": False,
            "true_guidance_scale": 4.0,
            "guidance_scale": 3.5,
            "guidance": 3.5,
            "num_inference_steps": 8,
            "steps": 20,
            "inference_step": 4,
            "inference_steps": 4,
            "rewrite_prompt": False,  # الوصف بتاعنا جاهز (Gemini حسّنه) — مش عايزين Space يعدّله
            "num_images_per_prompt": 1,
            "lora_choice": "None",
            "height": MAX_AI_SIDE,   # ⚡ بنمرّر الدقة: بعض المساحات بتفترض 256 فتطلع صورة صغيرة
            "width": MAX_AI_SIDE,
            "images": [{"image": handle_file(tmp.name)}],  # بغض النظر عن اسم البارامتر
        }
        args = []
        for p in params:
            v = values.get(p)
            if p in ("images", "input_images", "upload_images", "image") and not isinstance(v, list):
                v = [{"image": handle_file(tmp.name)}]
            args.append(v)

        # submit + timeout عشان لو Space معلّق منستناش للأبد (5 دقايق حد أقصى)
        job = client.submit(*args, api_name=api_name)
        res = job.result(timeout=300)

        data = _hf_result_to_bytes(res)
        if not data:
            raise RuntimeError("رجّع نتيجة مش مفهومة")
        return data

    for space in spaces:
        try:
            # التوكن بيرفع الكوتة اليومية وبيخلي الاتصال مستقر (لو مفيش توكن بنشتغل anonymous)
            data = _attempt(space, config.HF_TOKEN or None)
        except Exception as e:
            msg = getattr(e, "message", None) or str(e)
            # لو التوكن بايظ/اتلغى — نجرب نفس المساحة anonymous قبل ما نستسلم
            if config.HF_TOKEN and _is_auth_error(msg):
                try:
                    data = _attempt(space, None)
                    errors.append(f"{space}: التوكن مرفوض من HF — اشتغلنا anonymous")
                except Exception as e2:
                    msg2 = getattr(e2, "message", None) or str(e2)
                    errors.append(f"{space}: {msg2[:200]}")
                    continue
            else:
                errors.append(f"{space}: {msg[:200]}")
                continue
        try:
            os.unlink(tmp.name)
        except Exception:
            pass
        return data

    try:
        os.unlink(tmp.name)
    except Exception:
        pass
    raise RuntimeError("HF Spaces فشلوا:\n" + "\n".join(errors))


def _is_auth_error(msg: str) -> bool:
    """يكشف لو الخطأ سببه توكن HF مرفوض/ملغي (عشان نجرب anonymous)"""
    m = msg.lower()
    return any(k in m for k in (
        "401", "unauthorized", "invalid username", "invalid token",
        "forbidden", "authenticate", "revoked", "expired token",
    ))


def _hf_result_to_bytes(result) -> bytes | None:
    """يحوّل نتيجة gradio_client لبايتات صورة

    ⚡ الإصدارات الجديدة من المساحات بترجع Gallery: [{"image": "/path/file.webp"}]
    (dict جوه list) — الكود القديم مكانش بيعرفها ويرجّع «نتيجة مش مفهومة».
    """
    import os

    if isinstance(result, str) and os.path.exists(result):
        with open(result, "rb") as f:
            return f.read()
    # Gallery الجديدة: {"image": path} أو {"image": {"path": ...}}
    if isinstance(result, dict):
        for k in ("image", "path", "video", "name"):
            v = result.get(k)
            if isinstance(v, str) and os.path.exists(v):
                with open(v, "rb") as f:
                    return f.read()
            if isinstance(v, dict):
                got = _hf_result_to_bytes(v)
                if got:
                    return got
    if hasattr(result, "save"):  # PIL Image
        buf = io.BytesIO()
        result.save(buf, format="PNG")
        return buf.getvalue()
    if isinstance(result, dict):
        p = result.get("path")
        if p and os.path.exists(p):
            with open(p, "rb") as f:
                return f.read()
    if isinstance(result, (tuple, list)) and len(result) > 0:
        for item in result:  # أول عنصر فيه صورة فعلاً (مش رقم/نص)
            got = _hf_result_to_bytes(item)
            if got:
                return got
    return None


# ===============================================================
#  مزوّد 3: Cloudflare FLUX.2 klein
# ===============================================================
def _generate_cloudflare(prompt: str, image_bytes: bytes, ref_bytes: bytes | None, seed: int, model: str | None = None) -> bytes:
    import requests

    url = (
        "https://api.cloudflare.com/client/v4/accounts/"
        f"{config.CLOUDFLARE_ACCOUNT_ID}/ai/run/{model or CLOUDFLARE_EDIT_MODEL}"
    )
    headers = {"Authorization": f"Bearer {config.CLOUDFLARE_API_TOKEN}"}

    # FLUX.2 klein بياخد الصورة الأساسية كـ input_image_0 والمرجع كـ input_image_1
    last_error = None
    for attempt in range(3):
        files = {"input_image_0": ("texture.png", io.BytesIO(image_bytes), "image/png")}
        if ref_bytes is not None:
            files["input_image_1"] = ("reference.png", io.BytesIO(ref_bytes), "image/png")

        data = {"prompt": prompt}

        r = requests.post(url, headers=headers, files=files, data=data, timeout=180)

        if r.status_code == 200:
            ctype = r.headers.get("Content-Type", "")
            if "image" in ctype:
                return r.content
            try:
                j = r.json()
                result = j.get("result") or {}
                image_b64 = result.get("image") if isinstance(result, dict) else result
                if image_b64:
                    return base64.b64decode(image_b64)
            except Exception:
                pass
            raise RuntimeError("صيغة رد مش مفهومة")

        last_error = f"كود {r.status_code}: {r.text[:200]}"
        # "output flagged" = فلتر أمان عشوائي — نعيد المحاولة (seed بيتغير لوحده)
        if "flagged" in r.text and attempt < 2:
            continue
        break

    raise RuntimeError(last_error or "فشل Cloudflare")


# ===============================================================
# ===============================================================
#  مزوّدات الهدايا: Leonardo + Together + WaveSpeed
# ===============================================================
CLOUDFLARE_KLEIN_MODEL = "@cf/black-forest-labs/flux-2-klein-4b"


def _upload_bridge(image_bytes: bytes) -> str:
    if not config.ALLOW_PUBLIC_IMAGE_UPLOAD:
        raise RuntimeError("الرفع العام معطل لحماية الخصوصية؛ راجع ALLOW_PUBLIC_IMAGE_UPLOAD")
    # بعض المزودات (Together/WaveSpeed) بتطلب رابط عام للصورة بدل البايتات.
    # نرفعها على استضافة مجانية بدون حساب (catbox) ونرجع الرابط.
    import requests

    try:
        r = requests.post(
            "https://catbox.moe/user/api.php",
            data={"reqtype": "fileupload"},
            files={"fileToUpload": ("texture.png", io.BytesIO(image_bytes), "image/png")},
            timeout=90,
        )
        url = (r.text or "").strip()
        if r.status_code == 200 and url.startswith("http"):
            return url
    except Exception as e:
        raise RuntimeError(f"جسر الرفع المؤقت واقع: {e}")
    raise RuntimeError("جسر الرفع المؤقت رفض الصورة")


def _generate_together(prompt: str, image_bytes: bytes, seed: int = 0) -> bytes:
    # Together AI — FLUX.1 Kontext Pro (تعديل حقيقي عبر image_url)
    # docs: docs.together.ai/docs/quickstart-flux
    import requests

    if not config.TOGETHER_API_KEY:
        raise RuntimeError("TOGETHER_API_KEY مش موجودة")
    headers = {"Authorization": f"Bearer {config.TOGETHER_API_KEY}", "Content-Type": "application/json"}

    def _call(image_url: str) -> bytes:
        body = {
            "model": config.TOGETHER_IMAGE_MODEL,
            "prompt": prompt,
            "image_url": image_url,
            "width": 1024, "height": 1024,
            "steps": 28, "n": 1,
            "response_format": "url",
        }
        r = requests.post("https://api.together.xyz/v1/images/generations",
                          headers=headers, json=body, timeout=300)
        if r.status_code != 200:
            raise RuntimeError(f"Together كود {r.status_code}: {r.text[:200]}")
        items = (r.json().get("data") or [])
        if not items or not items[0].get("url"):
            raise RuntimeError("Together رجع رد فاضي")
        import urllib.request
        with urllib.request.urlopen(items[0]["url"], timeout=120) as u:
            return u.read()

    import base64 as _b64
    try:
        # المحاولة 1: data URI مباشرة (أسرع — من غير رفع خارجي)
        return _call("data:image/png;base64," + _b64.b64encode(image_bytes).decode())
    except Exception as e:
        msg = str(e).lower()
        if "401" in msg or "unauthorized" in msg or "402" in msg or "credit" in msg or "billing" in msg:
            raise  # مشكلة مفتاح/رصيد — إعادة المحاولة مش هتفيد
    # المحاولة 2: رفع مؤقت ثم رابط عام
    return _call(_upload_bridge(image_bytes))


def _generate_wavespeed(prompt: str, image_bytes: bytes, seed: int = 0) -> bytes:
    # WaveSpeed — Seedream edit (غير متزامن: submit ثم polling)
    # docs: wavespeed.ai/models/bytedance/seedream-v4.5/edit
    import requests
    import time

    if not config.WAVESPEED_API_KEY:
        raise RuntimeError("WAVESPEED_API_KEY مش موجودة")
    headers = {"Authorization": f"Bearer {config.WAVESPEED_API_KEY}", "Content-Type": "application/json"}
    submit_url = f"https://api.wavespeed.ai/api/v3/{config.WAVESPEED_MODEL}"

    def _submit(image_url: str) -> str:
        body = {"prompt": prompt, "images": [image_url], "max_images": 1}
        r = requests.post(submit_url, headers=headers, json=body, timeout=120)
        if r.status_code != 200:
            raise RuntimeError(f"WaveSpeed كود {r.status_code}: {r.text[:200]}")
        task = (r.json().get("data") or r.json())
        pid = task.get("id") if isinstance(task, dict) else None
        if not pid:
            raise RuntimeError("WaveSpeed مرجعش prediction id")
        return pid

    def _poll(pid: str) -> bytes:
        url = f"https://api.wavespeed.ai/api/v3/predictions/{pid}/result"
        deadline = time.time() + 420
        while time.time() < deadline:
            r = requests.get(url, headers=headers, timeout=60)
            res = (r.json().get("data") or r.json())
            status = (res.get("status") or "").lower()
            if status == "completed":
                outs = res.get("outputs") or []
                if not outs:
                    raise RuntimeError("WaveSpeed خلص من غير صور")
                first = outs[0]
                ou = first if isinstance(first, str) else first.get("url", "")
                import urllib.request
                with urllib.request.urlopen(ou, timeout=120) as u:
                    return u.read()
            if status in ("failed", "cancelled", "canceled", "timeout", "deleted", "error"):
                raise RuntimeError(f"WaveSpeed فشل: {str(res)[:200]}")
            time.sleep(4)
        raise RuntimeError("WaveSpeed طول أوي (timeout)")

    import base64 as _b64
    try:
        return _poll(_submit("data:image/png;base64," + _b64.b64encode(image_bytes).decode()))
    except Exception as e:
        msg = str(e).lower()
        if "401" in msg or "unauthorized" in msg or "402" in msg or "credit" in msg or "billing" in msg:
            raise
    return _poll(_submit(_upload_bridge(image_bytes)))


def _generate_leonardo(prompt: str, image_bytes: bytes, seed: int = 0) -> bytes:
    # Leonardo AI — img2img: رفع init image ثم generations ثم polling
    # docs: docs.leonardo.ai/docs/generate-images-using-image-to-image-guidance
    import requests
    import time
    import json as _json

    if not config.LEONARDO_API_KEY:
        raise RuntimeError("LEONARDO_API_KEY مش موجودة")
    headers = {"Authorization": f"Bearer {config.LEONARDO_API_KEY}",
               "Content-Type": "application/json", "accept": "application/json"}

    # 1) طلب رابط رفع لصورة البداية
    r = requests.post("https://cloud.leonardo.ai/api/rest/v1/init-image",
                      headers=headers, json={"extension": "png"}, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"Leonardo رفع كود {r.status_code}: {r.text[:200]}")
    up = (r.json().get("uploadInitImage") or {})
    init_id, post_url, fields = up.get("id"), up.get("url"), up.get("fields")
    if not init_id or not post_url:
        raise RuntimeError("Leonardo مرجعش رابط رفع")
    if isinstance(fields, str):
        try:
            fields = _json.loads(fields)
        except Exception:
            fields = {}
    # 2) رفع البايتات
    ru = requests.post(post_url, data=(fields or {}),
                       files={"file": ("texture.png", io.BytesIO(image_bytes), "image/png")},
                       timeout=120)
    if ru.status_code not in (200, 201, 204):
        raise RuntimeError(f"Leonardo رفع الصورة فشل كود {ru.status_code}")
    # 3) بدء التوليد (img2img بقوة متوسطة تحافظ على التخطيط)
    g = requests.post("https://cloud.leonardo.ai/api/rest/v1/generations", headers=headers, json={
        "prompt": prompt, "modelId": config.LEONARDO_MODEL_ID,
        "width": 1024, "height": 1024, "num_images": 1,
        "initImageId": init_id, "initStrength": 0.55,
    }, timeout=120)
    if g.status_code != 200:
        raise RuntimeError(f"Leonardo توليد كود {g.status_code}: {g.text[:200]}")
    gen_id = (g.json().get("sdGenerationJob") or {}).get("generationId")
    if not gen_id:
        raise RuntimeError("Leonardo مرجعش generationId")
    # 4) انتظار النتيجة
    deadline = time.time() + 420
    while time.time() < deadline:
        gr = requests.get(f"https://cloud.leonardo.ai/api/rest/v1/generations/{gen_id}",
                          headers=headers, timeout=60)
        pk = (gr.json().get("generations_by_pk") or {})
        st = (pk.get("status") or "").upper()
        if st == "COMPLETE":
            imgs = pk.get("generated_images") or []
            if not imgs or not imgs[0].get("url"):
                raise RuntimeError("Leonardo خلص من غير صور")
            import urllib.request
            with urllib.request.urlopen(imgs[0]["url"], timeout=120) as u:
                return u.read()
        if st == "FAILED":
            raise RuntimeError("Leonardo فشل في التوليد")
        time.sleep(5)
    raise RuntimeError("Leonardo طول أوي (timeout)")


#  تبسيط رسائل الأخطاء (للعرض — اللوج بيحتفظ بالنص الكامل)
# ===============================================================
def humanize_error(err: str) -> str:
    """يحوّل خطأ تقني طويل لرسالة عربية قصيرة مفهومة (سطر بسطر)"""
    lines = []
    for raw in str(err).split("\n"):
        line = raw.strip()
        if not line:
            continue
        low = line.lower()
        if "رسم صورة جديدة" in low or "اترفضت تلقائي" in low:
            short = "رسم صورة جديدة بدل التعديل — اترفضت تلقائياً 🚫"
        elif "insufficient balance" in low or "(402)" in low or " 402" in low:
            short = "رصيد pollen خلصان 💸"
        elif "out of credit" in low or "insufficient credit" in low or "billing" in low or "payment required" in low:
            short = "رصيد المزوّد خلص 💸"
        elif "3030" in low or "flagged" in low:
            short = "فلتر الأمان رفض النتيجة (عشوائي — جرّب تاني 🔄)"
        elif "moderat" in low or "content policy" in low:
            short = "فلتر المحتوى رفض الطلب 🛡️"
        elif "3040" in low or "capacity" in low:
            short = "زحمة على السيرفرات المجانية — جرّب تاني بعد شوية ⏳"
        elif "quota" in low:
            short = "كوتة HF اليومية خلصت — بتتجدد تلقائياً ⏳"
        elif "timeout" in low:
            short = "المساحة معلقة ومردتش في الوقت ⏱️"
        elif "paused" in low:
            short = "المساحة متوقفة مؤقتاً عند صاحبها ⏸️"
        elif "runtime_error" in low or "invalid state" in low:
            short = "المساحة عطلانة عند صاحبها 🔧"
        elif "could not find space" in low or "not find space" in low:
            short = "المساحة مش موجودة (اتمسحت؟) ❓"
        elif "connection" in low or "connect" in low:
            short = "مشكلة اتصال بالسيرفر 🌐"
        elif "401" in low or "unauthorized" in low:
            short = "مفتاح مرفوض (401) 🔑"
        elif "429" in low:
            short = "طلبات كتير ورا بعض — اهدى دقيقة ⏳"
        else:
            short = line if len(line) <= 140 else line[:140] + "…"
            lines.append(short)
            continue
        # نحافظ على اسم المفتاح/المساحة لو موجود في أول السطر
        prefix = ""
        if ":" in line:
            head = line.split(":", 1)[0].strip()
            if len(head) <= 60 and ("مفتاح" in head or "/" in head or " " not in head):
                prefix = head + ": "
        lines.append(prefix + short)
    return "\n".join(lines) if lines else "خطأ غير معروف"


# ===============================================================
#  تغيير اللون الدقيق (Recolor) — بدون AI
# ===============================================================
COLOR_NAMES = {
    "white": (255, 255, 255), "black": (0, 0, 0),
    "red": (255, 0, 0), "blue": (0, 0, 255), "green": (0, 128, 0),
    "yellow": (255, 255, 0), "orange": (255, 140, 0),
    "purple": (128, 0, 128), "pink": (255, 150, 180),
    "gray": (128, 128, 128), "grey": (128, 128, 128),
    "brown": (120, 60, 20), "navy": (0, 0, 100),
    "gold": (212, 175, 55), "cyan": (0, 200, 200),
    "silver": (192, 192, 192), "beige": (235, 220, 180),
    "maroon": (128, 0, 0), "olive": (100, 100, 0),
    "khaki": (180, 160, 100), "camo": (90, 100, 70),
}


def parse_color(text: str):
    s = text.strip().lower()
    if s in COLOR_NAMES:
        return COLOR_NAMES[s]
    if s.startswith("#"):
        s = s[1:]
        if len(s) == 3:
            s = "".join(c * 2 for c in s)
        if len(s) == 6:
            try:
                return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))
            except ValueError:
                return None
    return None


def _color_distance(a, b) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5


def recolor(image_bytes, target_color, source_color=None, tolerance=70):
    img = _open_image(image_bytes).convert("RGB")
    target = parse_color(target_color)
    if target is None:
        raise ValueError(f"لون مش مفهوم: {target_color}")

    src = parse_color(source_color) if source_color else (0, 0, 0)

    gray = img.convert("L")
    px = img.load()
    gx = gray.load()
    out = Image.new("RGB", img.size)
    ox = out.load()

    for y in range(img.height):
        for x in range(img.width):
            r, g, b = px[x, y]
            lum = gx[x, y]

            match = _color_distance((r, g, b), src) < tolerance

            if match:
                shade = lum / 255.0
                factor = 0.9 + 0.1 * shade
                ox[x, y] = (
                    int(target[0] * factor),
                    int(target[1] * factor),
                    int(target[2] * factor),
                )
            else:
                ox[x, y] = (r, g, b)

    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()


def save_texture(image_bytes, path):
    img = Image.open(io.BytesIO(image_bytes))
    img = img.convert("RGB")
    img.save(path, format="PNG")
    return path
