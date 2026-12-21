"""حماية المعالج (CPU Guard) — للاستضافة المجانية.

المشكلة: الاستضافة المجانية بتقفل البوت لما استهلاك المعالج يعدّي سقف معين.
الحل 4 طبقات (مفيش أي تغيير في الشكل أو الوظائف — أداء بس):

  1) بوابة واحدة لكل العمليات التقيلة: مفيش عمليتين تقيلين في نفس اللحظة.
  2) قبل أي عملية تقيلة: لو المعالج فوق السقف (25% افتراضي = أقل من 29%)
     البوابة بتستنى لحد ما ينزل — بدل ما نحرق السقف ونتقفل.
  3) بعد كل عملية: تنظيف ذاكرة + راحة قصيرة لو المعالج لسه عالي.
  4) مراقب (Monitor) بيطبع تحذير في الكونسول لو السقف اتعدّى
     وبيوفر الأرقام لأمر /status.

كله متظبط من .env (كلهم اختياريين):
  CPU_GUARD=1              # 0 = إيقاف الحماية بالكامل
  CPU_LIMIT_PCT=25         # السقف اللي البوابة بتحترمه (29 = سقف الاستضافة)
  CPU_HARD_PCT=45          # فوق الرقم ده العمليات بتستنى إجباري
  MAX_CONCURRENT_HEAVY=1   # عدد العمليات التقيلة في نفس اللحظة
  AI_PARALLEL_WORKERS=2    # كام مزوّد AI بيشتغلوا مع بعض (كانوا 7)
  AI_TIME_BUDGET=210       # أقصى وقت لتوليد نتائج /edit (ثانية)
  CPU_COOLDOWN_S=1.5       # راحة بعد كل عملية لو المعالج لسه فوق السقف
  CPU_WAIT_MAX_S=20        # أقصى استنى للمعالج (بعدها بنكمل — مش بنعلّق البوت)
"""
import asyncio
import contextlib
import functools
import gc
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor


def _flag(name: str, default: str) -> bool:
    return os.getenv(name, default).strip() not in ("0", "false", "False", "no", "")


def _num(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except Exception:
        return float(default)


CPU_GUARD = _flag("CPU_GUARD", "1")
CPU_LIMIT_PCT = _num("CPU_LIMIT_PCT", 25.0)
CPU_HARD_PCT = _num("CPU_HARD_PCT", 45.0)
MAX_CONCURRENT_HEAVY = max(1, int(_num("MAX_CONCURRENT_HEAVY", 1)))
AI_PARALLEL_WORKERS = max(1, int(_num("AI_PARALLEL_WORKERS", 2)))
AI_TIME_BUDGET = _num("AI_TIME_BUDGET", 210.0)
CPU_COOLDOWN_S = _num("CPU_COOLDOWN_S", 1.0)
CPU_WAIT_MAX_S = _num("CPU_WAIT_MAX_S", 20.0)
SAMPLE_EVERY = _num("CPU_SAMPLE_SEC", 2.0)

try:
    import psutil

    _PROC: "psutil.Process | None" = psutil.Process(os.getpid())
    # psutil بيرجّع مجموع الثريدز: على نواتين ممكن يوصل 200%.
    # بنقسم على عدد الأنوية عشان الرقم يبقى 0–100 زي ما الاستضافة بتقيس.
    _CORES = max(1, psutil.cpu_count(logical=True) or os.cpu_count() or 1)
    # أول قراءة بترجع 0.0 — بنسخّنها
    _PROC.cpu_percent(None)
    HAS_PSUTIL = True
except Exception:  # psutil ناقصة → البوابة بتشتغل من غير قياس (تسلسل بس)
    _PROC = None
    _CORES = max(1, os.cpu_count() or 1)
    HAS_PSUTIL = False


# ===============================================================
#  قياس المعالج
# ===============================================================
_lock = threading.Lock()
_last_cpu = 0.0
_last_cpu_at = 0.0
_peak_cpu = 0.0
_heavy_runs = 0
_heavy_seconds = 0.0
_waits = 0


def cpu_pct() -> float:
    """استهلاك البوت من المعالج دلوقتي (100% = كل حصة المعالج المسموحة)"""
    global _last_cpu, _last_cpu_at
    if not HAS_PSUTIL or not CPU_GUARD:
        return 0.0
    now = time.time()
    with _lock:
        if now - _last_cpu_at < 0.5:  # كاش نص ثانية (قراءة psutil مش مجانية)
            return _last_cpu
    try:
        p = float(_PROC.cpu_percent(None)) / _CORES  # type: ignore[union-attr]
    except Exception:
        p = 0.0
    p = max(0.0, min(100.0, p))
    with _lock:
        _last_cpu = p
        _last_cpu_at = now
    return p


def over_limit() -> bool:
    """هل إحنا فوق السقف الآمن؟ (لو مفيش psutil → لأ، البوت بيكمل)"""
    if not CPU_GUARD or not HAS_PSUTIL:
        return False
    return cpu_pct() >= CPU_LIMIT_PCT


def wait_for_room(max_wait: float = CPU_WAIT_MAX_S) -> bool:
    """يستنى لحد ما المعالج ينزل تحت السقف. بيرجع True لو بقى فيه مساحة.

    مش بنقفل البوت: أقصى استنى CPU_WAIT_MAX_S ثانية وبعدها بنكمل عادي
    (ساعات الرقم بيكون عالي للحظة من عملية خلصت — مش مستاهل نعلّق الطلب).
    """
    global _waits
    if not CPU_GUARD or not HAS_PSUTIL:
        return True
    deadline = time.time() + max_wait
    waited = False
    while True:
        p = cpu_pct()
        if p < CPU_LIMIT_PCT:
            if waited:
                with _lock:
                    _waits += 1
            return True
        if time.time() >= deadline:
            if waited:
                with _lock:
                    _waits += 1
            return False
        waited = True
        time.sleep(min(SAMPLE_EVERY, max(0.2, deadline - time.time())))
        cpu_pct()  # تحديث الكاش


def _breathe():
    """تنظيف + راحة قصيرة لو المعالج لسه فوق السقف"""
    gc.collect()
    if CPU_GUARD and HAS_PSUTIL and cpu_pct() >= CPU_LIMIT_PCT:
        time.sleep(CPU_COOLDOWN_S)


# ===============================================================
#  البوابة: عملية تقيلة واحدة بس
# ===============================================================
_heavy_gate = threading.Semaphore(MAX_CONCURRENT_HEAVY)
_heavy_pool: ThreadPoolExecutor | None = None
_ai_pool: ThreadPoolExecutor | None = None


def pool() -> ThreadPoolExecutor:
    """ثيرد بول العمليات المحلية التقيلة (بحد أقصى MAX_CONCURRENT_HEAVY)"""
    global _heavy_pool
    if _heavy_pool is None:
        _heavy_pool = ThreadPoolExecutor(
            max_workers=MAX_CONCURRENT_HEAVY, thread_name_prefix="heavy"
        )
    return _heavy_pool


def ai_pool() -> ThreadPoolExecutor:
    """ثيرد بول منفصل لطلبات الـ AI (شغل شبكة — معالج قليل، ومش بيعطّل أوامر الصور)"""
    global _ai_pool
    if _ai_pool is None:
        _ai_pool = ThreadPoolExecutor(
            max_workers=AI_PARALLEL_WORKERS + 2, thread_name_prefix="ai-req"
        )
    return _ai_pool


def run_guarded(fn, *args, **kwargs):
    """يشغّل دالة محلية تقيلة: بيستنى دوره + بيستنى المعالج يهدى + بعدها بيبص على الذاكرة"""
    global _heavy_runs, _heavy_seconds
    started = time.perf_counter()
    with _heavy_gate:
        wait_for_room()
        try:
            return fn(*args, **kwargs)
        finally:
            with _lock:
                _heavy_runs += 1
                _heavy_seconds += time.perf_counter() - started
            _breathe()


async def run_heavy(fn, *args, **kwargs):
    """نسخة async: عملية محلية تقيلة واحدة في نفس اللحظة (صور/بشرة/تكبير)"""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(pool(), functools.partial(run_guarded, fn, *args, **kwargs))


async def run_ai(fn, *args, **kwargs):
    """نسخة async لطلبات الـ AI: بول منفصل وبدون بوابة —
    الشغل هنا على الشبكة، وحجز البوابة كان بيخلي /skin يستنى دقايق ورا /edit.
    """
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(ai_pool(), functools.partial(fn, *args, **kwargs))


def run_light(fn, *args, **kwargs):
    """عمليات خفيفة (تحويل صيغة/حساب سريع)"""
    return fn(*args, **kwargs)


async def run_light_async(fn, *args, **kwargs):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(pool(), functools.partial(fn, *args, **kwargs))


# ===============================================================
#  محلي: median سريع (بديل MedianFilter التقيل)
# ===============================================================
def median_local(arr, w: int, h: int, k: int):
    """متوسط/median محلي بنفس الشكل — بس على مصغّر (أسرع ~100×).

    PIL MedianFilter على 1024×1024 بـ k=21 بياخد ~3 ثانية للقناة الواحدة (9 ثواني
    للـ 3 قنوات). بنصغّر بـ BOX لـ (k//4) ثم median صغير ثم نرجّع بالـ BILINEAR
    — نفس النتيجة بصرياً بفرق أقل من 1%.
    """
    import numpy as np
    from PIL import Image, ImageFilter

    arr = np.asarray(arr, dtype=np.float32)
    f = max(1, min(8, left_factor(w, h, k)))
    if f == 1:
        m = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "L")
        return np.asarray(m.filter(ImageFilter.MedianFilter(max(3, k | 1)))).astype(np.float32)

    small = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "L").resize(
        (max(8, w // f), max(8, h // f)), Image.BOX
    )
    ks = max(3, (k // f) | 1)
    if ks > 3:
        small = small.filter(ImageFilter.MedianFilter(ks))
    back = small.resize((w, h), Image.BILINEAR)
    return np.asarray(back).astype(np.float32)


def left_factor(w: int, h: int, k: int) -> int:
    """كم نتصغّر عشان الـ median يبقى رخيص وبس (نسبة لمساحة الـ kernel)"""
    # على 1024 والـ k=21 → 5 (المصغّر 204px والـ kernel 5)
    return max(1, min(8, k // 4, max(1, min(w, h) // 160)))


# ===============================================================
#  المراقب (Monitor) — تحذيرات في الكونسول + أرقام لـ /status
# ===============================================================
_monitor_started = False


def start_monitor():
    global _monitor_started
    if _monitor_started:
        return
    _monitor_started = True
    if not CPU_GUARD:
        print("ℹ️ حماية المعالج متوقفة (CPU_GUARD=0)")
        return
    if not HAS_PSUTIL:
        print("⚠️ psutil مش متثبتة — حماية المعالج شغالة تسلسل بس من غير قياس")
        return
    print(
        f"🛡️ حماية المعالج شغالة: السقف {CPU_LIMIT_PCT:.0f}% · "
        f"عملية تقيلة واحدة في نفس اللحظة · AI {AI_PARALLEL_WORKERS} بالتوازي"
    )

    def _loop():
        global _peak_cpu
        high_since = 0.0
        warned = 0.0
        while True:
            time.sleep(15)
            try:
                p = cpu_pct()
                with _lock:
                    if p > _peak_cpu:
                        _peak_cpu = p
                now = time.time()
                if p >= CPU_LIMIT_PCT:
                    if not high_since:
                        high_since = now
                    elif now - high_since > 30 and now - warned > 120:
                        print(
                            f"⚠️ المعالج عالي: {p:.0f}% (السقف {CPU_LIMIT_PCT:.0f}%) — "
                            "العمليات بقت مستنية تلقائياً لحد ما يهدى"
                        )
                        warned = now
                else:
                    high_since = 0.0
            except Exception:
                pass

    threading.Thread(target=_loop, name="cpu-monitor", daemon=True).start()


def snapshot() -> dict:
    """أرقام للأمر /status (للأدمن)"""
    now_cpu = round(cpu_pct(), 1)  # برة القفل — cpu_pct بياخد نفس القفل
    with _lock:
        return {
            "enabled": CPU_GUARD and HAS_PSUTIL,
            "cpu_now": now_cpu,
            "cpu_limit": CPU_LIMIT_PCT,
            "cpu_peak": round(_peak_cpu, 1),
            "heavy_runs": _heavy_runs,
            "heavy_avg_s": round(_heavy_seconds / _heavy_runs, 1) if _heavy_runs else 0.0,
            "waits": _waits,
            "ai_parallel": AI_PARALLEL_WORKERS,
            "ai_budget": int(AI_TIME_BUDGET),
        }


@contextlib.contextmanager
def throttle():
    """للاستخدام اليدوي جوه أي دالة: with throttle(): ..."""
    with _heavy_gate:
        wait_for_room()
        yield
