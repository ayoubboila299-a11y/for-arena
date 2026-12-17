"""تحميل الإعدادات من ملف .env"""
import os
from dotenv import load_dotenv

load_dotenv()

DISCORD_TOKEN = os.getenv("DISCORD_TOKEN", "")

# Gemini (بيستخدم لتحسين الوصف/prompt بس — مش لتوليد الصور)
# ⚠️ موديلات 2.5 اتقفلت للمستخدمين الجدد (سبتمبر 2026). البوت بيجرب لستة
# موديلات بالترتيب لحد ما واحد يشتغل.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_TEXT_MODELS_RAW = os.getenv(
    "GEMINI_TEXT_MODELS",
    os.getenv(
        "GEMINI_TEXT_MODEL",
        "gemini-3.5-flash,gemini-3.1-flash-lite,gemini-3-flash-preview,gemini-2.5-flash-lite",
    ),
)


def get_gemini_models() -> list[str]:
    """يرجع لستة موديلات Gemini النصية اللي نجربهم بالترتيب"""
    raw = GEMINI_TEXT_MODELS_RAW or ""
    return [m.strip() for m in raw.split(",") if m.strip()]

# Pollinations (المزوّد الأساسي — محتاج pollen)
# ممكن تحط أكتر من مفتاح (حسابات متعددة) مفصولين بفاصلة ","
# البوت بيجربهم واحد واحد، ولو رصيد واحد خلص بيروح للتاني تلقائياً.
POLLINATIONS_API_KEYS_RAW = os.getenv(
    "POLLINATIONS_API_KEYS",
    os.getenv("POLLINATIONS_API_KEY", ""),
)
EDIT_MODEL = os.getenv("EDIT_MODEL", "microsoft/mai-image-2.7-flash")  # الأحدث (2.5 اتقفل)


def get_pollinations_keys() -> list[str]:
    """يرجع لستة مفاتيح Pollinations النظيفة"""
    raw = POLLINATIONS_API_KEYS_RAW or ""
    keys = [k.strip() for k in raw.split(",") if k.strip()]
    return keys

# Cloudflare (مزوّد dev + مزوّد klein — مجاني 10k neurons/يوم)
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN", "")
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID", "")
CLOUDFLARE_EDIT_MODEL = os.getenv(
    "CLOUDFLARE_EDIT_MODEL", "@cf/black-forest-labs/flux-2-dev"
)

# ===== مزوّدات الهدايا (رصيد مرة واحدة — كلها اختيارية) =====
# لو المفتاح فاضي البوت بيتخطى المزوّد تلقائياً من غير أي خطأ.
# Leonardo: سجل من leonardo.ai ← API ← هتاخد $5 رصيد مجاني
LEONARDO_API_KEY = os.getenv("LEONARDO_API_KEY", "")
LEONARDO_MODEL_ID = os.getenv("LEONARDO_MODEL_ID", "6bef9f1b-29cb-40c7-b9df-32b51c1f67d3")  # Phoenix
# Together: سجل من together.ai ← هتاخد رصيد مجاني (Kontext = ملك التعديل)
TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY", "")
TOGETHER_IMAGE_MODEL = os.getenv("TOGETHER_IMAGE_MODEL", "black-forest-labs/FLUX.1-kontext-pro")
# WaveSpeed: سجل من wavespeed.ai ← $1 رصيد (Seedream = أقوى تعديل)
WAVESPEED_API_KEY = os.getenv("WAVESPEED_API_KEY", "")
WAVESPEED_MODEL = os.getenv("WAVESPEED_MODEL", "bytedance/seedream-v4.5/edit")

# Hugging Face Spaces (مزوّد 2 — Flux حقيقي مجاني عبر gradio_client)
# ممكن تحط أكتر من Space مفصولين بفاصلة "," — البوت بيجربهم بالترتيب.
# الافتراضي: Akjava/flux1-schnell-img2img (Space مجاني شغال ومجرب).
HF_SPACES_RAW = os.getenv("HF_SPACES", os.getenv("HF_SPACE", "LPX55/Qwen-Image-Edit-2511-Turbo-Lightning,multimodalart/Qwen-Image-Edit-Fast,linoyts/Qwen-Image-Edit-2511-Fast,FireRedTeam/FireRed-Image-Edit-1.1,prithivMLmods/FireRed-Image-Edit-1.0-Fast,Onise/Qwen-Image-Edit-2509-LoRAs-Fast2,Qwen/Qwen-Image-Edit,Qwen/Qwen-Image-Edit-2511,prithivMLmods/Qwen-Image-Edit-2511-LoRAs-Fast,black-forest-labs/FLUX.1-Kontext-Dev,Yuanshi/FLUX.1-Kontext-Turbo,Akjava/flux1-schnell-img2img"))
HF_API_NAME = os.getenv("HF_API_NAME", "/process_images")
# توكن Hugging Face (اختياري بس مهم جداً — بيرفع كوتة ZeroGPU وبيخلي الـ Spaces تشتغل باستقرار)
HF_TOKEN = os.getenv("HF_TOKEN", "")


def get_hf_spaces() -> list[str]:
    """يرجع لستة مساحات HF اللي نجربهم بالترتيب"""
    raw = HF_SPACES_RAW or ""
    return [s.strip() for s in raw.split(",") if s.strip()]

# روم البانل + كاتيجوري الغرف الخاصة
INTRO_CHANNEL_ID = int(os.getenv("INTRO_CHANNEL_ID", "0"))
CATEGORY_ID = int(os.getenv("CATEGORY_ID", "0"))

# قناة اللوج (تسجيل كل أحداث البوت)
LOG_CHANNEL_ID = int(os.getenv("LOG_CHANNEL_ID", "0"))

# مدة الإغلاق التلقائي للغرف (بالدقايق)
AUTO_CLOSE_MINUTES = int(os.getenv("AUTO_CLOSE_MINUTES", "15"))


def check_config() -> list[str]:
    """بيرجع لستة بالحاجات الناقصة في الإعدادات"""
    missing = []
    if not DISCORD_TOKEN or DISCORD_TOKEN == "ضع_التوكن_هنا":
        missing.append("DISCORD_TOKEN")
    if not INTRO_CHANNEL_ID:
        missing.append("INTRO_CHANNEL_ID")
    if not CATEGORY_ID:
        missing.append("CATEGORY_ID")
    return missing

# Explicit opt-in: Catbox publishes images via a public URL.
ALLOW_PUBLIC_IMAGE_UPLOAD = os.getenv("ALLOW_PUBLIC_IMAGE_UPLOAD", "0").strip() == "1"
