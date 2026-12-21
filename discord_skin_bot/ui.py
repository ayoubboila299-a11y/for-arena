"""MTA:SA SKIN PRO — نظام التصميم (طبقة العرض فقط).

قواعد الهوية:
- عربي أولاً: سطور قصيرة، هرمية واضحة، من غير حشو.
- الإنجليزي للمسميات التقنية فقط (kickers + أسماء الأوامر).
- GOLD للبراند والنتائج / PURPLE للتشغيل والتفاعل / أحمر هادي للتنبيهات.
- الإيموجي في أضيق الحدود.
"""
import discord

BRAND = "MTA:SA SKIN PRO"
GOLD = 0xD4AF37
PURPLE = 0x7C3AED
NOTICE = 0xB03A48


def _base(kicker: str, color: int) -> discord.Embed:
    e = discord.Embed(color=color)
    e.set_author(name=f"{BRAND} — {kicker}")
    return e


# ===============================================================
#  اللوحة الرئيسية (HOME)
# ===============================================================
def home_embed(bot_name: str) -> discord.Embed:
    e = _base("HOME", GOLD)
    e.title = "استوديو تعديل السكنات"
    e.description = (
        "حوّل سكنك في MTA:SA بوصف قصير — تعديل وبشرة وألوان وأدوات، كله في مكان واحد.\n\n"
        "`01` افتح غرفتك الخاصة\n"
        "`02` ارفع السكن واكتب طلبك\n"
        "`03` استلم النتيجة وعدّل عليها\n\n"
        "مجاني بالكامل — من غير خبرة ولا برامج."
    )
    e.set_footer(text=f"{bot_name} · الغرف بتتقفل تلقائياً بعد الخمول")
    return e


def room_welcome_embed(display_name: str, minutes: int) -> discord.Embed:
    e = _base("PRIVATE ROOM", GOLD)
    e.title = f"غرفة {display_name}"
    e.description = (
        "مساحتك الخاصة — محدش شايفها غيرك.\n\n"
        "ارفع سكنك واستخدم `/edit` عشان تبدأ،\n"
        "أو اقرا مركز الأوامر تحت للشرح الكامل."
    )
    e.set_footer(text=f"الغرفة بتتقفل تلقائياً بعد {minutes} دقيقة من غير استخدام")
    return e


# ===============================================================
#  مركز الأوامر (دليل تفاعلي بأقسام)
# ===============================================================
GUIDE_SECTIONS = ("home", "edit", "skin", "recolor", "tools")


def guide_embed(section: str = "home") -> discord.Embed:
    if section == "edit":
        e = _base("EDIT", PURPLE)
        e.title = "تعديل السكن"
        e.description = (
            "`/edit`\n\n"
            "ارفع صورتك واوصف التغيير — هتوصلك أكتر من نتيجة وتختار الأفضل.\n\n"
            "مثال: `خلي البدلة بيضا وضيف شعار ذهبي على الصدر`\n\n"
            "ارفق `dff` مع /edit لفحص UV ومعاينات قبل وبعد كل نتيجة.\n"
            "أو استخدم `/inspect_dff` مع الخامة وحدها للفحص.\n\n"
            "بعد النتيجة: **إعادة** لمحاولة جديدة · **تعديل** للبناء عليها"
        )
        return e
    if section == "skin":
        e = _base("SKIN", PURPLE)
        e.title = "لون البشرة"
        e.description = (
            "`/skin`\n\n"
            "اختار من 12 لون جاهز، أو حدد لونك الخاص.\n\n"
            "العيون والأسنان والشعر محميين تلقائياً.\n"
            "للأطراف العنيدة: التغطية `واسعة` · للدقة القصوى: `ضيقة`"
        )
        return e
    if section == "recolor":
        e = _base("RECOLOR", PURPLE)
        e.title = "تبديل الألوان"
        e.description = (
            "`/recolor`\n\n"
            "من لون → للون، بنفس التفاصيل والخامة.\n\n"
            "مثال: من `black` إلى `purple`\n"
            "(`target1` اللون الجديد · `target2` اللون الأصلي)"
        )
        return e
    if section == "tools":
        e = _base("TOOLS", PURPLE)
        e.title = "الأدوات"
        e.description = (
            "`/random` — سكن عشوائي بضغطة واحدة\n"
            "`/compare` — صورة قبل/بعد للمقارنة\n"
            "`/upscale` — تكبير 2x أو 4x بجودة عالية"
        )
        return e
    e = _base("GUIDE", GOLD)
    e.title = "مركز الأوامر"
    e.description = (
        "كل اللي محتاجه عشان تصمم سكنك.\n\n"
        "**تعديل** `/edit`\n"
        "ارفع السكن واوصف التغيير\n\n"
        "**البشرة** `/skin`\n"
        "12 لون جاهز أو لون مخصص\n\n"
        "**الألوان** `/recolor`\n"
        "من لون → للون بنفس التفاصيل\n\n"
        "**الأدوات** `/random` `/compare` `/upscale`\n"
        "عشوائي · مقارنة · تكبير"
    )
    e.set_footer(text="اختار قسم من الأزرار للتفاصيل")
    return e


class GuideView(discord.ui.View):
    # تنقل تفاعلي جوه رسالة الدليل (تعديل نفس الرسالة — من غير سبام)
    def __init__(self, section: str = "home"):
        super().__init__(timeout=180)
        for sid, label in (
            ("edit", "تعديل"),
            ("skin", "البشرة"),
            ("recolor", "الألوان"),
            ("tools", "الأدوات"),
        ):
            btn = discord.ui.Button(
                label=label, style=discord.ButtonStyle.secondary,
                custom_id=f"guide_{sid}",
            )

            async def _cb(interaction: discord.Interaction, _sid=sid):
                await interaction.response.edit_message(
                    embed=guide_embed(_sid), view=GuideView(_sid)
                )

            btn.callback = _cb
            self.add_item(btn)
        if section != "home":
            back = discord.ui.Button(
                label="رجوع", style=discord.ButtonStyle.secondary,
                custom_id="guide_home",
            )

            async def _back(interaction: discord.Interaction):
                await interaction.response.edit_message(
                    embed=guide_embed("home"), view=GuideView("home")
                )

            back.callback = _back
            self.add_item(back)


# ===============================================================
#  النتائج
# ===============================================================
def result_embed(index: int, total: int, prompt: str) -> discord.Embed:
    e = _base(f"RESULT · {index}/{total}", GOLD)
    e.title = "التصميم جاهز"
    e.description = (prompt or "")[:1500]
    return e


def simple_result(kicker: str, title: str, lines: list, footer: str | None = None) -> discord.Embed:
    e = _base(kicker, GOLD)
    e.title = title
    e.description = "\n".join(lines)
    if footer:
        e.set_footer(text=footer)
    return e


# ===============================================================
#  التنبيهات والأخطاء (للمستخدم — من غير تفاصيل تقنية)
# ===============================================================
def error_embed(title: str, message: str, hint: str | None = None) -> discord.Embed:
    e = _base("NOTICE", NOTICE)
    e.title = title
    e.description = message if not hint else f"{message}\n\n{hint}"
    return e


def admin_only_embed() -> discord.Embed:
    return error_embed("المشرفين فقط", "الأمر ده متاح للمشرفين.")


def need_image_embed(what: str = "صورة") -> discord.Embed:
    return error_embed("ملف غير صالح", f"لازم ترفق {what} بصيغة مدعومة (PNG أو JPG).")


def need_room_embed() -> discord.Embed:
    return error_embed(
        "الغرف الخاصة فقط",
        "الأوامر شغالة في غرفتك الخاصة — افتحها بزر «ابدأ التصميم» في اللوحة الرئيسية.",
    )


def failed_embed() -> discord.Embed:
    return error_embed("حصلت مشكلة", "التفاصيل اتسجلت تلقائياً — جرّب تاني بعد شوية.")


def all_failed_embed() -> discord.Embed:
    return error_embed("كل المحاولات فشلت", "جرّب تاني بعد شوية — لو اتكررت كلم المشرفين.")


# ===============================================================
#  رسائل الانتظار (هادية — نفس الروح)
# ===============================================================
QUOTES = [
    "بنجهز التصميم…",
    "بنظبط التفاصيل…",
    "المعاينة بتتكوّن…",
    "بنراجع الألوان…",
    "شغالين على طلبك…",
    "لحظات والتجهيز يخلص…",
    "بنلمّع اللمسات الأخيرة…",
    "التصميم بيستوي على نار هادية…",
    "الرسام مركز معاك…",
    "بنظبط الإضاءة…",
    "طلبك في الفرن…",
    "كل حاجة تحت السيطرة…",
]

STEPS = ["تجهيز الصورة…", "تطبيق التعديل…", "المراجعة النهائية…"]
