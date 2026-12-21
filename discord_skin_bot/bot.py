"""بوت Discord — مصمم تكستشرات GTA San Andreas (MTA:SA)

الميزات:
  - بانل تعريفي ذهبي في روم مخصص + زر "فتح غرفة خاصة"
  - غرف خاصة لكل عضو (مش شايفها غير صاحبها والمشرفين)
  - الأوامر محصورة في الغرف الخاصة (المشرفين يستخدموها في أي مكان)
  - /edit  -> تعديل/تصميم بالـ AI (يرجع كل النتائج الناجحة من غير أسماء) + إعادة 🔄 + تعديل ✏️
  - /test  -> اختبار كل الموديلات بأسمائها (مشرفين فقط)
  - /recolor -> تغيير لون دقيق (target1 = الجديد، target2 = الأصلي)
  - /skin    -> تغيير لون البشرة باحترافية (12 لون + مخصص، من غير AI)
  - إغلاق تلقائي للغرف بعد فترة خمول + زر "قفل الروم 🔒"
  - /help -> تعليمي كامل

طريقة التشغيل:
  1. اعمل .env من .env.example وحط المفاتيح
  2. pip install -r requirements.txt
  3. python bot.py
"""

import asyncio
import io
import os
import random
import time

import discord
from discord import app_commands
from discord.ext import commands

import config
import ai
import tools
import ui
import perf
import dff_preview


def _mb(n: int) -> str:
    return f"{n / 1024 / 1024:.1f}"

# موديول البشرة اختياري — لو numpy ناقصة البوت يشتغل عادي و/skin يرد بخطأ واضح
try:
    import skin
    SKIN_AVAILABLE = True
    SKIN_ERROR = ""
except Exception as e:
    skin = None  # type: ignore
    SKIN_AVAILABLE = False
    SKIN_ERROR = f"{type(e).__name__}: {e}"


class SkinBot(commands.Bot):
    def __init__(self):
        intents = discord.Intents.default()
        super().__init__(command_prefix="!", intents=intents)

        # غرف خاصة: channel_id -> {"owner_id":..., "last_activity":...}
        self.private_rooms = {}
        # بيانات إعادة/تعديل: message_id -> {"prompt":..., "image":..., "ref":..., "result":..., "channel_id":...}
        self.edit_cache = {}

    async def setup_hook(self):
        self.tree.add_command(edit_command)
        self.tree.add_command(inspect_dff_command)
        self.tree.add_command(recolor_command)
        self.tree.add_command(skin_command)
        self.tree.add_command(random_command)
        self.tree.add_command(compare_command)
        self.tree.add_command(upscale_command)
        self.tree.add_command(panel_command)
        self.tree.add_command(status_command)
        self.tree.add_command(test_command)
        self.tree.add_command(help_command)

        # تسجيل الأزرار الدائمة
        self.add_view(PanelView())
        self.add_view(RoomView())
        self.add_view(RetryView())

        # حماية المعالج: مراقب الاستهلاك + سقف العمليات التقيلة
        perf.start_monitor()

        await self.tree.sync()
        self.bg_task = self.loop.create_task(self.auto_close_loop())
        print("✅ الأوامر اتسجلت واتزامنت")

    async def on_ready(self):
        print(f"✅ البوت شغال باسم: {self.user}")
        # sync فوري لكل سيرفر عشان الأوامر الجديدة (زي /test) تظهر فوراً
        for guild in self.guilds:
            try:
                await self.tree.sync(guild=guild)
            except Exception:
                pass
        print("✅ الأوامر اتزامنت لكل السيرفرات")
        await log_event(
            "🟢 البوت اشتغل",
            f"**الاسم:** {self.user}\n**المزوّدات المتاحة:** "
            + ", ".join(self._available_providers()),
            0x2ECC71,
        )
        if not SKIN_AVAILABLE:
            print(f"⚠️ موديول البشرة مش شغال: {SKIN_ERROR}")
            await log_event(
                "⚠️ موديول البشرة (/skin) مش شغال",
                f"**السبب:** `{SKIN_ERROR}`\nغالباً مكتبة `numpy` ناقصة على السيرفر.",
                0xE67E22,
            )

    def _available_providers(self) -> list[str]:
        providers = []
        if config.get_pollinations_keys():
            providers.append(f"Pollinations ({len(config.get_pollinations_keys())} مفتاح)")
        if config.CLOUDFLARE_API_TOKEN and config.CLOUDFLARE_ACCOUNT_ID:
            providers.append("Cloudflare")
        if config.get_hf_spaces():
            providers.append("HF Space")
        if config.GEMINI_API_KEY:
            providers.append("Gemini (تحسين الوصف)")
        return providers or ["مفيش!"]

    def touch(self, channel_id: int):
        info = self.private_rooms.get(channel_id)
        if info:
            info["last_activity"] = time.time()

    async def auto_close_loop(self):
        await self.wait_until_ready()
        while not self.is_closed():
            await asyncio.sleep(60)
            now = time.time()
            timeout = config.AUTO_CLOSE_MINUTES * 60
            for cid in list(self.private_rooms.keys()):
                info = self.private_rooms[cid]
                if now - info["last_activity"] > timeout:
                    channel = self.get_channel(cid)
                    if channel:
                        try:
                            await channel.delete(reason="إغلاق تلقائي (خمول)")
                        except Exception:
                            pass
                    self.private_rooms.pop(cid, None)
                    self._cleanup_edit_cache(cid)

    def _cleanup_edit_cache(self, channel_id: int):
        for mid in list(self.edit_cache.keys()):
            if self.edit_cache[mid].get("channel_id") == channel_id:
                self.edit_cache.pop(mid, None)

    async def on_message(self, message):
        if message.author.bot:
            return
        if message.channel and message.channel.id in self.private_rooms:
            self.touch(message.channel.id)


bot = SkinBot()


# معالج عام لأخطاء أوامر الـ slash: التفاعلات المنتهية (10062) تحصل لو
# الاستضافة علّقت لحظة — نطبع سطراً واحداً بدل traceback كامل.
@bot.tree.error
async def _app_command_error(interaction: discord.Interaction, error):
    err = getattr(error, "original", error)
    if isinstance(err, discord.NotFound) and getattr(err, "code", None) == 10062:
        print("⚠️ تفاعل منتهي (10062): البوت كان مشغول لحظياً — المستخدم يعيد الضغط فقط.")
        return
    print(f"❌ خطأ في الأمر /{getattr(interaction.command, 'name', '?')}: {error}")
    try:
        if interaction.response.is_done():
            await interaction.followup.send(embed=ui.failed_embed(), ephemeral=True)
        else:
            await interaction.response.send_message(embed=ui.failed_embed(), ephemeral=True)
    except Exception:
        pass


# ===============================================================
#  فحص الصلاحية
# ===============================================================
def can_use(interaction: discord.Interaction) -> bool:
    member = interaction.user
    if getattr(member, "guild_permissions", None) and member.guild_permissions.administrator:
        return True
    return interaction.channel_id in bot.private_rooms


async def not_allowed(interaction: discord.Interaction):
    await interaction.response.send_message(embed=ui.need_room_embed(), ephemeral=True)


# ===============================================================
#  ألوان
# ===============================================================
GOLD = 0xD4AF37  # ذهبي كلاسيكي


# ===============================================================
#  رسائل الانتظار المسلية (Loader متحرك — 3 أنيميشنات عشوائية)
# ===============================================================
# رسائل الانتظار اتنقلت لـ ui.QUOTES (نظام التصميم)


class Loader:
    # رسالة انتظار متحركة بتتحدث كل ~2.5 ثانية بأنيميشن عشوائي
    def __init__(self, interaction, title="شغال على طلبك…"):
        self.interaction = interaction
        self.title = title
        self.message = None
        self._task = None
        self._style = random.randint(0, 2)  # 0: spinner / 1: شريط تقدم / 2: ساعة
        self._frame = 0
        self._quote = random.choice(ui.QUOTES)

    def _render(self):
        if self._style == 0:
            frames = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠿"
            anim = frames[self._frame % len(frames)]
            desc = f"### {anim} {self._quote}"
        elif self._style == 1:
            pct = min(90, 10 + self._frame * 7)
            filled = pct // 10
            bar = "▰" * filled + "▱" * (10 - filled)
            desc = f"### {self._quote}\n`{bar}` {pct}%"
        else:
            idx = self._frame % len(ui.STEPS)
            rows = []
            for j, step in enumerate(ui.STEPS):
                mark = "●" if j == idx else "○"
                rows.append(f"**{mark} {step}**" if j == idx else f"{mark} {step}")
            desc = "### " + self._quote + "\n" + "\n".join(rows)
        e = discord.Embed(title=self.title, description=desc, color=ui.PURPLE)
        e.set_author(name=f"{ui.BRAND} — PROCESSING")
        return e

    async def start(self):
        self.message = await self.interaction.followup.send(embed=self._render())
        self._task = asyncio.create_task(self._spin())
        return self.message

    async def _spin(self):
        try:
            while True:
                await asyncio.sleep(2.5)
                self._frame += 1
                if self._frame % 3 == 0:
                    self._quote = random.choice(ui.QUOTES)
                if self.message:
                    try:
                        await self.message.edit(embed=self._render())
                    except Exception:
                        break
        except asyncio.CancelledError:
            pass

    async def _stop(self):
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def finish(self, embed=None, files=None, view=None, content=None):
        # يحوّل رسالة الانتظار للنتيجة النهائية (تعديل نفس الرسالة)
        await self._stop()
        if self.message:
            try:
                await self.message.edit(content=content, embed=embed, attachments=files or [], view=view)
                return self.message
            except Exception:
                pass
        return await self.interaction.followup.send(content=content, embed=embed, files=files or [], view=view)

    async def dismiss(self):
        # يمسح رسالة الانتظار (لما النتيجة هتتبعت في رسالة جديدة)
        await self._stop()
        if self.message:
            try:
                await self.message.delete()
            except Exception:
                pass
            self.message = None


# ===============================================================
#  نظام اللوج (يسجل كل أحداث البوت في قناة اللوج)
# ===============================================================
async def log_event(title: str, description: str, color: int = 0x95A5A6):
    """يبعت حدث للقناة اللوج"""
    try:
        channel = bot.get_channel(config.LOG_CHANNEL_ID)
        if channel is None:
            return
        embed = discord.Embed(
            title=title,
            description=description[:2000],
            color=color,
            timestamp=discord.utils.utcnow(),
        )
        await channel.send(embed=embed)
    except Exception:
        pass


def log_user(interaction: discord.Interaction) -> str:
    return f"{interaction.user} (ID: {interaction.user.id})"


# ===============================================================
#  أزرار البانل (ذهبي + زر أخضر)
# ===============================================================
class PanelView(discord.ui.View):
    def __init__(self):
        super().__init__(timeout=None)

    @discord.ui.button(
        label="ابدأ التصميم",
        style=discord.ButtonStyle.primary,
        custom_id="open_private_room",
    )
    async def open_room(self, interaction: discord.Interaction, button):
        guild = interaction.guild
        category = guild.get_channel(config.CATEGORY_ID)
        if category is None:
            await interaction.response.send_message(
                embed=ui.error_embed("الإعداد ناقص", "غرف التصميم مش متظبطة — كلم المشرف."),
                ephemeral=True,
            )
            return

        await interaction.response.defer(thinking=True, ephemeral=True)

        overwrites = {
            guild.default_role: discord.PermissionOverwrite(view_channel=False),
            interaction.user: discord.PermissionOverwrite(
                view_channel=True,
                send_messages=True,
                read_message_history=True,
                attach_files=True,
                embed_links=True,
            ),
            guild.me: discord.PermissionOverwrite(
                view_channel=True,
                send_messages=True,
                manage_channels=True,
                manage_messages=True,
                read_message_history=True,
            ),
        }

        name = f"غرفة-{interaction.user.display_name}"
        try:
            channel = await category.create_text_channel(name=name, overwrites=overwrites)
        except Exception as e:
            await interaction.followup.send(embed=ui.error_embed("تعذر إنشاء الغرفة", "جرّب تاني — لو اتكررت كلم المشرف."), ephemeral=True)
            return

        bot.private_rooms[channel.id] = {
            "owner_id": interaction.user.id,
            "last_activity": time.time(),
        }

        await log_event(
            "🚪 فتح غرفة خاصة",
            f"**المستخدم:** {log_user(interaction)}\n**الغرفة:** {channel.mention}",
            0x3498DB,
        )

        welcome = ui.room_welcome_embed(interaction.user.display_name, config.AUTO_CLOSE_MINUTES)
        await channel.send(embeds=[welcome, tutorial_embed()], view=RoomView())

        await interaction.followup.send(
            f"غرفتك جاهزة: {channel.mention}", ephemeral=True
        )

    @discord.ui.button(
        label="طريقة الاستخدام",
        style=discord.ButtonStyle.secondary,
        custom_id="show_tutorial",
    )
    async def show_tutorial(self, interaction: discord.Interaction, button):
        await interaction.response.send_message(embed=tutorial_embed(), view=ui.GuideView(), ephemeral=True)


class RoomView(discord.ui.View):
    def __init__(self):
        super().__init__(timeout=None)

    @discord.ui.button(
        label="قفل الغرفة",
        style=discord.ButtonStyle.danger,
        custom_id="close_room",
    )
    async def close_room(self, interaction: discord.Interaction, button):
        info = bot.private_rooms.get(interaction.channel_id)
        if not info:
            await interaction.response.send_message(embed=ui.error_embed("مش غرفة خاصة", "الزر ده شغال جوه الغرف الخاصة بس."), ephemeral=True)
            return

        is_admin = (
            getattr(interaction.user, "guild_permissions", None)
            and interaction.user.guild_permissions.administrator
        )
        if interaction.user.id != info["owner_id"] and not is_admin:
            await interaction.response.send_message(
                embed=ui.error_embed("صاحب الغرفة فقط", "القفل متاح لصاحب الغرفة أو المشرفين."),
                ephemeral=True,
            )
            return

        await interaction.response.send_message("جاري قفل الغرفة…", ephemeral=True)
        await log_event(
            "🔒 قفل غرفة يدوي",
            f"**بواسطة:** {log_user(interaction)}\n**الغرفة:** {interaction.channel.name}",
            0xE67E22,
        )
        try:
            await interaction.channel.delete(reason="إغلاق يدوي")
        except Exception:
            pass
        bot.private_rooms.pop(interaction.channel_id, None)


# ===============================================================
#  مودال "تعديل على النتيجة"
# ===============================================================
class EditModal(discord.ui.Modal, title="تعديل على النتيجة"):
    prompt = discord.ui.TextInput(
        label="وصف التعديل الجديد",
        style=discord.TextStyle.paragraph,
        placeholder="مثلاً: خلي الياقة ذهبي واضف شعار على الصدر",
        required=True,
        max_length=1000,
    )

    def __init__(self, message_id: int):
        super().__init__()
        self.message_id = message_id

    async def on_submit(self, interaction: discord.Interaction):
        data = bot.edit_cache.get(self.message_id)
        if not data or "result" not in data:
            await interaction.response.send_message(
                embed=ui.error_embed("انتهت الصلاحية", "النتيجة دي قدمت — ابدأ طلب جديد."),
                ephemeral=True,
            )
            return

        await interaction.response.defer(thinking=True)
        loader = Loader(interaction, "تعديل على النتيجة…")
        await loader.start()

        try:
            # نعدّل على النتيجة الحالية (result) كأساس
            result, provider, _ = await perf.run_ai(
                ai.generate_edit, self.prompt.value, data["result"], None, None, data.get("mask")
            )
            await log_event(
                "✅ تعديل على النتيجة نجح",
                f"**المستخدم:** {log_user(interaction)}\n"
                f"**الوصف:** {self.prompt.value[:300]}\n**المزوّد:** {provider}",
                0x2ECC71,
            )
        except Exception as e:
            await loader.dismiss()
            await log_event(
                "❌ تعديل على النتيجة فشل",
                f"**المستخدم:** {log_user(interaction)}\n**الخطأ:** {str(e)[:800]}",
                0xE74C3C,
            )
            await interaction.followup.send(embed=ui.failed_embed())
            return


        await loader.dismiss()
        await _send_multi_results(
            interaction, self.prompt.value, data["result"], None,
            [(provider, result, "")], True, "", data.get("mask"), data.get("dff")
        )



# ===============================================================
#  أزرار النتيجة (إعادة + تعديل)
# ===============================================================
class RetryView(discord.ui.View):
    def __init__(self):
        super().__init__(timeout=None)

    @discord.ui.button(
        label="إعادة",
        style=discord.ButtonStyle.secondary,
        custom_id="retry_edit",
    )
    async def retry(self, interaction: discord.Interaction, button):
        data = bot.edit_cache.get(interaction.message.id)
        if not data:
            await interaction.response.send_message(
                embed=ui.error_embed("انتهت الصلاحية", "التوليد ده قدم — ابدأ طلب جديد."),
                ephemeral=True,
            )
            return

        await interaction.response.defer(thinking=True)
        loader = Loader(interaction, "محاولة جديدة…")
        await loader.start()

        try:
            # seed عشوائي جديد → نتائج جديدة من كل الموديلات
            results, enhanced, gemini_err = await perf.run_ai(
                ai.generate_all_models, data["prompt"], data["image"], data["ref"], None, data.get("mask")
            )
            await loader.dismiss()
            await _send_multi_results(
                interaction, data["prompt"], data["image"], data["ref"],
                results, enhanced, gemini_err, data.get("mask"), data.get("dff"),
            )
        except Exception as e:
            await loader.dismiss()
            await log_event(
                "❌ إعادة توليد فشلت",
                f"**المستخدم:** {log_user(interaction)}\n**الخطأ:** {str(e)[:800]}",
                0xE74C3C,
            )
            await interaction.followup.send(embed=ui.failed_embed())

    @discord.ui.button(
        label="تعديل",
        style=discord.ButtonStyle.primary,
        custom_id="edit_result",
    )
    async def edit_result(self, interaction: discord.Interaction, button):
        data = bot.edit_cache.get(interaction.message.id)
        if not data or "result" not in data:
            await interaction.response.send_message(
                embed=ui.error_embed("انتهت الصلاحية", "النتيجة دي قدمت — ابدأ طلب جديد."),
                ephemeral=True,
            )
            return
        await interaction.response.send_modal(EditModal(interaction.message.id))


# ===============================================================
#  التعليمي
# ===============================================================
def tutorial_embed() -> discord.Embed:
    return ui.guide_embed("home")


# ===============================================================
#  أمر البانل (للمشرفين)
# ===============================================================
@app_commands.command(name="panel", description="انشر بانل البوت (مشرفين فقط)")
async def panel_command(interaction: discord.Interaction):
    if not interaction.user.guild_permissions.administrator:
        await interaction.response.send_message(embed=ui.admin_only_embed(), ephemeral=True)
        return

    guild = interaction.guild
    channel = bot.get_channel(config.INTRO_CHANNEL_ID)
    if channel is None:
        await interaction.response.send_message(
            embed=ui.error_embed("الإعداد ناقص", "روم اللوحة مش متظبط — راجع `INTRO_CHANNEL_ID`."),
            ephemeral=True,
        )
        return

    bot_name = getattr(getattr(guild, "me", None), "display_name", "مصمم السكنات")
    embed = ui.home_embed(bot_name)

    # صورة البانر الكبيرة (لو ملف panel_banner.jpg موجود جنب البوت)
    banner_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "panel_banner.jpg")
    if os.path.exists(banner_path):
        banner = discord.File(banner_path, filename="panel_banner.jpg")
        embed.set_image(url="attachment://panel_banner.jpg")
        await channel.send(embed=embed, view=PanelView(), file=banner)
    else:
        await channel.send(embed=embed, view=PanelView())
    await interaction.response.send_message("تم نشر اللوحة الرئيسية.", ephemeral=True)


def _dff_summary(report: dict) -> str:
    name = discord.utils.escape_markdown(str(report["texture"])[:80])
    return (f"خامة: `{name}` · رؤوس: {report['vertices']} · مثلثات: {report['triangles']}\n"
            f"رؤوس UV خارج 0–1: {report['uv_outside_vertices']} · "
            f"الصورة: {report['image_width']}×{report['image_height']}\n"
            "المعاينة ثابتة تقريبية؛ UV الملتف يكرر الخامة. لا تشمل الأنيميشن أو إضاءة اللعبة. تأكد يدويًا من تطابق الخامة مع DFF.")


async def _send_dff_report(interaction, report, views, uv, title):
    summary = discord.Embed(title=f"فحص DFF — {title}", description=_dff_summary(report), color=ui.PURPLE)
    summary.set_image(url="attachment://dff_views.png")
    atlas = discord.Embed(title="شبكة UV على الخامة", description="الخطوط الخضراء توضح المثلثات؛ لا تثبت جودة التصميم أو توافق الخامة تلقائيًا.", color=ui.PURPLE)
    atlas.set_image(url="attachment://uv_map.png")
    await interaction.followup.send(embeds=[summary, atlas], files=[
        discord.File(io.BytesIO(views), filename="dff_views.png"),
        discord.File(io.BytesIO(uv), filename="uv_map.png")], allowed_mentions=discord.AllowedMentions.none())


@app_commands.command(name="inspect_dff", description="افحص DFF وخامة واعرض المجسم وشبكة UV")
@app_commands.describe(dff="ملف DFF للشخصية", texture="صورة خامة الشخصية PNG أو JPG")
async def inspect_dff_command(interaction: discord.Interaction, dff: discord.Attachment, texture: discord.Attachment):
    if not can_use(interaction):
        await not_allowed(interaction)
        return
    if not dff.filename.lower().endswith('.dff') or dff.size <= 0 or dff.size > dff_preview.MAX_DFF_BYTES:
        await interaction.response.send_message("أرفق ملف DFF لا يزيد عن 4MB.", ephemeral=True)
        return
    if not texture.content_type or not texture.content_type.startswith('image/') or texture.size > ai.MAX_IMAGE_BYTES:
        await interaction.response.send_message("أرفق صورة خامة لا تزيد عن 12MB.", ephemeral=True)
        return
    bot.touch(interaction.channel_id)
    await interaction.response.defer(thinking=True)
    loader = Loader(interaction, "فحص المجسم وUV…")
    try:
        await loader.start()
        dff_bytes, texture_bytes = await dff.read(), await texture.read()
        report, views, uv = await perf.run_heavy(dff_preview.inspect_and_render, dff_bytes, texture_bytes)
        await loader.dismiss()
        await _send_dff_report(interaction, report, views, uv, "قبل أي تعديل")
    except dff_preview.PreviewError as exc:
        await loader.dismiss()
        await interaction.followup.send(f"⚠️ {exc}", ephemeral=True)
    except Exception:
        await loader.dismiss()
        await interaction.followup.send("تعذر فحص الملف. تحقق من DFF والخامة وحاول مجددًا.", ephemeral=True)


# ===============================================================
#  أمر /edit — كل النتائج الناجحة من غير ذكر أسماء الموديلات
# ===============================================================
@app_commands.command(name="edit", description="تعديل السكن من وصف مكتوب")
@app_commands.describe(
    prompt="وصف التعديل (مثلاً: خلي البدلة بيضا مش سودا)",
    image="الصورة الأساسية (إجباري)",
    reference="صورة مرجعية إضافية (اختياري)",
    mask="اختياري: أبيض للتعديل وأسود للحماية، بنفس أبعاد السكن",
    dff="ملف DFF للشخصية: فحص ومعاينات قبل وبعد التعديل (اختياري)",
)
async def edit_command(
    interaction: discord.Interaction,
    prompt: str,
    image: discord.Attachment,
    reference: discord.Attachment | None = None,
    mask: discord.Attachment | None = None,
    dff: discord.Attachment | None = None,
):
    if not can_use(interaction):
        await not_allowed(interaction)
        return

    if not image.content_type or not image.content_type.startswith("image/"):
        await interaction.response.send_message(embed=ui.need_image_embed(), ephemeral=True)
        return

    if reference and (
        not reference.content_type or not reference.content_type.startswith("image/")
    ):
        await interaction.response.send_message(embed=ui.need_image_embed("صورة مرجعية"), ephemeral=True)
        return

    for attachment in (image, reference, mask):
        if attachment and (attachment.size > ai.MAX_IMAGE_BYTES or not attachment.content_type or not attachment.content_type.startswith("image/")):
            await interaction.response.send_message("كل المرفقات لازم تكون صور ثابتة وأقل من 12MB.", ephemeral=True)
            return

    if dff and (not dff.filename.lower().endswith(".dff") or dff.size > dff_preview.MAX_DFF_BYTES or dff.size <= 0):
        await interaction.response.send_message("أرفق ملف DFF لا يزيد عن 4MB.", ephemeral=True)
        return

    bot.touch(interaction.channel_id)
    await interaction.response.defer(thinking=True)

    await log_event(
        "🎨 أمر /edit",
        f"**المستخدم:** {log_user(interaction)}\n**الوصف:** {prompt[:500]}",
        0x3498DB,
    )

    loader = Loader(interaction, "تعديل السكن…")
    try:
        img_bytes = await image.read()
        ref_bytes = await reference.read() if reference else None
        mask_bytes = await mask.read() if mask else None
        dff_bytes = await dff.read() if dff else None

        # كل الموديلات — نرجع كل النتائج الناجحة (من غير أسماء الموديلات)
        await loader.start()
        if dff_bytes:
            report, before, uv = await perf.run_heavy(dff_preview.inspect_and_render, dff_bytes, img_bytes)
            await _send_dff_report(interaction, report, before, uv, "قبل التعديل")
        results, enhanced, gemini_err = await perf.run_ai(
            ai.generate_all_models, prompt, img_bytes, ref_bytes, None, mask_bytes
        )
        await loader.dismiss()
        await _send_multi_results(
            interaction, prompt, img_bytes, ref_bytes, results, enhanced, gemini_err, mask_bytes, dff_bytes
        )
    except ValueError as e:
        await loader.dismiss()
        await interaction.followup.send(f"⚠️ {e}", ephemeral=True)
    except Exception as e:
        await loader.dismiss()
        await log_event(
            "❌ التصميم فشل",
            f"**المستخدم:** {log_user(interaction)}\n**الخطأ:** {str(e)[:1000]}",
            0xE74C3C,
        )
        await interaction.followup.send(embed=ui.failed_embed())


async def _send_multi_results(
    interaction: discord.Interaction,
    prompt: str,
    img_bytes: bytes,
    ref_bytes: bytes | None,
    results,
    enhanced: bool = False,
    gemini_err: str = "",
    mask_bytes: bytes | None = None,
    dff_bytes: bytes | None = None,
):
    """يعرض كل النتائج الناجحة من غير ذكر أسماء الموديلات، والأخطاء تتروح للوغ"""
    ok = [r for r in results if r[1] is not None]
    failed = [r for r in results if r[1] is None]

    # نعلّم في اللوغ لو الوصف اتحسّن/اتترجم ولا لأ + السبب الحقيقي
    if not enhanced:
        reason = gemini_err or "السبب مش معروف"
        await log_event(
            "🌐 الوصف ما اتحوّلتش لإنجليزي (Gemini مش شغال)",
            f"**المستخدم:** {log_user(interaction)}\n**السبب:** {reason}",
            0xE67E22,
        )

    # أي موديل فشل → يسجل في اللوغ مع السبب (من غير ما يشوفه المستخدم)
    if failed:
        await log_event(
            "⚠️ موديلات فشلت في /edit",
            f"**المستخدم:** {log_user(interaction)}\n**الوصف:** {prompt[:300]}\n\n"
            + "\n".join(f"• **{n}**: {e}" for n, _, e in failed),
            0xE67E22,
        )

    if not ok:
        await interaction.followup.send(embed=ui.all_failed_embed())
        return

    await log_event(
        "✅ التصميم نجح", f"**المستخدم:** {log_user(interaction)}\n**نتائج:** {len(ok)}", 0x2ECC71
    )
    # Separate message/view per candidate: تعديل and إعادة act on THAT result.
    for i, (_, data, _) in enumerate(ok, 1):
        filename = f"result_{i}.png"
        embed = ui.result_embed(i, len(ok), prompt)
        embed.set_image(url=f"attachment://{filename}")
        embeds = [embed]
        files = [discord.File(io.BytesIO(data), filename=filename)]
        if dff_bytes:
            try:
                report, views, uv_after = await perf.run_heavy(dff_preview.inspect_and_render, dff_bytes, data)
                files.append(discord.File(io.BytesIO(views), filename="preview.png"))
                preview = discord.Embed(title="معاينة ثابتة بعد التعديل", description=_dff_summary(report), color=ui.PURPLE)
                preview.set_image(url="attachment://preview.png")
                embeds.append(preview)
                files.append(discord.File(io.BytesIO(uv_after), filename="uv_after.png"))
                uv_embed = discord.Embed(title="شبكة UV بعد التعديل", description="للمراجعة البصرية فقط؛ الشبكة لا تؤكد سلامة التصميم.", color=ui.PURPLE)
                uv_embed.set_image(url="attachment://uv_after.png")
                embeds.append(uv_embed)
                embed.set_footer(text="معاينة تقريبية ثابتة؛ ليست اختبارًا داخل MTA.")
            except Exception:
                embed.set_footer(text="تعذرت معاينة هذه النتيجة؛ لم تُفحص على المجسم.")
        else:
            embed.set_footer(text="بدون DFF لم تُفحص النتيجة على المجسم. أرفقه في /edit.")
        msg = await interaction.followup.send(files=files, embeds=embeds, view=RetryView(), allowed_mentions=discord.AllowedMentions.none())
        bot.edit_cache[msg.id] = {
            "prompt": prompt, "image": img_bytes, "ref": ref_bytes, "mask": mask_bytes,
            "dff": dff_bytes, "result": data, "channel_id": interaction.channel_id,
        }



async def _send_compare_results(interaction: discord.Interaction, prompt: str, results):
    """يعرض نتائج كل الموديلات جنب بعض بأسمائها (للمقارنة — وضع /test)"""
    files = []
    embeds = []

    ok = [r for r in results if r[1] is not None]
    failed = [r for r in results if r[1] is None]

    for i, (name, data, err) in enumerate(ok):
        f = discord.File(io.BytesIO(data), filename=f"cmp_{i}.png")
        files.append(f)
        ce = discord.Embed(title=name, color=ui.PURPLE)
        ce.set_author(name=f"{ui.BRAND} — TEST")
        ce.set_image(url=f"attachment://cmp_{i}.png")
        embeds.append(ce)

    if failed:
        fl = discord.Embed(
            title="موديلات فشلت",
            description="\n".join(f"**{n}**:\n{ai.humanize_error(e)}" for n, _, e in failed),
            color=ui.NOTICE,
        )
        embeds.append(fl)

    await log_event(
        "🔬 مقارنة الموديلات (أدمن /test)",
        f"**المستخدم:** {log_user(interaction)}\n**الوصف:** {prompt[:300]}\n"
        f"**نجح:** {len(ok)} | **فشل:** {len(failed)}",
        0x9B59B6,
    )

    await interaction.followup.send(
        content=f"**مقارنة الموديلات** — {prompt[:200]}",
        files=files,
        embeds=embeds,
    )


# ===============================================================
#  أمر /test — اختبار كل الموديلات بأسمائها (مشرفين فقط)
# ===============================================================
@app_commands.command(name="test", description="اختبار كل الموديلات بأسمائها (مشرفين فقط)")
@app_commands.describe(
    prompt="وصف التعديل",
    image="الصورة الأساسية (إجباري)",
    reference="صورة مرجعية إضافية (اختياري)",
)
async def test_command(
    interaction: discord.Interaction,
    prompt: str,
    image: discord.Attachment,
    reference: discord.Attachment | None = None,
):
    if not interaction.user.guild_permissions.administrator:
        await interaction.response.send_message(embed=ui.admin_only_embed(), ephemeral=True)
        return

    if not image.content_type or not image.content_type.startswith("image/"):
        await interaction.response.send_message(embed=ui.need_image_embed(), ephemeral=True)
        return

    if reference and (
        not reference.content_type or not reference.content_type.startswith("image/")
    ):
        await interaction.response.send_message(embed=ui.need_image_embed("صورة مرجعية"), ephemeral=True)
        return

    bot.touch(interaction.channel_id)
    await interaction.response.defer(thinking=True)

    await log_event(
        "🧪 أمر /test",
        f"**المستخدم:** {log_user(interaction)}\n**الوصف:** {prompt[:500]}",
        0x9B59B6,
    )

    loader = Loader(interaction, "اختبار الموديلات…")
    try:
        img_bytes = await image.read()
        ref_bytes = await reference.read() if reference else None
        await loader.start()
        results, _, _ = await perf.run_ai(
            ai.generate_all_models, prompt, img_bytes, ref_bytes, None
        )
        await loader.dismiss()
        await _send_compare_results(interaction, prompt, results)
    except Exception as e:
        await loader.dismiss()
        await log_event(
            "❌ اختبار الموديلات فشل",
            f"**المستخدم:** {log_user(interaction)}\n**الخطأ:** {str(e)[:1000]}",
            0xE74C3C,
        )
        await interaction.followup.send(embed=ui.failed_embed())


# ===============================================================
#  أمر /recolor
# ===============================================================
@app_commands.command(name="recolor", description="غيّر لون منطقة بدقة")
@app_commands.describe(
    texture="التكستشر (صورة)",
    target1="اللون الجديد (اللي هيتحول ليه) — white, red, #ffffff...",
    target2="اللون الأصلي (اللي هيتغير) — black, navy, #000000...",
    tolerance="مدى تقبل اختلاف اللون (افتراضي 70)",
)
async def recolor_command(
    interaction: discord.Interaction,
    texture: discord.Attachment,
    target1: str,
    target2: str,
    tolerance: int = 70,
):
    if not can_use(interaction):
        await not_allowed(interaction)
        return

    if not texture.content_type or not texture.content_type.startswith("image/"):
        await interaction.response.send_message(embed=ui.need_image_embed(), ephemeral=True)
        return

    if ai.parse_color(target1) is None:
        await interaction.response.send_message(
            embed=ui.error_embed("لون غير مفهوم", f"اللون `{target1}` مش مفهوم.",
                                 "استخدم اسم زي `red` أو hex زي `#FF0000`."),
            ephemeral=True,
        )
        return
    if ai.parse_color(target2) is None:
        await interaction.response.send_message(
            embed=ui.error_embed("لون غير مفهوم", f"اللون `{target2}` مش مفهوم.",
                                 "استخدم اسم زي `black` أو hex زي `#000000`."),
            ephemeral=True,
        )
        return

    bot.touch(interaction.channel_id)
    await interaction.response.defer(thinking=True)

    await log_event(
        "🎨 أمر /recolor",
        f"**المستخدم:** {log_user(interaction)}\n"
        f"**من:** {target2} → **إلى:** {target1}",
        0x9B59B6,
    )

    loader = Loader(interaction, "تبديل الألوان…")
    await loader.start()

    try:
        img_bytes = await texture.read()
        result = await perf.run_heavy(ai.recolor, img_bytes, target1, target2, tolerance)
    except Exception as e:
        await loader.dismiss()
        await log_event(
            "❌ تغيير اللون فشل",
            f"**المستخدم:** {log_user(interaction)}\n**الخطأ:** {str(e)[:800]}",
            0xE74C3C,
        )
        await interaction.followup.send(embed=ui.failed_embed())
        return

    path = ai.save_texture(result, "/tmp/recolored.png")

    embed = ui.simple_result(
        "RECOLOR", "تم تغيير اللون",
        [f"**من:** {target2}", f"**إلى:** {target1}"],
        "التفاصيل والخامة محفوظة",
    )

    file = discord.File(path, filename="recolored.png")
    embed.set_image(url="attachment://recolored.png")

    await loader.finish(embed=embed, files=[file])


# ===============================================================
#  أمر /skin — تغيير لون البشرة باحترافية (من غير AI — سريع ومضمون)
# ===============================================================
SKIN_COVERAGE_LABELS = {"balanced": "🤖 متوازنة", "wide": "💪 واسعة", "narrow": "🎯 ضيقة"}

_SKIN_TONE_CHOICES = (
    [app_commands.Choice(name=label, value=vid) for vid, label, _ in skin.TONES]
    if SKIN_AVAILABLE else
    [app_commands.Choice(name="⚠️ موديول البشرة مش شغال", value="unavailable")]
)


@app_commands.command(name="skin", description="تغيير لون البشرة (12 لون + مخصص)")
@app_commands.describe(
    texture="التكستشر اللي فيه البشرة (PNG)",
    tone="اختار لون البشرة الجديد من القايمة",
    custom="لو عايز لون مش في القايمة اكتبه هنا: #C68642 (اختياري)",
    strength="قوة التغيير % — 100 = تغيير كامل (اختياري)",
    coverage="التغطية: متوازنة / واسعة للأطراف العنيدة / ضيقة للدقة (اختياري)",
)
@app_commands.choices(tone=_SKIN_TONE_CHOICES)
@app_commands.choices(coverage=[
    app_commands.Choice(name="🤖 متوازنة (موصى به)", value="balanced"),
    app_commands.Choice(name="💪 واسعة (للأطراف العنيدة)", value="wide"),
    app_commands.Choice(name="🎯 ضيقة (دقة قصوى)", value="narrow"),
])
async def skin_command(
    interaction: discord.Interaction,
    texture: discord.Attachment,
    tone: str,
    custom: str | None = None,
    strength: app_commands.Range[int, 10, 100] = 100,
    coverage: str = "balanced",
):
    if not SKIN_AVAILABLE:
        await interaction.response.send_message(
            embed=ui.error_embed(
                "موديول البشرة واقع",
                "غالباً مكتبة `numpy` ناقصة — ضيفها في Additional Packages واعمل Restart.",
                f"`{SKIN_ERROR[:200]}`",
            ),
            ephemeral=True,
        )
        return

    if not can_use(interaction):
        await not_allowed(interaction)
        return

    if not texture.content_type or not texture.content_type.startswith("image/"):
        await interaction.response.send_message(embed=ui.need_image_embed(), ephemeral=True)
        return

    coverage_label = SKIN_COVERAGE_LABELS.get(coverage, SKIN_COVERAGE_LABELS["balanced"])
    if coverage not in SKIN_COVERAGE_LABELS:
        coverage = "balanced"

    # تحديد اللون المستهدف (المخصص يغلب على الاختيار)
    if custom:
        target_rgb = ai.parse_color(custom)
        if target_rgb is None:
            await interaction.response.send_message(
                embed=ui.error_embed("لون غير مفهوم", f"اللون `{custom}` مش مفهوم.",
                                     "استخدم hex زي `#C68642`."),
                ephemeral=True,
            )
            return
        tone_label = f"مخصص `{custom}`"
    else:
        if tone == "custom":
            await interaction.response.send_message(
                embed=ui.error_embed("لون مخصص ناقص", "اخترت «لون مخصص» — اكتب اللون في خانة `custom`.",
                                     "مثال: `#C68642`"),
                ephemeral=True,
            )
            return
        try:
            tone_label, hx = skin.tone_by_id(tone)
        except ValueError:
            await interaction.response.send_message(embed=ui.error_embed("لون غير معروف", "اختار لون من القايمة."), ephemeral=True)
            return
        target_rgb = skin.hex_to_rgb(hx)

    bot.touch(interaction.channel_id)
    await interaction.response.defer(thinking=True)

    await log_event(
        "🎭 أمر /skin",
        f"**المستخدم:** {log_user(interaction)}\n**اللون:** {tone_label}\n"
        f"**الشدة:** {strength}% — **التغطية:** {coverage_label}",
        0xE67E22,
    )

    loader = Loader(interaction, "تغيير لون البشرة…")
    await loader.start()

    try:
        img_bytes = await texture.read()
        result, pct = await perf.run_heavy(
            skin.change_skin_tone, img_bytes, target_rgb, strength, coverage
        )
    except ValueError as e:
        # مفيش بشرة مكتشفة — رسالة لطيفة للمستخدم (مش خطأ تقني)
        await loader.dismiss()
        await interaction.followup.send(embed=ui.error_embed("تعذر التنفيذ", f"{e}"))
        return
    except Exception as e:
        await loader.dismiss()
        await log_event(
            "❌ تغيير لون البشرة فشل",
            f"**المستخدم:** {log_user(interaction)}\n**الخطأ:** {str(e)[:800]}",
            0xE74C3C,
        )
        await interaction.followup.send(embed=ui.failed_embed())
        return

    with open("/tmp/skin_result.png", "wb") as f:
        f.write(result)
    with open("/tmp/skin_swatch.png", "wb") as f:
        f.write(skin.make_swatch(target_rgb))

    embed = ui.simple_result(
        "SKIN", "تم تغيير لون البشرة",
        [f"**اللون:** {tone_label}",
         f"**الشدة:** {strength}% · **التغطية:** {coverage_label}",
         f"**البشرة المكتشفة:** {pct}%"],
        "العيون والأسنان والشعر محميين تلقائياً",
    )
    if pct < 3.0:
        embed.add_field(
            name="ملاحظة",
            value="البشرة المكتشفة قليلة — اتأكد إن الصورة فيها وش أو إيدين واضحين.",
            inline=False,
        )

    file = discord.File("/tmp/skin_result.png", filename="skin_result.png")
    swatch = discord.File("/tmp/skin_swatch.png", filename="skin_swatch.png")
    embed.set_image(url="attachment://skin_result.png")
    embed.set_thumbnail(url="attachment://skin_swatch.png")

    await loader.finish(embed=embed, files=[file, swatch])

    await log_event(
        "✅ تغيير لون البشرة نجح",
        f"**المستخدم:** {log_user(interaction)}\n**اللون:** {tone_label} — **البشرة:** {pct}%",
        0x2ECC71,
    )


# ===============================================================
#  أمر /random — عجلة الحظ 🎰
# ===============================================================
@app_commands.command(name="random", description="سكن عشوائي بضغطة واحدة")
@app_commands.describe(
    texture="التكستشر (PNG)",
    نوع="إيه اللي يبقى عشوائي؟ البشرة / اللبس / كله",
)
@app_commands.choices(نوع=[
    app_commands.Choice(name="كله عشوائي", value="all"),
    app_commands.Choice(name="البشرة بس", value="skin"),
    app_commands.Choice(name="اللبس بس", value="outfit"),
])
async def random_command(
    interaction: discord.Interaction,
    texture: discord.Attachment,
    نوع: str = "all",
):
    if not SKIN_AVAILABLE:
        await interaction.response.send_message(
            embed=ui.error_embed("موديول البشرة واقع", f"`{SKIN_ERROR[:200]}`"),
            ephemeral=True,
        )
        return

    if not can_use(interaction):
        await not_allowed(interaction)
        return

    if not texture.content_type or not texture.content_type.startswith("image/"):
        await interaction.response.send_message(embed=ui.need_image_embed(), ephemeral=True)
        return

    if نوع not in ("all", "skin", "outfit"):
        نوع = "all"

    bot.touch(interaction.channel_id)
    await interaction.response.defer(thinking=True)

    await log_event(
        "🎰 أمر /random",
        f"**المستخدم:** {log_user(interaction)}\n**النوع:** {نوع}",
        0xF39C12,
    )

    loader = Loader(interaction, "نتيجة عشوائية…")
    await loader.start()

    try:
        img_bytes = await texture.read()

        def _work():
            data = img_bytes
            notes = []
            if نوع in ("all", "outfit"):
                data, deg = tools.randomize_outfit(data)
                notes.append(f"اللبس: إزاحة لون {deg}°")
            if نوع in ("all", "skin"):
                pool = [t for t in skin.TONES if t[0] != "custom"]
                _vid, label, hx = random.choice(pool)
                data, pct = skin.change_skin_tone(data, skin.hex_to_rgb(hx), 100, "balanced")
                notes.append(f"البشرة: {label} (مكتشفة {pct}%)")
            return data, notes

        result, notes = await perf.run_heavy(_work)
    except ValueError as e:
        await loader.dismiss()
        await interaction.followup.send(embed=ui.error_embed("تعذر التنفيذ", f"{e}"))
        return
    except Exception as e:
        await loader.dismiss()
        await log_event(
            "❌ عجلة الحظ فشلت",
            f"**المستخدم:** {log_user(interaction)}\n**الخطأ:** {str(e)[:800]}",
            0xE74C3C,
        )
        await interaction.followup.send(embed=ui.failed_embed())
        return

    with open("/tmp/random_result.png", "wb") as f:
        f.write(result)

    embed = ui.simple_result("RANDOM", "نتيجة عشوائية", notes, "جرّب تاني لحظ مختلف")

    file = discord.File("/tmp/random_result.png", filename="random_result.png")
    embed.set_image(url="attachment://random_result.png")

    await loader.finish(embed=embed, files=[file])

    await log_event(
        "✅ عجلة الحظ نجحت",
        f"**المستخدم:** {log_user(interaction)}\n" + "\n".join(notes),
        0x2ECC71,
    )


# ===============================================================
#  أمر /compare — قبل/بعد 🆚 (محلي وسريع)
# ===============================================================
@app_commands.command(name="compare", description="مقارنة قبل/بعد")
@app_commands.describe(
    before="الصورة الأصلية (قبل)",
    after="الصورة الجديدة (بعد)",
    layout="الاتجاه: جنب بعض ولا فوق بعض",
)
@app_commands.choices(layout=[
    app_commands.Choice(name="جنب بعض", value="horizontal"),
    app_commands.Choice(name="فوق بعض", value="vertical"),
])
async def compare_command(
    interaction: discord.Interaction,
    before: discord.Attachment,
    after: discord.Attachment,
    layout: str = "horizontal",
):
    if not can_use(interaction):
        await not_allowed(interaction)
        return

    for att in (before, after):
        if not att.content_type or not att.content_type.startswith("image/"):
            await interaction.response.send_message(embed=ui.need_image_embed("صورتين"), ephemeral=True)
            return

    if layout not in ("horizontal", "vertical"):
        layout = "horizontal"

    bot.touch(interaction.channel_id)
    await interaction.response.defer(thinking=True)

    try:
        b1 = await before.read()
        b2 = await after.read()
        result = await perf.run_heavy(tools.compare_collage, b1, b2, layout)
    except Exception as e:
        await interaction.followup.send(embed=ui.failed_embed())
        return

    with open("/tmp/compare.png", "wb") as f:
        f.write(result)

    sides = "**قبل** → **بعد**" if layout == "horizontal" else "**قبل** ↓ **بعد**"
    embed = ui.simple_result("COMPARE", "قبل / بعد", [sides], "الترتيب: قبل ثم بعد")
    file = discord.File("/tmp/compare.png", filename="compare.png")
    embed.set_image(url="attachment://compare.png")

    await interaction.followup.send(embed=embed, file=file)

    await log_event(
        "🆚 أمر /compare",
        f"**المستخدم:** {log_user(interaction)}",
        0x3498DB,
    )


# ===============================================================
#  أمر /upscale — تكبير بجودة 🔍 (محلي وسريع)
# ===============================================================
@app_commands.command(name="upscale", description="تكبير التكستشر 2x/4x بجودة عالية")
@app_commands.describe(
    texture="التكستشر (PNG)",
    scale="قوة التكبير",
)
@app_commands.choices(scale=[
    app_commands.Choice(name="2x (موصى به)", value="2"),
    app_commands.Choice(name="4x (للصور الصغيرة)", value="4"),
])
async def upscale_command(
    interaction: discord.Interaction,
    texture: discord.Attachment,
    scale: str = "2",
):
    if not can_use(interaction):
        await not_allowed(interaction)
        return

    if not texture.content_type or not texture.content_type.startswith("image/"):
        await interaction.response.send_message(embed=ui.need_image_embed(), ephemeral=True)
        return

    mult = 4 if scale == "4" else 2

    bot.touch(interaction.channel_id)
    await interaction.response.defer(thinking=True)

    await log_event(
        "🔍 أمر /upscale",
        f"**المستخدم:** {log_user(interaction)}\n**التكبير:** {mult}x",
        0x3498DB,
    )

    loader = Loader(interaction, "تكبير الصورة…")
    await loader.start()

    try:
        img_bytes = await texture.read()

        def _work():
            from PIL import Image as _Image
            import io as _io
            w1, h1 = _Image.open(_io.BytesIO(img_bytes)).size
            out = tools.upscale_image(img_bytes, mult)
            w2, h2 = _Image.open(_io.BytesIO(out)).size
            return out, (w1, h1), (w2, h2)

        result, (w1, h1), (w2, h2) = await perf.run_heavy(_work)
    except Exception as e:
        await loader.dismiss()
        await interaction.followup.send(embed=ui.failed_embed())
        return

    size_mb = len(result) / 1024 / 1024
    if len(result) > 7_500_000:
        await loader.dismiss()
        await interaction.followup.send(
            embed=ui.error_embed(
                "النتيجة كبيرة أوي",
                f"الحجم {size_mb:.1f} ميجا وحد الديسكورد 8 ميجا.",
                "جرّب تكبير **2x** بدل 4x.",
            )
        )
        return

    with open("/tmp/upscaled.png", "wb") as f:
        f.write(result)

    embed = ui.simple_result(
        "UPSCALE", "تم التكبير",
        [f"من **{w1}×{h1}** إلى **{w2}×{h2}** ({mult}x)",
         f"الحجم: {size_mb:.1f} ميجا"],
        "الشفافية محفوظة",
    )

    file = discord.File("/tmp/upscaled.png", filename="upscaled.png")
    embed.set_image(url="attachment://upscaled.png")

    await loader.finish(embed=embed, files=[file])

    await log_event(
        "✅ تكبير نجح",
        f"**المستخدم:** {log_user(interaction)}\n**من:** {w1}×{h1} → **إلى:** {w2}×{h2}",
        0x2ECC71,
    )


# ===============================================================
#  أمر /help
# ===============================================================
@app_commands.command(name="help", description="مركز الأوامر وطريقة الاستخدام")
async def help_command(interaction: discord.Interaction):
    await interaction.response.send_message(embed=tutorial_embed(), view=ui.GuideView())


@app_commands.command(name="status", description="حالة المزوّدات والمفاتيح (مشرفين فقط)")
async def status_command(interaction: discord.Interaction):
    if not interaction.user.guild_permissions.administrator:
        await interaction.response.send_message(embed=ui.admin_only_embed(), ephemeral=True)
        return

    # حجز فوري للتفاعل: يحمي من 10062 لو الاستضافة بطيئة لحظياً
    try:
        await interaction.response.defer(ephemeral=True)
    except discord.NotFound:
        return  # انتهت صلاحية التفاعل قبل الرد — مفيش حاجة نعملها

    lines = []
    keys = config.get_pollinations_keys()
    if keys:
        for i, k in enumerate(keys, 1):
            lines.append(f"• مفتاح Pollinations #{i}: `...{k[-4:]}`")
    else:
        lines.append("• Pollinations: ❌ مفيش مفاتيح")

    if config.CLOUDFLARE_API_TOKEN and config.CLOUDFLARE_ACCOUNT_ID:
        lines.append("• Cloudflare: ✅ متصل")
    else:
        lines.append("• Cloudflare: ❌ مش متصل")

    if config.get_hf_spaces():
        lines.append(f"• HF Space: ✅ `{', '.join(config.get_hf_spaces())}`")
    else:
        lines.append("• HF Space: ❌ مش مضبوط")

    if config.GEMINI_API_KEY:
        lines.append(f"• Gemini (تحسين الوصف): ✅ `{', '.join(config.get_gemini_models())}`")
    else:
        lines.append("• Gemini (تحسين الوصف): ❌ مش متصل")

    lines.append("• Leonardo ($5 هدية): ✅ متصل" if config.LEONARDO_API_KEY else "• Leonardo ($5 هدية): ❌ (اختياري)")
    lines.append("• Together (Kontext): ✅ متصل" if config.TOGETHER_API_KEY else "• Together (Kontext): ❌ (اختياري)")
    lines.append("• WaveSpeed (Seedream): ✅ متصل" if config.WAVESPEED_API_KEY else "• WaveSpeed (Seedream): ❌ (اختياري)")

    cpu = perf.snapshot()
    if cpu["enabled"]:
        lines.append(
            f"• المعالج الآن: **{cpu['cpu_now']}%** (سقف {cpu['cpu_limit']:.0f}%)"
            f" · أعلى قمة: {cpu['cpu_peak']}%"
        )
        lines.append(
            f"• عمليات تقيلة: {cpu['heavy_runs']} (متوسط {cpu['heavy_avg_s']}ث)"
            f" · مرات استنى: {cpu['waits']}"
        )
        lines.append(f"• AI بالتوازي: {cpu['ai_parallel']} · ميزانية الوقت: {cpu['ai_budget']}ث")
    elif not perf.CPU_GUARD:
        lines.append("• حماية المعالج: ⚠️ متوقفة (CPU_GUARD=0)")
    else:
        lines.append("• حماية المعالج: ⚠️ من غير قياس (psutil مش متثبتة)")

    if SKIN_AVAILABLE:
        lines.append("• تغيير البشرة (/skin): ✅ شغال")
    else:
        lines.append(f"• تغيير البشرة (/skin): ❌ `{SKIN_ERROR[:100]}`")

    embed = discord.Embed(
        title="حالة المزوّدات",
        description="\n".join(lines),
        color=ui.PURPLE,
    )
    embed.set_author(name=f"{ui.BRAND} — ADMIN")
    embed.set_footer(text="الترتيب: Pollinations → dev → HF → Leonardo → Kontext → Seedream → klein")
    try:
        await interaction.followup.send(embed=embed, ephemeral=True)
    except discord.NotFound:
        pass  # التفاعل انتهى أثناء البناء — مش مستاهل traceback


if __name__ == "__main__":
    missing = config.check_config()
    if missing:
        print("❌ في إعدادات ناقصة في ملف .env:")
        for m in missing:
            print(f"   - {m}")
        print("\nاقرا README.md عشان تعرف تجيب المفاتيح منين.")
        exit(1)

    bot.run(config.DISCORD_TOKEN)
