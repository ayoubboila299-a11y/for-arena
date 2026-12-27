"""
Discord skin-design bot.

Usage in Discord:
    /skin id:173 prompt:man in black balaclava and brown bowler hat, black turtleneck, brown harness
    /skin id:173 image:<upload the design you want> prompt:<optional extra notes>
    /skin id:158 source:fpbot

Outputs: turntable GIF (3D preview), design texture PNG, sheet PNG and the
finished {model}.txd ready to drop into your GTA SA / SA-MP files.

Free AI only (see ai_backends.py): Hugging Face (free token) -> Cloudflare
Workers AI (free) -> Gradio FLUX Kontext space (keyless) -> Pollinations.
Set keys in .env (copy .env.example). Without any key the bot still runs via
the keyless spaces/Pollinations chain.
"""
import asyncio
import io
import os
import traceback

import discord
from discord import app_commands
from PIL import Image

import ai_backends
import skinengine
import sources

HERE = os.path.dirname(os.path.abspath(__file__))


def load_env(path=None):
    path = path or os.path.join(HERE, '.env')
    if not os.path.exists(path):
        return
    for line in open(path, encoding='utf-8'):
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        k, v = line.split('=', 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env()
TOKEN = os.environ.get('DISCORD_TOKEN', '').strip()
if not TOKEN:
    raise SystemExit('DISCORD_TOKEN is empty — copy .env.example to .env and put your bot token there.')

with open(os.path.join(HERE, 'template144.bin'), 'rb') as f:
    TEMPLATE = f.read()[:144]

BACKEND = ai_backends.get_backend()

client = discord.Client(intents=discord.Intents.default())
tree = app_commands.CommandTree(client)


@client.event
async def on_ready():
    await tree.sync()
    print(f'Logged in as {client.user} | AI backends: {BACKEND.status()}', flush=True)


@tree.command(name='aistatus', description='Show which free AI backends are configured')
async def aistatus(interaction: discord.Interaction):
    names = BACKEND.status()
    txt = ('**AI backends (free chain, tried in order):**\n' +
           '\n'.join(f'• `{n}`' for n in names))
    if 'huggingface' not in names:
        txt += '\n\nنصيحة: أضف `HF_TOKEN` مجانًا من huggingface.co لتحصل على أفضل رسم تحريري.'
    await interaction.response.send_message(txt, ephemeral=True)


@tree.command(name='skin', description='صمّم سكن GTA SA من رقم السكن + وصف وصورة (اختياري)')
@app_commands.describe(
    id='رقم السكن من 0 إلى 311',
    prompt='وصف التصميم بالإنجليزية يعطي أفضل نتيجة، مثال: black balaclava, brown bowler hat, turtleneck, harness',
    image='صورة التصميم المطلوب (اختياري)',
    source='مصدر الملفات: kewka (افتراضي) أو fpbot أو owner/repo',
)
async def skin_cmd(interaction: discord.Interaction,
                   id: int,
                   prompt: str = None,
                   image: discord.Attachment = None, source: str = 'kewka'):
    await interaction.response.defer(thinking=True)
    if not (0 <= id <= 311):
        await interaction.followup.send('❌ رقم السكن لازم يكون بين 0 و 311.')
        return
    progress_msg = await interaction.followup.send('⏳ جاري العمل على السكن…')

    state = {'last': ''}

    async def progress(text):
        if text == state['last']:
            return
        state['last'] = text
        try:
            await progress_msg.edit(content=f'⏳ {text}')
        except Exception:
            pass

    try:
        idmap = await asyncio.to_thread(sources.get_idmap)
        model = idmap.get(id)
        if not model:
            await progress_msg.edit(content=f'❌ رقم السكن `{id}` غير موجود بالخريطة (المتاح 0..311).')
            return

        await progress(f'جلب ملفات الموديل `{model}` من GitHub…')
        dff, txd, used = await asyncio.to_thread(sources.get_skin_files, model, source or 'kewka')

        ref = None
        if image is not None:
            await progress('قراءة صورة المرجع…')
            raw = await image.read()
            ref = Image.open(io.BytesIO(raw)).convert('RGB')
            ref.thumbnail((1024, 1024))

        def run_pipeline():
            return skinengine.build_skin(
                dff, txd, BACKEND,
                user_prompt=prompt or '',
                ref_image=ref,
                template144=TEMPLATE,
                progress=lambda m: asyncio.run_coroutine_threadsafe(
                    progress(m), client.loop).result(timeout=30),
                model_name=model,
            )

        await progress(f'بناء السكن `{model}` (رسم القطع بالذكاء الاصطناعي + إسقاط على الـUV)…')
        result = await asyncio.to_thread(run_pipeline)
    except Exception as e:
        traceback.print_exc()
        await progress_msg.edit(content=f'❌ صار خطأ: `{e}`\nجرّب رقم سكن آخر أو مصدر آخر، أو شوف الكونسول للتفاصيل.')
        return

    # prepare attachments
    design_buf = io.BytesIO()
    result['design'].save(design_buf, format='PNG')
    design_buf.seek(0)
    sheet_buf = io.BytesIO()
    result['preview_sheet'].save(sheet_buf, format='PNG')
    sheet_buf.seek(0)

    files = [
        discord.File(io.BytesIO(result['preview_gif']), filename=f'{model}_preview.gif'),
        discord.File(sheet_buf, filename=f'{model}_preview.png'),
        discord.File(design_buf, filename=f'{model}_design_2048.png'),
        discord.File(io.BytesIO(result['txd']), filename=f'{model}.txd'),
        discord.File(io.BytesIO(result['txd_1024']), filename=f'{model}_1024.txd'),
    ]
    info = (f'✅ **خلص!** سكن `{model}` (ID {id}) — المصدر: {used}\n'
            f'الطريقة: {result["mode"]} | رسم ناجح: {result["edits_ok"]}/{result["edits_tot"]} قطعة\n'
            f'الملفات: معاينة GIF دوّارة + صورة المعاينة + التيكستشر PNG + `{model}.txd` (و1024)')
    try:
        await progress_msg.edit(content=info, attachments=files)
    except Exception:
        await interaction.followup.send(info, files=files)


if __name__ == '__main__':
    client.run(TOKEN)
