# بوت ديسكورد تصميم سكنات GTA SA 🎨

بوت يصمم أي سكن من **ID السكن (0–311)** + **وصف** و/أو **صورة مرجعية**،
ويعطيك: معاينة 3D دوّارة (GIF) + صورة معاينة + التيكستشر **PNG** + ملف **TXD** جاهز للعبة.

## كيف يشتغل؟ (نفس طريقة سكن 293 بالضبط)
1. يجيب ملفات السكن الأصلي `.dff/.txd` من GitHub.
2. يرندر قطع الموديل (رأس/جذع/ذراعين/أرجل — أمامي/خلفي/جانبي) على خلفية رمادية من التيكستشر الأصلي.
3. يرسم كل قطعة بالذكاء الاصطناعي **داخل السيليويت نفسه** (نفس الشكل والحجم والخلفية).
4. يسقط الرسومات على الـUV الأصلي بـ3D (أوزان حسب اتجاه السطح + محاذاة حافة بحافة)،
   ويحزم TXD بـDXT1 كامل الميبز.
5. يرندر معاينة أمامية/خلفية/جانبية + GIF دوّار.

## الذكاء الاصطناعي — مجاني 100% (مكس موديلات، بالترتيب)
| # | الموديل | شو يسوي | يحتاج مفتاح؟ |
|---|---------|---------|--------------|
| 1 | Gradio Space — FLUX.1-Kontext-dev | **رسم تحريري** (الأساسي — أثبت شغله) | مجاني — كوتا ZeroGPU يومية عبر `HF_TOKEN` |
| 2 | Pollinations — kontext legacy بدون مفتاح + gen edits بالمفتاح | **رسم تحريري** + توليد | بدون مفتاح / مفتاح مجاني اختياري |
| 3 | Cloudflare Workers AI — FLUX.2-klein-4b img2img (multipart) | **رسم تحريري** + توليد | حساب مجاني (10k neurons/يوم) |
| 4 | Hugging Face — SD3-medium | رسم تحريري (احتياطي أخير — حاليًا 402 billing) | يحتاج رصيد مدفوع |

البوت يجربهم بالترتيب تلقائيًا، ولو باك-إند فشل مرتين بيتخطى مؤقتًا (Circuit Breaker) عشان الكوتا اليومية لما تخلص ميضيعش وقت.
Kontext هو الأساسي (كوتاه بتتجدد يوميًا)، وPollinations legacy بيشتغل بدون مفتاح خالص كخط تاني حقيقي.

## الإعداد (مرة واحدة)

### 1) إنشاء بوت الديسكورد
1. ادخل [discord.com/developers/applications](https://discord.com/developers/applications) ← New Application.
2. من اليسار: **Bot** ← Reset Token ← انسخ التوكن.
3. من **OAuth2 → URL Generator**: اختر scopes: `bot` و `applications.commands`،
   وpermissions: `Send Messages` + `Attach Files` + `Use Slash Commands`، وانسخ الرابط وادعُ البوت لسيرفرك.

### 2) توكنات مجانية (اختيارية لكن الأفضل)
- **Hugging Face**: [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) ←
  **Fine-grained token** وفعّل فيه صلاحية **"Make calls to Inference Providers"**
  (التوكن العادي Read بيرجع 401/403 من الـrouter الجديد) ← انسخه وضعه في `HF_TOKEN`.
- **Cloudflare** (اختياري): سجّل مجانًا ← Workers AI ← Get token، وضع `CF_ACCOUNT_ID` و`CF_API_TOKEN`.
  التوكن لازم يكون Account Token بصلاحية Workers AI — لو طلع لك 403 يبقى التوكن ناقص الصلاحية دي.
- **Pollinations** (اختياري): مفتاح مجاني من [enter.pollinations.ai](https://enter.pollinations.ai) ← حطه في `POLLINATIONS_API_KEY` (بيشغّل رسم التحرير بموديل kontext).
- **GitHub** (اختياري): يرفع حد الجلب — `GITHUB_TOKEN`.

### 3) التثبيت والتشغيل
```bash
cd Skin_Discord_Bot
pip install -r requirements.txt
cp .env.example .env      # ثم ضع التوكنات داخل .env (مهم: .env لا يُرفع على GitHub أبدًا)
python bot.py
```
البوت يحتاج جهاز شغّال (جهازك أو VPS رخيص) طوال الوقت اللي تبغاه يشتغل.

## الاستخدام داخل الديسكورد
```
/skin id:173 prompt:black balaclava, brown bowler hat, black turtleneck with brown harness, belt, black cargo pants
/skin id:173 image:<ارفع صورة التصميم> prompt:<ملاحظات إضافية اختيارية>
/skin id:158 source:fpbot
/aistatus
```
- `id`: رقم السكن 0–311 (خريطة الأرقام مدمجة وجلبها حي من kewka/sa-skins).
- `prompt`: الوصف — **الإنجليزية تعطي أفضل نتيجة** مع الموديلات.
- `image`: صورة مرجعية (اختيارية) — البوت يقرأها ويستخدمها.
- `source`: مصدر الملفات:
  - `kewka` (الافتراضي): `kewka/sa-skins` (موديل + تيكستشر).
  - `fpbot`: الموديل من kewka والتيكستشر من مجلد **remasted skins for FP Bot** في مستودعك.
  - أي `owner/repo` ثاني (branch رئيسي، بحث تلقائي بالمسارات الشائعة).

المخرجات: `{model}.txd` + `{model}_1024.txd` + `{model}_design_2048.png` + معاينة.
ملف الـTXD ينحط مكان الأصلي بنفس الاسم داخل مجلد السكن باللعبة (SAMP/أندرويد حسب نسختك).

## ملاحظات مهمة
- لو فشل الرسم التحريري لكل القطع، البوت يولّد صورة مفهوم ويسقطها على الـUV (جودة أقل) ويخبرك بالوضع بالمخرجات.
- كلمة `belt` أو **حزام** بالوصف تضيف حزامًا وإبزيمًا تلقائيًا بمحاذاة دقيقة.
- كل تشغيل يأخذ دقيقة-ثلاثة حسب سرعة الموديلات المجانية (صفوف الانتظار).
- الاختبار المحلي بدون ديسكورد: `python selftest.py 173` (يستخدم باك-إند تجريبي).
- Pollinations legacy بترفع صورة القطعة (رندر لعبة) مؤقتًا لأستضافة مجانية عشان تحصل على لينك عام — مفيش بيانات شخصية، بس خد بالك إن الصورة بتبقى عامة مؤقتًا.

## بنية المشروع
```
bot.py          واجهة الديسكورد (أوامر سلاش + رفع الملفات)
skinengine.py   محرك السكنات: بارس DFF/TXD، تصنيف قطع، رندر، إسقاط UV، حزم TXD، معاينة
ai_backends.py  مكس الموديلات المجانية (HF ← Cloudflare ← Kontext ← Pollinations)
sources.py      جلب الملفات من GitHub + خريطة ID
idmap.json      خريطة ID→موديل (نسخة مدمجة احتياطية)
template144.bin قالب هيدر TXD المضغوط
selftest.py     اختبار كامل بدون ديسكورد
```
