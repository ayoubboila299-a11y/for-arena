# Authentic Peds Remaster — GTA San Andreas

ملفات TXD بأسماء ملفاتها الأصلية في اللعبة مثل `truth.txd`، موزّعة على تسعة ملفات ZIP مستقلة. بعد تحميلها، فكّ محتويات مجلد `txd/` واستبدل الملفات باستخدام محرّر IMG بعد إنشاء نسخة احتياطية من `gta3.img`.

## صور خامات السكنات PNG

[فولدر PNG بأرقام MTA](MTA%20Skin%20Textures%20PNG/) يحتوي 298 صورة خامة رئيسية مثل `283.png`، وفي `extra textures/` الخامات الإضافية. [تفاصيل وملاحظات الأرقام الناقصة](png_export/README.md) و[جدول الصور](png_export/manifest.csv).

## فولدر FP Bot

[remasted skins for FP Bot](remasted%20skins%20for%20FP%20Bot/) يحتوي على ملفات TXD المجمّعة بأسمائها الأصلية، مع تطبيق إصلاحات المناطق الموضعية المتاحة وآخر مراجعة للسكن 174. يحتوي على **298 ملفاً لا 312**؛ [التفاصيل والأرقام غير الموجودة وطريقة إعادة البناء](fp_bot/README.md)، و[جدول الأرقام والأسماء وSHA-256](fp_bot/manifest.csv). الإصلاحات تجريبية ولم تُختبر في اللعبة، ومشكلة تحميل الـSpecial IDs لم تُحلّ بعد.

## روابط التحميل

| الجزء | نطاق أرقام السكنات | ZIP |
|---|---|---|
| 01 | 1–40 | [تحميل](new_archives/GTA-SA-Peds-OriginalNames-01.zip) |
| 02 | 41–78 | [تحميل](new_archives/GTA-SA-Peds-OriginalNames-02.zip) |
| 03 | 79–114 | [تحميل](new_archives/GTA-SA-Peds-OriginalNames-03.zip) |
| 04 | 115–151 | [تحميل](new_archives/GTA-SA-Peds-OriginalNames-04.zip) |
| 05 | 152–186 | [تحميل](new_archives/GTA-SA-Peds-OriginalNames-05.zip) |
| 06 | 187–222 | [تحميل](new_archives/GTA-SA-Peds-OriginalNames-06.zip) |
| 07 | 223–257 | [تحميل](new_archives/GTA-SA-Peds-OriginalNames-07.zip) |
| 08 | 258–294 | [تحميل](new_archives/GTA-SA-Peds-OriginalNames-08.zip) |
| 09 | 295–312 | [تحميل](new_archives/GTA-SA-Peds-OriginalNames-09.zip) |

## المحتوى والتنبيهات

- 290 ملف TXD مع خامة محسّنة بدقة 1024×1024، و8 ملفات TXD أصلية دون تعديل للأرقام 31، 40، 45، 63، 92، 140، 145، 178.
- الأرقام غير المستخدمة في MTA غير مضمّنة، وكذلك CJ رقم 0. في كل ZIP ملف `manifest.json` يربط رقم السكن باسم ملف TXD.
- الخامات المستبدلة مخزنة بدون ضغط XRGB32 وبدون mipmaps؛ يُحافَظ على باقي الخامات في ملف TXD.
- فُحصت سلامة الأرشيفات ومحتويات الخامات، ولم تُختبر داخل اللعبة. قد تكون هناك مشاكل في محاذاة UV للصور المولّدة كما ينبه صاحب المشروع.
- [مصدر الخامات المحسّنة](https://github.com/ayoubgalai22-web/PF_Skins/tree/main/Authentic_Peds_Remaster) و[مصدر ملفات TXD الأصلية وقائمة أرقام MTA](https://github.com/kewka/sa-skins).
