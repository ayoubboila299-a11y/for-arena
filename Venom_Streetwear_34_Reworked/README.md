# Reworked black symbiote streetwear — MTA IDs 19 & 108

Reworked from the actual 1024×1024 UV atlases, replacing the earlier flat dark outfit with detailed fitted fabric, muscular shading, black loose trousers, dark shoes, a redrawn chest emblem and white mask lenses. Each folder includes a PNG texture, an editable PSD, and four-view static DFF preview. PSD layers separate the original atlas, suit/arms, trousers, head, shoes, emblem and lenses; ID 108 includes a painted necklace layer. The reopened PSD composite was compared with the PNG and matched exactly.

- **ID 19, bmydj:** original model has a bucket hat; its brim obscures part of the mask lenses. Necklace/watch seen in the preview are separate original materials (`neckcross` and `watchcro`) and are not in the PNG; preserve them in the target TXD. The hat and accessory geometry are unchanged.
- **ID 108, lsv1:** original head has bandana geometry. The necklace is painted on the texture, not 3D. Lenses can have uneven edges in profile due to the model's UV mapping. His face and body shape are not changed by the PNG.

These are texture-only interpretations; trouser silhouette, face/headwear and shoes cannot be modeled into an exact copy of the reference through texture edits. White marks outside the front design seen in an earlier iteration were removed from the reviewed static views, but animation and other game conditions have not been tested; do not assume every UV artifact has been ruled out. No MTA gameplay test was performed. No TXD or DFF is included. Use the matching original DFF and the remastered texture version and keep all other TXD materials.

DFF source: `kewka/sa-skins` public/skins; source texture: this repository at commit `c0d8ad0`, `remasted skins for FP Bot`.
