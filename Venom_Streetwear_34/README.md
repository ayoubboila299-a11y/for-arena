# Black symbiote streetwear, IDs 19 and 108

The PNGs are 1024×1024 edits of the matching remastered pedestrian UV atlases. Each PSD contains the original atlas, separately editable dark outfit/arms, pants, head and sneaker regions, the white chest spider and eye lenses; ID 108 also has a separate painted gold necklace. The four-view previews are static renders of the matching stock DFFs. PNGs match the reopened PSD composites.

- **19 — bmydj:** muscular body, existing necklace and wrist accessories, long pants. The hat brim is model geometry and obscures the upper part of the painted eye lenses. Its necklace and watch are separate original materials (`neckcross` and `watchcro`), retained in the preview but not included in the PNG. Keep them in the target TXD.
- **108 — lsv1:** bare upper body and long black pants. Bandana, face and facial hair remain in the model; the gold necklace is a flat painted texture. Eye-lens edges are less clean from the sides because of the head's UV layout. The bracelet experiment was omitted because it fragmented on the back.

These are texture-only interpretations, **not exact reproductions**: headwear, face shape, hands, trousers and shoes cannot be remodeled by painting an atlas. No DFF or TXD is supplied. UVs were inspected from four static views and an obvious spill was removed, but this does not establish that every animated pose is free of artifacts. No MTA gameplay/animation test was performed; test against the exact DFF and remastered texture version before use.

Sources for matching model/reference texture: `kewka/sa-skins` public/skins (DFF) and `ayoubboila299-a11y/for-arena` commit `c0d8ad0`, `remasted skins for FP Bot` (TXD). Additional original textures must stay intact when replacing the atlas.
