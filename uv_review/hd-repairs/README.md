# Experimental repairs to enhanced textures — partial batch

> **Correction:** The user rejected the approach used in the latest batch. Do not use `HD-repairs-experimental-05.zip` or `06.zip` as fixes. Ten overlapping IDs have new, partial same-skin original-region proposals in [`../original-region-repairs/`](../original-region-repairs/README.md); ID 278 now has a partial helmet-patch proposal. The older descriptions below are historical and do not indicate acceptance.

These are **25 experimental proposals**, not a completed fix for all reported IDs, and not the requested remaster of all 25 previous overrides. They have not been tested in GTA SA or MTA. The comparisons are simplified front/back model renders, not in-game screenshots; seams, other angles, animations, lighting and actual loading can expose problems not shown here. In particular, ID 15 still has dark lines on the arms in the preview, and ID 93's feet differ from the original. Do not treat these as verified full fixes.

| ID | TXD | Visible issue targeted in preview | Enhanced source of patch |
|---|---|---|---|
| 35 | hmogar.txd | Misplaced face and leg detail | Enhanced ID 36; face identity changes |
| 47 | hmycr.txd | Objects in hand atlas area | Enhanced ID 110 |
| 114 | vla1.txd | Objects / extra hand in atlas | Enhanced IDs 110 and 175 |
| 147 | wmybu.txd | Eye in ear atlas area | Ear from same enhanced atlas; not clear in front/back renders |
| 154 | wmybe.txd | Hands, feet and missing skin | AI-generated skin, with original layout reference |
| 174 | sfr2.txd | Objects in hand atlas area | Enhanced ID 110 |
| 198 | cwfyfr1.txd | Face, black arms and hat | AI-generated face, enhanced ID 93 hands and own boot leather |
| 241 | smyst.txd | Symbol in hair area | Same enhanced atlas |
| 261 | wmycd1.txd | Chin in ear atlas area | Ear from same enhanced atlas; not clear in front/back renders |
| 278 | lvfd1.txd | Flat uniform and flag on hat | AI-generated fabric and hat patch |
| 38 | hfori.txd | Shoe on shirt and black forearms | Same enhanced atlas |
| 41 | hfyst.txd | Shoe sole in hand area | Enhanced ID 93 hands |
| 78 | wmotr1.txd | Face on shirt | Enhanced ID 14 fabric, darkened |
| 162 | cwmyhb1.txd | Black hands | Same enhanced atlas (skin, not detailed hands) |
| 175 | sfr3.txd | Objects on hands / arms | Enhanced ID 110 hands and tattoo |
| 196 | cwfofr.txd | Black forearms | Same enhanced atlas |
| 220 | sbmocd.txd | Trouser fabric on lower legs | Same enhanced atlas |
| 282 | lvpd1.txd | Black upper back | Enhanced ID 288 shirt |
| 14 | bmori.txd | White forearms | Same enhanced atlas |
| 15 | bmost.txd | Shoe graphics on trouser legs | Same enhanced atlas |
| 93 | wfyst.txd | Bare upper torso instead of top | Enhanced ID 122 shirt fabric |
| 115 | vla2.txd | Exposed upper back | Same enhanced atlas |
| 117 | triada.txd | Shirt detail appearing down the back | Same enhanced atlas |
| 122 | dnb2.txd | Bare front/shoulders instead of shirt | Same enhanced atlas |
| 295 | torino.txd | Bare upper arms instead of jacket | Same enhanced atlas |

For each file the main texture starts with the 1024×1024 enhanced image; selected areas are painted using fabric or skin from an enhanced image or generated imagery, not direct pastes of the original upscaled texture. This necessarily changes the content of the selected areas rather than retaining every remaster detail there. The blend area percentages and hashes are in `manifest-all.json`; IDs 35, 41, 47, 78, 93, 114, 174, 175, 198 and 282 borrow from other characters, so colour, details and style may differ. ID 162 uses skin sampled from the same atlas, not anatomically detailed hand imagery. ID 38 still has hand texture problems; ID 78 may show a mismatched shirt collar. For IDs 154, 198 and 278 the generation used the enhanced atlas and a resized original as a layout reference; output can reinterpret or resemble that reference, and is not guaranteed to have preserved every HD detail. Generated input images are saved under `generated-inputs/` and their hashes are in the manifest. ID 154 still has chest-like detail on the back; ID 198 may show colour differences at seams. Areas outside the blend remain pixel-identical to the enhanced baseline. These edits change atlas pixels, not DFF UV coordinates. Other TXD textures are checked unchanged. The main texture is XRGB32, without mipmaps, as in the base package.

The separate `Reported-IDs-original-upscaled` packages are **not** these repairs and are not recommended for this request: they replace the HD atlas with an enlarged original. Previous reviewed/recheck overrides likewise may contain original patches.

## Use and feedback

1. Back up `gta3.img` and any existing overrides. These are optional tests, not replacements for the whole pack.
2. Install the original-named base package first. Extract all six ZIPs here and replace the matching `.txd` filenames in `gta3.img` **last**, after any older override packs. Existing modloader or MTA server resources may override these files, so verify which file is actually loaded. Do not rename TXDs to numeric IDs.
3. Inspect `preview-ID.jpg`: original / enhanced baseline / proposed, front and rear. Test in game and revert from the backup if problems occur. Screenshots with the ID, angle, game (single player or MTA) and which overrides are installed help diagnose remaining errors.

The remaining 38 of the 63 uniquely reported IDs are not repaired in this batch; see `remaining-reported-ids.csv`. The diagnostic `remaining-baseline-previews.pdf` covers the 56 IDs that remained at the start of this second batch, including 18 IDs addressed in the later batches. It shows the original and enhanced baseline, not the new proposals. No conclusion is claimed for the unresolved IDs. The special-ID loading issue remains separate and unresolved.

## Reproduction and checks

`../tools/build_hd_repairs.py` needs Pillow, NumPy, Numba and DragonFF. Example (paths refer to source checkout roots):

```sh
python uv_review/tools/build_hd_repairs.py --dragonff /path/to/DragonFF --skins /path/to/PF_Skins --originals /path/to/sa-skins
```

Use `--parts 5 6` to rebuild only the newest batch. Generated source images are stored locally; regeneration itself is not deterministic, while the assembly step is reproducible.

Sources used: PF_Skins `977b5240074e68013ed0f4e0bb95decb962f6993`; sa-skins `988023bd6721a73b6d4d7febad440f9ea664dfb0`; DragonFF `319847f7803f102c5aa31fa38e8b3284117db40a`. The build checks that each base TXD main texture matches the enhanced PNG, that output pixels match the edited image and that other native textures are byte-identical; then checks ZIP CRC and TXD SHA-256. The existing renderer/TXD writer in `smart_uv.py` is used as a library, not its automatic proposal algorithm.
