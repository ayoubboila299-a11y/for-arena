# Experimental repairs to enhanced textures — partial batch

These are **seven experimental proposals**, not a completed fix for all reported IDs, and not the requested remaster of all 25 previous overrides. They have not been tested in GTA SA or MTA. The comparisons are simplified front/back model renders, not in-game screenshots; seams, other angles, animations, lighting and actual loading can expose problems not shown here. In particular, ID 15 still has dark lines on the arms in the preview, and ID 93's feet differ from the original. Do not treat these as verified full fixes.

| ID | TXD | Visible issue targeted in preview | Enhanced source of patch |
|---|---|---|---|
| 14 | bmori.txd | White forearms | Same enhanced atlas |
| 15 | bmost.txd | Shoe graphics on trouser legs | Same enhanced atlas |
| 93 | wfyst.txd | Bare upper torso instead of top | Enhanced ID 122 shirt fabric |
| 115 | vla2.txd | Exposed upper back | Same enhanced atlas |
| 117 | triada.txd | Shirt detail appearing down the back | Same enhanced atlas |
| 122 | dnb2.txd | Bare front/shoulders instead of shirt | Same enhanced atlas |
| 295 | torino.txd | Bare upper arms instead of jacket | Same enhanced atlas |

For each file the main texture starts with the 1024×1024 enhanced image; manually selected areas are painted using fabric or skin from an enhanced image, not the original upscaled texture. This necessarily changes the content of the selected areas rather than retaining every remaster detail there. The blend area percentages and hashes are in `manifest-all.json`; ID 93 borrows a different character's fabric and may not be a perfect stylistic match. Areas outside the blend remain pixel-identical to the enhanced baseline. These edits change atlas pixels, not DFF UV coordinates. Other TXD textures are checked unchanged. The main texture is XRGB32, without mipmaps, as in the base package.

The separate `Reported-IDs-original-upscaled` packages are **not** these repairs and are not recommended for this request: they replace the HD atlas with an enlarged original. Previous reviewed/recheck overrides likewise may contain original patches.

## Use and feedback

1. Back up `gta3.img` and any existing overrides. These are optional tests, not replacements for the whole pack.
2. Install the original-named base package first. Extract both ZIPs here and replace the matching `.txd` filenames in `gta3.img` **last**, after any older override packs. Existing modloader or MTA server resources may override these files, so verify which file is actually loaded. Do not rename TXDs to numeric IDs.
3. Inspect `preview-ID.jpg`: original / enhanced baseline / proposed, front and rear. Test in game and revert from the backup if problems occur. Screenshots with the ID, angle, game (single player or MTA) and which overrides are installed help diagnose remaining errors.

The remaining 56 of the 63 uniquely reported IDs are not repaired in this batch; no conclusion is claimed for them. The special-ID loading issue remains separate and unresolved.

## Reproduction and checks

`../tools/build_hd_repairs.py` needs Pillow, NumPy, Numba and DragonFF. Example (paths refer to source checkout roots):

```sh
python uv_review/tools/build_hd_repairs.py --dragonff /path/to/DragonFF --skins /path/to/PF_Skins --originals /path/to/sa-skins
```

Sources used: PF_Skins `977b5240074e68013ed0f4e0bb95decb962f6993`; sa-skins `988023bd6721a73b6d4d7febad440f9ea664dfb0`; DragonFF `319847f7803f102c5aa31fa38e8b3284117db40a`. The build checks that each base TXD main texture matches the enhanced PNG, that output pixels match the edited image and that other native textures are byte-identical; then checks ZIP CRC and TXD SHA-256. The existing renderer/TXD writer in `smart_uv.py` is used as a library, not its automatic proposal algorithm.
