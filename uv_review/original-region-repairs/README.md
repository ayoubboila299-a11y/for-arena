# Same-skin original region replacements (experimental)

These are **50 partial proposals**, not a complete repair of the 63 reported skins. They replace the corresponding selected regions of each enhanced atlas with pixels from that **same model's original TXD**. They do not use AI-generated images or content from another character. ZIPs 01–08 supersede the overlapping TXDs in the rejected `HD-repairs-experimental-05.zip` and `06.zip`; ID 278 now has a targeted helmet-patch proposal in ZIP 03. Do not install the rejected 05/06 packages for these IDs.

| ZIP | IDs | Original GTA IMG filenames |
|---|---|---|
| 01 | 35, 154, 198 | hmogar.txd, wmybe.txd, cwfyfr1.txd |
| 02 | 47, 114, 147, 174, 241, 261 | hmycr.txd, vla1.txd, wmybu.txd, sfr2.txd, smyst.txd, wmycd1.txd |
| 03 | 26, 52, 71, 116, 232, 278 | wmybp.txd, wmymoun.txd, wmysgrd.txd, vla3.txd, swfost.txd, lvfd1.txd |
| 04 | 66, 180, 249 | bmypol1.txd, bmytatt.txd, bmypimp.txd |
| 05 | 28, 36, 185, 186, 187, 257 | bmydrug.txd, wmygol1.txd, sbmyri.txd, somyri.txd, somybu.txd, swfystr.txd |
| 06 | 32, 62, 105, 141, 265, 288 | dwmolc1.txd, wmopj.txd, fam1.txd, sofybu.txd, tenpen.txd, dsher.txd |
| 07 | 14, 15, 38, 41, 78, 93, 111, 115, 117, 122, 162, 196, 220, 282, 295 | See manifest-07.json |
| 08 | 67, 126, 175, 267, 286 | bmypol2.txd, vmaff3.txd, sfr3.txd, hern.txd, fbi.txd |
| 09 (revision) | 174 | sfr2.txd; replaces the ID 174 file from ZIP 02 only |

## What was done and limitations

The original TXDs are from the pinned `sa-skins` checkout. For each, the original image (128×256 for most of these, 128×128 for ID 52, 256×256 for IDs 265 and 267) is resampled to the 1024×1024 enhanced atlas dimensions as a whole, then selected regions are copied at the same normalized UV positions. The TXD main texture stays 1024×1024; DFF geometry and UV coordinates are not changed. Original regions necessarily have less detail than the HD areas; there is **no remaster or image generation**. Each mask shows white copied regions and black untouched enhanced regions. Manifests give exact rectangle coordinates, percentage, and hashes. For ID 154, the original areas cover **66.93%** of the atlas (including distorted torso, hands and feet); this is a substantial loss of HD detail, not a full-HD repair. Remaining pixels are exactly the baseline enhanced pixels; other TXD textures are checked unchanged.

The comparisons (`preview-ID.jpg`) show original, enhanced baseline and this proposal, front/back. ZIPs 01–08 also have `profile-ID.jpg` for two profile-depth views, and combined PDFs `previews-original-region-repairs-03-04.pdf` and `previews-original-region-repairs-05.pdf` and `previews-original-region-repairs-06.pdf` and `previews-original-region-repairs-08.pdf`. They are software renders, not GTA or MTA tests. They do not prove that seams, hands, ears, animations, lighting or loading are correct. The older ID 174 proposal in ZIP 02 left a miscoloured bandana and neck; revision 09 restores those regions and retains its previous arm repair. The revision replaces 25.73% of the atlas and remains experimental; IDs 147 and 261 target small ear regions that these views do not adequately validate. ID 47's shirt and other non-target areas remain the enhanced design. ID 32 restores the shirt sleeves; ID 105 restores original green sleeves (a design change, not proof of a UV error); ID 141 restores the stocking region; and ID 288 removes misplaced sunglasses from the hat. ID 62 restores most of the shirt and sleeves (38.51% of the atlas) and leaves a noticeable difference in detail at the hem where it meets enhanced pants. ID 265 restores the original shoulder insignia and removes a small misplaced head mark, but this does not resolve or diagnose the separate special-ID loading problem. ID 28 restores a small strip in the rear trousers; its patch can be visibly softer than the surrounding HD. ID 36 targets a small ear-like region and is difficult to validate from the renders. ID 185 restores the hand island, ID 186 removes misplaced belt graphics from the jacket, ID 187 restores the hands, and ID 257 restores the original upper-chest area; mismatched detail or colour remains possible at boundaries. For ID 26 the restored skin may have a visible colour boundary on the forearm; ID 52 restores the face but retains the enhanced clothing and helmet; ID 278 restores only the flag area on the helmet and retains the flat enhanced uniform. In ZIP 07, ID 15 can show a difference in detail where restored lower legs meet HD trousers; IDs 115 and 282 can have visible differences where original jacket backs meet enhanced sleeves; and restored skin on IDs 14, 38, 41, 162, 196 and 220 can differ in colour or detail at boundaries. In ZIP 08, ID 67 restores the collar and most of the sweatshirt back, so its back is softer and less detailed; ID 175 replaces mispositioned bullet-shaped imagery on the hands and may have a seam against the enhanced tattoo; ID 126 restores the original exposed neckline; ID 267 restores the original front shirt and undershirt (a design difference, not confirmed as a UV error) and does not resolve the separate special-ID loading issue; ID 286 restores the original tie and collar instead of a misplaced FBI graphic. No claim is made that every visual issue in these files is fixed.

## Install for a test

1. Back up `gta3.img` and existing override files. Install the base pack first.
2. Extract ZIPs 01–08 as needed. Replace only the files inside `txd/` by their **original names**, after other override packs. Avoid the old experimental 05/06 files. Existing modloader or MTA resources may override these replacements.
3. For ID 174, optionally install `revision-174/Original-region-repairs-09.zip` **after ZIP 02**; it replaces only `sfr2.txd` and contains the previous arm patch plus the bandana, hair and neck patches. Back up first.
4. Check in game, including side views and animations; revert any file that looks worse. These are partial experiments and not tested in game.

The 33 IDs that remained after ZIP 06 were reviewed together. ZIP 07 proposed patches for 15; ZIP 08 adds five further partial proposals. The following 13 remain **unresolved and unchanged**: 11, 13, 23, 24, 110, 113, 183, 266, 281, 283, 291, 292, 294. This does not mean they are free of problems; these renders do not provide enough evidence to identify the affected region safely. `current-63-status.csv` records the current coverage. `followup-174-and-unresolved-13.pdf` shows the revised 174 proposal alongside enlarged front, back and side renders of the unresolved 13. `followup-13-observations.csv` records what was visible; this does not rule out faults in game. For these 13, each DFF material texture reference was present in its base TXD; the one referenced additional texture (`neckcross` for ID 110) was byte-identical to the original TXD. This structural check does not prove visual alignment or in-game loading. `review-remaining-33.pdf` and its CSV record the **earlier** review before ZIP 08, not the current status. Earlier proposals, including ones borrowing content from other characters, do not satisfy the current method and should not be treated as completed repairs. Full rechecking, the prior 25 override remasters, and the separate Special ID loading issue remain incomplete.

## Reproduce and verify

```sh
python uv_review/tools/build_original_region_repairs.py --dragonff /path/to/DragonFF --originals /path/to/sa-skins --part 1
python uv_review/tools/build_original_region_repairs.py --dragonff /path/to/DragonFF --originals /path/to/sa-skins --part 2
python uv_review/tools/build_original_region_repairs.py --dragonff /path/to/DragonFF --originals /path/to/sa-skins --part 3
python uv_review/tools/build_original_region_repairs.py --dragonff /path/to/DragonFF --originals /path/to/sa-skins --part 4
python uv_review/tools/build_original_region_repairs.py --dragonff /path/to/DragonFF --originals /path/to/sa-skins --part 5
python uv_review/tools/build_original_region_repairs.py --dragonff /path/to/DragonFF --originals /path/to/sa-skins --part 6
python uv_review/tools/build_original_region_repairs.py --dragonff /path/to/DragonFF --originals /path/to/sa-skins --part 7
python uv_review/tools/build_original_region_repairs.py --dragonff /path/to/DragonFF --originals /path/to/sa-skins --part 8
python uv_review/tools/build_original_region_repairs.py --dragonff /path/to/DragonFF --originals /path/to/sa-skins --part 9 --out uv_review/original-region-repairs/revision-174
```

Requires Pillow, NumPy, Numba and DragonFF; original `sa-skins` commit `988023bd6721a73b6d4d7febad440f9ea664dfb0`, DragonFF commit `319847f7803f102c5aa31fa38e8b3284117db40a`. The builder uses the existing TXD writer and renderer only, not automatic UV proposal generation. It checks exact decoded pixels against the resized original inside the binary masks and against the enhanced baseline outside them, plus additional texture equality, ZIP CRC and TXD SHA-256. These checks establish provenance and technical consistency, not visual correctness.

To reproduce the profile JPGs for ZIPs 01–08, run `python uv_review/tools/render_original_region_profiles.py --dragonff /path/to/DragonFF --originals /path/to/sa-skins --parts 1 2 3 4 5 6 7 8`. These are unlit software renders, not in-game images.

To reproduce the revised ID 174 side views, run `python uv_review/tools/render_original_region_profiles.py --dragonff /path/to/DragonFF --originals /path/to/sa-skins --parts 9 --out uv_review/original-region-repairs/revision-174`.
