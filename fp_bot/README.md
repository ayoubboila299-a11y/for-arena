# remasted skins for FP Bot

The folder `remasted skins for FP Bot/` contains the **TXDs themselves**, using their original GTA IMG filenames. It is assembled from the nine base packs plus same-skin original-region repairs 01–08, with revision 09 taking precedence for `sfr2.txd` (ID 174). These are the same **experimental, partial** proposals described in `uv_review/original-region-repairs/README.md`.

## Contents and limitations

- **298 TXD files** with IDs between 1 and 312: **290 enhanced** (including 50 partial same-skin repair proposals), and **8 unchanged originals** (IDs 31, 40, 45, 63, 92, 140, 145, 178). The main replaced texture in enhanced TXDs is 1024×1024; the restored regions originate from the same model's lower-resolution original.
- The current pinned source mapping has no entries in this range for **3, 4, 5, 6, 8, 42, 65, 74, 86, 119, 149, 208, 273, 289**. We have not invented TXDs, assigned other characters' files to those IDs, or inferred why the entries are absent. CJ (ID 0) is also not included. Thus this is **not 312 TXDs**.
- `manifest.csv` maps each included ID to its original filename, base/repair archive and SHA-256. An ID in this CSV or an enhanced TXD is not proof that Single Player, MTA or a Discord bot actually loads it. The reported Special ID loading issue remains unresolved. Confirm your bot's required naming and loading format; these filenames are **not numeric IDs**.
- ID 290 was previously found **partially enhanced**. All repairs remain untested in GTA/MTA; 13 of the 63 reported IDs have no same-skin partial repair proposal. Look for seams and other errors in game, and use backups. The replaced textures are stored uncompressed as XRGB32 without mipmaps.
- Folder size is approximately 1.2 GiB. GitHub's folder page does not provide a one-click folder-only ZIP; clone/download the branch or use the assembly script below with the existing split archives.

## Rebuild

From a checkout of this branch (with `new_archives/` and `uv_review/original-region-repairs/` present), run:

```sh
python fp_bot/build_fp_bot_folder.py
```

The script checks archive CRCs, repair hashes, filenames and duplicate IDs, applies repairs in order, writes the output files and manifest, and refuses to silently delete unrelated TXDs in the output folder. It requires only Python's standard library. It does not add missing IDs, modify the DFFs, or verify in-game appearance.
