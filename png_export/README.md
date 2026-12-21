# MTA skin textures — PNG

[`MTA Skin Textures PNG/`](../MTA%20Skin%20Textures%20PNG/) contains **298 main texture atlases** losslessly exported from the selected FP Bot TXDs, named with their MTA skin IDs (e.g. `283.png`). These are texture atlases, not screenshots or renders of characters. Their dimensions are unchanged: 290 images are 1024×1024; eight images, IDs 31, 40, 45, 63, 92, 140, 145 and 178, are the original 128×256 textures. ID 290 is known to be only partially enhanced. The PNGs include the latest same-skin partial repair proposals already used by the FP Bot TXDs, including revision 09 of ID 174.

Some TXDs include other independent textures such as jewelry or glasses. All **24 additional textures** are under `extra textures/<texture-name>/<ID>.png`, so their numeric filenames do not collide with the main images or each other. Use only the root PNGs if your bot expects one image per ID. See `manifest.csv` and `extra-textures-manifest.csv` for source TXDs, exact internal texture names, dimensions and SHA-256 hashes.

The source ID mapping has no entries for **3, 4, 5, 6, 8, 42, 65, 74, 86, 119, 149, 208, 273, 289**. CJ ID 0 is not included. Missing entries were not guessed or substituted. PNGs do not contain the TXD file, game model or UV coordinates. They have not been tested in a bot or in the game; partial repairs may still have visible seams and the Special ID loading issue is unresolved.

## Reproducing the export

Requires Python 3, Pillow, and [DragonFF](https://github.com/Parik27/DragonFF) checked out at commit `319847f7803f102c5aa31fa38e8b3284117db40a`. With the 9 base archives, `fp_bot/manifest.csv` and the `remasted skins for FP Bot/` TXD folder available:

```sh
python -m pip install Pillow
python png_export/export_png.py --dragonff /path/to/DragonFF
```

The script matches exact internal texture names from the original archive manifests, verifies source SHA-256 hashes and lossless RGBA pixels after PNG decoding, and records filenames and PNG hashes. It rejects unexpected existing PNGs instead of deleting them. Format decoding is performed by DragonFF and Pillow; no resizing, upscaling, generation or cross-skin borrowing is performed during this export.
