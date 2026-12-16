# Ivory pinstripe / burgundy reference — IDs 124 & 186

Two texture adaptations, each containing a PNG atlas, layered PSD, and a four-view static DFF render. The PSD composite was checked pixel-for-pixel against the PNG. `vmaff1` is for ID 124 and `sOMYRI` is for ID 186. The DFFs were consulted and the texture iterated across front/back/sides; neither was tested in MTA.

The reference shows no visible tattoos, so none were added. The lower legs and shoes are outside the reference image; the original dark shoes were retained rather than invented as part of the reference. Both faces and hair are texture adaptations based on the reference; they are approximate rather than identical likenesses, since UVs and facial geometry are fixed.

Known differences and limitations:
- ID 124 has a shorter jacket mesh and a separate lower-sleeve UV island, so its sleeve joins and pinstripes are not continuous at the shoulder. A thin waist edge remains. The chest opening and chain are painted into the shirt, not modelled in 3D. The face and neck have some visible shading differences.
- ID 186 has a longer jacket closer in silhouette, but its chest/neck UV compresses into a few pixels, so the skin appears flat in the opening and the necklace could not be added cleanly. The face shows some stretching around the chin and the collar has a speckled patch. Stripes bend or change spacing at some mesh seams.
- A texture alone cannot change hair shape, jacket length, body pose or face geometry; no claim of perfect likeness or flawless UVs in every animation is made.

Base data: the corresponding existing project `MTA_Skins/mafia_boss/texture.png` and `vmaff1.dff` for 124; original 1024 texture and `somyri.dff` used in `Suit_186` for 186. Retain matching texture names when importing into a TXD; TXD/DFF are not part of this package.
