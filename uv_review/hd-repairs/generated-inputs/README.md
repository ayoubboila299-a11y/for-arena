# Generated source atlases

These are saved AI-generated candidate images used as **inputs**, not TXDs or standalone installation files. Build script `../../tools/build_hd_repairs.py` composites only specified regions onto the enhanced baseline. Pixel-identical preservation outside the blend is checked. Original low-resolution source atlases were resized and supplied as *layout references* alongside the enhanced images; they were not directly pasted by the build script. Generated output may nonetheless resemble or reproduce details from those references.

- `regenerated-154.png`: prompted for aligned skin, hands and feet while keeping the enhanced face and shorts. The model-render proposal still has chest-like details on the back.
- `regenerated-198.png`: prompted to reconstruct the face and hands in the original atlas layout. Only the face-side region is used; enhanced ID 93 supplies the hands and skin, and its own enhanced boot supplies hat leather.
- `regenerated-278.png`: prompted to produce detailed firefighter fabric at the original atlas coordinates and replace a flag with a dark patch, retaining the enhanced face and badge.

The prompts requested 1024×1024 flat UV atlases; the outputs have that size. They are not evidence of correct UV mapping: the simplified previews and in-game testing are needed. Their SHA-256 values appear in the corresponding ZIP manifests. Re-running the generative step will not reproduce identical pixels; assembling from these saved PNGs is deterministic at the TXD level with the pinned sources and compatible library versions.
