from __future__ import annotations

import gc
import os
import re
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from appearance import patch_many, unify_from_reference
import appearance as _appearance
import quality
from engine import (
    automatic,
    bind_materials,
    build_watermark_payload,
    cpu_pace,
    downscale_texture_max_size,
    embed_invisible_watermark,
    read_dictionary,
    read_model,
    render,
    landmarks,
    orient_mesh_for_face,
    reset_cpu_governor,
    upscale_texture_min_size,
)

MAX_FACE_PIXELS = 8_000_000
MAX_FACE_SIDE = int(os.getenv("ATELIER_MAX_FACE_SIDE", "640"))


def _clean_name(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(value).stem).strip("_-")
    return (name or "skin")[:48]


def _make_comparison(
    preview: Image.Image,
    texture: Image.Image,
    output_path: Path,
    watermark_payload: dict | None = None,
) -> None:
    """Create one Discord-friendly image with the rendered result beside its PNG texture."""
    cell = 384
    header = 44
    canvas = Image.new("RGB", (cell * 2, cell + header), (24, 27, 34))
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 14), "RESULT PREVIEW", fill=(245, 245, 250))
    draw.text((cell + 16, 14), "FACE TEXTURE PNG", fill=(245, 245, 250))

    preview_rgba = preview.convert("RGBA").resize((cell, cell), Image.Resampling.LANCZOS)
    canvas.paste(preview_rgba, (0, header), preview_rgba)

    texture_rgba = texture.convert("RGBA")
    texture_rgba.thumbnail((cell, cell), Image.Resampling.LANCZOS)
    x = cell + (cell - texture_rgba.width) // 2
    y = header + (cell - texture_rgba.height) // 2
    canvas.paste(texture_rgba, (x, y), texture_rgba)
    if watermark_payload is not None:
        canvas = embed_invisible_watermark(canvas, watermark_payload)
    canvas.save(output_path, format="PNG", compress_level=1)


def build_atelier_package_from_files(
    dff_path: str | Path,
    txd_path: str | Path,
    face_image_path: str | Path,
    skin_id: int,
    appearance_mode: str,
    output_dir: str | Path,
    model_name: str,
    mask_overrides: dict[int, str | Path] | None = None,
    watermark_meta: dict | None = None,
    hair_mode: str = "match",
    custom_texture_path: str | Path | None = None,
) -> tuple[Path, Path, Path, Path, str, Path | None, dict | None, dict[int, Path]]:
    """Fit a face onto already-paired DFF/TXD assets and export previews + files.

    The DFF geometry is preserved. The TXD is patched with the processed face
    texture(s); individual PNGs are exported alongside the final DFF/TXD ZIP.
    """
    skin_id = int(skin_id)
    if not 0 <= skin_id <= 312:
        raise ValueError("معرّف السكن لازم يكون بين 0 و312.")
    mode = appearance_mode.strip().casefold()
    if mode not in {"face", "unify"}:
        raise ValueError("الوضع لازم يكون face أو unify.")
    # Enforce reference-driven 100% skin unification regardless of caller mode.
    mode = "unify"
    reset_cpu_governor()

    dff_source = Path(dff_path)
    txd_source = Path(txd_path)
    if not dff_source.is_file() or not txd_source.is_file():
        raise ValueError("ملفات DFF/TXD الخاصة بالسكن غير موجودة.")

    face_path = Path(face_image_path)
    with Image.open(face_path) as opened:
        opened.load()
        if opened.width * opened.height > MAX_FACE_PIXELS:
            raise ValueError("صورة الوجه تتجاوز حد 8 ميغابكسل.")
        if min(opened.size) < 64:
            raise ValueError("صورة الوجه يلزم أن تكون 64×64 بكسل على الأقل.")
        source = opened.convert("RGBA")
    if max(source.size) > MAX_FACE_SIDE:
        source.thumbnail((MAX_FACE_SIDE, MAX_FACE_SIDE), Image.Resampling.LANCZOS)
    cpu_pace()

    # Advisory input checks (never blocks; engine.landmarks() still rejects images with no clear face).
    quality_warnings: list[str] = []
    try:
        quality_warnings.extend(quality.face_warnings(quality.face_metrics(source, landmarks(source))))
    except Exception:
        pass

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="atelier-fit-", dir=destination):
        mesh = read_model(dff_source)
        cpu_pace()
        textures = read_dictionary(txd_source)
        downscaled_any = False
        for tex_item in textures:
            tex_img = tex_item["image"]
            if tex_img.width > 512 or tex_img.height > 512:
                tex_img = downscale_texture_max_size(tex_img, 512)
                tex_item["image"] = tex_img
                tex_item["width"] = tex_img.width
                tex_item["height"] = tex_img.height
                downscaled_any = True
        if downscaled_any:
            gc.collect()
        cpu_pace()
        selected, material_images = bind_materials(mesh, textures)
        cpu_pace()
        orig_base_texture = textures[selected]["image"]
        orig_material_images = list(material_images)
        if orig_base_texture.width < 512 or orig_base_texture.height < 512:
            orig_base_texture = upscale_texture_min_size(orig_base_texture, 512)
            orig_material_images = [
                orig_base_texture if int(tex_idx) == int(selected) else img
                for tex_idx, img in zip(mesh["material_texture"], orig_material_images)
            ]
            cpu_pace()

        fallback_tex = None
        fallback_materials = None
        effective_hair_mode = hair_mode
        if custom_texture_path is not None:
            custom_path = Path(custom_texture_path)
            if not custom_path.is_file():
                raise ValueError("ملف الخامة الخاصة غير موجود.")
            with Image.open(custom_path) as custom_opened:
                custom_opened.load()
                if custom_opened.width * custom_opened.height > 16_000_000:
                    raise ValueError("صورة الخامة الخاصة تتجاوز حد 16 ميغابكسل.")
                if min(custom_opened.size) < 64:
                    raise ValueError("صورة الخامة الخاصة يلزم أن تكون 64×64 بكسل على الأقل.")
                custom_img = custom_opened.convert("RGBA")
            if custom_img.width > 512 or custom_img.height > 512:
                custom_img = downscale_texture_max_size(custom_img, 512)
                gc.collect()
            textures[selected]["image"] = custom_img
            textures[selected]["width"] = custom_img.width
            textures[selected]["height"] = custom_img.height
            material_images = [
                custom_img if int(tex_idx) == int(selected) else img
                for tex_idx, img in zip(mesh["material_texture"], material_images)
            ]
            fallback_tex = orig_base_texture
            fallback_materials = orig_material_images
            effective_hair_mode = "keep"
            cpu_pace()
        base_texture = textures[selected]["image"]
        if base_texture.width < 512 or base_texture.height < 512:
            base_texture = upscale_texture_min_size(base_texture, 512)
            textures[selected]["image"] = base_texture
            textures[selected]["width"] = base_texture.width
            textures[selected]["height"] = base_texture.height
            material_images = [
                base_texture if int(tex_idx) == int(selected) else img
                for tex_idx, img in zip(mesh["material_texture"], material_images)
            ]
            cpu_pace()

        # Some peds (e.g. 294 wuzimu) have their head lying on its side in the DFF frame; turn the in-memory mesh upright
        # so the front render shows a face. The exported DFF is a byte copy of the source and is not affected.
        orient_mesh_for_face(
            mesh,
            base_texture,
            material_images,
            fallback_tex=fallback_tex,
            fallback_materials=fallback_materials,
        )
        cpu_pace()

        face_texture, _before, _debug, _stats, face_mask = automatic(
            mesh,
            base_texture,
            source,
            1.0,
            0.0 if mode == "unify" else 0.8,
            12,
            selected,
            material_images,
            fallback_tex=fallback_tex,
            fallback_materials=fallback_materials,
        )
        replacements = {selected: face_texture}
        appearance_info = None
        skin_masks = {}

        if mode == "unify":
            appearance_items, appearance_info, skin_masks = unify_from_reference(
                mesh,
                textures,
                selected,
                face_texture,
                source,
                face_mask,
                mask_overrides=mask_overrides,
                hair_mode=effective_hair_mode,
            )
            replacements = {
                int(item["index"]): item["final"]
                for item in appearance_items
                if np.any(np.asarray(item["final"].convert("RGBA")) != np.asarray(item["original"].convert("RGBA")))
            }
            replacements.setdefault(selected, face_texture)
            face_texture = replacements[selected]
            quality_warnings.extend(
                quality.output_warnings(
                    quality.skin_residual(
                        mesh, textures, selected, replacements,
                        _appearance._lab, _appearance._strict_skin_pixels, _appearance._uv_coverage_mask,
                        _appearance._sample_model_skin_lab, _appearance._body_uv_regions,
                    )
                )
            )

        wm_meta = dict(watermark_meta or {})
        wm_meta.setdefault("operation", "face_atelier")
        wm_meta.setdefault("skin_id", skin_id)
        wm_payload = build_watermark_payload(**{
            k: wm_meta[k]
            for k in ("user_id", "username", "server_name", "server_invite", "guild_id", "operation", "skin_id", "timestamp")
            if k in wm_meta
        })

        # Inject invisible LSB digital watermark into every final texture (both PNG and TXD carry it).
        replacements = {
            tex_idx: embed_invisible_watermark(tex_img, wm_payload)
            for tex_idx, tex_img in replacements.items()
        }
        face_texture = replacements[selected]

        final_txd = patch_many(txd_source.read_bytes(), replacements)
        material_after = [
            replacements.get(texture_index, image)
            for texture_index, image in zip(mesh["material_texture"], material_images)
        ]
        preview = embed_invisible_watermark(render(mesh, face_texture, 384, 0, material_after, alpha_test=True)[0], wm_payload)
        cpu_pace(0.004)
        side_preview = embed_invisible_watermark(render(mesh, face_texture, 320, 35, material_after, alpha_test=True)[0], wm_payload)
        cpu_pace(0.004)

        model_slug = _clean_name(model_name)
        final_dff = destination / f"{model_slug}.dff"
        final_txd_path = destination / f"{model_slug}.txd"
        preview_path = destination / f"{model_slug}_{skin_id}_preview.png"
        side_preview_path = destination / f"{model_slug}_{skin_id}_side.png"
        texture_dir = destination / f"{model_slug}_{skin_id}_textures"
        texture_dir.mkdir(parents=True, exist_ok=True)
        comparison_path = destination / f"{model_slug}_{skin_id}_result_and_texture.png"

        final_dff.write_bytes(dff_source.read_bytes())
        final_txd_path.write_bytes(final_txd)
        preview.save(preview_path, format="PNG", compress_level=1)
        side_preview.save(side_preview_path, format="PNG", compress_level=1)

        exported_textures: dict[int, Path] = {}
        for texture_index, image in replacements.items():
            texture_name = textures[texture_index].get("name") or f"texture_{texture_index}"
            texture_slug = _clean_name(texture_name)
            png_path = texture_dir / f"{texture_index}_{texture_slug}.png"
            image.save(png_path, format="PNG", compress_level=1)
            exported_textures[texture_index] = png_path
        texture_png_path = exported_textures[selected]
        _make_comparison(preview, face_texture, comparison_path, watermark_payload=wm_payload)
        cpu_pace()

        if appearance_info is None:
            appearance_info = {}
        appearance_info["dffPath"] = str(final_dff)
        appearance_info["txdPath"] = str(final_txd_path)
        appearance_info["sidePreviewPath"] = str(side_preview_path)
        appearance_info["exportedTextures"] = {int(k): str(v) for k, v in exported_textures.items()}
        appearance_info["watermarkPayload"] = wm_payload
        appearance_info["warnings"] = list(dict.fromkeys(quality_warnings))

    gc.collect()
    return final_txd_path, preview_path, texture_png_path, comparison_path, model_name, None, appearance_info, {}
