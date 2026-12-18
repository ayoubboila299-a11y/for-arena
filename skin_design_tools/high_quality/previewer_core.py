from __future__ import annotations

import gc
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from engine import (
    bind_materials,
    build_watermark_payload,
    cpu_pace,
    embed_invisible_watermark,
    pose_ped_naturally,
    read_dictionary,
    read_model,
    render_full_body,
    reset_cpu_governor,
)

STAGE_FILENAME = "pro_fashion_background.png"

# Exact showcase placement rectangles on pro_fashion_background.png (2048x1536)
FRONT_BOX = (222, 154, 420, 1228)   # (X, Y, W, H) on the left
BACK_BOX = (1391, 154, 434, 1228)   # (X, Y, W, H) on the right


def _clean_slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(value).stem).strip("_-")
    return (slug or "skin")[:48]


def _pick_primary_texture(mesh: dict, textures: list[dict], default_idx: int) -> int:
    """Pick the texture slot covering the largest 3D ped surface area."""
    if len(textures) <= 1:
        return default_idx
    v = mesh["v"]
    tri = mesh["tri"]
    tri_tex = mesh["tri_texture"]
    areas = np.zeros(len(textures), dtype=np.float64)
    tv = v[tri]
    tri_area = 0.5 * np.linalg.norm(np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0]), axis=1)
    for j, tex_idx in enumerate(tri_tex):
        if 0 <= int(tex_idx) < len(textures):
            areas[int(tex_idx)] += float(tri_area[j])
    if areas.max() > 0:
        return int(areas.argmax())
    return default_idx


def prepare_uploaded_texture(design_path: str | Path, target_w: int, target_h: int) -> Image.Image:
    """Load uploaded PNG/JPG/WEBP design preserving its full original resolution & alpha."""
    with Image.open(design_path) as opened:
        opened.load()
        if min(opened.size) < 16:
            raise ValueError("أبعاد صورة التصميم صغيرة جدًا (الحد الأدنى 16×16 بكسل).")
        rgba = opened.convert("RGBA")

    # Keep original uploaded resolution (never downscale to 512); upscale only if smaller than TXD slot.
    render_w = max(int(target_w), rgba.width)
    render_h = max(int(target_h), rgba.height)

    arr = np.asarray(rgba, dtype=np.uint8)
    has_transparency = bool(arr[..., 3].min() < 250)
    if not has_transparency:
        rgb = rgba.convert("RGB")
        if rgb.size != (render_w, render_h):
            rgb = rgb.resize((render_w, render_h), Image.Resampling.LANCZOS)
        out = rgb.convert("RGBA")
        out.putalpha(255)
        return out

    # Premultiplied-alpha resize prevents dark/white halos around transparent cutouts.
    rgb_f = arr[..., :3].astype(np.float32)
    a_f = (arr[..., 3:4].astype(np.float32)) / 255.0
    premul = Image.fromarray(np.clip(rgb_f * a_f, 0.0, 255.0).round().astype(np.uint8), mode="RGB")
    alpha_im = Image.fromarray(arr[..., 3], mode="L")
    if rgba.size != (render_w, render_h):
        premul = premul.resize((render_w, render_h), Image.Resampling.LANCZOS)
        alpha_im = alpha_im.resize((render_w, render_h), Image.Resampling.LANCZOS)
    p_arr = np.asarray(premul, dtype=np.float32)
    a_out = np.asarray(alpha_im, dtype=np.float32)[..., None] / 255.0
    safe_a = np.maximum(a_out, 1e-4)
    unpremul = np.where(a_out > 0.01, np.clip(p_arr / safe_a, 0.0, 255.0), 0.0)
    final_rgba = np.dstack((unpremul.round().astype(np.uint8), np.asarray(alpha_im, dtype=np.uint8)))
    return Image.fromarray(final_rgba, mode="RGBA")


def _harmonize_and_integrate_sprite(
    sprite: Image.Image,
    stage_side: str,
) -> Image.Image:
    """Blend ped sprite naturally into the Pro Fashion room lighting & atmosphere (no sharp cutout look)."""
    rgba = np.asarray(sprite.convert("RGBA"), dtype=np.float32)
    h, w = rgba.shape[:2]
    if h < 12 or w < 12:
        return sprite

    rgb = rgba[..., :3]
    alpha = rgba[..., 3] / 255.0
    mask = (alpha > 0.15).astype(np.uint8)
    if not mask.any():
        return sprite

    # 1) Subtle room ambient integration (purple/gold neon atmosphere + crisp midtone separation)
    lum = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) / 255.0
    shadow_w = np.clip(1.0 - lum * 1.4, 0.0, 1.0)[..., None]
    ambient_tint = np.array([26.0, 16.0, 38.0], dtype=np.float32)
    rgb = rgb * (1.0 - 0.055 * shadow_w) + ambient_tint * (0.065 * shadow_w)

    # Gentle marble floor purple/gold bounce light near legs & shoes
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    floor_bounce = np.clip((y_norm - 0.68) / 0.32, 0.0, 1.0) ** 1.35
    bounce_color = np.array([145.0, 92.0, 182.0], dtype=np.float32)
    rgb = rgb * (1.0 - 0.065 * floor_bounce) + bounce_color * (0.065 * floor_bounce)

    # Soft studio edge-wrap + anti-aliased micro-feather so silhouette blends smoothly into background depth
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    cpu_pace()
    edge_wrap = np.clip(1.0 - dist / 3.8, 0.0, 1.0) ** 1.45
    gx = cv2.Sobel(alpha, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(alpha, cv2.CV_32F, 0, 1, ksize=5)
    cpu_pace()
    gmag = np.sqrt(gx * gx + gy * gy) + 1e-6
    nx = gx / gmag
    ny = gy / gmag

    left_edge = np.clip(nx, 0.0, 1.0)
    right_edge = np.clip(-nx, 0.0, 1.0)
    top_edge = np.clip(ny, 0.0, 1.0)
    if stage_side == "left":
        gold_dir = np.clip(right_edge * 0.90 + top_edge * 0.35, 0.0, 1.0)
        purple_dir = np.clip(left_edge * 0.90 + top_edge * 0.20, 0.0, 1.0)
    else:
        gold_dir = np.clip(left_edge * 0.90 + top_edge * 0.35, 0.0, 1.0)
        purple_dir = np.clip(right_edge * 0.90 + top_edge * 0.20, 0.0, 1.0)

    gold_rgb = np.array([255.0, 210.0, 125.0], dtype=np.float32)
    purple_rgb = np.array([180.0, 76.0, 255.0], dtype=np.float32)
    inv = np.clip(1.0 - rgb / 255.0, 0.20, 1.0)
    rgb = np.clip(
        rgb
        + (edge_wrap * gold_dir * 0.24)[..., None] * gold_rgb * inv
        + (edge_wrap * purple_dir * 0.22)[..., None] * purple_rgb * inv,
        0.0,
        255.0,
    )

    # Anti-aliased sub-pixel outer feather (eliminates harsh pasted-on cutout boundary)
    soft_a = cv2.GaussianBlur(alpha, (3, 3), sigmaX=0.65, sigmaY=0.65)
    inner_keep = np.clip((dist - 1.2) / 1.5, 0.0, 1.0)
    final_alpha = np.where(alpha > 0.01, np.maximum(alpha * inner_keep, soft_a), 0.0) * 255.0

    out = np.dstack((rgb.round().astype(np.uint8), np.clip(final_alpha, 0.0, 255.0).round().astype(np.uint8)))
    return Image.fromarray(out, mode="RGBA")


def _apply_photoshop_drop_shadow(
    canvas: Image.Image,
    sprite: Image.Image,
    px: int,
    py: int,
    *,
    angle_deg: float = 120.0,
    distance: float = 10.0,
    spread_pct: float = 4.0,
    size_px: float = 10.0,
    opacity: float = 1.0,
) -> None:
    """Apply Photoshop Drop Shadow (Multiply, Black, 100%, Angle 120, Distance 10px, Spread 4%, Size 10px)."""
    alpha = np.asarray(sprite, dtype=np.float32)[..., 3] / 255.0
    if not alpha.any():
        return

    # Photoshop angle 120° places light at upper-left, casting shadow toward lower-right (+dx, +dy)
    rad = np.radians(angle_deg)
    dx = int(round(-np.cos(rad) * distance))
    dy = int(round(np.sin(rad) * distance))

    pad = int(np.ceil(size_px * 2.0 + abs(dx) + abs(dy) + 8))
    sh_map = np.pad(alpha, ((pad, pad), (pad, pad)), mode="constant", constant_values=0.0)

    # Spread 4%: subtle choke expansion before blur
    if spread_pct > 0:
        dilate_r = max(1, int(round(size_px * (spread_pct / 100.0) * 1.2)))
        k = 2 * dilate_r + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        sh_dilated = cv2.dilate(sh_map, kernel)
        spread_mix = np.clip(spread_pct / 100.0 * 3.0, 0.0, 0.5)
        sh_map = sh_map * (1.0 - spread_mix) + sh_dilated * spread_mix

    sigma = max(0.8, size_px * 0.45)
    sh_blur = cv2.GaussianBlur(sh_map, (0, 0), sigmaX=sigma, sigmaY=sigma)
    cpu_pace()
    sh_blur = np.clip(sh_blur * opacity, 0.0, 1.0)

    # Destination region on canvas shifted by (dx, dy)
    sx0 = px - pad + dx
    sy0 = py - pad + dy
    sx1 = sx0 + sh_blur.shape[1]
    sy1 = sy0 + sh_blur.shape[0]

    cx0 = max(0, sx0)
    cy0 = max(0, sy0)
    cx1 = min(canvas.width, sx1)
    cy1 = min(canvas.height, sy1)
    if cx1 <= cx0 or cy1 <= cy0:
        return

    patch_sh = sh_blur[cy0 - sy0 : cy1 - sy0, cx0 - sx0 : cx1 - sx0][..., None]
    c_arr = np.asarray(canvas, dtype=np.float32)
    # Multiply with pure black (0, 0, 0) at opacity 100% preserves alpha while darkening stage pixels naturally
    c_arr[cy0:cy1, cx0:cx1, :3] *= (1.0 - patch_sh)
    canvas.paste(Image.fromarray(np.clip(c_arr, 0.0, 255.0).round().astype(np.uint8), mode="RGBA"), (0, 0))


def _add_marble_reflection(
    canvas: Image.Image,
    sprite: Image.Image,
    px: int,
    foot_y: int,
    stage_side: str,
) -> None:
    """Create a coordinated marble floor reflection aligned with the room's purple/gold neon lighting."""
    nw, nh = sprite.size
    refl_h = min(int(nh * 0.24), max(0, canvas.height - foot_y))
    if refl_h <= 12:
        return

    refl_src = sprite.crop((0, max(0, nh - refl_h), nw, nh)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    r_arr = np.asarray(refl_src, dtype=np.float32).copy()

    # Directional glossy marble blur (stronger vertical streak, subtle horizontal soften)
    r_arr[..., :3] = cv2.GaussianBlur(r_arr[..., :3], (5, 15), sigmaX=1.0, sigmaY=3.6)
    r_arr[..., 3] = cv2.GaussianBlur(r_arr[..., 3], (5, 15), sigmaX=1.0, sigmaY=3.4)

    # Harmonize reflection tint with the dark purple/gold glossy marble floor
    marble_tint = np.array([56.0, 32.0, 74.0], dtype=np.float32) if stage_side == "left" else np.array([50.0, 28.0, 68.0], dtype=np.float32)
    r_arr[..., :3] = np.clip(r_arr[..., :3] * 0.88 + marble_tint * 0.22, 0.0, 255.0)
    t = np.linspace(0.0, 1.0, refl_h, dtype=np.float32)[:, None]
    fade = 0.48 * ((1.0 - t) ** 1.45)
    r_arr[..., 3] *= fade

    refl = Image.fromarray(np.clip(r_arr, 0.0, 255.0).astype(np.uint8), mode="RGBA")
    canvas.alpha_composite(refl, (px, foot_y - 2))


def _add_floor_shadows(
    canvas: Image.Image,
    sprite: Image.Image,
    px: int,
    foot_y: int,
    box: tuple[int, int, int, int],
) -> None:
    """Anchor shoes cleanly onto the marble floor (tight Contact Shadow + directional Angle-120 Ambient Pool)."""
    x, _y, w, _h = box
    nw, nh = sprite.size
    alpha = np.asarray(sprite, dtype=np.uint8)[..., 3]

    sole_band_h = min(nh, max(12, int(round(nh * 0.045))))
    sole_band = alpha[nh - sole_band_h : nh, :]
    col_has_foot = sole_band.max(axis=0) > 40
    foot_xs = np.flatnonzero(col_has_foot)

    if len(foot_xs) >= 4:
        f_left = px + int(foot_xs[0])
        f_right = px + int(foot_xs[-1])
        f_center = 0.5 * (f_left + f_right)
        f_span = max(36, f_right - f_left)
    else:
        f_left = x + int(w * 0.18)
        f_right = x + int(w * 0.82)
        f_center = 0.5 * (f_left + f_right)
        f_span = max(36, f_right - f_left)

    # 1) Ambient Ground Pool slightly offset toward lower-right (matching Angle 120° key light)
    ambient = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ad = ImageDraw.Draw(ambient)
    amb_pad = max(28, int(round(f_span * 0.35)))
    ad.ellipse(
        [
            int(round(f_left - amb_pad + 8)),
            foot_y - 12,
            int(round(f_right + amb_pad + 14)),
            foot_y + 28,
        ],
        fill=(4, 2, 10, 155),
    )
    ambient = ambient.filter(ImageFilter.GaussianBlur(20.0))
    canvas.alpha_composite(ambient)

    # 2) Tight Contact Shadow directly under the actual shoe soles
    contact = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    if len(foot_xs) >= 2:
        sole_weight = (sole_band.astype(np.float32) / 255.0).max(axis=0)
        strip = np.zeros((9, nw, 4), dtype=np.float32)
        v_prof = np.array([0.20, 0.55, 0.90, 1.0, 1.0, 0.85, 0.50, 0.25, 0.10], dtype=np.float32)[:, None]
        strip[..., 0] = 3.0
        strip[..., 1] = 2.0
        strip[..., 2] = 8.0
        strip[..., 3] = 240.0 * v_prof * sole_weight[None, :]
        strip_im = Image.fromarray(np.clip(strip, 0.0, 255.0).astype(np.uint8), mode="RGBA")
        contact.alpha_composite(strip_im, (px, foot_y - 4))
    else:
        cd = ImageDraw.Draw(contact)
        cd.ellipse(
            [int(round(f_center - f_span * 0.45)), foot_y - 6, int(round(f_center + f_span * 0.45)), foot_y + 6],
            fill=(3, 2, 8, 235),
        )
    contact = contact.filter(ImageFilter.GaussianBlur(4.2))
    canvas.alpha_composite(contact)


def _place_ped_on_stage(
    canvas: Image.Image,
    sprite: Image.Image,
    box: tuple[int, int, int, int],
    stage_side: str = "left",
) -> None:
    x, y, w, h = box
    # Fit full ped height into `h` (1228 px) while keeping natural width
    scale = min(h / max(sprite.height, 1), (w * 1.48) / max(sprite.width, 1))
    nw = max(1, int(round(sprite.width * scale)))
    nh = max(1, int(round(sprite.height * scale)))
    resized = sprite.resize((nw, nh), Image.Resampling.LANCZOS)
    harmonized = _harmonize_and_integrate_sprite(resized, stage_side=stage_side)
    px = x + (w - nw) // 2
    py = y + (h - nh)
    foot_y = y + h

    _add_marble_reflection(canvas, harmonized, px, foot_y, stage_side=stage_side)
    cpu_pace()
    _add_floor_shadows(canvas, harmonized, px, foot_y, box)
    cpu_pace()
    _apply_photoshop_drop_shadow(
        canvas,
        harmonized,
        px,
        py,
        angle_deg=120.0,
        distance=10.0,
        spread_pct=4.0,
        size_px=10.0,
        opacity=1.0,
    )
    cpu_pace()
    canvas.alpha_composite(harmonized, (px, py))
    cpu_pace()


def build_skin_preview_from_files(
    dff_path: str | Path,
    txd_path: str | Path,
    design_image_path: str | Path,
    skin_id: int,
    output_dir: str | Path,
    model_name: str,
    target_texture_index: int | None = None,
    watermark_meta: dict | None = None,
) -> dict:
    """Replace the target texture on an MTA/GTA SA ped and render Front + Back on pro_fashion_background.png."""
    skin_id = int(skin_id)
    if not 0 <= skin_id <= 312:
        raise ValueError("معرّف السكن لازم يكون بين 0 و312.")
    reset_cpu_governor()

    dff_source = Path(dff_path)
    txd_source = Path(txd_path)
    if not dff_source.is_file() or not txd_source.is_file():
        raise ValueError("ملفات DFF/TXD الخاصة بالسكن غير موجودة.")

    stage_path = Path(__file__).resolve().parent.parent / "user_supplied" / STAGE_FILENAME
    if not stage_path.is_file():
        raise ValueError(f"ملف خلفية العرض {STAGE_FILENAME} غير موجود.")

    mesh = read_model(dff_source, require_head=False)
    cpu_pace()
    # Keep original TXD texture dimensions and resolution in Previewer (no 512 downscale here).
    textures = read_dictionary(txd_source)
    cpu_pace()
    default_idx, material_images = bind_materials(mesh, textures, require_head=False)
    cpu_pace()

    if target_texture_index is not None:
        selected = int(target_texture_index)
        if not 0 <= selected < len(textures):
            raise ValueError("رقم الخامة المستهدفة غير صالح لهذا السكن.")
    else:
        selected = _pick_primary_texture(mesh, textures, default_idx)

    target_tex = textures[selected]
    adapted_tex = prepare_uploaded_texture(design_image_path, int(target_tex["width"]), int(target_tex["height"]))
    cpu_pace()

    material_after = [
        adapted_tex if int(tex_idx) == int(selected) else img
        for tex_idx, img in zip(mesh["material_texture"], material_images)
    ]

    # Pose skeleton naturally (breaks stiff T/A-pose & aligns sideways DFFs upright)
    posed_mesh = pose_ped_naturally(mesh)
    cpu_pace()

    front_sprite = render_full_body(
        posed_mesh, material_after, angle=-5, render_w=760, render_h=1420, pitch=6.0, stage_side="left"
    )
    back_sprite = render_full_body(
        posed_mesh, material_after, angle=174, render_w=760, render_h=1420, pitch=6.0, stage_side="right"
    )

    with Image.open(stage_path) as stg:
        stg.load()
        stage = stg.convert("RGBA")

    _place_ped_on_stage(stage, front_sprite, FRONT_BOX, stage_side="left")
    _place_ped_on_stage(stage, back_sprite, BACK_BOX, stage_side="right")
    cpu_pace()

    wm_payload = None
    final_stage = stage.convert("RGB")
    front_marked = front_sprite
    back_marked = back_sprite
    if watermark_meta is not None:
        wm_meta = dict(watermark_meta)
        wm_meta.setdefault("operation", "skin_preview")
        wm_meta.setdefault("skin_id", skin_id)
        wm_payload = build_watermark_payload(**{
            k: wm_meta[k] for k in ("user_id", "username", "server_name", "server_invite", "guild_id", "operation", "skin_id", "timestamp") if k in wm_meta
        })
        final_stage = embed_invisible_watermark(final_stage, wm_payload)
        front_marked = embed_invisible_watermark(front_sprite, wm_payload)
        back_marked = embed_invisible_watermark(back_sprite, wm_payload)

    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    slug = _clean_slug(model_name)
    showcase_path = dest / f"{slug}_{skin_id}_showcase.png"
    front_path = dest / f"{slug}_{skin_id}_front.png"
    back_path = dest / f"{slug}_{skin_id}_back.png"

    final_stage.save(showcase_path, format="PNG", compress_level=2)
    cpu_pace()
    front_marked.save(front_path, format="PNG", compress_level=2)
    cpu_pace()
    back_marked.save(back_path, format="PNG", compress_level=2)
    cpu_pace()
    gc.collect()

    return {
        "showcasePath": showcase_path,
        "frontPath": front_path,
        "backPath": back_path,
        "skinId": skin_id,
        "modelName": model_name,
        "selectedTextureIndex": selected,
        "selectedTextureName": target_tex["name"],
        "selectedTextureSize": (int(target_tex["width"]), int(target_tex["height"])),
        "availableTextures": [
            {
                "index": int(t["index"]),
                "name": str(t["name"]),
                "width": int(t["width"]),
                "height": int(t["height"]),
            }
            for t in textures
        ],
        "watermarkPayload": wm_payload,
    }
