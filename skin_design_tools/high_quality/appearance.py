"""Reference-driven appearance unification for Face Atelier.

The uploaded face is the colour reference for body skin. The freshly fitted face
is never colour-matched back to the model. Body recolouring is limited to a
reviewable per-texture mask and never edits DFF geometry or head-surface UVs.
"""
from __future__ import annotations

from pathlib import Path

import cv2
from scipy.spatial import cKDTree
import os
import numpy as np
from PIL import Image

from engine import (
    _DEFAULT_RENDER_SIZE,
    _ear_triangles,
    cpu_pace,
    landmarks,
    landmarks_model,
    native_chunks,
    patch_txd,
    projection,
    raster_tri_repeat,
    render,
)

_FACE_SKIN_PATCHES = (
    (50, 101, 205, 187, 123),
    (280, 330, 425, 411, 352),
    (10, 109, 108, 151, 337, 338),
)


def _lab(rgb: np.ndarray) -> np.ndarray:
    """OpenCV float Lab, L in 0..100 and a/b in their signed float ranges."""
    return cv2.cvtColor(np.asarray(rgb, dtype=np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def _robust_stats(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(samples, dtype=np.float32).reshape(-1, 3)
    if len(values) < 8:
        raise ValueError("عينة الألوان غير كافية لإجراء المطابقة المرجعية")
    center = np.median(values, axis=0)
    q10, q90 = np.percentile(values, [10, 90], axis=0)
    spread = np.maximum((q90 - q10) / 2.563, 1.0)
    return center.astype(np.float32), spread.astype(np.float32)


def _clean_skin_stats(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ignore dark tattoo ink/creases and extreme highlights when estimating skin center."""
    values = np.asarray(samples, dtype=np.float32).reshape(-1, 3)
    if len(values) < 16:
        return _robust_stats(values)
    l_lo, l_hi = np.percentile(values[:, 0], [25, 90])
    lit = values[(values[:, 0] >= l_lo) & (values[:, 0] <= l_hi)]
    if len(lit) >= 16:
        return _robust_stats(lit)
    return _robust_stats(values)


def _face_skin_reference(image: Image.Image, model: bool = False) -> dict:
    """Read skin colour only from cheek/forehead landmarks in the uploaded face (or in a rendered model head)."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    pts = landmarks_model(image) if model else landmarks(image)
    roi = np.zeros((h, w), dtype=np.uint8)
    for ids in _FACE_SKIN_PATCHES:
        polygon = np.round(pts[list(ids)]).astype(np.int32)
        cv2.fillConvexPoly(roi, cv2.convexHull(polygon), 255)

    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    y, cr, cb = cv2.split(ycc)
    plausible = (y > 8) & (cr > 95) & (cr < 205) & (cb > 45) & (cb < 185)
    use = (roi > 0) & plausible
    if int(use.sum()) < 24:
        use = roi > 0
    if int(use.sum()) < 24:
        raise ValueError("لم أستطع أخذ عينة بشرة موثوقة من صورة الوجه")

    lab = _lab(rgb)
    samples = lab[use]
    center0 = np.median(samples, axis=0)
    mad = np.median(np.abs(samples - center0), axis=0)
    limit = np.maximum(mad * 3.5, np.array([5.0, 4.0, 4.0], dtype=np.float32))
    keep = np.all(np.abs(samples - center0) <= limit, axis=1)
    samples = samples[keep] if int(keep.sum()) >= 24 else samples
    ycc_center = np.median(ycc[use].astype(np.float32), axis=0)
    center, spread = _robust_stats(samples)
    return {
        "points": pts,
        "samples": samples,
        "center": center,
        "spread": spread,
        "ycc_center": ycc_center,
    }


def _skin_like(
    rgb: np.ndarray,
    reference_ycc: np.ndarray,
    model_lab: np.ndarray | None = None,
    allow_shadow: bool = False,
) -> np.ndarray:
    """Strict skin proposal excluding neutral black/grey/white clothing and hats."""
    image = np.asarray(rgb, dtype=np.uint8)
    ycc = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    y, cr, cb = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    sat = hsv[..., 1]

    sep_min = 6.0 if allow_shadow else 10.0
    sat_min = 14 if allow_shadow else 20
    warm_chroma = ((cr - cb) >= sep_min) & (sat >= sat_min) & (y >= 10) & (y <= 248)
    broad_skin = (cr >= 131.0) & (cr <= 185.0) & (cb >= 72.0) & (cb <= 126.0)
    if model_lab is not None:
        lab = _lab(image)
        chroma_dist = np.linalg.norm(lab[..., 1:] - model_lab[1:].reshape(1, 1, 2), axis=2)
        l_limit = 38.0 if allow_shadow else 30.0
        c_limit = 16.0 if allow_shadow else 14.0
        l_dist = np.abs(lab[..., 0] - float(model_lab[0]))
        return (chroma_dist <= c_limit) & (l_dist <= l_limit) & warm_chroma

    ref_cr, ref_cb = float(reference_ycc[1]), float(reference_ycc[2])
    ref_distance = ((cr - ref_cr) / 24.0) ** 2 + ((cb - ref_cb) / 20.0) ** 2
    reference_skin = ref_distance <= 1.25
    return (broad_skin | reference_skin) & warm_chroma


def _body_uv_regions(
    mesh: dict, items: list[dict]
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Rasterize body UVs, protected head UVs, waist-bridge UVs and lower-body UVs."""
    item_by_index = {int(item["index"]): item for item in items}
    body = {
        idx: np.zeros((int(item["height"]), int(item["width"])), dtype=bool)
        for idx, item in item_by_index.items()
    }
    head_uv = {idx: np.zeros_like(mask) for idx, mask in body.items()}
    waist_uv = {idx: np.zeros_like(mask) for idx, mask in body.items()}
    lower_uv = {idx: np.zeros_like(mask) for idx, mask in body.items()}

    vertices = np.asarray(mesh["v"], dtype=np.float64)
    triangles = np.asarray(mesh["tri"], dtype=np.int32)
    head_vertices = np.asarray(mesh["head"], dtype=bool)
    triangle_head = head_vertices[triangles].all(axis=1)
    anatomy = np.asarray(mesh.get("anatomy", np.zeros(len(vertices))), dtype=np.int32)

    if np.any(anatomy == 2):
        tri_all_lower = (anatomy[triangles] == 2).all(axis=1)
        tri_any_lower = (anatomy[triangles] == 2).any(axis=1)
        triangle_lower = tri_all_lower
        triangle_waist = tri_any_lower & (~tri_all_lower)
    else:
        lo, hi = float(vertices[:, 0].min()), float(vertices[:, 0].max())
        centers = vertices[triangles].mean(axis=1)[:, 0]
        triangle_lower = centers < lo + 0.38 * max(hi - lo, 1e-8)
        triangle_waist = np.zeros(len(triangles), dtype=bool)

    triangle_texture = np.asarray(mesh["tri_texture"], dtype=np.int32)
    uv = np.asarray(mesh["uv"], dtype=np.float64)
    for tri_index, tri in enumerate(triangles):
        if tri_index % 120 == 0:
            cpu_pace()
        texture_index = int(triangle_texture[tri_index])
        item = item_by_index.get(texture_index)
        if item is None:
            continue
        if triangle_head[tri_index]:
            target = head_uv[texture_index]
        elif triangle_waist[tri_index]:
            target = waist_uv[texture_index]
        elif triangle_lower[tri_index]:
            target = lower_uv[texture_index]
        else:
            target = body[texture_index]
        region = raster_tri_repeat(
            uv[tri] * np.array([item["width"], item["height"]], dtype=np.float64),
            int(item["width"]),
            int(item["height"]),
        )
        if region is None:
            continue
        yy, xx, _ = region
        target[yy, xx] = True

    for idx in body:
        item = item_by_index.get(idx)
        if item is not None:
            w = int(item["width"])
            if w >= 6:
                huv = head_uv[idx]
                for dst_x, src_x in ((w - 2, w - 3), (w - 1, w - 2), (1, 2), (0, 1)):
                    huv[:, dst_x] |= huv[:, src_x]
        body[idx] &= ~head_uv[idx]
        waist_uv[idx] &= ~head_uv[idx]
        lower_uv[idx] &= ~head_uv[idx] & ~body[idx]
    return body, head_uv, waist_uv, lower_uv


def _strict_skin_pixels(lab: np.ndarray, model_lab: np.ndarray) -> np.ndarray:
    """Skin vs khaki/olive/brown cloth, grey, hair: skin is clearly red-shifted."""
    a_min = max(3.5, 0.45 * float(model_lab[1]))
    c_min = 0.60 * float(np.hypot(model_lab[1], model_lab[2]))
    chroma_dist = np.linalg.norm(lab[..., 1:] - model_lab[1:].reshape(1, 1, 2), axis=2)
    return (
        (lab[..., 1] >= a_min)
        & (np.hypot(lab[..., 1], lab[..., 2]) >= c_min)
        & (chroma_dist <= 12.0)
        & (np.abs(lab[..., 0] - float(model_lab[0])) <= 32.0)
    )


def _accept_lower_skin_islands(item: dict, lower_mask: np.ndarray, model_lab: np.ndarray | None) -> np.ndarray:
    """Lower-body UV islands (bare belly / legs) that really are skin.

    Whole islands are judged, so trousers, shorts, shoes and belts stay untouched even
    when their colour is close to skin, while a bare midriff or legs get recoloured.
    """
    out = np.zeros_like(lower_mask)
    if model_lab is None or not lower_mask.any():
        return out
    rgba = np.asarray(item["image"].convert("RGBA"), dtype=np.uint8)
    lab = _lab(rgba[..., :3])
    strict = _strict_skin_pixels(lab, model_lab) & (rgba[..., 3] > 0)
    count, labels = cv2.connectedComponents(lower_mask.astype(np.uint8), connectivity=8)
    for comp in range(1, count):
        island = labels == comp
        area = int(island.sum())
        if area < 80:
            continue
        if float(strict[island].mean()) >= 0.55:
            out |= island
    return out


def _uv_coverage_mask(mesh: dict, item: dict) -> np.ndarray:
    """Boolean mask of all texels touched by any DFF triangle on `item`."""
    w, h = int(item["width"]), int(item["height"])
    idx = int(item["index"])
    covered = np.zeros((h, w), dtype=bool)
    triangles = np.asarray(mesh["tri"], dtype=np.int32)
    tri_texture = np.asarray(mesh["tri_texture"], dtype=np.int32)
    uv = np.asarray(mesh["uv"], dtype=np.float64) * np.array([w, h], dtype=np.float64)
    for tri_index, tri in enumerate(triangles):
        if int(tri_texture[tri_index]) != idx:
            continue
        region = raster_tri_repeat(uv[tri], w, h)
        if region is not None:
            covered[region[0], region[1]] = True
    return covered


def _auto_skin_mask(
    image: Image.Image,
    safe_body: np.ndarray,
    reference_ycc: np.ndarray,
    model_lab: np.ndarray | None = None,
) -> np.ndarray:
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    candidate = safe_body & _skin_like(rgb, reference_ycc, model_lab=model_lab) & (rgba[..., 3] > 0)
    if not candidate.any():
        return candidate
    close_k = 5 if min(candidate.shape[:2]) >= 400 else 3
    closed = cv2.morphologyEx(candidate.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8)) > 0
    candidate = closed & safe_body & (rgba[..., 3] > 0)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8), 8)
    min_comp = 28 if min(candidate.shape[:2]) >= 400 else 12
    if count > 1:
        kept = np.zeros_like(candidate)
        for component in range(1, count):
            if stats[component, cv2.CC_STAT_AREA] >= min_comp:
                kept[labels == component] = True
        candidate = kept
    return candidate


def _padding_skin_mask(
    image: Image.Image,
    all_uv: np.ndarray,
    mask: np.ndarray,
    head_uv: np.ndarray,
    reference_ycc: np.ndarray,
    model_lab: np.ndarray | None,
    grow: int = 14,
) -> np.ndarray:
    """Skin-coloured texels OUTSIDE every UV triangle (UV padding / bleed + flat fill).

    They are never mapped on the model, but mip-mapping and bilinear filtering pull
    them in at UV borders, so an un-recoloured brown halo shows around hands/arms and
    a tan strip under the neck. Only warm skin-like texels connected to the recoloured
    mask (within `grow` px) are taken; neutral clothing/hair padding is left alone.
    """
    rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    rgb = rgba[..., :3]
    if not mask.any():
        return np.zeros_like(mask)
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    warm = ((ycc[..., 1] - ycc[..., 2]) >= 6.0) & (hsv[..., 1] >= 14) & (ycc[..., 0] >= 10) & (ycc[..., 0] <= 250)
    pad = (~all_uv) & warm & (rgba[..., 3] > 0) & (~head_uv)
    if model_lab is not None:
        lab_p = _lab(rgb)
        a_min = max(3.5, 0.35 * float(model_lab[1]))
        pad &= (lab_p[..., 1] >= a_min) & (np.hypot(lab_p[..., 1], lab_p[..., 2]) >= 0.55 * float(np.hypot(model_lab[1], model_lab[2])))
    if not pad.any():
        return pad
    k = 2 * int(grow) + 1
    near = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    seed = pad & near
    if not seed.any():
        return seed
    # keep only padding connected to the seed (flood through warm padding)
    count, labels = cv2.connectedComponents(pad.astype(np.uint8), connectivity=8)
    keep_ids = np.unique(labels[seed])
    keep_ids = keep_ids[keep_ids > 0]
    return np.isin(labels, keep_ids) & pad


def _read_mask_override(path: str | Path, size: tuple[int, int], safe_body: np.ndarray) -> np.ndarray:
    with Image.open(path) as opened:
        if opened.size != size:
            raise ValueError(f"أبعاد القناع لازم تكون {size[0]}×{size[1]} بكسل دون تغيير")
        rgba = np.asarray(opened.convert("RGBA"), dtype=np.uint8)
    gray = cv2.cvtColor(rgba, cv2.COLOR_RGBA2GRAY)
    binary = (gray >= 128) & (rgba[..., 3] >= 128)
    return binary & safe_body


def _dark_tattoo_mask(
    lab: np.ndarray,
    ycc: np.ndarray,
    mask: np.ndarray,
    excluded_holes: np.ndarray | None = None,
) -> np.ndarray:
    """Detect local-contrast tattoo ink without falsely flagging broad warm lower-belly/back shadows."""
    l_chan = lab[..., 0]
    warmth = ycc[..., 1].astype(np.float32) - ycc[..., 2].astype(np.float32)
    k = min(25, max(13, int(round(min(l_chan.shape[:2]) * 13.0 / 256.0)) | 1))
    blur_l = cv2.GaussianBlur(l_chan, (k, k), 0)
    ink = mask & (
        ((l_chan < 24.0) & ((blur_l - l_chan) >= 2.8) & (warmth < 16.0))
        | ((l_chan < 20.5) & (warmth < 9.5))
        | ((l_chan < 11.5) & (warmth < 11.5))
    )
    if excluded_holes is not None and excluded_holes.shape == mask.shape and excluded_holes.any():
        # Feather 1px around dark tattoo cores excluded from skin_mask so no square borders appear.
        hole_ring = cv2.dilate(excluded_holes.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
        ink |= mask & hole_ring & (l_chan < 23.0) & (warmth < 15.0)
    return ink


def _transfer_full_reference(
    base: Image.Image,
    mask: np.ndarray,
    source_stats: tuple[np.ndarray, np.ndarray],
    body_stats: tuple[np.ndarray, np.ndarray],
    protect_dark_ink: bool = True,
    pixel_weight: np.ndarray | None = None,
    max_l_gain: float = 1.05,
    max_l_over_target: float | None = 3.0,
    lift_body_shadow: bool = False,
    all_uv: np.ndarray | None = None,
    shading_preserve: float = 0.14,
    excluded_holes: np.ndarray | None = None,
) -> Image.Image:
    """Natural Lab skin transfer preserving muscle depth, UV borders, and crisp tattoo ink."""
    rgba = np.asarray(base.convert("RGBA"), dtype=np.uint8)
    if not mask.any():
        return Image.fromarray(rgba)
    source_center, source_spread = source_stats
    body_center, body_spread = body_stats
    lab = _lab(rgba[..., :3])
    ycc = cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2YCrCb)

    gain = np.empty(3, dtype=np.float32)
    gain[0] = np.clip(source_spread[0] / max(float(body_spread[0]), 1.0), 0.70, max_l_gain)
    gain[1:] = np.clip(source_spread[1:] / np.maximum(body_spread[1:], 1.0), 0.65, 1.20)

    dark_ink = _dark_tattoo_mask(lab, ycc, mask, excluded_holes=excluded_holes)
    lab_l = lab[..., 0].copy()

    if lift_body_shadow and float(source_center[0]) > float(body_center[0]) + 2.0:
        shadow_pivot = float(body_center[0]) - 3.5
        deep_skin = mask & (~dark_ink) & (lab[..., 0] < shadow_pivot) & (lab[..., 0] >= 9.5)
        if deep_skin.any():
            compressed_l = shadow_pivot + (lab[..., 0] - shadow_pivot) * 0.35
            lab_l = np.where(deep_skin, compressed_l, lab_l)

    transferred_l = (lab_l - float(body_center[0])) * gain[0] + float(source_center[0])
    keep_l = float(np.clip(shading_preserve, 0.0, 0.30))
    blended_l = (1.0 - keep_l) * transferred_l + keep_l * np.where(
        lab_l > 0.0,
        np.clip(lab_l + (float(source_center[0]) - float(body_center[0])) * 0.75, 0.0, 100.0),
        lab[..., 0],
    )
    if max_l_over_target is not None:
        blended_l = np.minimum(blended_l, float(source_center[0]) + float(max_l_over_target))
    blended_l = np.clip(blended_l, 0.0, 100.0)

    new_a = np.clip(
        (lab[..., 1] - float(body_center[1])) * gain[1] + float(source_center[1]),
        -128.0,
        127.0,
    )
    new_b = np.clip(
        (lab[..., 2] - float(body_center[2])) * gain[2] + float(source_center[2]),
        -128.0,
        127.0,
    )

    mapped_lab = np.stack([blended_l, new_a, new_b], axis=-1).astype(np.float32)
    rgb_mapped = np.clip(cv2.cvtColor(mapped_lab, cv2.COLOR_LAB2RGB) * 255.0, 0.0, 255.0)

    # Soften mask edges only against adjacent mapped UV content, never fading at ~all_uv UV borders.
    blur_base = (mask | (~all_uv)) if (all_uv is not None and all_uv.shape == mask.shape) else mask
    soft = cv2.GaussianBlur(blur_base.astype(np.float32), (5, 5), 0)
    edit_weight = np.where(mask, np.clip(soft * 1.12, 0.40, 1.0), 0.0).astype(np.float32)

    if pixel_weight is not None and pixel_weight.shape == mask.shape:
        edit_weight *= np.clip(pixel_weight.astype(np.float32), 0.0, 1.0)

    if protect_dark_ink and dark_ink.any():
        ink_soft = cv2.GaussianBlur(dark_ink.astype(np.float32), (5, 5), 0)
        edit_weight *= np.clip(1.0 - ink_soft * 0.96, 0.02, 1.0)

    cpu_pace()
    orig_f = rgba[..., :3].astype(np.float32)
    blended = orig_f * (1.0 - edit_weight[..., None]) + rgb_mapped * edit_weight[..., None]
    out = rgba.copy()
    out[mask, :3] = np.clip(blended[mask], 0.0, 255.0).round().astype(np.uint8)
    return Image.fromarray(out)


def _clear_hair_reference(image: Image.Image, skin_ref: dict) -> tuple[np.ndarray | None, str]:
    """Return hair samples only when the uploaded portrait shows textured hair clearly."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    pts = skin_ref["points"]
    face_height = float(pts[152, 1] - pts[10, 1])
    face_width = float(abs(pts[454, 0] - pts[234, 0]))
    if face_height < 28 or face_width < 20:
        return None, "منطقة الشعر في المرجع صغيرة أو غير واضحة؛ لون الشعر الأصلي محفوظ"
    center_x = float((pts[234, 0] + pts[454, 0]) * 0.5)
    y1 = int(np.floor(pts[10, 1] - 0.06 * face_height))
    y0 = int(np.floor(pts[10, 1] - 0.56 * face_height))
    x0 = int(np.floor(center_x - 0.58 * face_width))
    x1 = int(np.ceil(center_x + 0.58 * face_width))
    y0, y1 = max(0, y0), min(rgb.shape[0], y1)
    x0, x1 = max(0, x0), min(rgb.shape[1], x1)
    if y1 - y0 < max(8, int(0.12 * face_height)) or x1 - x0 < 12:
        return None, "المرجع أصلع أو الشعر/أعلى الرأس غير ظاهر بما يكفي؛ لون الشعر الأصلي محفوظ"

    patch = rgb[y0:y1, x0:x1]
    patch_lab = _lab(patch)
    skin_lab = skin_ref["center"].reshape(1, 1, 3)
    candidate = (
        (np.abs(patch_lab[..., 0] - skin_lab[..., 0]) >= 13.0)
        | (np.linalg.norm(patch_lab[..., 1:] - skin_lab[..., 1:], axis=2) >= 15.0)
    )
    ph, pw = candidate.shape
    local_y, local_x = np.mgrid[:ph, :pw]
    scalp_center_y = float(pts[10, 1] - y0 - 0.24 * face_height)
    scalp_region = (
        ((local_x + x0 - center_x) / max(0.62 * face_width, 1.0)) ** 2
        + ((local_y - scalp_center_y) / max(0.34 * face_height, 1.0)) ** 2
        <= 1.0
    )
    candidate &= scalp_region
    border_n = max(2, int(min(ph, pw) * 0.05))
    border_samples = np.concatenate(
        (
            patch_lab[:border_n].reshape(-1, 3),
            patch_lab[-border_n:].reshape(-1, 3),
            patch_lab[:, :border_n].reshape(-1, 3),
            patch_lab[:, -border_n:].reshape(-1, 3),
        ),
        axis=0,
    )
    background_center = np.median(border_samples, axis=0)
    background_distance = np.linalg.norm(patch_lab - background_center.reshape(1, 1, 3), axis=2)
    candidate &= background_distance >= 10.0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8), 8)
    bottom_start = max(0, int(ph * 0.72))
    central_start, central_end = int(pw * 0.10), int(pw * 0.90)
    connected = np.unique(labels[bottom_start:, central_start:central_end])
    keep_ids = [
        comp for comp in connected
        if comp > 0 and stats[comp, cv2.CC_STAT_AREA] >= max(30, int(ph * pw * 0.025))
    ]
    if not keep_ids:
        return None, "لا توجد خصل شعر واضحة متصلة بمنطقة الجبهة؛ اللون الأصلي محفوظ"
    candidate = np.isin(labels, keep_ids)
    coverage = float(candidate.mean())
    if coverage < 0.10 or coverage > 0.88:
        return None, "قد يكون المرجع أصلعًا أو عليه قبعة/غطاء؛ لون الشعر الأصلي محفوظ"

    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    edge_density = float((np.abs(lap[candidate]) > 10.0).mean()) if candidate.any() else 0.0
    colour_spread = float(np.mean(np.std(_lab(patch)[candidate], axis=0))) if candidate.any() else 0.0
    sobel_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    row_coverage = (sobel_y > max(18.0, float(np.percentile(sobel_y, 85)))).mean(axis=1)
    middle_rows = row_coverage[int(ph * 0.18):int(ph * 0.88)]
    flat_brim = bool(len(middle_rows) and float(middle_rows.max()) > 0.72)
    if flat_brim or (edge_density < 0.025 and colour_spread < 6.0):
        return None, "الشعر/القبعة في المرجع غير مؤكد بصريًا؛ اللون الأصلي محفوظ"

    samples = _lab(patch)[candidate]
    center = np.median(samples, axis=0)
    mad = np.median(np.abs(samples - center), axis=0)
    keep = np.all(np.abs(samples - center) <= np.maximum(mad * 3.5, 4.0), axis=1)
    samples = samples[keep] if int(keep.sum()) >= 20 else samples
    return samples, "وجدت خصل شعر واضحة في صورة المرجع"


def _sample_model_skin_lab(mesh: dict, item: dict) -> np.ndarray | None:
    """Sample original model skin Lab directly from rendered face cheeks/forehead."""
    try:
        model_view, _, _ = render(mesh, item["image"], max(_DEFAULT_RENDER_SIZE, *item["image"].size), 0)
        return _face_skin_reference(model_view, model=True)["center"]
    except Exception:
        return None


def _hair_geometry_uv(mesh: dict, item: dict, selected: int) -> np.ndarray | None:
    """UV texels that geometrically belong to HAIR, whatever their colour (or None if unsure).

    Colour alone cannot separate warm brown / auburn hair from skin. The model's own geometry can:
    triangles above the hairline (top cap of the head) and triangles behind the ear plane and above
    chin level (sides/back of the skull) are hair. Hairline = top of the forehead in the model's
    own rendered face landmarks. Face, ears and neck are not touched.
    Model axes: v[:,0] up, v[:,1] forward, v[:,2] lateral (see engine.projection).
    """
    try:
        size = max(_DEFAULT_RENDER_SIZE, *item["image"].size)
        view, _, _ = render(mesh, item["image"], size, 0)
        pts = _face_skin_reference(view, model=True)["points"]
    except Exception:
        return None
    v = np.asarray(mesh["v"], dtype=np.float64)
    head = np.asarray(mesh["head"], dtype=bool)
    tri = np.asarray(mesh["tri"], dtype=np.int32)
    tri_tex = np.asarray(mesh["tri_texture"], dtype=np.int32)
    hv = v[head]
    lo, hi = float(hv[:, 0].min()), float(hv[:, 0].max())
    span = (hi - lo) * 1.18
    cy = (hi + lo) / 2.0

    def up_of(screen_y: float) -> float:                    # inverse of engine.projection's vertical axis
        return cy + (size / 2.0 - float(screen_y)) / size * span

    up_hairline = up_of(pts[10, 1])
    up_chin = up_of(pts[152, 1])
    face_h = up_hairline - up_chin
    if face_h <= 1e-6:
        return None
    ear_tris = _ear_triangles(mesh, int(selected))
    f_ear = None
    ear_depth = 0.0
    if ear_tris.any():
        f_ear = float(np.mean(v[tri[ear_tris]][..., 1]))
        ear_depth = float(np.ptp(v[tri[ear_tris]][..., 1]))
    cent = v[tri].mean(axis=1)
    on_head = head[tri].any(axis=1) & (tri_tex == int(selected)) & ~ear_tris
    top_cap = cent[:, 0] > up_hairline + 0.02 * face_h
    back = np.zeros_like(top_cap)
    if f_ear is not None:
        back = (cent[:, 1] < f_ear - 0.35 * ear_depth) & (cent[:, 0] > up_chin + 0.10 * face_h)
    hair_tris = on_head & (top_cap | back)
    if not hair_tris.any():
        return None
    w, h = int(item["width"]), int(item["height"])
    uv = np.asarray(mesh["uv"], dtype=np.float64) * np.array([w, h], dtype=np.float64)
    out = np.zeros((h, w), dtype=bool)
    for ti in np.flatnonzero(hair_tris):
        r = raster_tri_repeat(uv[tri[ti]], w, h)
        if r is not None:
            out[r[0], r[1]] = True
    return out


def _head_skin_uv_region(
    mesh: dict,
    item: dict,
    head_mask: np.ndarray,
    face_blend: np.ndarray,
    reference_ycc: np.ndarray,
    model_center: np.ndarray | None = None,
    body_mask: np.ndarray | None = None,
    hair_geo: np.ndarray | None = None,
) -> np.ndarray:
    """Original clean skin pixels on the forehead/neck/ears outside the newly pasted face."""
    rgba = np.asarray(item["image"].convert("RGBA"), dtype=np.uint8)
    rgb = rgba[..., :3]
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).astype(np.int16)
    y, cr, cb = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    warm_skin = (cr - cb >= 9) & (y >= 24) & (y <= 245)
    expanded_head = cv2.dilate(head_mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    if body_mask is not None and body_mask.shape == head_mask.shape:
        expanded_head &= ~body_mask
    surface = head_mask | expanded_head
    candidate = surface & _skin_like(rgb, reference_ycc, model_lab=model_center) & warm_skin & (rgba[..., 3] > 0)
    if face_blend.shape == candidate.shape:
        candidate &= face_blend < 0.98
    if not candidate.any():
        return candidate

    lab = _lab(rgb)
    if model_center is None:
        model_center = _sample_model_skin_lab(mesh, item)
    if model_center is None:
        seed = candidate & (y >= 28) & (cr - cb >= 12)
        if int(seed.sum()) >= 20:
            model_center = np.median(lab[seed], axis=0)
    if model_center is None:
        return np.zeros_like(candidate)

    dl = lab[..., 0] - float(model_center[0])
    close = (
        (dl >= -22.0)
        & (dl <= 34.0)
        & (np.linalg.norm(lab[..., 1:] - model_center[1:].reshape(1, 1, 2), axis=2) <= 14.0)
        & (lab[..., 0] >= 22.0)
    )
    # v24: blond / grey / white hair is colour-neutral (Lab a* ~ 0) while skin is
    # reddish (a* ~ 8-10). The old chroma-distance test accepted pale hair as skin,
    # which painted pink speckles over the scalp. Require real skin redness.
    skin_a_min = max(3.5, 0.45 * float(model_center[1]))
    skin_c_min = 0.60 * float(np.hypot(model_center[1], model_center[2]))
    not_hair = (lab[..., 1] >= skin_a_min) & (np.hypot(lab[..., 1], lab[..., 2]) >= skin_c_min)
    candidate &= close & not_hair
    closed = cv2.morphologyEx(candidate.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    candidate = closed & surface & warm_skin & not_hair & (lab[..., 0] >= 22.0) & (rgba[..., 3] > 0)
    # v24k: flushed skin (ear rims, lips of the model) is much redder than the cheek (a* 25-35 vs ~13) and
    # failed the chroma-distance test, so it stayed bright coral next to the recoloured face. It is not
    # hair (geometry decides that below), so take it as skin; the chroma compression then calms it.
    flushed = (
        surface
        & (lab[..., 1] >= max(float(model_center[1]) + 6.0, 17.0))
        & (lab[..., 2] >= 10.0)
        & (lab[..., 0] >= 30.0) & (lab[..., 0] <= 88.0)
        & (rgba[..., 3] > 0)
    )
    candidate |= flushed
    if face_blend.shape == candidate.shape:
        candidate &= face_blend < 0.98
    # v24: anti-aliased hairline / ear-rim texels are a skin+hair mixture that fails the
    # strict test, which left a light outline around the forehead. Grow the mask a few
    # texels into mildly reddish, non-dark neighbours (never into dark or neutral hair).
    if candidate.any():
        a_floor = max(3.0, 0.30 * float(model_center[1]))
        relaxed = (
            surface
            & (lab[..., 1] >= a_floor)
            & ((lab[..., 2] - lab[..., 1]) >= 2.0)
            & (lab[..., 0] >= 24.0)
            & (lab[..., 0] <= 97.0)
            & (rgba[..., 3] > 0)
        )
        if face_blend.shape == candidate.shape:
            relaxed &= face_blend < 0.98
        if hair_geo is not None and hair_geo.shape == relaxed.shape:
            relaxed &= ~hair_geo           # never grow skin into texels that geometry says are hair (beige halo)
        grown = candidate.copy()
        for _ in range(4):
            grown |= (cv2.dilate(grown.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & relaxed
        candidate = grown
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8), 8)
    if count > 1:
        kept = np.zeros_like(candidate)
        for component in range(1, count):
            if stats[component, cv2.CC_STAT_AREA] >= 10:
                kept[labels == component] = True
        candidate = kept
    if hair_geo is not None and hair_geo.shape == candidate.shape and model_center is not None:
        # v24k: geometry says hair -> not skin, unless the texel is unmistakably skin-coloured
        # (a bald scalp). Warm brown / auburn hair used to be recoloured with the skin transfer.
        clearly_skin = _strict_skin_pixels(lab, np.asarray(model_center, np.float32))
        candidate &= ~(hair_geo & ~clearly_skin)
    return candidate


def _pasted_face_skin_stats(
    face_texture: Image.Image,
    face_blend: np.ndarray,
    reference: dict,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Measure actual clean skin Lab from the baked face (excluding beard/shadow) so body/neck match it."""
    fb = np.asarray(face_blend, dtype=np.float32)
    rgb = np.asarray(face_texture.convert("RGB"), dtype=np.uint8)
    if fb.shape != rgb.shape[:2]:
        return None
    lab_all = _lab(rgb)
    skin_px = (fb >= 0.65) & _skin_like(rgb, reference["ycc_center"]) & (lab_all[..., 0] >= 22.0)
    if int(skin_px.sum()) < 24:
        skin_px = (fb >= 0.65) & _skin_like(rgb, reference["ycc_center"])
    if int(skin_px.sum()) < 24:
        skin_px = fb >= 0.70
    if int(skin_px.sum()) < 16:
        return None
    lab_px = lab_all[skin_px]
    lo, hi = np.percentile(lab_px[:, 0], [22, 72])
    core = lab_px[(lab_px[:, 0] >= lo) & (lab_px[:, 0] <= hi)]
    if len(core) < 12:
        core = lab_px
    return _clean_skin_stats(core)


def _forehead_neck_stats(
    face_texture: Image.Image,
    face_blend: np.ndarray,
    reference: dict,
    fallback: tuple[np.ndarray, np.ndarray],
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Sample clean upper-face (forehead) and lower-face (chin/jaw skin excluding dark beard) separately."""
    fb = np.asarray(face_blend, dtype=np.float32)
    rgb = np.asarray(face_texture.convert("RGB"), dtype=np.uint8)
    if fb.shape != rgb.shape[:2]:
        return fallback, fallback
    lab_all = _lab(rgb)
    min_skin_l = max(18.0, float(fallback[0][0]) - 9.0)
    skin_px = (fb >= 0.55) & _skin_like(rgb, reference["ycc_center"]) & (lab_all[..., 0] >= min_skin_l)
    ys = np.where(skin_px)[0]
    if len(ys) < 24:
        return fallback, fallback
    y_lo, y_hi = int(ys.min()), int(ys.max())
    span = max(y_hi - y_lo, 1)
    upper_mask = skin_px & (np.arange(rgb.shape[0])[:, None] <= y_lo + int(0.42 * span))
    lower_mask = skin_px & (np.arange(rgb.shape[0])[:, None] >= y_lo + int(0.58 * span))

    def _clean_region(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if int(mask.sum()) < 12:
            return fallback
        px = lab_all[mask]
        p_lo, p_hi = np.percentile(px[:, 0], [30, 74])
        sub = px[(px[:, 0] >= p_lo) & (px[:, 0] <= p_hi)]
        return _clean_skin_stats(sub if len(sub) >= 8 else px)

    return _clean_region(upper_mask), _clean_region(lower_mask)


def _pull_ear_to_skin(arr: np.ndarray, region: np.ndarray, target_center: np.ndarray, dead: float = 5.0, keep: float = 0.35) -> np.ndarray:
    """Compress chroma outliers (ears, rims, flushed patches) toward the skin target.

    Ears are naturally redder than the face; after a mean/std transfer they stay visibly
    pink next to a duller face. Chroma beyond `dead` units from the target is scaled by
    `keep`; shading (L) and fine detail are left alone.
    """
    if not region.any():
        return arr
    out = arr.copy()
    lab = _lab(out[..., :3])
    center = np.asarray(target_center, dtype=np.float32)[1:]
    dev = lab[..., 1:] - center.reshape(1, 1, 2)
    norm = np.linalg.norm(dev, axis=2)
    scale = np.where(norm > dead, (dead + (norm - dead) * keep) / np.maximum(norm, 1e-6), 1.0).astype(np.float32)
    mixed = lab.copy()
    mixed[..., 1:] = center.reshape(1, 1, 2) + dev * scale[..., None]
    rgb = np.clip(cv2.cvtColor(mixed, cv2.COLOR_LAB2RGB) * 255.0, 0, 255).round().astype(np.uint8)
    out[region, :3] = rgb[region]
    return out


def _seam_offsets(arr: np.ndarray, skin_outside: np.ndarray, face_blend: np.ndarray, reference_ycc: np.ndarray, sigma_local: float = 7.0) -> dict | None:
    """Local Lab difference (inside face minus outside skin) along the pasted-face boundary.

    Positive dL = the surrounding skin is darker than the face next to it. Shared by the
    correction (`_harmonize_face_seam`) and by the regression tests, so both use one definition.
    """
    fb = np.asarray(face_blend, dtype=np.float32)
    if fb.shape != skin_outside.shape or not skin_outside.any():
        return None
    core = fb >= 0.60
    if int(core.sum()) < 200:
        return None
    rgb = arr[..., :3]
    lab = _lab(rgb)
    skin_now = _skin_like(rgb, reference_ycc, allow_shadow=True)
    sel = core & skin_now
    med_l = float(np.median(lab[sel][:, 0])) if sel.sum() > 50 else float(np.median(lab[core][:, 0]))
    inner_ring = core & (cv2.erode(core.astype(np.uint8), np.ones((11, 11), np.uint8)) == 0)
    inner = inner_ring & skin_now & (np.abs(lab[..., 0] - med_l) <= 22.0)
    near = cv2.dilate(core.astype(np.uint8), np.ones((19, 19), np.uint8)) > 0
    # measure only on real skin: the mask also contains hairline-fringe texels (skin+hair mixtures)
    outer = near & skin_outside & skin_now & (fb < 0.05) & (lab[..., 1] >= 5.0) & (lab[..., 0] >= 28.0)
    if int(inner.sum()) < 40 or int(outer.sum()) < 40:
        return None

    def smooth(values, mask, sigma):
        m = mask.astype(np.float32)
        weight = cv2.GaussianBlur(m, (0, 0), sigma)
        acc = np.stack([cv2.GaussianBlur(values[..., c] * m, (0, 0), sigma) for c in range(3)], axis=-1)
        return acc / np.maximum(weight[..., None], 1e-6), weight

    local_inner, w_in = smooth(lab, inner, sigma_local)
    local_outer, w_out = smooth(lab, outer, sigma_local)
    band = outer & (w_in > 0.02) & (w_out > 0.02)
    if int(band.sum()) < 40:
        return None
    offset_band = (local_inner - local_outer) * band[..., None]
    return dict(lab=lab, core=core, band=band, offset_band=offset_band, skin_now=skin_now, local_inner=local_inner, local_outer=local_outer)


def _harmonize_face_seam(
    arr: np.ndarray,
    skin_outside: np.ndarray,
    face_blend: np.ndarray,
    reference_ycc: np.ndarray,
    tau: float = 34.0,
    sigma_local: float = 7.0,
    sigma_field: float = 16.0,
    max_dl: float = 16.0,
    max_dab: float = 7.0,
    strength: float = 0.92,
) -> np.ndarray:
    """Remove the colour step between the pasted face and the surrounding head/neck skin.

    The face comes from a photograph (its own lighting) while the rest of the head keeps the
    model's baked shading, so the boundary can show a clear lightness step (e.g. a darker
    forehead band above a brighter face, or a bright neck under a darker jaw). We measure the
    local Lab difference just outside vs just inside the face boundary, spread it into a
    smooth offset field, and apply it to the surrounding skin, fading out with distance from
    the face so the body keeps its own tone further away. Hair and non-skin are untouched.
    """
    fb = np.asarray(face_blend, dtype=np.float32)
    meas = _seam_offsets(arr, skin_outside, fb, reference_ycc, sigma_local)
    if meas is None:
        return arr
    out = arr.copy()
    rgb = out[..., :3]
    lab, core, band, offset_band, skin_now = meas["lab"], meas["core"], meas["band"], meas["offset_band"], meas["skin_now"]
    local_inner, local_outer = meas["local_inner"], meas["local_outer"]

    def smooth(values: np.ndarray, mask: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
        m = mask.astype(np.float32)
        weight = cv2.GaussianBlur(m, (0, 0), sigma)
        acc = np.stack([cv2.GaussianBlur(values[..., c] * m, (0, 0), sigma) for c in range(3)], axis=-1)
        return acc / np.maximum(weight[..., None], 1e-6), weight

    field, w_field = smooth(offset_band, band, sigma_field)
    # The field is only trustworthy near measured boundary texels. Where the band is sparse (a short side
    # segment) an average of FAR segments of opposite sign made the local step worse, so its influence fades
    # with the local band density.
    trust = np.clip(w_field / 0.10, 0.0, 1.0)[..., None]
    field = np.where((w_field > 1e-3)[..., None], field * trust, 0.0)
    field[..., 0] = np.clip(field[..., 0], -max_dl, max_dl)
    ab = field[..., 1:]
    n = np.linalg.norm(ab, axis=2, keepdims=True)
    field[..., 1:] = ab * np.minimum(1.0, max_dab / np.maximum(n, 1e-6))

    dist = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5)
    fade = np.exp(-dist / float(tau)).astype(np.float32)
    # The correction must reach the feathered rim (0.05 <= fb < 0.60) and taper to zero where it
    # meets the face; stopping at fb < 0.05 left a visible dashed step along the boundary.
    apply_mask = skin_outside & (fb < 0.60) & (lab[..., 0] >= 20.0) & (lab[..., 1] >= 1.0)
    taper = np.clip(1.0 - fb / 0.60, 0.0, 1.0).astype(np.float32)
    # Fringe texels (skin+hair mixtures) get a slightly gentler correction. The weight must vary
    # smoothly: a hard skin/non-skin switch left a dotted line of uncorrected texels along the hairline.
    likeness = np.clip(0.60 + 0.40 * cv2.GaussianBlur(skin_now.astype(np.float32), (0, 0), 1.6), 0.0, 1.0)
    weight = (fade * strength * likeness * taper * apply_mask.astype(np.float32))[..., None]
    mixed = lab + field * weight
    rgb_new = np.clip(cv2.cvtColor(mixed.astype(np.float32), cv2.COLOR_LAB2RGB) * 255.0, 0, 255).round().astype(np.uint8)
    out[..., :3] = np.where(weight > 0, rgb_new, rgb)
    return out


def _align_head_skin_to_face(
    arr: np.ndarray,
    hd_part: np.ndarray,
    face_blend: np.ndarray,
    reference_ycc: np.ndarray,
) -> np.ndarray:
    """Softly feather the 0<fb<0.50 outer rim so chin-to-neck and forehead-to-face transitions are seamless."""
    fb = np.asarray(face_blend, dtype=np.float32)
    if fb.shape != hd_part.shape or not hd_part.any():
        return arr
    rim = hd_part & (fb > 0.0) & (fb < 0.50)
    if not rim.any():
        return arr
    rim_dil = cv2.dilate(rim.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
    lab_now = _lab(arr[..., :3])
    skin_guard = _skin_like(arr[..., :3], reference_ycc, allow_shadow=True) & (lab_now[..., 0] >= 18.0)
    feather_mask = rim_dil & (hd_part | ((fb < 0.50) & skin_guard)) & skin_guard
    if not feather_mask.any():
        return arr
    w_mask = feather_mask.astype(np.float32)
    b_num = cv2.GaussianBlur(arr[..., :3].astype(np.float32) * w_mask[..., None], (5, 5), 0)
    b_den = np.maximum(cv2.GaussianBlur(w_mask, (5, 5), 0), 1e-6)
    blur = b_num / b_den[..., None]
    w = np.where(feather_mask & (b_den > 1e-3), 0.42 * np.clip(1.0 - np.abs(fb - 0.22) / 0.34, 0.0, 1.0), 0.0)[..., None]
    out = arr.copy()
    out[..., :3] = np.clip(arr[..., :3].astype(np.float32) * (1.0 - w) + blur * w, 0.0, 255.0).round().astype(np.uint8)
    return out


def _seal_head_uv_seams(
    arr: np.ndarray,
    hd_part: np.ndarray,
    face_blend: np.ndarray,
    all_uv: np.ndarray | None,
    reference_ycc: np.ndarray,
) -> np.ndarray:
    """Eliminate UV-mirror and unmapped-gutter seam lines along forehead, nose, chin, and neck."""
    out = arr.copy()
    h_tex, w_tex = out.shape[:2]
    fb = np.asarray(face_blend, dtype=np.float32)
    has_fb = fb.shape == hd_part.shape
    skin_surface = hd_part | ((fb >= 0.35) if has_fb else False)

    if w_tex >= 12:
        for dst_x, src_x in (
            (w_tex - 4, w_tex - 5),
            (w_tex - 3, w_tex - 4),
            (w_tex - 2, w_tex - 3),
            (w_tex - 1, w_tex - 2),
            (3, 4),
            (2, 3),
            (1, 2),
            (0, 1),
        ):
            in_gutter = (~all_uv[:, dst_x]) if (all_uv is not None and all_uv.shape == hd_part.shape) else False
            edge_l = _lab(out[:, dst_x : dst_x + 1, :3])[:, 0, 0]
            src_l = _lab(out[:, src_x : src_x + 1, :3])[:, 0, 0]
            weak_edge = (~skin_surface[:, dst_x]) | in_gutter | (edge_l < src_l - 4.0)
            # Also heal mirror-axis lighting cliffs on skin (L>=34) right at the outermost 2px seam.
            is_outer_mirror = dst_x in (w_tex - 2, w_tex - 1, 0, 1)
            mirror_cliff = is_outer_mirror & (edge_l >= 34.0) & (src_l >= 34.0) & (np.abs(edge_l - src_l) >= 4.0)
            row_fill = skin_surface[:, src_x] & (weak_edge | mirror_cliff) & (out[:, dst_x, 3] > 0)
            if has_fb and not is_outer_mirror:
                row_fill &= (fb[:, dst_x] < 0.72) | in_gutter | (~skin_surface[:, dst_x])
            if row_fill.any():
                if is_outer_mirror:
                    # Smoothly blend 75% toward inward column so mirror seam has zero step cliff.
                    out[row_fill, dst_x, :3] = np.clip(
                        out[row_fill, dst_x, :3].astype(np.float32) * 0.25 + out[row_fill, src_x, :3].astype(np.float32) * 0.75,
                        0.0,
                        255.0,
                    ).round().astype(np.uint8)
                else:
                    out[row_fill, dst_x, :3] = out[row_fill, src_x, :3]
                hd_part = hd_part.copy()
                hd_part[row_fill, dst_x] = True
                skin_surface[row_fill, dst_x] = True

        pure_hd = hd_part & ((fb < 0.35) if has_fb else True)
        right_skin = pure_hd[:, w_tex - 8 : w_tex - 4].sum(axis=1) >= 3
        if right_skin.any():
            ref_r = np.median(out[right_skin, w_tex - 8 : w_tex - 4, :3].astype(np.float32), axis=1)
            for dst_x, alpha in ((w_tex - 1, 0.85), (w_tex - 2, 0.78), (w_tex - 3, 0.65), (w_tex - 4, 0.45), (w_tex - 5, 0.25)):
                row_seam = right_skin & (out[:, dst_x, 3] > 0)
                if has_fb:
                    row_seam &= fb[:, dst_x] < 0.35
                if row_seam.any():
                    out[row_seam, dst_x, :3] = np.clip(
                        out[row_seam, dst_x, :3].astype(np.float32) * (1.0 - alpha) + ref_r[row_seam[right_skin]] * alpha,
                        0.0,
                        255.0,
                    ).round().astype(np.uint8)

        left_skin = pure_hd[:, 4:8].sum(axis=1) >= 3
        if left_skin.any():
            ref_l = np.median(out[left_skin, 4:8, :3].astype(np.float32), axis=1)
            for dst_x, alpha in ((0, 0.85), (1, 0.78), (2, 0.65), (3, 0.45), (4, 0.25)):
                row_seam = left_skin & (out[:, dst_x, 3] > 0)
                if has_fb:
                    row_seam &= fb[:, dst_x] < 0.35
                if row_seam.any():
                    out[row_seam, dst_x, :3] = np.clip(
                        out[row_seam, dst_x, :3].astype(np.float32) * (1.0 - alpha) + ref_l[row_seam[left_skin]] * alpha,
                        0.0,
                        255.0,
                    ).round().astype(np.uint8)

    if all_uv is not None and all_uv.shape == skin_surface.shape:
        lab_now = _lab(out[..., :3])
        ycc_now = cv2.cvtColor(out[..., :3], cv2.COLOR_RGB2YCrCb).astype(np.int16)
        skin_seed = skin_surface & _skin_like(out[..., :3], reference_ycc) & (lab_now[..., 0] >= 22.0)
        unmapped_skin_or_dark = (lab_now[..., 0] < 22.0) | (
            ((ycc_now[..., 1] - ycc_now[..., 2]) >= 3) & (lab_now[..., 0] <= 92.0)
        )
        gutter_target = (~all_uv) & unmapped_skin_or_dark
        dil1 = cv2.dilate(skin_seed.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
        fringe = dil1 & (~skin_seed) & (lab_now[..., 0] < 18.0) & ((fb < 0.25) if has_fb else True)
        bleed_zone = gutter_target | fringe
        if skin_seed.any() and bleed_zone.any():
            dil2 = cv2.dilate(skin_seed.astype(np.uint8), np.ones((9, 9), np.uint8), iterations=1) > 0
            fill_zone = dil2 & bleed_zone
            if fill_zone.any():
                dists, labels = cv2.distanceTransformWithLabels((~skin_seed).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
                ys_s, xs_s = np.where(skin_seed)
                idx_s = np.clip(labels - 1, 0, len(ys_s) - 1)
                valid_bleed = fill_zone & (dists <= 4.1)
                out[valid_bleed, :3] = out[ys_s[idx_s[valid_bleed]], xs_s[idx_s[valid_bleed]], :3]
    return out


def _refine_forehead_seamless(
    arr: np.ndarray,
    face_texture: Image.Image,
    hd_part: np.ndarray,
    face_blend: np.ndarray,
    all_uv: np.ndarray | None,
    reference_ycc: np.ndarray,
) -> np.ndarray:
    """Match the forehead strip seamlessly to the exact skin tone just above the eyes/eyebrows
    without touching hair or the center seam."""
    fb = np.asarray(face_blend, dtype=np.float32)
    if fb.shape != hd_part.shape or not hd_part.any():
        return arr

    ft_rgb = np.asarray(face_texture.convert("RGB"), dtype=np.uint8)
    ft_lab = _lab(ft_rgb)
    face_skin = (fb >= 0.65) & _skin_like(ft_rgb, reference_ycc) & (ft_lab[..., 0] >= 24.0)
    ys = np.where(face_skin)[0]
    if len(ys) < 24:
        return arr
    y_lo, y_hi = int(ys.min()), int(ys.max())
    span = max(y_hi - y_lo, 1)

    row_grid = np.arange(arr.shape[0])[:, None]
    # Sample directly from the upper brow/forehead band (above eyes & eyebrows) of the pasted face
    brow_band = face_skin & (row_grid >= y_lo + int(0.05 * span)) & (row_grid <= y_lo + int(0.28 * span))
    if int(brow_band.sum()) < 16:
        brow_band = face_skin & (row_grid <= y_lo + int(0.38 * span))
    if int(brow_band.sum()) < 12:
        return arr

    up_px = ft_lab[brow_band]
    p_lo, p_hi = np.percentile(up_px[:, 0], [35, 80])
    pure_fh = up_px[(up_px[:, 0] >= p_lo) & (up_px[:, 0] <= p_hi)]
    if len(pure_fh) < 8:
        pure_fh = up_px
    fh_target_center = np.median(pure_fh, axis=0)
    fh_target_spread = np.maximum(
        (np.percentile(pure_fh, 90, axis=0) - np.percentile(pure_fh, 10, axis=0)) / 2.563,
        1.0,
    )

    y_full = float(y_lo) + 0.18 * float(span)
    y_zero = float(y_lo) + 0.36 * float(span)
    vert_w = np.clip((y_zero - row_grid.astype(np.float32)) / max(y_zero - y_full, 1.0), 0.0, 1.0)
    mapped_uv = all_uv if (all_uv is not None and all_uv.shape == hd_part.shape) else np.ones_like(hd_part)

    out = arr.copy()
    cur_lab = _lab(out[..., :3]).astype(np.float32)
    # Exclude dark hair pixels strictly from forehead skin transfer
    clean_hd_fh = hd_part & mapped_uv & (cur_lab[..., 0] >= 22.0) & _skin_like(out[..., :3], reference_ycc, allow_shadow=True)
    fh_zone = (vert_w > 0.0) & clean_hd_fh & (fb < 0.72)
    if not fh_zone.any():
        return out

    cur_fh = cur_lab[fh_zone & (fb < 0.25)]
    if len(cur_fh) < 10:
        cur_fh = cur_lab[fh_zone]
    if len(cur_fh) >= 8:
        cur_center = np.median(cur_fh, axis=0)
        cur_spread = np.maximum(
            (np.percentile(cur_fh, 90, axis=0) - np.percentile(cur_fh, 10, axis=0)) / 2.563,
            1.0,
        )
        gain = np.clip(fh_target_spread / cur_spread, 0.72, 1.05)
        matched_lab = (cur_lab - cur_center.reshape(1, 1, 3)) * gain.reshape(1, 1, 3) + fh_target_center.reshape(1, 1, 3)
        matched_lab[..., 0] = np.clip(matched_lab[..., 0], 0.0, 100.0)
        matched_lab[..., 1:] = np.clip(matched_lab[..., 1:], -128.0, 127.0)
        matched_rgb = np.clip(cv2.cvtColor(matched_lab.astype(np.float32), cv2.COLOR_LAB2RGB) * 255.0, 0.0, 255.0)

        edge_w = vert_w * np.where(fh_zone, np.clip(1.0 - fb / 0.72, 0.0, 1.0), 0.0)
        out[..., :3] = np.clip(
            out[..., :3].astype(np.float32) * (1.0 - edge_w[..., None]) + matched_rgb * edge_w[..., None],
            0.0,
            255.0,
        ).round().astype(np.uint8)

    # Feather ONLY inside clean skin transition between pasted brow and original forehead (never into hair)
    fh_rim = (vert_w > 0.0) & clean_hd_fh & (fb > 0.0) & (fb < 0.72)
    if fh_rim.any():
        skin_valid = (clean_hd_fh | ((fb >= 0.45) & _skin_like(out[..., :3], reference_ycc))) & mapped_uv
        w_mask = skin_valid.astype(np.float32)
        b_num = cv2.GaussianBlur(out[..., :3].astype(np.float32) * w_mask[..., None], (7, 7), 0)
        b_den = np.maximum(cv2.GaussianBlur(w_mask, (7, 7), 0), 1e-6)
        blur_skin = b_num / b_den[..., None]
        fw = np.where(
            fh_rim & (b_den > 0.2),
            0.68 * vert_w * np.clip(1.0 - np.abs(fb - 0.34) / 0.42, 0.0, 1.0),
            0.0,
        )[..., None]
        out[..., :3] = np.clip(
            out[..., :3].astype(np.float32) * (1.0 - fw) + blur_skin * fw,
            0.0,
            255.0,
        ).round().astype(np.uint8)

    return out


def _seal_body_uv_seams(
    arr: np.ndarray,
    skin_mask: np.ndarray,
    all_uv: np.ndarray | None,
    reference_ycc: np.ndarray,
    face_blend: np.ndarray | None = None,
) -> np.ndarray:
    """Soften 1px UV-island borders inside skin_mask and gently bleed 1.5px into dark gutter (~all_uv)."""
    if all_uv is None or all_uv.shape != skin_mask.shape or not skin_mask.any():
        return arr

    out = arr.copy()
    rgb = out[..., :3]
    lab_now = _lab(rgb)
    ycc_now = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    dark_ink = _dark_tattoo_mask(lab_now, ycc_now, skin_mask)
    fb = (
        np.asarray(face_blend, dtype=np.float32)
        if (face_blend is not None and np.asarray(face_blend).shape == skin_mask.shape)
        else None
    )

    clean_skin = skin_mask & (~dark_ink) & (lab_now[..., 0] >= 16.0) & all_uv
    if fb is not None:
        clean_skin &= fb < 0.45
    uv_border = clean_skin & (cv2.dilate((~all_uv).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0)
    if uv_border.any() and int(clean_skin.sum()) >= 24:
        w_mask = clean_skin.astype(np.float32)
        s_num = cv2.GaussianBlur(rgb.astype(np.float32) * w_mask[..., None], (5, 5), 0)
        s_den = np.maximum(cv2.GaussianBlur(w_mask, (5, 5), 0), 1e-6)
        s_blur = s_num / s_den[..., None]
        apply_b = uv_border & (s_den > 0.15)
        if apply_b.any():
            out[apply_b, :3] = np.clip(
                rgb[apply_b].astype(np.float32) * 0.55 + s_blur[apply_b] * 0.45,
                0.0,
                255.0,
            ).round().astype(np.uint8)

    # Subtle 1.5px bleed ONLY into dark unmapped ~all_uv gutter so bilinear sampling never pulls black lines.
    rgb2 = out[..., :3]
    lab2 = _lab(rgb2)
    ycc2 = cv2.cvtColor(rgb2, cv2.COLOR_RGB2YCrCb)
    skin_seed = clean_skin & (lab2[..., 0] >= 18.0) & (
        _skin_like(rgb2, reference_ycc, allow_shadow=True)
        | ((ycc2[..., 1].astype(np.int16) - ycc2[..., 2].astype(np.int16)) >= 6)
    )
    bleed_target = (~all_uv) & (
        (lab2[..., 0] < 16.0)
        | (((ycc2[..., 1].astype(np.int16) - ycc2[..., 2].astype(np.int16)) >= 4) & (lab2[..., 0] <= 92.0))
    )
    if fb is not None:
        bleed_target &= fb < 0.25
    if skin_seed.any() and bleed_target.any():
        dil = cv2.dilate(skin_seed.astype(np.uint8), np.ones((9, 9), np.uint8), iterations=1) > 0
        fill = dil & bleed_target
        if fill.any():
            dists, labels = cv2.distanceTransformWithLabels((~skin_seed).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            ys_s, xs_s = np.where(skin_seed)
            idx_s = np.clip(labels - 1, 0, len(ys_s) - 1)
            valid = fill & (dists <= 4.1)
            out[valid, :3] = out[ys_s[idx_s[valid]], xs_s[idx_s[valid]], :3]
    return out


def _ear_uv_region(mesh: dict, selected: int, item: dict, face_blend: np.ndarray) -> np.ndarray:
    """Lateral ear UVs (outside baked face blend) so dark/light ears match body skin."""
    w, h = int(item["width"]), int(item["height"])
    ear_mask = np.zeros((h, w), dtype=bool)
    ear_tris = _ear_triangles(mesh, int(selected))
    if not ear_tris.any():
        return ear_mask
    uv = np.asarray(mesh["uv"], dtype=np.float64) * np.array([w, h], dtype=np.float64)
    tri = np.asarray(mesh["tri"], dtype=np.int32)
    for tri_index in np.flatnonzero(ear_tris):
        region = raster_tri_repeat(uv[tri[tri_index]], w, h)
        if region is not None:
            ear_mask[region[0], region[1]] = True
    # v24k: the lobe and rim belong to triangles NEXT to the ear shell. They stayed bright coral because
    # they are in no mask. Add the 1-ring neighbours, but only their reddish, light (skin-like) texels so
    # hair around the ear is never taken.
    tri_tex = np.asarray(mesh["tri_texture"], dtype=np.int32)
    head_any = np.asarray(mesh["head"], dtype=bool)[tri].any(axis=1)
    # Adjacency by POSITION, not vertex index: vertices are duplicated along UV seams, so shared indices miss
    # the lobe/rim triangles. Triangles whose centroid is within ~0.6 ear-diagonals of an ear triangle.
    v_all = np.asarray(mesh["v"], dtype=np.float64)
    centroids = v_all[tri].mean(axis=1)
    ear_pts = v_all[tri[ear_tris]].reshape(-1, 3)
    diag = float(np.linalg.norm(ear_pts.max(axis=0) - ear_pts.min(axis=0)))
    near_ear = cKDTree(centroids[ear_tris]).query(centroids, k=1)[0] <= 0.6 * diag
    ring = near_ear & head_any & (tri_tex == int(selected)) & ~ear_tris
    if ring.any():
        ring_mask = np.zeros_like(ear_mask)
        for tri_index in np.flatnonzero(ring):
            region = raster_tri_repeat(uv[tri[tri_index]], w, h)
            if region is not None:
                ring_mask[region[0], region[1]] = True
        lab_i = _lab(np.asarray(item["image"].convert("RGB"), dtype=np.uint8))
        ear_mask |= ring_mask & (lab_i[..., 1] >= 12.0) & (lab_i[..., 0] >= 35.0)
    if face_blend.shape == ear_mask.shape:
        ear_mask &= face_blend < 0.01
    return ear_mask


def _model_hair_mask(
    mesh: dict,
    item: dict,
    selected: int,
    face_blend: np.ndarray,
) -> tuple[np.ndarray | None, str]:
    """Conservative UV hair proposal; uncertain model hats/bald heads are untouched."""
    image = item["image"]
    size = max(_DEFAULT_RENDER_SIZE, *image.size)
    model_view, face_ids, _ = render(mesh, image, size, 0)
    try:
        model_reference = _face_skin_reference(model_view, model=True)
        pts = model_reference["points"]
    except Exception:
        return None, "تعذر تحديد حدود رأس السكن بوضوح؛ لون الشعر الأصلي محفوظ"

    scale = size / 512.0
    face_height = float(pts[152, 1] - pts[10, 1])
    face_width = float(abs(pts[454, 0] - pts[234, 0]))
    eye_distance = float(np.linalg.norm(pts[[33, 133]].mean(axis=0) - pts[[362, 263]].mean(axis=0)))
    if face_height < max(18.0, 30.0 * scale) or face_width < max(15.0, 25.0 * scale) or eye_distance < max(8.0, 12.0 * scale):
        return None, "حدود شعر السكن غير واضحة؛ اللون الأصلي محفوظ"

    pos, _, _ = projection(mesh, size, 0)
    silhouette_top = float(pos[np.asarray(mesh["head"], dtype=bool), 1].min())
    if float(pts[10, 1]) - silhouette_top > 0.43 * face_height:
        return None, "شكل أعلى الرأس قد يكون قبعة/غطاء؛ اللون الأصلي محفوظ"

    w, h = image.size
    idx = int(item["index"])
    mask = np.zeros((h, w), dtype=bool)
    if idx != selected:
        return mask, ""
    uv = np.asarray(mesh["uv"], dtype=np.float64)
    tri = np.asarray(mesh["tri"], dtype=np.int32)
    head = np.asarray(mesh["head"], dtype=bool)
    tri_texture = np.asarray(mesh["tri_texture"], dtype=np.int32)
    center_x = float((pts[234, 0] + pts[454, 0]) * 0.5)
    x0, x1 = center_x - 0.66 * face_width, center_x + 0.66 * face_width
    hairline = float(pts[10, 1]) - 0.065 * eye_distance

    for tri_index, vertices in enumerate(tri):
        if tri_texture[tri_index] != selected or not head[vertices].all():
            continue
        region = raster_tri_repeat(uv[vertices] * np.array([w, h], dtype=np.float64), w, h)
        if region is None:
            continue
        yy, xx, bary = region
        screen = bary @ pos[vertices]
        sx = np.clip(np.rint(screen[:, 0]).astype(int), 0, size - 1)
        sy = np.clip(np.rint(screen[:, 1]).astype(int), 0, size - 1)
        visible = face_ids[sy, sx] == tri_index
        keep = (
            visible
            & (screen[:, 1] < hairline)
            & (screen[:, 0] >= x0)
            & (screen[:, 0] <= x1)
        )
        mask[yy[keep], xx[keep]] = True

    rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    texture_lab = _lab(rgba[..., :3])
    model_center = model_reference["center"].reshape(1, 1, 3)
    model_skin = (
        (np.abs(texture_lab[..., 0] - model_center[..., 0]) < 15.0)
        & (np.linalg.norm(texture_lab[..., 1:] - model_center[..., 1:], axis=2) < 18.0)
    )
    mask &= ~model_skin & (rgba[..., 3] > 0)
    if face_blend.shape == mask.shape:
        mask &= face_blend < 0.01
    pixels = int(mask.sum())
    if pixels < max(80, int(w * h * 0.00008)):
        return None, "لم أجد مساحة شعر واضحة على السكن؛ اللون الأصلي محفوظ"
    hair_pixels = _lab(rgba[..., :3])[mask]
    variation = float(np.mean(np.std(hair_pixels, axis=0)))
    if variation < 5.5:
        return None, "خامة أعلى الرأس مسطحة أو ملتبسة مع قبعة؛ اللون الأصلي محفوظ"
    return mask, "وجدت منطقة شعر منفصلة وواضحة على السكن"


def _hair_reference_fallback(image: Image.Image, skin_ref: dict) -> tuple[np.ndarray | None, str]:
    """Hair colour for face textures (flat UV maps) and other images the strict portrait test refuses.

    A UV face map has hair on both sides of the face and a black background notch above the forehead,
    which the strict test reads as 'hat / bald'. Here we only need a colour: sample the whole region
    above the forehead (wide), drop pure-black background, keep clearly non-skin textured texels.
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    pts = skin_ref["points"]
    fh = float(pts[152, 1] - pts[10, 1]); fw = float(abs(pts[454, 0] - pts[234, 0]))
    if fh < 28 or fw < 20:
        return None, "منطقة الشعر في الصورة صغيرة؛ لون الشعر الأصلي محفوظ"
    cx = float((pts[234, 0] + pts[454, 0]) * 0.5)
    y0 = 0; y1 = min(rgb.shape[0], int(pts[10, 1] - 0.05 * fh))
    x0 = max(0, int(cx - 0.95 * fw)); x1 = min(rgb.shape[1], int(cx + 0.95 * fw))
    if y1 - y0 < 8 or x1 - x0 < 12:
        return None, "أعلى الرأس غير ظاهر في الصورة؛ لون الشعر الأصلي محفوظ"
    lab = _lab(rgb[y0:y1, x0:x1])
    skin = skin_ref["center"].reshape(1, 1, 3)
    not_black = lab[..., 0] >= 6.0                       # background / empty UV area is pure black
    differs = ((np.abs(lab[..., 0] - skin[..., 0]) >= 12.0) | (np.linalg.norm(lab[..., 1:] - skin[..., 1:], axis=2) >= 14.0)) & not_black
    if float(differs.sum()) / max(float(not_black.sum()), 1.0) < 0.30 or int(differs.sum()) < 400:
        return None, "لا أرى شعرًا واضحًا فوق الجبهة (قد يكون الرأس أصلع)؛ لون الشعر الأصلي محفوظ"
    samples = lab[differs]
    center = np.median(samples, axis=0)
    mad = np.median(np.abs(samples - center), axis=0)
    samples = samples[np.all(np.abs(samples - center) <= np.maximum(mad * 3.5, 4.0), axis=1)]
    if len(samples) < 200:
        return None, "عينة الشعر غير كافية؛ لون الشعر الأصلي محفوظ"
    if float(np.median(samples[:, 0])) > 80.0:
        return None, "المنطقة فوق الجبهة فاتحة جدًا (خلفية أو قبعة بيضاء)؛ لون الشعر الأصلي محفوظ"
    if float(np.std(samples[:, 0])) < 2.5:
        return None, "المنطقة فوق الجبهة مسطحة بلا خصل (قبعة أو خلفية)؛ لون الشعر الأصلي محفوظ"
    return samples, "أخذت لون الشعر من أعلى الجبهة في الصورة"


def _recolor_hair_preserving_detail(
    base: Image.Image,
    weight: np.ndarray,
    target: tuple[np.ndarray, np.ndarray],
    current: tuple[np.ndarray, np.ndarray],
) -> Image.Image:
    """Recolour hair to the photo's hair colour like a careful manual edit: keep every strand.

    - darker target: lightness is multiplied (relative strand contrast is kept);
    - lighter target: strands are re-centred on the target and their contrast is scaled to the
      target's own spread (limited, so black-hair noise is not amplified);
    - chroma: target colour plus a fraction of the original variation (keeps warm/cool strand mix).
    `weight` is a soft matte, so hairline texels blend instead of showing an outline.
    """
    rgba = np.asarray(base.convert("RGBA"), dtype=np.uint8).copy()
    w = np.asarray(weight, dtype=np.float32)
    mask = w > 0.05
    if not mask.any():
        return Image.fromarray(rgba)
    lab = _lab(rgba[..., :3])
    m_c = np.asarray(current[0], np.float32); m_s = np.maximum(np.asarray(current[1], np.float32), 0.5)
    t_c = np.asarray(target[0], np.float32).copy(); t_s = np.maximum(np.asarray(target[1], np.float32), 0.5)
    L = lab[..., 0]
    if t_c[0] <= m_c[0]:
        k = float(np.clip(t_c[0] / max(float(m_c[0]), 1.0), 0.15, 1.0))
        newL = L * k
        newL = newL + (t_c[0] - float(np.median(newL[mask])))
    else:
        g = float(np.clip(t_s[0] / m_s[0], 0.8, 2.2))
        # Hairline texels (skin+hair mixtures) sit far above the hair's own lightness range; amplifying that
        # deviation turned them into a bright cream outline. Cap the deviation to the hair's real range.
        dev = np.clip(L - m_c[0], -3.0 * m_s[0], 3.0 * m_s[0])
        newL = t_c[0] + dev * g
    newL = np.clip(newL, 0.0, 100.0)
    keep = 0.55
    new = lab.copy()
    new[..., 0] = newL
    new[..., 1] = t_c[1] + (lab[..., 1] - m_c[1]) * keep
    new[..., 2] = t_c[2] + (lab[..., 2] - m_c[2]) * keep
    rgb_new = np.clip(cv2.cvtColor(new.astype(np.float32), cv2.COLOR_LAB2RGB) * 255.0, 0, 255).astype(np.float32)
    ww = np.clip(w, 0.0, 1.0)[..., None]
    rgba[..., :3] = (rgba[..., :3].astype(np.float32) * (1.0 - ww) + rgb_new * ww).round().astype(np.uint8)
    return Image.fromarray(rgba)


def _hair_already_close(item: dict, region: np.ndarray, target_center: np.ndarray) -> bool:
    """Skip only when the model's hair already has (almost exactly) the photo's hair colour."""
    lab = _lab(np.asarray(item["image"].convert("RGB"), dtype=np.uint8))
    cur = np.median(lab[region > 0.5] if region.dtype != bool else lab[region], axis=0)
    t = np.asarray(target_center, dtype=np.float32)
    return abs(float(cur[0] - t[0])) <= 4.5 and float(np.linalg.norm(cur[1:] - t[1:])) <= 6.0


def _hair_reference_samples(source: Image.Image, reference: dict) -> tuple[np.ndarray | None, str]:
    """Hair colour samples of the uploaded face: strict portrait sampler first, flat-UV fallback second.

    The strict sampler can pick up the pure-black background of a flat UV face map (the notch above the
    forehead) and call it 'hair' -> target colour black -> nothing visibly changes. Black background is not
    a hair colour: drop it, and distrust a sample that was mostly background.
    """
    samples, msg = _clear_hair_reference(source, reference)
    if samples is not None:
        non_black = samples[samples[:, 0] >= 6.0]
        if len(non_black) >= max(200, 0.5 * len(samples)):
            return non_black, msg
        samples = None
    return _hair_reference_fallback(source, reference)


def _trim_hair_samples(samples: np.ndarray) -> np.ndarray:
    """Drop pure-black background texels and the brightest strand highlights / hairline skin."""
    samples = samples[samples[:, 0] >= 6.0] if (samples[:, 0] >= 6.0).sum() >= 60 else samples
    if len(samples) < 80:
        return samples
    l = samples[:, 0]
    keep = l <= np.percentile(l, 85) if float(np.median(l)) < 45.0 else (l >= np.percentile(l, 12)) & (l <= np.percentile(l, 88))
    out = samples[keep]
    return out if len(out) >= 60 else samples


def _model_hair_region(
    item: dict,
    head_uv_sel: np.ndarray,
    face_blend: np.ndarray,
    all_uv: np.ndarray | None,
    model_skin_lab: np.ndarray | None = None,
    hair_geo: np.ndarray | None = None,
) -> tuple[np.ndarray | None, str]:
    """Soft hair matte (float 0..1) of the selected texture, or None when unsure.

    `head_uv_sel` already has the recoloured skin (forehead/neck/ears) removed, so what is left is
    hair (and a few accessories). Texels next to the face and on the hairline are INCLUDED with a
    weight that falls with how skin-like they are (a hard cut-off left blond outlines around the
    face). Guards: enough area, hair-like palette, lightness texture (cap / helmet are flat).
    """
    rgba = np.asarray(item["image"].convert("RGBA"), dtype=np.uint8)
    lab = _lab(rgba[..., :3])
    fb = np.asarray(face_blend, dtype=np.float32)
    outside_face = (fb < 0.25) if fb.shape == head_uv_sel.shape else np.ones_like(head_uv_sel)
    region = head_uv_sel & (rgba[..., 3] > 0) & outside_face     # near-black texels inside covered UV are hair too
    if hair_geo is not None and hair_geo.shape == region.shape:
        # geometry-known hair (above the hairline / behind the ear) joins the matte whatever its colour,
        # except texels that are unmistakably skin (a bald scalp). Near-black texels are hair too.
        geo = hair_geo & (rgba[..., 3] > 0) & outside_face
        if model_skin_lab is not None:
            geo &= ~_strict_skin_pixels(lab, np.asarray(model_skin_lab, np.float32))
        region |= geo
    if all_uv is not None and all_uv.shape == region.shape:
        region &= all_uv
    n = int(region.sum())
    if n < 1200:
        return None, "لم أجد مساحة شعر كافية على السكن؛ اللون الأصلي محفوظ"
    px = lab[region]
    med = np.median(px, axis=0)
    if med[1] < -4.0 or med[1] > 22.0 or med[2] < -6.0 or float(np.hypot(med[1], med[2])) > 38.0:
        return None, "ألوان أعلى رأس السكن لا تشبه الشعر (قد تكون قبعة/غطاء)؛ اللون الأصلي محفوظ"
    if float(np.std(px[:, 0])) < 3.0:
        return None, "خامة أعلى الرأس مسطحة (قبعة أو غطاء)؛ اللون الأصلي محفوظ"
    count, labels, stats, _ = cv2.connectedComponentsWithStats(region.astype(np.uint8), 8)
    keep = np.zeros_like(region)
    for comp in range(1, count):
        if stats[comp, cv2.CC_STAT_AREA] >= 60:
            keep |= labels == comp
    if int(keep.sum()) < 1200:
        return None, "لم أجد مساحة شعر كافية على السكن؛ اللون الأصلي محفوظ"
    weight = keep.astype(np.float32)
    weight = np.clip(cv2.GaussianBlur(weight, (0, 0), 0.8), 0.0, 1.0) * (cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    return weight.astype(np.float32), "وجدت منطقة شعر على السكن"


def unify_from_reference(
    mesh: dict,
    items: list[dict],
    selected: int,
    face_texture: Image.Image,
    source: Image.Image,
    face_blend: np.ndarray,
    mask_overrides: dict[int, str | Path] | None = None,
    hair_mode: str = "match",
) -> tuple[list[dict], dict, dict[int, np.ndarray]]:
    """Apply the new reference-to-body method, never recolouring the fresh face.

    hair_mode: "keep" (default) leaves the model's hair untouched; "match" recolours the
    model's hair to the hair colour found in the uploaded face image (when both are clear).
    """
    reference = _face_skin_reference(source)
    body_regions, head_uv, waist_uv, lower_uv = _body_uv_regions(mesh, items)
    by_index = {int(item["index"]): item for item in items}
    selected_idx = int(selected)
    model_skin_lab = _sample_model_skin_lab(mesh, by_index[selected_idx]) if selected_idx in by_index else None
    for _idx, _lower in lower_uv.items():
        if _lower.any():
            _lab_ref = model_skin_lab if model_skin_lab is not None else None
            accepted = _accept_lower_skin_islands(by_index[_idx], _lower, _lab_ref)
            if accepted.any():
                body_regions[_idx] = body_regions[_idx] | accepted
    extra_head_skin = None
    ear_uv = None
    hair_geo = None
    if selected_idx in by_index:
        selected_item = by_index[selected_idx]
        fb = np.asarray(face_blend, dtype=np.float32)
        ear_uv = _ear_uv_region(mesh, selected_idx, selected_item, fb)
        hair_geo = _hair_geometry_uv(mesh, selected_item, selected_idx)
        head_skin_uv = _head_skin_uv_region(
            mesh,
            selected_item,
            head_uv[selected_idx],
            fb,
            reference["ycc_center"],
            model_center=model_skin_lab,
            body_mask=body_regions[selected_idx],
            hair_geo=hair_geo,
        )
        extra_head_skin = ear_uv | head_skin_uv
        if extra_head_skin.any():
            body_regions[selected_idx] = body_regions[selected_idx] | extra_head_skin
            head_uv[selected_idx] = head_uv[selected_idx] & ~extra_head_skin

    overrides = {int(k): Path(v) for k, v in (mask_overrides or {}).items()}
    skin_masks: dict[int, np.ndarray] = {}
    tattoo_holes_map: dict[int, np.ndarray] = {}
    unknown = sorted(set(overrides) - set(by_index))
    if unknown:
        raise ValueError("رقم خامة في اسم القناع غير موجود في TXD: " + ", ".join(map(str, unknown)))

    for idx, item in by_index.items():
        cpu_pace(0.004)
        safe_body = body_regions.get(idx)
        if safe_body is None or not safe_body.any():
            if idx in overrides:
                raise ValueError(f"الخامة {idx} لا تحتوي مساحة جسم آمنة للقناع")
            continue
        override = overrides.get(idx)
        if override is not None:
            if not override.is_file():
                raise ValueError(f"ملف قناع الخامة {idx} غير موجود")
            paintable = safe_body | ~head_uv.get(idx, np.zeros_like(safe_body))
            mask = _read_mask_override(override, item["image"].size, paintable)
        else:
            mask = _auto_skin_mask(item["image"], safe_body, reference["ycc_center"], model_lab=model_skin_lab)
            rgb_i = np.asarray(item["image"].convert("RGB"), dtype=np.uint8)
            lab_i = _lab(rgb_i)
            ycc_i = cv2.cvtColor(rgb_i, cv2.COLOR_RGB2YCrCb)
            # Track dark tattoo cores excluded inside skin islands so borders fade softly with no squares.
            base_body = safe_body & (~extra_head_skin if (idx == selected_idx and extra_head_skin is not None) else True)
            tattoo_holes_map[idx] = base_body & (~mask) & (lab_i[..., 0] < 24.0)

            w_uv = waist_uv.get(idx)
            if w_uv is not None and w_uv.any() and mask.any():
                rgba_i = np.asarray(item["image"].convert("RGBA"), dtype=np.uint8)
                core_body = mask & (~extra_head_skin if (idx == selected_idx and extra_head_skin is not None) else True)
                if core_body.any():
                    waist_skin = (
                        w_uv
                        & _skin_like(rgb_i, reference["ycc_center"], model_lab=model_skin_lab, allow_shadow=True)
                        & (rgba_i[..., 3] > 0)
                    )
                    if waist_skin.any():
                        combined_w = core_body | waist_skin
                        closed_w = cv2.morphologyEx(combined_w.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
                        not_ink = ~_dark_tattoo_mask(lab_i, ycc_i, np.ones_like(head_uv.get(idx, np.zeros_like(mask))))
                        combined_w = closed_w & (safe_body | w_uv) & not_ink & (rgba_i[..., 3] > 0)
                        cnt, lbl, _, _ = cv2.connectedComponentsWithStats(combined_w.astype(np.uint8), 8)
                        for comp in range(1, cnt):
                            comp_m = lbl == comp
                            if (comp_m & core_body).any():
                                mask |= comp_m
            if idx == selected_idx and ear_uv is not None and ear_uv.any():
                ear_clean = ear_uv & (lab_i[..., 0] >= 9.0) & ((ycc_i[..., 1].astype(np.int16) - ycc_i[..., 2].astype(np.int16)) >= 2)
                # v24: ears are redder than cheeks and failed the chroma test, so they were never
                # recoloured. The ear UV island is known from the DFF, so take it directly.
                mask |= ear_clean
                ear_closed = cv2.morphologyEx((mask & ear_uv).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
                ear_rim = cv2.dilate((mask & ear_uv).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
                mask |= (ear_closed | ear_rim) & ear_clean

        if override is None:
            item_cov = _uv_coverage_mask(mesh, item)
            mask |= _padding_skin_mask(
                item["image"], item_cov, mask, head_uv.get(idx, np.zeros_like(mask)),
                reference["ycc_center"], model_skin_lab,
            )
        mask &= ~head_uv.get(idx, np.zeros_like(mask))
        if idx == selected_idx and np.asarray(face_blend).shape == mask.shape:
            fb_arr = np.asarray(face_blend, dtype=np.float32)
            if extra_head_skin is not None:
                allow_edge = extra_head_skin & (fb_arr < 0.98)
                mask = (mask & (fb_arr < 0.60)) | (mask & allow_edge)
            else:
                mask &= fb_arr < 0.60
        skin_masks[idx] = mask

    body_samples = []
    head_samples = []
    for idx, mask in skin_masks.items():
        if not mask.any():
            continue
        lab_img = _lab(np.asarray(by_index[idx]["image"].convert("RGB")))
        if idx == selected_idx and extra_head_skin is not None and extra_head_skin.any():
            fb_arr = np.asarray(face_blend, dtype=np.float32)
            hs_mask = mask & extra_head_skin & ((fb_arr < 0.05) if fb_arr.shape == mask.shape else True)
            bd_mask = mask & ~extra_head_skin
            if hs_mask.any():
                head_samples.append(lab_img[hs_mask])
            if bd_mask.any():
                bp = lab_img[bd_mask]
                if len(bp) > 30000:
                    bp = bp[np.linspace(0, len(bp) - 1, 30000).astype(np.int64)]
                body_samples.append(bp)
        else:
            pixels = lab_img[mask]
            if len(pixels) > 30000:
                pixels = pixels[np.linspace(0, len(pixels) - 1, 30000).astype(np.int64)]
            body_samples.append(pixels)

    combined_body = np.concatenate(body_samples, axis=0) if body_samples else np.empty((0, 3), dtype=np.float32)
    combined_head = np.concatenate(head_samples, axis=0) if head_samples else np.empty((0, 3), dtype=np.float32)
    body_stats = _clean_skin_stats(combined_body) if len(combined_body) >= 8 else (_clean_skin_stats(combined_head) if len(combined_head) >= 8 else None)
    head_stats = _clean_skin_stats(combined_head) if len(combined_head) >= 8 else body_stats
    source_stats = (reference["center"], reference["spread"])
    pasted_stats = _pasted_face_skin_stats(face_texture, face_blend, reference)
    if pasted_stats is not None:
        upper_face_stats, lower_face_stats = _forehead_neck_stats(face_texture, face_blend, reference, pasted_stats)
        # Match body and neck 100% to the baked face skin tone so there is zero color step
        body_target_stats = (
            pasted_stats[0] * 0.85 + source_stats[0] * 0.15,
            pasted_stats[1] * 0.85 + source_stats[1] * 0.15,
        )
        head_center = upper_face_stats[0] * 0.45 + lower_face_stats[0] * 0.55
        head_spread = upper_face_stats[1] * 0.45 + lower_face_stats[1] * 0.55
        head_target_stats = (
            head_center * 0.65 + body_target_stats[0] * 0.35,
            head_spread * 0.65 + body_target_stats[1] * 0.35,
        )
    else:
        head_target_stats = source_stats
        body_target_stats = source_stats

    # Preserve original model hair completely so dark hair never turns into grey/beige patches
    hair_samples = None
    model_hair_mask = None
    selected_all_uv = _uv_coverage_mask(mesh, by_index[selected_idx]) if selected_idx in by_index else None
    hair_applied = False
    hair_detail = "لون الشعر الأصلي محفوظ لمنع التداخل مع الجبهة"
    result: list[dict] = []
    diagnostics: list[dict] = []
    hair_stats = None
    if str(hair_mode).casefold() == "match" and selected_idx in by_index:
        h_samples, h_msg = _hair_reference_samples(source, reference)
        if h_samples is None:
            hair_detail = h_msg
        else:
            m_region, m_msg = _model_hair_region(by_index[selected_idx], head_uv[selected_idx], np.asarray(face_blend, np.float32), selected_all_uv, model_skin_lab, hair_geo)
            if m_region is None:
                hair_detail = m_msg
            elif _hair_already_close(by_index[selected_idx], m_region, _robust_stats(_trim_hair_samples(h_samples))[0]):
                hair_detail = "شعر السكن قريب من لون شعر صورتك أصلًا، فتركته كما هو لأن إعادة التلوين تضر ولا تفيد"
            else:
                hair_samples, model_hair_mask = h_samples, m_region
                hair_stats = _robust_stats(_trim_hair_samples(h_samples))
                _rgb = np.clip(cv2.cvtColor(np.asarray(hair_stats[0], np.float32).reshape(1, 1, 3), cv2.COLOR_LAB2RGB) * 255.0, 0, 255).astype(int).reshape(3)
                hair_detail = f"طابقت لون الشعر مع الصورة (RGB تقريبًا {_rgb[0]},{_rgb[1]},{_rgb[2]})"
    else:
        hair_detail = "لون الشعر الأصلي محفوظ"

    for item in items:
        idx = int(item["index"])
        original = item["image"]
        base = face_texture if idx == int(selected) else original
        final = base.copy()
        skin_mask = skin_masks.get(idx, np.zeros((item["height"], item["width"]), dtype=bool))
        item_all_uv = selected_all_uv if idx == selected_idx else (_uv_coverage_mask(mesh, item) if skin_mask.any() else None)
        t_holes = tattoo_holes_map.get(idx)
        if idx == selected_idx and extra_head_skin is not None and (skin_mask & extra_head_skin).any():
            bd_part = skin_mask & ~extra_head_skin
            hd_part = skin_mask & extra_head_skin
            if body_stats is not None and bd_part.any():
                _fbw = np.asarray(face_blend, dtype=np.float32)
                _bd_weight = np.clip(1.0 - _fbw, 0.0, 1.0) if _fbw.shape == bd_part.shape else None
                final = _transfer_full_reference(
                    final,
                    bd_part,
                    body_target_stats,
                    body_stats,
                    pixel_weight=_bd_weight,
                    protect_dark_ink=True,
                    max_l_gain=1.05,
                    max_l_over_target=3.0,
                    lift_body_shadow=True,
                    all_uv=item_all_uv,
                    shading_preserve=0.14,
                    excluded_holes=t_holes,
                )
            if head_stats is not None and hd_part.any():
                cpu_pace()
                transferred_orig = _transfer_full_reference(
                    original,
                    hd_part,
                    head_target_stats,
                    head_stats,
                    protect_dark_ink=False,
                    max_l_gain=0.90,
                    max_l_over_target=2.0,
                    all_uv=item_all_uv,
                    shading_preserve=0.12,
                )
                cpu_pace()
                t_arr = np.asarray(transferred_orig.convert("RGBA"), dtype=np.float32)
                o_arr = np.asarray(original.convert("RGBA"), dtype=np.float32)
                f_arr = np.asarray(final.convert("RGBA"), dtype=np.float32)
                fb_arr = np.asarray(face_blend, dtype=np.float32)
                if fb_arr.shape == hd_part.shape:
                    orig_share = np.clip(1.0 - fb_arr, 0.0, 1.0)
                    f_arr[hd_part, :3] = np.clip(
                        f_arr[hd_part, :3] + orig_share[hd_part, None] * (t_arr[hd_part, :3] - o_arr[hd_part, :3]),
                        0.0,
                        255.0,
                    )
                else:
                    f_arr[hd_part, :3] = t_arr[hd_part, :3]
                arr = np.clip(f_arr, 0.0, 255.0).round().astype(np.uint8)
                _fb_chk = np.asarray(face_blend, dtype=np.float32)
                _pull_region = hd_part & (_fb_chk < 0.05) if _fb_chk.shape == hd_part.shape else hd_part
                arr = _pull_ear_to_skin(arr, _pull_region, head_target_stats[0], dead=2.0, keep=0.15)
                cpu_pace()
                arr = _align_head_skin_to_face(arr, hd_part, face_blend, reference["ycc_center"])
                cpu_pace()
                arr = _seal_head_uv_seams(arr, hd_part, face_blend, selected_all_uv, reference["ycc_center"])
                cpu_pace()
                arr = _refine_forehead_seamless(arr, face_texture, hd_part, face_blend, selected_all_uv, reference["ycc_center"])
                cpu_pace()
                arr = _seal_body_uv_seams(arr, skin_mask, item_all_uv, reference["ycc_center"], face_blend=face_blend)
                cpu_pace()
                if not os.environ.get("ATELIER_NO_SEAM"):
                    arr = _harmonize_face_seam(arr, skin_mask, face_blend, reference["ycc_center"])
                    cpu_pace()
                final = Image.fromarray(arr)
        elif body_stats is not None and skin_mask.any():
            cpu_pace()
            final = _transfer_full_reference(
                final,
                skin_mask,
                body_target_stats,
                body_stats,
                protect_dark_ink=True,
                max_l_gain=1.05,
                max_l_over_target=3.0,
                lift_body_shadow=True,
                all_uv=item_all_uv,
                shading_preserve=0.14,
                excluded_holes=t_holes,
            )
            cpu_pace()
            arr = _seal_body_uv_seams(
                np.asarray(final.convert("RGBA"), dtype=np.uint8),
                skin_mask,
                item_all_uv,
                reference["ycc_center"],
                face_blend=face_blend if idx == selected_idx else None,
            )
            final = Image.fromarray(arr)

        hair_mask = np.zeros((item["height"], item["width"]), dtype=bool)
        if idx == int(selected) and hair_samples is not None and model_hair_mask is not None:
            weights = np.asarray(model_hair_mask, dtype=np.float32)
            # A texel the skin pass did not recolour must not keep its old skin/hair mixture colour (that was the
            # beige halo along the hairline): it follows the hair. Texels the skin pass did take are excluded softly.
            skin_taken = cv2.GaussianBlur(skin_mask.astype(np.float32), (0, 0), 0.8)
            weights = weights * (1.0 - np.clip(skin_taken, 0.0, 1.0))
            hair_mask = weights > 0.5
            orig_lab = _lab(np.asarray(original.convert("RGB"), dtype=np.uint8))
            current_px = orig_lab[hair_mask]
            if len(current_px) >= 40:
                current_stats = _robust_stats(current_px)
                target_stats = _robust_stats(_trim_hair_samples(hair_samples))
                final = _recolor_hair_preserving_detail(final, weights, target_stats, current_stats)
                hair_applied = True

        changed = int(np.any(np.asarray(final) != np.asarray(original), axis=2).sum())
        diagnostics.append(
            {
                "index": idx,
                "name": item["name"],
                "skinPixels": int(skin_mask.sum()),
                "hairPixels": int(hair_mask.sum()) if hair_applied and idx == int(selected) else 0,
                "changedPixels": changed,
                "maskSize": list(original.size),
                "maskWasCorrected": idx in overrides,
            }
        )
        result.append(
            {
                "index": idx,
                "name": item["name"],
                "original": original,
                "base": base,
                "final": final,
                "skin_mask": skin_mask,
                "hair_mask": hair_mask,
                "coverage": body_regions.get(idx, np.zeros((item["height"], item["width"]), bool)),
            }
        )

    return result, {
        "method": "مرجع الوجه الجديد ← بشرة الجسم؛ نقل لوني Lab مع حفظ الظلال والوشوم والحدود",
        "faceColorPreserved": True,
        "geometryChanged": False,
        "bodyStrength": 100,
        "sourceSkinRGB": np.clip(
            cv2.cvtColor(reference["center"].reshape(1, 1, 3), cv2.COLOR_LAB2RGB)[0, 0] * 255.0,
            0,
            255,
        ).round().astype(int).tolist(),
        "hairApplied": bool(hair_applied),
        "hairMessage": hair_detail or "لا يوجد مرجع شعر واضح؛ اللون الأصلي محفوظ",
        "diagnostics": diagnostics,
    }, skin_masks


def patch_many(original: bytes, replacements: dict[int, Image.Image]) -> bytes:
    result = original
    for idx, image in sorted(replacements.items()):
        cpu_pace(0.004)
        result = patch_txd(result, image, int(idx))
        cpu_pace(0.004)
    before = native_chunks(original)
    after = native_chunks(result)
    for i, (start, stop) in enumerate(before):
        if i not in replacements:
            new_start, new_stop = after[i]
            if original[start:stop] != result[new_start:new_stop]:
                raise ValueError("خامة خارج نطاق التعديل تغيّرت؛ أوقفت التصدير")
    return result
