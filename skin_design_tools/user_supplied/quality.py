"""Input / output quality checks for Face Atelier.

Everything here returns *advisory* warnings (Arabic strings for Discord). Nothing in this
module blocks an export; hard failures stay in engine.landmarks() / automatic().
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

# MediaPipe FaceMesh indices
_EYE_R = (33, 133)      # image-left eye (outer, inner)
_EYE_L = (362, 263)     # image-right eye (inner, outer)
_NOSE = 1
_CHEEK_L, _CHEEK_R = 234, 454
_FOREHEAD, _CHIN = 10, 152
_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
         148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

# thresholds (calibrated in tests/run_regression.py --quality-selftest)
MIN_FACE_WIDTH_PX = 170
MAX_YAW = 0.20
MAX_ROLL_DEG = 10.0
MIN_SHARPNESS = 18.0
MIN_LUMA, MAX_LUMA = 55.0, 228.0
MAX_SIDE_LIGHT_DIFF = 0.15
MAX_CLIPPED = 0.20
CROP_BORDER = 0.015      # a landmark this close to the image border (or beyond) counts as cropped
CROP_MIN_LANDMARKS = 12


def face_metrics(source: Image.Image, pts: np.ndarray) -> dict:
    """Numbers describing how usable the source face is. `pts` = engine.landmarks(source)."""
    pts = np.asarray(pts, dtype=np.float32)
    eye_r = pts[list(_EYE_R)].mean(axis=0)
    eye_l = pts[list(_EYE_L)].mean(axis=0)
    eye_dist = float(np.linalg.norm(eye_l - eye_r))
    face_w = float(np.linalg.norm(pts[_CHEEK_L] - pts[_CHEEK_R]))
    iw, ih = source.size
    cropped_pts = int(((pts[:, 0] < CROP_BORDER * iw) | (pts[:, 0] > (1 - CROP_BORDER) * iw) | (pts[:, 1] < CROP_BORDER * ih) | (pts[:, 1] > (1 - CROP_BORDER) * ih)).sum())
    nose = pts[_NOSE]
    dl = float(np.linalg.norm(nose - pts[_CHEEK_L])); dr = float(np.linalg.norm(nose - pts[_CHEEK_R]))
    yaw = (dl - dr) / max(dl + dr, 1e-6)
    roll = float(np.degrees(np.arctan2(eye_l[1] - eye_r[1], eye_l[0] - eye_r[0])))

    rgb = np.asarray(source.convert("RGB"))
    mask = np.zeros(rgb.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(pts[_OVAL]).astype(np.int32)], 255)
    ys, xs = np.nonzero(mask)
    if len(xs) < 200:
        return dict(face_w=face_w, eye_dist=eye_dist, yaw=yaw, roll=roll, sharpness=0.0, luma=0.0, side_diff=0.0, clipped=0.0, cropped_pts=cropped_pts)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    crop = gray[y0:y1, x0:x1].astype(np.float32)
    crop = crop / max(float(crop.mean()), 1.0) * 128.0   # exposure-invariant sharpness (dark photos are not blurry)
    scale = 256.0 / max(crop.shape[1], 1)
    crop = cv2.resize(crop, (256, max(8, int(crop.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    sharp = float(cv2.Laplacian(crop, cv2.CV_32F).var())
    inside = mask > 0
    luma = float(gray[inside].mean())
    clipped = float((gray[inside] >= 248).mean())
    mid_x = float((pts[_CHEEK_L][0] + pts[_CHEEK_R][0]) / 2.0)
    left = inside & (np.arange(gray.shape[1])[None, :] < mid_x)
    right = inside & ~left
    if left.sum() > 100 and right.sum() > 100:
        a, b = float(gray[left].mean()), float(gray[right].mean())
        side = abs(a - b) / max(a, b, 1.0)
    else:
        side = 0.0
    return dict(face_w=face_w, eye_dist=eye_dist, yaw=yaw, roll=roll, sharpness=sharp, luma=luma, side_diff=side, clipped=clipped, cropped_pts=cropped_pts)


def face_warnings(m: dict) -> list[str]:
    out: list[str] = []
    if m.get("cropped_pts", 0) >= CROP_MIN_LANDMARKS:
        out.append("صورة الوجه مقصوصة (الوجه يخرج عن حواف الصورة)، فاستُخدم الجزء الظاهر فقط وبقية الوجه أخذ لون بشرة السكن مطابقًا للون وجهك. للحصول على أفضل نتيجة استخدم صورة تُظهر الوجه كاملًا مع الأذنين وأعلى الجبهة.")
    if m["face_w"] < MIN_FACE_WIDTH_PX:
        out.append("الوجه صغير داخل الصورة، فالتفاصيل ستكون ضعيفة. استخدم صورة قريبة أكثر أو بدقة أعلى.")
    if abs(m["yaw"]) > MAX_YAW:
        out.append("الوجه غير أمامي تمامًا (مائل جانبيًا)، وهذا يسبب أخطاء عند الصدغ والخد. الأفضل صورة أمامية مباشرة.")
    if abs(m["roll"]) > MAX_ROLL_DEG:
        out.append("الرأس مائل في الصورة؛ اعتدل بالوجه قبل الرفع للحصول على توافق أفضل.")
    if m["sharpness"] < MIN_SHARPNESS:
        out.append("الصورة ضبابية أو منخفضة الحدّة، وستظهر الملامح ناعمة.")
    if m["luma"] < MIN_LUMA:
        out.append("الصورة مظلمة، وقد يخرج لون البشرة أغمق من الحقيقي.")
    elif m["luma"] > MAX_LUMA or m.get("clipped", 0.0) > MAX_CLIPPED:
        out.append("الصورة مضيئة جدًا (محروقة)، وقد يخرج لون البشرة باهتًا.")
    if m["side_diff"] > MAX_SIDE_LIGHT_DIFF:
        out.append("الإضاءة غير متوازنة (ظل قوي على أحد جانبي الوجه)، وقد يظهر فرق لون بين الجانبين.")
    return out


def skin_residual(mesh, textures, selected, replacements, lab_fn, strict_fn, uv_cover_fn, model_lab_fn, head_fn) -> dict:
    """Share of skin-coloured, body-mapped texels that were NOT recoloured (selected texture)."""
    try:
        item = textures[selected]
        model_lab = model_lab_fn(mesh, item)
        if model_lab is None or selected not in replacements:
            return dict(ratio=0.0, pixels=0)
        orig = np.asarray(item["image"].convert("RGBA"), np.uint8)
        new = np.asarray(replacements[selected].convert("RGBA"), np.uint8)
        if new.shape != orig.shape:
            return dict(ratio=0.0, pixels=0)
        head = head_fn(mesh, textures)[1][selected]
        area = uv_cover_fn(mesh, item) & ~head
        lab = lab_fn(orig[..., :3])
        skin = strict_fn(lab, model_lab) & (orig[..., 3] > 0) & (lab[..., 0] >= 20) & area
        changed = np.abs(new[..., :3].astype(int) - orig[..., :3].astype(int)).max(axis=2) > 3
        n = int(skin.sum())
        return dict(ratio=float((skin & ~changed).sum() / max(n, 1)), pixels=int((skin & ~changed).sum()))
    except Exception:
        return dict(ratio=0.0, pixels=0)


def output_warnings(res: dict) -> list[str]:
    if res["ratio"] > 0.08 and res["pixels"] > 600:
        pct = int(round(res["ratio"] * 100))
        return [f"بقي حوالي {pct}% من جلد السكن بلونه الأصلي (غالبًا لون جلد أو إضاءة خارج المعتاد). جرّب صورة وجه بإضاءة أهدأ أو رقم سكن آخر."]
    return []
