"""Classical two-image comparison baseline: aligned absolute difference + SSIM."""
import base64
import time

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from . import preprocessing as pp


def to_data_url(img: np.ndarray, ext: str = ".png") -> str:
    ok, buf = cv2.imencode(ext, img)
    mime = "image/png" if ext == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf.tobytes()).decode()


def overlay_heat(img: np.ndarray, heat01: np.ndarray, alpha: float = 0.65, floor: float = 0.0) -> np.ndarray:
    """Blend a JET-style heatmap onto img, only where heat > floor."""
    heat8 = np.clip(heat01 * 255, 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(heat8, cv2.COLORMAP_INFERNO)
    a = (np.clip((heat01 - floor) / max(1e-6, 1 - floor), 0, 1) * alpha)[..., None]
    return np.clip(img * (1 - a) + color * a, 0, 255).astype(np.uint8)


def compare(ref: np.ndarray, test: np.ndarray, align: bool = True,
            threshold: float = 0.15, min_region_px: int = 150) -> dict:
    t0 = time.perf_counter()
    ref = pp.limit_size(ref)
    if align:
        test_a, info = pp.align_to_reference(ref, test)
    else:
        h, w = ref.shape[:2]
        test_a, info = cv2.resize(test, (w, h), interpolation=cv2.INTER_AREA), {"aligned": False, "reason": "disabled"}

    g1 = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(test_a, cv2.COLOR_BGR2GRAY)
    g1b, g2b = cv2.GaussianBlur(g1, (5, 5), 0), cv2.GaussianBlur(g2, (5, 5), 0)

    ssim_score, ssim_map = structural_similarity(g1b, g2b, full=True, data_range=255)
    ssim_change = np.clip(1.0 - ssim_map, 0, 1)
    abs_change = cv2.absdiff(g1b, g2b).astype(np.float32) / 255.0
    abs_change = np.clip(abs_change * 2.0, 0, 1)
    change = np.clip(0.5 * ssim_change + 0.5 * abs_change, 0, 1)
    change = cv2.GaussianBlur(change, (0, 0), 2)

    mask = (change > threshold).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    regions = []
    keep = np.zeros_like(mask)
    labels = cv2.connectedComponentsWithStats(mask, connectivity=8)[1]
    for i in range(1, n):
        x, y, w, h, area = [int(v) for v in stats[i]]
        if area < min_region_px:
            continue
        keep[labels == i] = 255
        regions.append({"x": x, "y": y, "w": w, "h": h, "area_px": area,
                        "mean_change": round(float(change[labels == i].mean()), 3)})
    regions.sort(key=lambda r: -r["area_px"])

    vis = test_a.copy()
    heat_vis = overlay_heat(test_a, change, floor=threshold)
    for r in regions[:50]:
        cv2.rectangle(heat_vis, (r["x"], r["y"]), (r["x"] + r["w"], r["y"] + r["h"]), (60, 60, 240), 2)

    changed_pct = 100.0 * float((keep > 0).sum()) / keep.size
    return {
        "ssim": round(float(ssim_score), 4),
        "changed_area_pct": round(changed_pct, 3),
        "region_count": len(regions),
        "regions": regions[:50],
        "alignment": info,
        "threshold": threshold,
        "resolution": [int(ref.shape[1]), int(ref.shape[0])],
        "processing_ms": int((time.perf_counter() - t0) * 1000),
        "images": {
            "reference": to_data_url(ref, ".jpg"),
            "test": to_data_url(vis, ".jpg"),
            "overlay": to_data_url(heat_vis, ".jpg"),
            "mask": to_data_url(keep),
        },
    }
