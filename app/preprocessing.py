"""Upload validation, image loading and alignment."""
import cv2
import numpy as np

MAX_BYTES = 25 * 1024 * 1024
ALLOWED_EXT = {"jpg", "jpeg", "png", "bmp", "tif", "tiff"}


class ImageError(ValueError):
    """Raised for invalid uploads; message is safe to show to users."""


def validate_and_load(data: bytes, filename: str = "", max_bytes: int = MAX_BYTES) -> np.ndarray:
    if not data:
        raise ImageError("Empty file.")
    if len(data) > max_bytes:
        raise ImageError(f"File too large (limit {max_bytes // (1024 * 1024)} MB).")
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext and ext not in ALLOWED_EXT:
        raise ImageError(f"Unsupported format '.{ext}'. Use JPG, PNG, BMP or TIFF.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ImageError("Could not decode image.")
    if min(img.shape[:2]) < 16:
        raise ImageError("Image is too small (min 16 px per side).")
    return img


def limit_size(img: np.ndarray, max_side: int = 1600) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def align_to_reference(ref: np.ndarray, test: np.ndarray, min_matches: int = 12):
    """Warp `test` onto `ref` using ORB + RANSAC homography.

    Returns (aligned_test, info). If alignment fails or is implausible, returns the
    test image resized to the reference with info["aligned"] = False.
    """
    h, w = ref.shape[:2]
    resized = cv2.resize(test, (w, h), interpolation=cv2.INTER_AREA) if test.shape[:2] != (h, w) else test
    info = {"aligned": False, "matches": 0, "inliers": 0, "reason": ""}

    g1 = cv2.equalizeHist(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY))
    g2 = cv2.equalizeHist(cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY))
    orb = cv2.ORB_create(nfeatures=2000)
    k1, d1 = orb.detectAndCompute(g1, None)
    k2, d2 = orb.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < min_matches or len(k2) < min_matches:
        info["reason"] = "not enough features"
        return resized, info

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    good = []
    for pair in matcher.knnMatch(d2, d1, k=2):
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
            good.append(pair[0])
    info["matches"] = len(good)
    if len(good) < min_matches:
        info["reason"] = "not enough matches"
        return resized, info

    src = np.float32([k2[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k1[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if H is None:
        info["reason"] = "homography failed"
        return resized, info
    inliers = int(mask.sum())
    info["inliers"] = inliers
    if inliers < min_matches:
        info["reason"] = "too few inliers"
        return resized, info

    # Reject wild warps (extreme scale/shear) so we never hide real changes.
    sx = np.hypot(H[0, 0], H[1, 0])
    sy = np.hypot(H[0, 1], H[1, 1])
    if not (0.6 < sx < 1.6 and 0.6 < sy < 1.6) or abs(H[2, 0]) > 1e-2 or abs(H[2, 1]) > 1e-2:
        info["reason"] = "implausible transform"
        return resized, info

    warped = cv2.warpPerspective(resized, H, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
    info["aligned"] = True
    return warped, info
