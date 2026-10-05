"""Similarity metrics. Every compare_* returns a score in [0, 1] (1 = identical)."""
import time
import cv2
import numpy as np
from . import fingerprints as fp


# ----- raw metrics -----
def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def euclidean(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


# ----- method-level comparison -----
def compare_phash(img1, img2) -> dict:
    t = time.perf_counter()
    h1, h2 = fp.phash(img1), fp.phash(img2)
    d = hamming(h1, h2)
    return {"method": "phash", "score": 1 - d / len(h1), "detail": f"Hamming distance {d}/64",
            "fingerprint_bytes": 8, "time_ms": (time.perf_counter() - t) * 1000}


def orb_score(p1, d1, p2, d2, cap=True):
    """Score two ORB fingerprints (keypoint coords + descriptors). Returns (score 0-1, good, inliers)."""
    if d1 is None or d2 is None or len(d1) < 5 or len(d2) < 5:
        return 0.0, 0, 0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = bf.knnMatch(d1, d2, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
    score = len(good) / max(1, min(len(d1), len(d2)))
    inliers = 0
    if len(good) >= 8:   # geometric verification: matches must agree on one homography
        src = np.float32([p1[m.queryIdx] for m in good]).reshape(-1, 1, 2)
        dst = np.float32([p2[m.trainIdx] for m in good]).reshape(-1, 1, 2)
        _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        inliers = int(mask.sum()) if mask is not None else 0
        score = inliers / max(1, min(len(d1), len(d2)))
    if not cap:                # search ranking: keep the raw inlier ratio so scores don't saturate
        return score, len(good), inliers
    return min(1.0, score / 0.15), len(good), inliers   # ~0.15 inlier ratio = strong match


def compare_orb(img1, img2) -> dict:
    t = time.perf_counter()
    k1, d1 = fp.orb_descriptors(img1)
    k2, d2 = fp.orb_descriptors(img2)
    score, good, inl = orb_score(fp.kp_points(k1), d1, fp.kp_points(k2), d2)
    return {"method": "orb", "score": float(score),
            "detail": f"{good} good matches, {inl} geometric inliers",
            "fingerprint_bytes": 0 if d1 is None else int(d1.nbytes),
            "time_ms": (time.perf_counter() - t) * 1000}


def compare_cnn(img1, img2) -> dict:
    t = time.perf_counter()
    e1, e2 = fp.cnn_embedding(img1), fp.cnn_embedding(img2)
    cos = cosine(e1, e2)
    euc = euclidean(e1, e2)
    return {"method": "cnn", "score": max(0.0, cos),
            "detail": f"cosine {cos:.3f}, euclidean {euc:.3f}",
            "fingerprint_bytes": int(e1.nbytes), "time_ms": (time.perf_counter() - t) * 1000}


METHODS = {"phash": compare_phash, "orb": compare_orb, "cnn": compare_cnn}
