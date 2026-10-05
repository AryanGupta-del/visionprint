"""Image degradations from the PPT: rotation, scaling, blur, noise, brightness, compression."""
import cv2
import numpy as np


def rotate(img, angle=15):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


def scale(img, f=0.5):
    return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)


def blur(img, k=7):
    return cv2.GaussianBlur(img, (k, k), 0)


def noise(img, sigma=15):
    n = np.random.default_rng(0).normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)


def brightness(img, delta=40):
    return cv2.convertScaleAbs(img, alpha=1.0, beta=delta)


def compression(img, quality=15):
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


TRANSFORMS = {"rotation": rotate, "scaling": scale, "blur": blur,
              "noise": noise, "brightness": brightness, "compression": compression}
