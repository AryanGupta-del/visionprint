"""
Fingerprint generators. Each one turns an image into a small, comparable representation.

  phash : 64 bits (8 bytes)          -> compared with Hamming distance
  orb   : up to N x 32 bytes         -> compared with feature matching (Hamming + ratio test)
  cnn   : 512 floats (ResNet18)      -> compared with cosine / Euclidean distance
"""
import cv2
import numpy as np

_orb = cv2.ORB_create(nfeatures=500)


def load_image(data: bytes) -> np.ndarray:
    """Decode JPG/PNG bytes into a BGR image."""
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image (use JPG/JPEG/PNG).")
    return img


# ---------- 1. Perceptual hash (DCT based) ----------
def phash(img: np.ndarray, hash_size: int = 8, highfreq_factor: int = 4) -> np.ndarray:
    """Returns a flat array of hash_size*hash_size bits (0/1)."""
    size = hash_size * highfreq_factor                      # 32x32
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)
    low = dct[:hash_size, :hash_size]                       # keep low frequencies only
    return (low > np.median(low)).flatten().astype(np.uint8)


def phash_hex(bits: np.ndarray) -> str:
    return np.packbits(bits).tobytes().hex()


# ---------- 2. ORB local features ----------
def orb_descriptors(img: np.ndarray):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # normalise size so very large images do not dominate the time
    h, w = gray.shape
    scale = 512 / max(h, w)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.equalizeHist(gray)                           # helps with brightness changes
    kps, desc = _orb.detectAndCompute(gray, None)
    return kps, desc


def kp_points(kps) -> np.ndarray:
    return np.array([k.pt for k in kps], dtype=np.float32).reshape(-1, 2)


# ---------- 3. CNN features (ResNet18, lazy loaded) ----------
_cnn = None


def _load_cnn():
    global _cnn
    if _cnn is None:
        import torch
        import torchvision.models as models
        import torchvision.transforms as T
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        net.fc = torch.nn.Identity()                        # output = 512-d embedding
        net.eval()
        tf = T.Compose([
            T.ToPILImage(), T.Resize(256), T.CenterCrop(224), T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        _cnn = (net, tf, torch)
    return _cnn


def cnn_available() -> bool:
    try:
        import torch, torchvision  # noqa: F401
        return True
    except Exception:
        return False


def cnn_embedding(img: np.ndarray) -> np.ndarray:
    net, tf, torch = _load_cnn()
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    with torch.no_grad():
        vec = net(tf(rgb).unsqueeze(0))[0].numpy()
    return vec / (np.linalg.norm(vec) + 1e-12)              # L2-normalised


# ---------- helpers for fast search ----------
def phash_rotations(img: np.ndarray) -> list:
    """pHash of the image rotated 0/90/180/270 - makes search robust to 90-degree turns."""
    return [phash(np.ascontiguousarray(np.rot90(img, k))) for k in range(4)]
