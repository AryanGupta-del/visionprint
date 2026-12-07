"""Single-image anomaly detection, PatchCore-style.

Train: extract ResNet patch features (layer2 + layer3) from 1-6 defect-free reference images,
subsample them with greedy k-center coreset sampling into a memory bank.
Detect: each test patch is scored by its L2 distance to the nearest bank patch.
The image score is the max patch score. The threshold is a heuristic calibrated on lightly
augmented copies of the references; it is NOT a validated decision boundary. Evaluate on a
labelled benchmark (e.g. MVTec AD) before relying on it.
"""
import time

import cv2
import numpy as np

from . import diff

BACKBONES = {"resnet18": "ResNet-18 (ImageNet)"}
LAYER_SETS = {"l2l3": ("layer2", "layer3"), "l2": ("layer2",), "l3": ("layer3",)}
STRIDE = 8                      # layer2 stride; also the patch size in input pixels
MAX_SIDE = 320                  # input long side for feature extraction (speed/accuracy trade-off)

_torch = None


def _t():
    global _torch
    if _torch is None:
        import torch
        _torch = torch
    return _torch


class AnomalyModel:
    def __init__(self, backbone="resnet18", layers="l2l3", coreset_pct=50, seed=0):
        if backbone not in BACKBONES:
            raise ValueError(f"Unknown backbone '{backbone}'.")
        if layers not in LAYER_SETS:
            raise ValueError(f"Unknown layer set '{layers}'.")
        self.backbone, self.layers, self.coreset_pct, self.seed = backbone, layers, coreset_pct, seed
        self.net, self.pretrained = self._build()
        self.bank = None
        self.nominal_mean = self.nominal_std = None
        self.ref_images = []
        self.ref_count = 0

    # ---- feature extractor ----
    def _build(self):
        torch = _t()
        import torchvision.models as models
        pretrained = True
        try:
            net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        except Exception:
            net = models.resnet18(weights=None)   # offline: random init, flagged in output
            pretrained = False
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        return net, pretrained

    def _prep(self, img):
        h, w = img.shape[:2]
        s = MAX_SIDE / max(h, w)
        nh, nw = max(STRIDE * 4, int(round(h * s / STRIDE)) * STRIDE), max(STRIDE * 4, int(round(w * s / STRIDE)) * STRIDE)
        rgb = cv2.cvtColor(cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = (rgb.astype(np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        return _t().from_numpy(x.transpose(2, 0, 1)).unsqueeze(0), (nh // STRIDE, nw // STRIDE)

    def features(self, img):
        """Returns (patches [N, C], grid (gh, gw))."""
        torch = _t()
        import torch.nn.functional as F
        x, (gh, gw) = self._prep(img)
        n = self.net
        with torch.no_grad():
            x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
            f1 = n.layer1(x)
            f2 = n.layer2(f1)
            f3 = n.layer3(f2)
            feats = {"layer2": f2, "layer3": f3}
            outs = []
            for name in LAYER_SETS[self.layers]:
                f = F.avg_pool2d(feats[name], 3, 1, 1)          # local neighbourhood aggregation
                if f.shape[-2:] != (gh, gw):
                    f = F.interpolate(f, size=(gh, gw), mode="bilinear", align_corners=False)
                outs.append(f)
            f = torch.cat(outs, dim=1)
        return f[0].permute(1, 2, 0).reshape(-1, f.shape[1]), (gh, gw)

    # ---- training ----
    @staticmethod
    def _coreset(feats, frac, seed):
        torch = _t()
        n = feats.shape[0]
        k = max(1, int(n * frac))
        if k >= n:
            return feats
        g = torch.Generator().manual_seed(seed)
        idx = [int(torch.randint(0, n, (1,), generator=g))]
        mind = torch.cdist(feats, feats[idx[0]:idx[0] + 1]).squeeze(1)
        for _ in range(k - 1):
            i = int(torch.argmax(mind))
            idx.append(i)
            mind = torch.minimum(mind, torch.cdist(feats, feats[i:i + 1]).squeeze(1))
        return feats[idx]

    def fit(self, images):
        torch = _t()
        if not 1 <= len(images) <= 6:
            raise ValueError("Provide 1-6 reference images.")
        allf = []
        self.ref_images = images
        for im in images:
            f, _ = self.features(im)
            allf.append(f)
        feats = torch.cat(allf)
        total = feats.shape[0]
        self.bank = self._coreset(feats, self.coreset_pct / 100.0, self.seed)
        self.ref_count = len(images)
        # nominal score distribution: lightly perturbed refs vs. the bank
        nominal = []
        for im in images:
            for aug in self._augment(im):
                s, _ = self._patch_scores(aug)
                nominal.append(float(s.max()))
        self.nominal_mean = float(np.mean(nominal))
        self.nominal_std = float(max(np.std(nominal), 0.05 * self.nominal_mean, 1e-6))
        return {"bank_patches": int(self.bank.shape[0]), "total_patches": int(total),
                "feature_dim": int(self.bank.shape[1]), "references": len(images),
                "pretrained": self.pretrained}

    @staticmethod
    def _augment(img):
        h, w = img.shape[:2]
        out = []
        for dx, dy, gain in [(3, 0, 1.06), (-3, 2, 0.94), (0, -3, 1.0)]:
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            a = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            out.append(np.clip(a.astype(np.float32) * gain, 0, 255).astype(np.uint8))
        return out

    # ---- inference ----
    def _patch_scores(self, img):
        torch = _t()
        f, grid = self.features(img)
        d = torch.cdist(f, self.bank)
        s = d.min(dim=1).values.numpy()
        return s, grid

    def threshold(self, sensitivity: float) -> float:
        sensitivity = float(np.clip(sensitivity, 0.0, 1.0))
        k = 0.5 + 5.0 * (1.0 - sensitivity)       # higher sensitivity -> lower threshold
        return self.nominal_mean + k * self.nominal_std

    def detect(self, img, sensitivity=0.7):
        if self.bank is None:
            raise RuntimeError("Model is not trained. Upload references and click Train.")
        t0 = time.perf_counter()
        s, (gh, gw) = self._patch_scores(img)
        thr = self.threshold(sensitivity)
        score = float(s.max())
        grid = s.reshape(gh, gw)
        affected = int((s > thr).sum())
        is_anom = score > thr

        h, w = img.shape[:2]
        scale = 1600 / max(h, w)
        if scale < 1:
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            h, w = img.shape[:2]
        amap = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        amap = cv2.GaussianBlur(amap, (0, 0), sigmaX=max(h, w) / 90)
        heat = np.clip((amap - thr * 0.6) / max(thr * 1.4 - thr * 0.6, 1e-6), 0, 1)   # 0 at 0.6x, 1 at 1.4x threshold
        heat_vis = diff.overlay_heat(img, heat, alpha=0.7, floor=0.25)

        box = None
        mask = (amap > thr).astype(np.uint8)
        if mask.any():
            ys, xs = np.where(mask > 0)
            box = {"x": int(xs.min()), "y": int(ys.min()), "w": int(xs.max() - xs.min()), "h": int(ys.max() - ys.min())}

        if is_anom and box:
            cv2.rectangle(heat_vis, (box["x"], box["y"]), (box["x"] + box["w"], box["y"] + box["h"]), (68, 68, 239), 2)
            cv2.putText(heat_vis, "DEFECT", (box["x"], max(14, box["y"] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (68, 68, 239), 2)

        return {
            "is_anomaly": bool(is_anom),
            "score": round(score, 4),
            "threshold": round(float(thr), 4),
            "anomaly_score_pct": int(np.clip(round(100 * score / (2 * thr)), 0, 100)),
            "margin_pct": round(100.0 * (score - thr) / thr, 1),
            "peak_intensity_pct": round(float(np.clip(heat.max(), 0, 1) * 100), 1),
            "affected_patches": affected,
            "total_patches": int(gh * gw),
            "sensitivity": round(float(sensitivity), 2),
            "bank_patches": int(self.bank.shape[0]),
            "bbox": box,
            "resolution": [int(w), int(h)],
            "pretrained_backbone": self.pretrained,
            "processing_ms": int((time.perf_counter() - t0) * 1000),
            "images": {
                "test": diff.to_data_url(img, ".jpg"),
                "overlay": diff.to_data_url(heat_vis, ".jpg"),
                "reference": diff.to_data_url(self.ref_images[0], ".jpg") if self.ref_images else None,
            },
        }
