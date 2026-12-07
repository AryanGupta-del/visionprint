import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import diff, preprocessing as pp
from app.anomaly import AnomalyModel
from app.main import app

client = TestClient(app)


def textured(seed=0, size=(240, 320)):
    rng = np.random.default_rng(seed)
    base = rng.integers(60, 140, size, dtype=np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 1.5)
    img = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    cv2.circle(img, (160, 120), 70, (200, 200, 200), 3)
    cv2.rectangle(img, (40, 40), (90, 80), (30, 160, 220), -1)
    return img


def png(img):
    return cv2.imencode(".png", img)[1].tobytes()


def with_defect(img):
    d = img.copy()
    cv2.ellipse(d, (200, 150), (28, 10), 30, 0, 360, (20, 20, 230), -1)
    return d


# ---- validation ----
def test_validate_rejects_bad_inputs():
    with pytest.raises(pp.ImageError):
        pp.validate_and_load(b"", "a.png")
    with pytest.raises(pp.ImageError):
        pp.validate_and_load(b"not an image", "a.png")
    with pytest.raises(pp.ImageError):
        pp.validate_and_load(png(textured()), "a.exe")
    with pytest.raises(pp.ImageError):
        pp.validate_and_load(png(textured()), "a.png", max_bytes=10)


# ---- alignment + diff ----
def test_alignment_recovers_shift():
    ref = textured()
    M = np.float32([[1, 0, 6], [0, 1, -4]])
    shifted = cv2.warpAffine(ref, M, (320, 240), borderMode=cv2.BORDER_REPLICATE)
    aligned, info = pp.align_to_reference(ref, shifted)
    assert info["aligned"]
    err_before = np.abs(ref.astype(int) - shifted.astype(int)).mean()
    err_after = np.abs(ref.astype(int) - aligned.astype(int)).mean()
    assert err_after < err_before


def test_diff_identical_has_no_regions():
    ref = textured()
    r = diff.compare(ref, ref.copy())
    assert r["region_count"] == 0
    assert r["ssim"] > 0.99


def test_diff_finds_defect_location():
    ref = textured()
    r = diff.compare(ref, with_defect(ref), align=False)
    assert r["region_count"] >= 1
    x, y, w, h = (r["regions"][0][k] for k in "xywh")
    assert x <= 200 <= x + w and y <= 150 <= y + h
    assert r["changed_area_pct"] > 0


# ---- anomaly ----
@pytest.fixture(scope="module")
def trained():
    refs = [textured(), cv2.convertScaleAbs(textured(), alpha=1.03, beta=2)]
    m = AnomalyModel(coreset_pct=30)
    m.fit(refs)
    return m, refs[0]


def test_anomaly_flags_defect_not_clean(trained):
    m, ref = trained
    clean = m.detect(ref, 0.7)
    bad = m.detect(with_defect(ref), 0.7)
    assert bad["score"] > clean["score"]
    assert bad["is_anomaly"] and not clean["is_anomaly"]
    assert bad["affected_patches"] > 0
    b = bad["bbox"]
    assert b["x"] <= 200 <= b["x"] + b["w"] + 16


def test_sensitivity_moves_threshold(trained):
    m, _ = trained
    assert m.threshold(0.9) < m.threshold(0.3)


def test_detect_before_train_errors():
    r = client.post("/api/v2/anomaly/detect", files={"image": ("a.png", png(textured()), "image/png")},
                    data={"domain": "never-trained"})
    assert r.status_code == 409


# ---- API ----
def test_api_diff_and_anomaly_flow():
    ref = textured()
    r = client.post("/api/v2/diff", files={"reference": ("r.png", png(ref), "image/png"),
                                           "test": ("t.png", png(with_defect(ref)), "image/png")},
                    data={"domain": "industrial", "align": "false"})
    assert r.status_code == 200 and r.json()["region_count"] >= 1

    tr = client.post("/api/v2/anomaly/train",
                     files=[("references", ("a.png", png(ref), "image/png")),
                            ("references", ("b.png", png(textured()), "image/png"))],
                     data={"domain": "industrial", "coreset_pct": "30"})
    assert tr.status_code == 200 and tr.json()["bank_patches"] > 0
    d = client.post("/api/v2/anomaly/detect", files={"image": ("t.png", png(with_defect(ref)), "image/png")},
                    data={"domain": "industrial", "sensitivity": "0.7"})
    assert d.status_code == 200 and d.json()["is_anomaly"] is True


def test_api_rejects_bad_upload():
    r = client.post("/api/v2/diff", files={"reference": ("r.png", b"junk", "image/png"),
                                           "test": ("t.png", b"junk", "image/png")})
    assert r.status_code == 400


def test_domains_endpoint():
    j = client.get("/api/v2/domains").json()
    assert {"industrial", "satellite", "medical"} <= set(j)
