"""VisionPrint 2.0 API: comparison baseline + anomaly detection + domain profiles."""
from typing import List

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from . import anomaly, diff, domains
from . import preprocessing as pp

router = APIRouter(prefix="/api/v2", tags=["v2"])

_models = {}   # single-user dev store keyed by domain name


async def _load(f: UploadFile):
    try:
        return pp.validate_and_load(await f.read(), f.filename or "")
    except pp.ImageError as e:
        raise HTTPException(400, str(e))


@router.get("/domains")
def list_domains():
    return {k: {kk: vv for kk, vv in v.items()} for k, v in domains.DOMAINS.items()} | {
        "_anomaly": {"backbones": anomaly.BACKBONES, "layer_sets": list(anomaly.LAYER_SETS)}}


@router.post("/diff")
async def diff_endpoint(reference: UploadFile = File(...), test: UploadFile = File(...),
                        domain: str = Form("general"), align: bool = Form(True),
                        threshold: float = Form(-1.0)):
    cfg = domains.get_domain(domain)
    ref, tst = await _load(reference), await _load(test)
    thr = cfg["diff_threshold"] if threshold < 0 else min(max(threshold, 0.02), 0.9)
    out = diff.compare(ref, tst, align=align, threshold=thr, min_region_px=cfg["min_region_px"])
    out["domain"] = domain
    out["caveat"] = cfg["caveat"]
    return out


@router.post("/anomaly/train")
async def anomaly_train(references: List[UploadFile] = File(...), domain: str = Form("general"),
                        backbone: str = Form("resnet18"), layers: str = Form("l2l3"),
                        coreset_pct: int = Form(50)):
    if not 1 <= len(references) <= 6:
        raise HTTPException(400, "Provide 1-6 reference images.")
    imgs = [await _load(f) for f in references]
    try:
        m = anomaly.AnomalyModel(backbone, layers, min(max(coreset_pct, 5), 100))
        info = m.fit(imgs)
    except ValueError as e:
        raise HTTPException(400, str(e))
    _models[domain] = m
    info["caveat"] = domains.get_domain(domain)["caveat"]
    return info


@router.post("/anomaly/detect")
async def anomaly_detect(image: UploadFile = File(...), domain: str = Form("general"),
                         sensitivity: float = Form(0.7)):
    m = _models.get(domain)
    if m is None:
        raise HTTPException(409, "Train the model first: upload 1-6 defect-free reference images.")
    img = await _load(image)
    out = m.detect(img, sensitivity)
    out["caveat"] = domains.get_domain(domain)["caveat"]
    return out
