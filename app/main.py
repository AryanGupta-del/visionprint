"""FastAPI backend. Run:  uvicorn app.main:app --reload"""
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi import Response
from fastapi.middleware.cors import CORSMiddleware
from . import fingerprints as fp, similarity as sim, agent, db
from .routes_v2 import router as v2_router
from .routes_inspection import router as inspection_router

app = FastAPI(title="VisionPrint AI")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(v2_router)
app.include_router(inspection_router)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.get("/dashboard")
def dashboard():
    return FileResponse("static/dashboard.html")


@app.get("/health")
@app.get("/api/health")
def health():
    return {"status": "ok", "cnn_available": fp.cnn_available()}


async def _read(f: UploadFile):
    try:
        return fp.load_image(await f.read())
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/fingerprint")
async def fingerprint(image: UploadFile = File(...)):
    """Return the compact fingerprint of one image."""
    img = await _read(image)
    bits = fp.phash(img)
    _, d = fp.orb_descriptors(img)
    return {"phash_hex": fp.phash_hex(bits), "phash_bytes": 8,
            "orb_keypoints": 0 if d is None else len(d),
            "original_size_bytes": img.nbytes}


@app.post("/compare")
@app.post("/api/compare")
async def compare(image1: UploadFile = File(...), image2: UploadFile = File(...), method: str = "agent"):
    """method = agent | phash | orb | cnn"""
    a, b = await _read(image1), await _read(image2)
    if method == "agent":
        result = agent.decide(a, b)
    else:
        if method not in sim.METHODS:
            raise HTTPException(400, "method must be agent, phash, orb or cnn")
        if method == "cnn" and not fp.cnn_available():
            raise HTTPException(400, "PyTorch not installed")
        result = sim.METHODS[method](a, b)
        result["verdict"] = "MATCH" if result["score"] >= agent.THRESHOLD else "NO MATCH"
        result["methods_used"] = [method]
        result["threshold"] = agent.THRESHOLD
        result["explanation"] = f"{result['verdict']} ({result['score']:.3f}) using {method}."
    db.save_history(
        image1_name=image1.filename,
        image2_name=image2.filename,
        method_requested=method,
        methods_used=result.get("methods_used", [method]),
        score=result.get("final_score", result.get("score", 0.0)),
        verdict=result.get("verdict", "UNKNOWN"),
        explanation=result.get("explanation"),
    )
    return result


@app.get("/history")
@app.get("/api/history")
def history_list():
    return db.list_history()


# ---------------- Image library: visual search & duplicate detection ----------------
@app.post("/library/add")
@app.post("/api/library/add")
async def library_add(images: list[UploadFile] = File(...)):
    """Upload one or many images; their fingerprints are stored."""
    added = []
    for f in images:
        added.append(db.add_image(f.filename, await _read(f)))
    return {"added": len(added)}


@app.get("/library")
@app.get("/api/library")
def library_list():
    items = db.list_images()
    fp_total = sum(i["fingerprint_bytes"] for i in items)
    raw_total = sum(i["original_bytes"] for i in items)
    return {"count": len(items), "images": items, "fingerprint_total_bytes": fp_total,
            "original_total_bytes": raw_total}


@app.get("/library/thumb/{image_id}")
@app.get("/api/library/thumb/{image_id}")
def library_thumb(image_id: int):
    t = db.thumb(image_id)
    if t is None:
        raise HTTPException(404, "not found")
    return Response(content=t, media_type="image/jpeg")


@app.delete("/library")
@app.delete("/api/library")
def library_clear():
    db.clear()
    return {"cleared": True}


@app.post("/search")
@app.post("/api/search")
async def search(image: UploadFile = File(...), k: int = 5):
    """Find the k most similar images in the library."""
    return db.search(await _read(image), k=k)
