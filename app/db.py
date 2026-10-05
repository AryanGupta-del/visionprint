"""
Fingerprint library (SQLite - zero setup; swap for PostgreSQL later, the SQL is standard).

Two-stage search = the "rapid matching" idea:
  Stage 1: scan ALL 64-bit pHashes with vectorised Hamming distance (microseconds per thousand images)
  Stage 2: re-rank only the best candidates with ORB + geometric check (accurate, so used sparingly)
"""
import sqlite3, time
import cv2
import numpy as np
from . import fingerprints as fp, similarity as sim

DB_PATH = "library.db"
_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)   # popcount lookup


def _conn():
    c = sqlite3.connect(DB_PATH)
    c.execute("""CREATE TABLE IF NOT EXISTS images(
        id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, phash BLOB,
        orb_desc BLOB, orb_pts BLOB, thumb BLOB, raw_bytes INTEGER)""")
    c.execute("""CREATE TABLE IF NOT EXISTS history(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        image1_name TEXT,
        image2_name TEXT,
        method_requested TEXT,
        methods_used TEXT,
        score REAL,
        verdict TEXT,
        explanation TEXT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    )""")
    return c


def add_image(name: str, img: np.ndarray) -> dict:
    bits = fp.phash(img)
    kps, d = fp.orb_descriptors(img)
    pts = fp.kp_points(kps) if d is not None else np.zeros((0, 2), np.float32)
    d = d if d is not None else np.zeros((0, 32), np.uint8)
    h, w = img.shape[:2]; s = 96 / max(h, w)
    _, thumb = cv2.imencode(".jpg", cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
    with _conn() as c:
        cur = c.execute("INSERT INTO images(name,phash,orb_desc,orb_pts,thumb,raw_bytes) VALUES(?,?,?,?,?,?)",
                        (name, np.packbits(bits).tobytes(), d.tobytes(), pts.tobytes(), thumb.tobytes(), int(img.nbytes)))
    return {"id": cur.lastrowid, "name": name}


def list_images():
    with _conn() as c:
        rows = c.execute("SELECT id,name,length(phash)+length(orb_desc)+length(orb_pts),raw_bytes FROM images").fetchall()
    return [{"id": r[0], "name": r[1], "fingerprint_bytes": r[2], "original_bytes": r[3]} for r in rows]


def thumb(image_id: int):
    with _conn() as c:
        r = c.execute("SELECT thumb FROM images WHERE id=?", (image_id,)).fetchone()
    return r[0] if r else None


def clear():
    with _conn() as c:
        c.execute("DELETE FROM images")


def save_history(image1_name: str, image2_name: str, method_requested: str, methods_used: list[str] | tuple[str, ...] | str,
                score: float, verdict: str, explanation: str | None = None):
    methods_value = ", ".join(methods_used) if isinstance(methods_used, (list, tuple)) else str(methods_used)
    with _conn() as c:
        cur = c.execute(
            "INSERT INTO history(image1_name, image2_name, method_requested, methods_used, score, verdict, explanation) VALUES(?,?,?,?,?,?,?)",
            (image1_name, image2_name, method_requested, methods_value, float(score), verdict, explanation or ""),
        )
    return {"id": cur.lastrowid, "saved": True}


def list_history():
    with _conn() as c:
        rows = c.execute(
            "SELECT id, image1_name, image2_name, method_requested, methods_used, score, verdict, explanation, created_at FROM history ORDER BY id DESC"
        ).fetchall()
    out = []
    for r in rows:
        out.append({
            "id": r[0],
            "image1Name": r[1],
            "image2Name": r[2],
            "methodRequested": r[3],
            "methodsUsed": r[4],
            "score": float(r[5]),
            "verdict": r[6],
            "explanation": r[7],
            "createdAt": r[8],
        })
    return out


def search(img: np.ndarray, k: int = 5, pool: int = 50) -> dict:
    with _conn() as c:
        rows = c.execute("SELECT id,name,phash,orb_desc,orb_pts FROM images").fetchall()
    if not rows:
        return {"results": [], "total_images": 0}

    # ---- Stage 1: vectorised Hamming scan over every stored pHash ----
    t0 = time.perf_counter()
    lib = np.frombuffer(b"".join(r[2] for r in rows), np.uint8).reshape(-1, 8)
    best = np.full(len(rows), 64, dtype=np.int32)
    for bits in fp.phash_rotations(img):                       # min over 4 rotations
        q = np.packbits(bits)
        best = np.minimum(best, _POP[lib ^ q].sum(axis=1))
    stage1_ms = (time.perf_counter() - t0) * 1000
    cand = np.argsort(best)[:max(pool, k)]

    # ---- Stage 2: ORB + RANSAC re-rank on candidates only ----
    t1 = time.perf_counter()
    kq, dq = fp.orb_descriptors(img)
    pq = fp.kp_points(kq) if dq is not None else None
    out = []
    for i in cand:
        rid, name, _, d_blob, p_blob = rows[i]
        d = np.frombuffer(d_blob, np.uint8).reshape(-1, 32)
        p = np.frombuffer(p_blob, np.float32).reshape(-1, 2)
        orb, _, _ = sim.orb_score(pq, dq, p, d, cap=False) if dq is not None and len(d) else (0.0, 0, 0)
        ph = 1 - best[i] / 64
        score = 0.8 * min(1.0, orb / 0.6) + 0.2 * ph
        out.append({"id": rid, "name": name, "score": round(float(score), 3),
                    "phash_similarity": round(float(ph), 3), "orb_score": round(float(orb), 3)})
    out.sort(key=lambda r: -r["score"])
    return {"results": out[:k], "total_images": len(rows), "candidates_reranked": len(cand),
            "stage1_ms": round(stage1_ms, 2), "stage2_ms": round((time.perf_counter() - t1) * 1000, 2)}
