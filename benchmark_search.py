"""
Proves the thesis of the project: fingerprints cut TIME and STORAGE vs full-image comparison.

  python benchmark_search.py            (default 2000 synthetic images)
  python benchmark_search.py 5000
"""
import sys, time
import numpy as np
from app import fingerprints as fp
from app.db import _POP

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
rng = np.random.default_rng(0)
SIZE = 256
print(f"Building {N} synthetic {SIZE}x{SIZE} images...")
images = [rng.integers(0, 255, (SIZE, SIZE, 3), dtype=np.uint8) for _ in range(N)]
query = images[N // 2].copy()

# --- Baseline: compare full pixels against every image (what the PPT calls "full-image comparison") ---
t = time.perf_counter()
mse = [np.mean((query.astype(np.float32) - im.astype(np.float32)) ** 2) for im in images]
full_s = time.perf_counter() - t
full_best = int(np.argmin(mse))

# --- Fingerprint: pHash of each image computed once (offline), then a single vectorised scan ---
t = time.perf_counter()
lib = np.stack([np.packbits(fp.phash(im)) for im in images])
index_s = time.perf_counter() - t
t = time.perf_counter()
q = np.packbits(fp.phash(query))
dist = _POP[lib ^ q].sum(axis=1)
scan_s = time.perf_counter() - t
fp_best = int(np.argmin(dist))

raw_mb = N * SIZE * SIZE * 3 / 1e6
fp_kb = lib.nbytes / 1e3
print(f"\n{'':24}{'Full image':>14}{'Fingerprint':>14}")
print(f"{'Search time (1 query)':24}{full_s*1000:>11.1f} ms{scan_s*1000:>11.2f} ms   -> {full_s/scan_s:,.0f}x faster")
print(f"{'Storage':24}{raw_mb:>11.1f} MB{fp_kb:>11.1f} KB   -> {raw_mb*1000/fp_kb:,.0f}x smaller")
print(f"{'Found the right image':24}{str(full_best == N//2):>14}{str(fp_best == N//2):>14}")
print(f"\n(One-time cost to fingerprint {N} images: {index_s:.1f} s)")
