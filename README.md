# VisionPrint AI – Rapid Image Matching Using Compact Visual Fingerprints

## Run it (5 steps)
```bash
cd visionprint
python -m venv venv
venv\Scripts\activate            # Windows   |   source venv/bin/activate  (Mac/Linux)
pip install -r requirements.txt  # first install of torch is large (~200 MB CPU build)
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000 (web UI) or http://127.0.0.1:8000/docs (auto API docs).

Benchmark: `python evaluate.py --synthetic`  or  `python evaluate.py --data path/to/images`

Docker: `docker build -t visionprint . && docker run -p 8000:8000 visionprint`

## Structure
```
visionprint/
├── app/
│   ├── fingerprints.py   # pHash (64-bit), ORB descriptors, ResNet18 CNN embedding
│   ├── similarity.py     # Hamming, cosine, Euclidean + per-method compare functions
│   ├── agent.py          # "Agentic AI": inspects images, picks methods, fuses scores, explains
│   ├── transforms.py     # rotation, scaling, blur, noise, brightness, compression
│   └── main.py           # FastAPI: GET /, /health, POST /fingerprint, POST /compare
├── static/index.html     # simple upload-and-compare UI
├── evaluate.py           # accuracy / speed / fingerprint-size benchmark per transformation
├── requirements.txt
└── Dockerfile
```

## New: library + visual search
- `POST /library/add` - upload many images; stores 8-byte pHash + ORB fingerprint + thumbnail (SQLite `library.db`)
- `POST /search` - 2-stage search: vectorised pHash scan (4 rotations) -> ORB + RANSAC re-rank of top candidates
- `python benchmark_search.py 2000` - proves speed/storage gain vs full-image comparison
- Known limit: pHash cannot see arbitrary-angle rotation, so stage 1 may miss rotated images in big libraries.
  Rotated queries then depend on `pool` in `db.search`. For large libraries use CNN embeddings + FAISS for stage 1.

## VisionPrint AI v1.0 - Research Prototype

### Project Overview

A multi-model computer vision platform for civilian visual
inspection and printed document intelligence.

### Implemented Features

- Image fingerprinting and similarity comparison
- Industrial surface anomaly inspection
- Interactive visual inspection dashboard
- Document quality assessment
- Printed document layout analysis
- GPU-accelerated TrOCR recognition
- Multi-line printed document recognition
- Structured JSON document reports

### Experimental Results

| Metric | Result |
|---|---|
| Synthetic OCR samples | 10 |
| Average text similarity | 99.12% |
| Case-insensitive exact match | 90% |
| Character error rate | 1.60% |
| Word error rate | 2.78% |
| Average single-line inference | 365.8 ms |
| Document reader unit tests | 8/8 passed |
| Latest full test suite | 38 passed, 2 memory errors |

### Technology Stack

Python, OpenCV, PyTorch, Transformers, TrOCR, CUDA,
FastAPI, React, Java Spring Boot and SQLite.

### Limitations and Future Scope

- Real-world OCR accuracy requires further evaluation.
- Document layout segmentation remains a baseline.
- Multi-line OCR is available through Python.
- OCR dashboard and REST API integration are future work.
- Full-suite testing encountered memory limitations on
  an 8 GB RAM development machine.

### Development Status

Version 1.0 research prototype development concluded.

