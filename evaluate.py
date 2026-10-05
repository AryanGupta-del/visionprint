"""
Benchmark: accuracy, speed and fingerprint size per method, per image transformation.

  python evaluate.py --data data/images          # your own folder (e.g. a COCO subset)
  python evaluate.py --synthetic                 # quick demo with generated images

For every image we make a POSITIVE pair (original vs transformed copy) and a NEGATIVE pair
(original vs a different image), then check how well each method separates the two.
"""
import argparse, glob, os, time
import cv2
import numpy as np
from app import fingerprints as fp, similarity as sim
from app.transforms import TRANSFORMS

THRESH = 0.70


def synthetic_images(n=20, size=320):
    rng = np.random.default_rng(1)
    out = []
    for _ in range(n):
        img = np.full((size, size, 3), rng.integers(40, 200, 3), np.uint8)
        for _ in range(25):
            c = tuple(int(x) for x in rng.integers(0, 255, 3))
            p1 = tuple(int(x) for x in rng.integers(0, size, 2))
            if rng.random() < 0.5:
                cv2.circle(img, p1, int(rng.integers(10, 60)), c, -1)
            else:
                p2 = tuple(int(x) for x in rng.integers(0, size, 2))
                cv2.rectangle(img, p1, p2, c, -1)
        out.append(img)
    return out


def load_folder(path, limit=50):
    files = sorted(glob.glob(os.path.join(path, "*")))[:limit]
    imgs = [cv2.imread(f) for f in files]
    return [i for i in imgs if i is not None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--methods", default="phash,orb" + (",cnn" if fp.cnn_available() else ""))
    args = ap.parse_args()

    images = synthetic_images() if args.synthetic or not args.data else load_folder(args.data)
    if len(images) < 3:
        raise SystemExit("Need at least 3 images.")
    methods = args.methods.split(",")
    print(f"{len(images)} images | methods: {methods} | threshold {THRESH}\n")
    print(f"{'transform':<12}{'method':<8}{'accuracy':>9}{'avg ms':>9}{'fp bytes':>10}")

    for tname, tf in TRANSFORMS.items():
        for m in methods:
            correct, total, ms, size = 0, 0, [], []
            for i, img in enumerate(images):
                other = images[(i + 1) % len(images)]
                for a, b, truth in [(img, tf(img), True), (img, other, False)]:
                    r = sim.METHODS[m](a, b)
                    correct += (r["score"] >= THRESH) == truth
                    total += 1
                    ms.append(r["time_ms"]); size.append(r["fingerprint_bytes"])
            print(f"{tname:<12}{m:<8}{correct/total:>9.2%}{np.mean(ms):>9.1f}{int(np.mean(size)):>10}")
        print()


if __name__ == "__main__":
    main()
