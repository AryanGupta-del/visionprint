"""
"Agentic AI" layer: look at the two images, decide which matching approach(es) to run,
run them, fuse the scores, and explain the decision.

This is a transparent rule-based agent (fast, free, no API key). If GROQ_API_KEY is set,
the final explanation is rewritten in plain English by an LLM.
"""
import os
import cv2
import numpy as np
from . import fingerprints as fp
from . import similarity as sim

THRESHOLD = 0.70   # final score >= threshold -> "match". Tune this using evaluate.py.


def analyse(img) -> dict:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    return {
        "size": (w, h),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),   # low = blurry
        "brightness": float(gray.mean()),
        "noise": float(np.std(gray.astype(np.float32) - cv2.GaussianBlur(gray, (3, 3), 0))),
    }


def plan(a: dict, b: dict) -> tuple[list[str], list[str]]:
    """Choose methods + weights based on image conditions. Returns (methods, reasons)."""
    methods, reasons = ["phash"], ["pHash is the cheapest check, so it always runs."]
    ratio = max(a["size"][0] / b["size"][0], b["size"][0] / a["size"][0])
    blurry = min(a["sharpness"], b["sharpness"]) < 60
    noisy = max(a["noise"], b["noise"]) > 8
    bright_gap = abs(a["brightness"] - b["brightness"]) > 40

    if ratio > 1.5:
        reasons.append(f"Resolutions differ by {ratio:.1f}x, so ORB (scale-invariant) is added.")
        methods.append("orb")
    if bright_gap:
        reasons.append("Brightness differs a lot; ORB/CNN handle this better than raw pixels.")
        methods.append("orb")
    if blurry or noisy:
        reasons.append("Image is blurry/noisy, so ORB corners are unreliable; CNN features are added.")
        methods.append("cnn")
    if len(methods) == 1:
        reasons.append("Images are similar in condition, so a second opinion from ORB is added.")
        methods.append("orb")
    methods = list(dict.fromkeys(methods))
    if "cnn" in methods and not fp.cnn_available():
        methods.remove("cnn")
        reasons.append("CNN wanted but PyTorch is not installed, so it was skipped.")
    return methods, reasons


def decide(img1, img2) -> dict:
    a, b = analyse(img1), analyse(img2)
    methods, reasons = plan(a, b)
    results = [sim.METHODS[m](img1, img2) for m in methods]

    # Fusion: if the cheap pHash is very confident either way, trust it (early exit = speed).
    ph = next(r for r in results if r["method"] == "phash")
    if ph["score"] >= 0.92:
        final, reasons = ph["score"], reasons + ["pHash is near-identical, so the answer is confident."]
    else:
        final = max(r["score"] for r in results if r["method"] != "phash") * 0.7 + ph["score"] * 0.3 \
            if len(results) > 1 else ph["score"]
    verdict = "MATCH" if final >= THRESHOLD else "NO MATCH"

    out = {"verdict": verdict, "final_score": round(float(final), 3), "threshold": THRESHOLD,
           "methods_used": methods, "reasons": reasons, "results": results,
           "image_stats": {"image1": a, "image2": b}}
    out["explanation"] = _explain(out)
    return out


def _explain(out: dict) -> str:
    base = f"{out['verdict']} (score {out['final_score']}). " + " ".join(out["reasons"])
    key = os.getenv("GROQ_API_KEY")
    if not key:
        return base
    try:
        from groq import Groq
        r = Groq(api_key=key).chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content":
                       "Explain this image-matching result to a non-technical user in 2 sentences:\n" + str(out["results"]) + base}])
        return r.choices[0].message.content
    except Exception:
        return base
