"""Calibrate the analyser thresholds against real generation outcomes.

Loads the model once, then walks one variable at a time and records what Eruku
actually produced. Run with the app server stopped so the GPU is free:

    .venv/Scripts/python.exe sweep_calibrate.py
"""
import sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
import numpy as np
from pathlib import Path
from PIL import Image, ImageFilter
from app import eruku

OUT = Path("data/_test_out"); OUT.mkdir(parents=True, exist_ok=True)
TMP = OUT / "_sweep_tmp.png"
TEXT = "The quick brown fox jumps over the lazy dog"
base = eruku.prepare_style(Image.open(OUT / "iam_style_1.png"), boost=False)   # 1320x64
A0 = np.asarray(base.convert("L")).astype(np.float32)


def run(axis, setting, img):
    """Generate from `img` and report style metrics beside output metrics."""
    m = eruku._measure_strip(img)
    img.save(TMP)
    t0 = time.time()
    try:
        gen = eruku._local_generate(TMP, TEXT, "")
    except Exception as e:
        print("%-10s %-10s GEN FAILED %s" % (axis, setting, str(e)[:60]), flush=True)
        return
    rep = eruku.inspect_output(gen, TEXT)
    g = np.asarray(gen.convert("L")).astype(np.float32)
    print("%-10s %-10s | style ink=%.4f thick=%4.1f contr=%3.0f asp=%5.1f cov=%.3f "
          "| out ink=%.4f min=%3.0f runp90=%4.1f ppc=%4.1f ok=%-5s (%.0fs)" % (
              axis, setting, m["ink"], m["thickness"], m["contrast"], m["aspect"],
              m["coverage"], rep["ink"], g.min(), rep["run_p90"], rep["px_per_char"],
              rep["ok"], time.time() - t0), flush=True)


def as_img(arr):
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "L").convert("RGB")


print("### A. FAINTNESS  (fade ink toward white; the real blank-render failure)", flush=True)
for alpha in (1.00, 0.80, 0.65, 0.55, 0.45, 0.35, 0.25):
    run("faint", "a=%.2f" % alpha, as_img(255.0 - (255.0 - A0) * alpha))

print("### B. THICKNESS  (erode/dilate at 4x so each step is ~0.25px)", flush=True)
big = base.convert("L").resize((base.width * 4, 256), Image.LANCZOS)
for label, filt, n in (("thick+3", ImageFilter.MinFilter(3), 3),
                       ("thick+2", ImageFilter.MinFilter(3), 2),
                       ("thick+1", ImageFilter.MinFilter(3), 1),
                       ("as-is",   None,                     0),
                       ("thin-1",  ImageFilter.MaxFilter(3), 1),
                       ("thin-2",  ImageFilter.MaxFilter(3), 2),
                       ("thin-3",  ImageFilter.MaxFilter(3), 3)):
    im = big
    for _ in range(n):
        im = im.filter(filt)
    run("thickness", label, im.resize((base.width, 64), Image.LANCZOS).convert("RGB"))

print("### C. CONTRAST  (lift the paper toward grey, ink stays dark)", flush=True)
for bg in (255, 220, 190, 160, 130, 105):
    run("contrast", "bg=%d" % bg, as_img(20.0 + (A0 / 255.0) * (bg - 20.0)))

print("### D. LENGTH  (crop the style line shorter; geometry otherwise untouched)", flush=True)
for frac in (1.0, 0.6, 0.4, 0.25, 0.15, 0.09, 0.05):
    w = max(64, int(base.width * frac))
    run("length", "w=%d" % w, base.crop((0, 0, w, 64)))

print("### E. SOURCE RES  (shrink the ORIGINAL, then prepare it as usual)", flush=True)
orig = Image.open(OUT / "iam_style_1.png").convert("RGB")
for h in (88, 60, 44, 32, 22, 14):
    small = orig.resize((max(8, int(orig.width * h / orig.height)), h), Image.LANCZOS)
    run("source_h", "h=%d" % h, eruku.prepare_style(small, boost=False))

print("### F. COVERAGE  (pad blank space on the right)", flush=True)
for pad in (0.0, 0.5, 1.0, 2.0, 4.0):
    w = int(base.width * (1 + pad))
    canvas = Image.new("RGB", (w, 64), "white")
    canvas.paste(base, (0, 0))
    run("coverage", "pad=%.1fx" % pad, canvas)

print("SWEEPDONE", flush=True)
