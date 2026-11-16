"""Can Eruku follow the saved hand at all? A GPU experiment, not a test.

    python -u tests/likeness_probe.py

Generates the same two sentences from several preparations of the one real
style sample, with and without a transcription, and across guidance scales.
Everything lands under data/_test_out/likeness/: one PNG per run, two contact
sheets per sentence (labelled, and blind with letter codes), and results.json.

Stop the server first: one GPU user at a time. Loading the model needs about
7 GB of free Windows commit (Task Manager > Performance > Memory > Committed);
with less it dies with MemoryError inside the VAE load.
"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config, eruku

PROFILE = config.DATA_DIR / "profiles" / "c1c15dd1fafe"
SRC = PROFILE / "style" / "839bdda5ef_src.png"
STORED = PROFILE / "style" / "839bdda5ef.png"
OUT = config.DATA_DIR / "_test_out" / "likeness"

# The four written lines of the sample: (box in the source, what it says).
LINES = [
    ((92, 209, 910, 364), "Hello i am"),
    ((166, 413, 1331, 576), "an asshole"),
    ((152, 684, 1331, 829), "make things quick"),
    ((171, 857, 583, 991), "please."),
]
STORED_LINE = 2                         # the stored strip is LINES[2]

TEXTS = {
    "t1": "please make things quick and say hello",       # words from the sample
    "t2": "The quick brown fox jumps over a lazy dog",
}
TIGHT = 0.95                            # writing fills the strip, as the stored one does
FIT = 0.64                              # writing at the size of the model's own output
STROKE_PX = 1.8                         # minimum stroke width in the 64px strip


# ---------------------------------------------------------------- style prep
def clean_source():
    """The source as pure dark ink on white: no paper tone, no ruled lines."""
    g = np.asarray(Image.open(SRC).convert("L")).astype(np.float32)
    g = 255.0 - g                                   # white ink on dark paper
    bg, fg = float(np.percentile(g, 85)), float(np.percentile(g, 2))
    thr = bg - 0.45 * (bg - fg)                     # ruled lines sit above this
    alpha = np.clip((thr - g) / max(1.0, thr - fg), 0.0, 1.0)
    return Image.fromarray((255.0 - alpha * 255.0).astype(np.uint8), "L")


def baseline_row(crop):
    a = 255.0 - np.asarray(crop).astype(np.float32)
    prof = np.convolve(a.sum(axis=1), np.ones(5) / 5.0, mode="same")
    y = int(np.argmax(prof))
    while y + 1 < len(prof) and prof[y + 1] >= 0.4 * prof.max():
        y += 1
    return y + 1


def thickness(strip):
    return eruku._measure_strip(strip.convert("RGB"))["thickness"]


def to_strip(line_img, frac):
    """Fit a clean line into a 64px strip with the writing `frac` of its height,
    thickening the strokes at source resolution until they survive the shrink."""
    for r in range(0, 9):
        img = line_img.filter(ImageFilter.MinFilter(2 * r + 1)) if r else line_img
        h = int(round(img.height / frac))
        canvas = Image.new("L", (img.width + 16, h), 255)
        canvas.paste(img, (8, (h - img.height) // 2))
        w = max(64, int(64 * canvas.width / canvas.height))
        strip = canvas.resize((w, 64), Image.LANCZOS).convert("RGB")
        if thickness(strip) >= STROKE_PX:
            break
    return strip, r


def line_crop(clean, i, pad=10):
    x0, y0, x1, y1 = LINES[i][0]
    return clean.crop((max(0, x0 - pad), max(0, y0 - pad),
                       min(clean.width, x1 + pad), min(clean.height, y1 + pad)))


def stitched(clean):
    """All four lines end to end at their true relative size, baselines level."""
    crops = [line_crop(clean, i) for i in range(len(LINES))]
    bases = [baseline_row(c) for c in crops]
    up = max(bases)
    down = max(c.height - b for c, b in zip(crops, bases))
    gap = int(0.5 * np.median([c.height for c in crops]))
    total = sum(c.width for c in crops) + gap * (len(crops) - 1)
    out = Image.new("L", (total, up + down), 255)
    x = 0
    for c, b in zip(crops, bases):
        out.paste(c, (x, up - b))
        x += c.width + gap
    return out


def build_styles():
    clean = clean_source()
    one = line_crop(clean, STORED_LINE)
    every = stitched(clean)
    said = LINES[STORED_LINE][1]
    said_all = " ".join(t for _, t in LINES)
    styles = {}
    styles["A_stored"] = (Image.open(STORED).convert("RGB"), said, 0)
    for name, img, frac, tr in [("B_clean_tight", one, TIGHT, said),
                                ("C_clean_fit", one, FIT, said),
                                ("D_all_tight", every, TIGHT, said_all),
                                ("E_all_fit", every, FIT, said_all)]:
        strip, r = to_strip(img, frac)
        styles[name] = (strip, tr, r)
    return styles


# ------------------------------------------------------------------ measures
def ink_mask(img):
    w = eruku._ink_weights(img)
    return None if w is None else w > 0.4


def slant_deg(mask):
    """Shear (degrees, + = leaning right) that makes the strokes most upright."""
    ys, xs = np.nonzero(mask)
    if ys.size < 50:
        return None
    best, best_score = 0, -1.0
    for deg in range(-50, 51, 2):
        sx = np.round(xs + (ys - mask.shape[0] / 2.0) * np.tan(np.radians(deg))).astype(int)
        hist = np.bincount(sx - sx.min()).astype(np.float64)
        score = float((hist ** 2).sum())
        if score > best_score:
            best, best_score = deg, score
    return best


def body_height(mask):
    """Height of the dense band of the writing (the letter bodies), in px."""
    prof = np.convolve(mask.sum(axis=1).astype(np.float64), np.ones(3) / 3.0, mode="same")
    if prof.max() <= 0:
        return None
    top = bot = int(np.argmax(prof))
    while bot + 1 < len(prof) and prof[bot + 1] >= 0.4 * prof.max():
        bot += 1
    while top - 1 >= 0 and prof[top - 1] >= 0.4 * prof.max():
        top -= 1
    return bot - top + 1


def measure(img, text):
    mask = ink_mask(img)
    if mask is None:
        return {"blank": True}
    cols = np.nonzero(mask.any(axis=0))[0]
    rows = np.nonzero(mask.any(axis=1))[0]
    width = int(cols[-1] - cols[0] + 1) if cols.size else 0
    body = body_height(mask)
    return {"blank": False, "slant": slant_deg(mask), "body_px": body,
            "ink_h": int(rows[-1] - rows[0] + 1) if rows.size else 0,
            "px_per_char": round(width / max(1, len(text)), 1),
            "char_w_per_body": round(width / max(1, len(text)) / body, 2) if body else None,
            "stroke": thickness(img)}


# ---------------------------------------------------------------- generation
def generate(model, style, text, style_text, cfg, seed):
    import torch
    torch.manual_seed(seed)
    cap = eruku.max_tokens_for(text)
    guard = eruku._StopGuard(cap, 180.0, None)
    handle = model.t5_to_special.register_forward_hook(guard)
    t0 = time.time()
    try:
        with torch.inference_mode():
            out = model.generate_handwriting(style_image=style, gen_text=text,
                                             style_text=style_text, cfg_scale=cfg,
                                             max_new_tokens=cap)
    finally:
        handle.remove()
    return out.convert("RGB"), {"tokens": guard.steps, "cap": cap,
                                "stopped": guard.stopped,
                                "seconds": round(time.time() - t0, 1)}


def plan():
    runs = []
    for s in ("A_stored", "B_clean_tight", "C_clean_fit", "D_all_tight", "E_all_fit"):
        for tr in (False, True):
            runs.append((s, tr, 1.25, 0))
    for s, tr in (("A_stored", False), ("E_all_fit", True)):
        for cfg in (1.0, 2.0, 3.0):
            runs.append((s, tr, cfg, 0))
        runs.append((s, tr, 1.25, 1))               # same settings, another seed
    return runs


def run_id(s, tr, cfg, seed):
    return "%s_%s_cfg%s_s%d" % (s, "tr" if tr else "none", ("%g" % cfg).replace(".", "p"), seed)


# -------------------------------------------------------------------- sheets
def sheet(rows, path, scale=1.5, label_w=330):
    """rows: list of (label, image). Labels left, images right, one per row."""
    ims = [(lab, im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS))
           for lab, im in rows]
    w = label_w + max(im.width for _, im in ims) + 20
    h = sum(im.height + 14 for _, im in ims) + 10
    page = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(page)
    y = 10
    for lab, im in ims:
        d.text((8, y + im.height // 2 - 6), lab, fill=(0, 0, 0))
        page.paste(im, (label_w, y))
        d.line([(0, y + im.height + 6), (w, y + im.height + 6)], fill=(225, 225, 225))
        y += im.height + 14
    page.save(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    styles = build_styles()
    refs = {}
    for name, (strip, tr, r) in styles.items():
        strip.save(OUT / ("style_%s.png" % name))
        refs[name] = dict(measure(strip, tr), width=strip.width, transcription=tr,
                          thickened_px=r)
        print("style %-18s %4dpx  %s" % (name, strip.width, refs[name]), flush=True)

    model = eruku.load_local()["model"]
    results = []
    for tkey, text in TEXTS.items():
        for (s, tr, cfg, seed) in plan():
            strip, said, _ = styles[s]
            rid = "%s_%s" % (tkey, run_id(s, tr, cfg, seed))
            img, info = generate(model, strip, text, said if tr else "", cfg, seed)
            img.save(OUT / (rid + ".png"))
            rep = eruku.inspect_output(img, text)
            row = dict(id=rid, text=tkey, style=s, transcription=tr, cfg=cfg, seed=seed,
                       width=img.width, ok=rep["ok"], smeared=rep["smeared"],
                       **info, **measure(img, text))
            results.append(row)
            print("%-44s w=%4d ok=%-5s tok=%3d/%3d %-9s %5.1fs slant=%s body=%s ppc=%s"
                  % (rid, img.width, rep["ok"], info["tokens"], info["cap"], info["stopped"],
                     info["seconds"], row.get("slant"), row.get("body_px"),
                     row.get("px_per_char")), flush=True)

    rng = random.Random(7)
    key = {}
    for tkey in TEXTS:
        mine = [r for r in results if r["text"] == tkey]
        ref_rows = [("SAMPLE " + n, styles[n][0]) for n in ("A_stored", "E_all_fit")]
        sheet(ref_rows + [(r["id"][3:], Image.open(OUT / (r["id"] + ".png"))) for r in mine],
              OUT / ("sheet_%s.png" % tkey))
        order = mine[:]
        rng.shuffle(order)
        blind = []
        for i, r in enumerate(order):
            code = "%s%02d" % (tkey.upper(), i + 1)
            key[code] = r["id"]
            blind.append((code, Image.open(OUT / (r["id"] + ".png"))))
        sheet([("REFERENCE", styles["E_all_fit"][0])] + blind,
              OUT / ("blind_%s.png" % tkey), label_w=110)

    (OUT / "results.json").write_text(json.dumps(
        {"texts": TEXTS, "styles": refs, "runs": results, "blind_key": key}, indent=1),
        encoding="utf-8")
    print("done:", OUT, flush=True)


if __name__ == "__main__":
    main()
