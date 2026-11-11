"""End-to-end check: sheet -> "written on" -> photographed -> scanned back.

Run with:  python tests/test_pipeline.py

This is the test that matters most. It fakes a phone photo (perspective skew,
uneven lighting, JPEG noise) and asserts every character is recovered from the
correct cell with correct baseline alignment. If this passes, the capture half
of the app is sound.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app import config, glyphs, profiles, sheet

FAILS = []


def check(label, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print("  [%s] %s%s" % (status, label, ("  -- " + detail) if detail else ""))
    if not cond:
        FAILS.append(label)


def fill_sheet(page_idx=0, font_size=195):
    """Render a sheet page and 'write' each character sitting on the baseline."""
    img = sheet.render_page(page_idx, profile_name="Synthetic")
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype("C:/Windows/Fonts/ariali.ttf", font_size)
    start = page_idx * config.PER_PAGE
    chars = config.CHARSET[start:start + config.PER_PAGE]
    for i, ch in enumerate(chars):
        g = config.writing_area(i)
        wx0, _, _, _ = g["box"]
        # anchor "ls" = left baseline, so ink truly sits on the printed line.
        d.text((wx0 + 60, g["base"]), ch, font=font, fill=(20, 24, 90), anchor="ls")
    return img, chars


def fake_photo(pil_img, skew=0.035, shade=0.28, jpeg=72):
    """Distort a clean page the way a hand-held phone photo would."""
    bgr = cv2.cvtColor(np.asarray(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]

    # 1. Perspective: tilt the page corners.
    dx, dy = w * skew, h * skew
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[dx * 1.6, dy], [w - dx, dy * 0.4],
                      [w - dx * 0.5, h - dy * 1.3], [dx, h - dy]])
    M = cv2.getPerspectiveTransform(src, dst)
    bgr = cv2.warpPerspective(bgr, M, (w, h), borderValue=(255, 255, 255))

    # 2. Uneven lighting: a soft diagonal gradient, like a window or lamp.
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = 1.0 - shade * ((xx / w) * 0.6 + (yy / h) * 0.4)
    bgr = np.clip(bgr.astype(np.float32) * grad[..., None], 0, 255).astype(np.uint8)

    # 3. Sensor noise + JPEG compression.
    bgr = np.clip(bgr.astype(np.int16) +
                  np.random.default_rng(7).normal(0, 3.5, bgr.shape).astype(np.int16),
                  0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg])
    assert ok
    return enc.tobytes()


def main():
    out = config.DATA_DIR / "_test_out"
    out.mkdir(exist_ok=True)

    print("\n1. Sheet generation")
    pdf = sheet.sheet_pdf(profile_name="Synthetic")
    (out / "capture_sheet.pdf").write_bytes(pdf)
    check("PDF generated, >1 page", pdf[:5] == b"%PDF-" and sheet.page_count() == 2,
          "%d pages, %.0f KB" % (sheet.page_count(), len(pdf) / 1024))

    print("\n2. Fake a filled + photographed sheet")
    filled, chars = fill_sheet(0)
    filled.save(out / "filled_clean.png")
    photo = fake_photo(filled)
    (out / "filled_photo.jpg").write_bytes(photo)
    check("photo encoded", len(photo) > 10000, "%.0f KB JPEG" % (len(photo) / 1024))

    print("\n3. Scan it back")
    records, meta = sheet.scan(photo, "photo.jpg")
    check("perspective registered via fiducials", all(m["registered"] for m in meta))
    found = [r["char"] for r in records]
    missing = [c for c in chars if c not in found]
    check("all %d cells recovered" % len(chars), not missing,
          "found %d, missing %r" % (len(found), missing))
    check("no phantom glyphs from empty cells", len(records) == len(chars),
          "%d records for %d written cells" % (len(records), len(chars)))

    print("\n4. Measure the recovered glyphs")
    by_char = {}
    for r in records:
        m = glyphs.analyse(r["mask"], r["baseline_y"], r["unit"])
        if m:
            by_char[r["char"]] = m
    check("every record analysed", len(by_char) == len(records),
          "%d analysed" % len(by_char))

    # 'a' is an x-height letter: its ink should top out near 1.0 x-heights.
    a = by_char.get("a")
    if a:
        check("x-height letter 'a' ascent ~1.0u", 0.80 <= a["ascent"] <= 1.25,
              "ascent=%.2fu h=%.2fu" % (a["ascent"], a["h"]))
    # 'b' has an ascender, so it must be clearly taller than 'a'.
    b = by_char.get("b")
    if a and b:
        check("ascender 'b' taller than 'a'", b["ascent"] > a["ascent"] * 1.25,
              "b=%.2fu vs a=%.2fu" % (b["ascent"], a["ascent"]))
    # 'p' descends below the baseline.
    p = by_char.get("p")
    if p:
        check("descender 'p' drops below baseline", p["descent"] > 0.15,
              "descent=%.2fu" % p["descent"])
    # The source font was italic, so slant must read positive (leaning right).
    slants = [v["slant"] for k, v in by_char.items() if k.isalpha()]
    if slants:
        med = float(np.median(slants))
        check("italic source detected as right-leaning", med > 4.0,
              "median slant=%+.1f deg" % med)

    print("\n5. Import into a profile")
    prof = profiles.create("Synthetic Test")
    pid = prof["id"]
    try:
        added = 0
        for r in records:
            if profiles.add_sample(pid, r["char"], r["mask"], r["baseline_y"],
                                   r["unit"], source="sheet"):
                added += 1
        prof = profiles.load(pid)
        check("samples persisted", added == len(records),
              "%d stored, stats=%s" % (added, prof["stats"]))
        check("glyph PNGs on disk",
              all(profiles.glyph_path(pid, c, s["id"]).exists()
                  for c, ss in prof["chars"].items() for s in ss))
    finally:
        profiles.delete(pid)        # leave nothing behind between runs
    check("throwaway profile removed", not profiles.profile_dir(pid).exists())

    print("\n   -> artifacts in %s" % out)

    print("\n%s  (%d failed)" % ("ALL PASSED" if not FAILS else "FAILURES: " + ", ".join(FAILS), len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
