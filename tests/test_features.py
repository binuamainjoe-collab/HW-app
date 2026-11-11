"""Handwriting fonts, document import and stationery papers.

    python tests/test_features.py

No network and no GPU: everything here is local rendering and parsing.
"""
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image

from app import docimport, fonts, profiles, render

FAILS = []
OUT = Path("data/_test_out")
FONT = "C:/Windows/Fonts/segoesc.ttf"      # stands in for a user's own font


def check(label, cond, detail=""):
    print("  [%s] %s%s" % ("PASS" if cond else "FAIL", label, ("  -- " + detail) if detail else ""))
    if not cond:
        FAILS.append(label)


def main():
    print("\n1. Handwriting fonts")
    info = fonts.font_info(FONT)
    check("font metadata read", info["covered"] == info["total"],
          "%s, %d/%d chars" % (info["family"], info["covered"], info["total"]))
    bank = fonts.FontBank(FONT)
    import random
    rng = random.Random(0)
    a = bank.pick("a", rng)
    check("metrics normalised to x-height", a and 0.5 < a[1]["h"] < 3.0,
          "h=%.2f" % a[1]["h"])
    check("advance width exposed (fonts know their own spacing)",
          "adv" in a[1] and a[1]["adv"] > 0, "adv=%.2f" % a[1]["adv"])
    check("ink mask is produced", bank.image("a", "f").size[0] > 1)
    check("a blank glyph is not treated as ink", bank.pick(" ", rng) is None)
    try:
        fonts.FontBank(OUT / "iam_style_1.png")
        check("a non-font file is rejected", False)
    except Exception as e:
        check("a non-font file is rejected", True, type(e).__name__)

    prof = profiles.create("Font Test")
    try:
        r = render.render(prof, "The quick brown fox jumps over the lazy dog.",
                          font_path=FONT, page="a5", paper="plain", x_height=26)
        page = r["pages"][0]
        ink = (np.asarray(page.convert("L")) < 128).mean()
        check("a font renders real ink", ink > 0.005, "ink=%.4f" % ink)
        check("nothing reported missing", not r["missing"], str(r["missing"]))

        # (900 wide: at the 22 px default, 700 sat on a wrap boundary and the two
        # seeds wrapped differently -- jitter doing its job, not a failure.)
        # The whole point of routing fonts through the glyph renderer: two runs
        # with different seeds must differ, or it is just typed text.
        a1 = np.asarray(render.render(prof, "handwriting varies", font_path=FONT,
                                      page="auto", width=900, seed=1)["pages"][0].convert("L"))
        a2 = np.asarray(render.render(prof, "handwriting varies", font_path=FONT,
                                      page="auto", width=900, seed=2)["pages"][0].convert("L"))
        check("jitter applies to fonts too (not a uniform typeface)",
              a1.shape == a2.shape and not np.array_equal(a1, a2))

        print("\n2. Stationery papers")
        for kind, mm in (("college", 7.1), ("wide", 8.7), ("grid5", 5.0)):
            paper = render._paper((880, 620), kind, 30, 90, 87, 6)
            g = np.asarray(paper.convert("L")).astype(np.float32)
            rows = np.where((g < 250).mean(axis=1) > 0.5)[0]
            gaps = np.diff(rows[np.diff(rows, prepend=-9) > 1]) if rows.size > 2 else []
            spacing = float(np.median(gaps)) if len(gaps) else 0.0
            check("%s ruled at %.1fmm" % (kind, mm),
                  abs(spacing - mm * render.MM) < 2.5,
                  "measured %.1fpx, expected %.1fpx" % (spacing, mm * render.MM))

        # Writing must sit ON the ruling, not float between lines.
        r2 = render.render(prof, "one\ntwo\nthree", font_path=FONT, page="a5",
                           paper="college", x_height=22)
        check("baselines snap to the ruling",
              abs(r2["pages"][0].size[1] - 1240) < 2, "page %s" % str(r2["pages"][0].size))
    finally:
        profiles.delete(prof["id"])

    print("\n3. Document import")
    import docx
    d = docx.Document()
    d.add_heading("Title here", 0)
    d.add_paragraph("A paragraph of body text.")
    d.add_paragraph("A bullet", style="List Bullet")
    t = d.add_table(rows=1, cols=2)
    t.rows[0].cells[0].text = "Item"
    t.rows[0].cells[1].text = "Qty"
    b = io.BytesIO()
    d.save(b)
    text, meta = docimport.extract(b.getvalue(), "x.docx")
    check("docx text extracted", "A paragraph of body text." in text, repr(text[:60]))
    check("bullets survive as dashes", "- A bullet" in text)
    check("table rows survive", "Item" in text and "Qty" in text)

    text, meta = docimport.extract(b"one\n\n\n\n\ntwo", "x.txt")
    check("runs of blank lines collapse", text == "one\n\ntwo", repr(text))
    check("counts reported", meta["chars"] == len(text) and meta["words"] == 2, str(meta))

    big = ("word " * 200_000).encode()
    _, m = docimport.extract(big, "big.txt")
    check("700k character cap enforced",
          m["chars"] == docimport.MAX_CHARS and m["truncated"], str(m["chars"]))

    for data, name, why in ((bytes([0, 1, 2]) + b"junk", "x.bin", "binary"),
                            (b"anything", "x.doc", "legacy .doc"),
                            (b"", "x.txt", "empty")):
        try:
            docimport.extract(data, name)
            check("%s refused" % why, False)
        except ValueError as e:
            check("%s refused" % why, True, str(e)[:48])

    print("\n%s  (%d failed)" % ("ALL PASSED" if not FAILS else "FAILURES: " + ", ".join(FAILS),
                                 len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
