"""Pages laid out by flowing word images: units, words, equations, one hand.

    python tests/test_mixed.py

CPU only. eruku.generate_line is replaced by a fake that draws one dark block per
word on a light 64px strip, so find_word_gaps works on it and nothing touches the
GPU. Equations are tiny hand-made layouts (a solid rule) so their ink is easy to
find on the page. The profile and the style image are throwaway.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image

from app import config, eruku, mathdoc, profiles, render as glyph_render

FAILS = []
P = [chr(mathdoc.PUA + i) for i in range(6)]
CHAR_W = 26          # fake px per character
GAP_W = 20           # fake px between words
BLOCK = (20, 44)     # rows the fake word blocks occupy (baseline lands on 44)
SCALE22 = 22 / eruku.XHEIGHT_IN_STRIP


def check(label, cond, detail=""):
    line = "  [%s] %s%s" % ("PASS" if cond else "FAIL", label,
                            ("  -- " + str(detail)) if detail else "")
    print(line.encode("ascii", "replace").decode("ascii"))
    if not cond:
        FAILS.append(label)


CALLS = []
FAIL_ALL = False        # every fake generation reports not-ok
FAIL_TEXTS = set()      # ... or just these exact texts


def fake_generate_line(style_path, gen_text, style_text="", use_cache=True,
                       job=None, carrier=True):
    CALLS.append(gen_text)
    if FAIL_ALL or gen_text in FAIL_TEXTS:
        return Image.new("RGB", (200, 64), (245, 245, 245)), {
            "ok": False, "stopped": "token_cap", "seconds": 0.0, "cached": False,
            "width": 200, "carrier": False}
    words = gen_text.split()
    w = 10 + sum(len(x) * CHAR_W for x in words) + GAP_W * max(0, len(words) - 1) + 10
    a = np.full((64, w), 245, np.uint8)
    x = 10
    for word in words:
        a[BLOCK[0]:BLOCK[1], x:x + len(word) * CHAR_W] = 30
        x += len(word) * CHAR_W + GAP_W
    return Image.fromarray(a, "L").convert("RGB"), {
        "ok": True, "stopped": None, "seconds": 0.0, "cached": False,
        "width": w, "carrier": False}


def layout(latex, width, height=40, display=False):
    """A solid-rule 'equation'; its baseline falls at 0.78 of its height."""
    return {"latex": latex, "display": display, "width": width, "height": height,
            "em": 64, "glyphs": [], "rules": [{"x": 0, "y": 0, "w": width,
                                               "h": int(height * 0.78)}],
            "stretches": [], "boxes": []}


def eq(latex, width, height=40, display=False):
    return {"display": display, "latex": latex,
            "layout": layout(latex, width, height, display)}


def bands(page, axis_gap=4):
    """Row bands that hold ink: [(y0, y1_exclusive)]."""
    a = np.asarray(page.convert("L"))
    rows = np.nonzero((a < 100).any(axis=1))[0]
    out = []
    for y in rows:
        if out and y - out[-1][1] <= axis_gap:
            out[-1][1] = y + 1
        else:
            out.append([int(y), int(y) + 1])
    return [tuple(b) for b in out]


def runs(page, y0, y1, min_gap=6):
    """Column runs of ink inside a row band: [(x0, x1_exclusive)]."""
    a = np.asarray(page.convert("L"))[y0:y1]
    cols = np.nonzero((a < 100).any(axis=0))[0]
    out = []
    for x in cols:
        if out and x - out[-1][1] <= min_gap:
            out[-1][1] = x + 1
        else:
            out.append([int(x), int(x) + 1])
    return [tuple(r) for r in out]


def bottom_of(page, x0, x1, y0, y1):
    a = np.asarray(page.convert("L"))[y0:y1, x0:x1]
    ys = np.nonzero((a < 100).any(axis=1))[0]
    return y0 + int(ys[-1]) + 1


def main():
    out = config.DATA_DIR / "_test_out" / "mixed"
    out.mkdir(parents=True, exist_ok=True)
    style = out / "_throwaway_style.png"
    Image.new("RGB", (400, 90), (250, 250, 250)).save(style)
    prof = profiles.create("Mixed Test")
    prof["settings"].update({"ink": "#000000", "paper": "plain", "page": "a4",
                             "x_height": 22})
    saved = (eruku.generate_line, eruku._calib_get, eruku.MAX_LINES, eruku.is_cancelled)
    saved_path = eruku.CALIB_PATH           # nothing here may touch the real store
    eruku.CALIB_PATH = out / "_throwaway_calibration.json"
    eruku.generate_line = fake_generate_line
    # Letter height reads the same store under a suffixed key and must stay
    # unknown, or equations are resized.
    eruku._calib_get = lambda sid: None if sid.endswith(eruku.XH_SUFFIX) else 29.0
    eruku.MAX_LINES = 60
    try:
        run(prof, style)
        flow_tests(prof, style)
        race_test()
    finally:
        (eruku.generate_line, eruku._calib_get, eruku.MAX_LINES,
         eruku.is_cancelled) = saved
        eruku.CALIB_PATH = saved_path
        (out / "_throwaway_calibration.json").unlink(missing_ok=True)
        profiles.delete(prof["id"])
        style.unlink(missing_ok=True)
    check("throwaway profile removed", not profiles.profile_dir(prof["id"]).exists())
    print("\n%s  (%d failed)" % ("ALL PASSED" if not FAILS else "FAILURES: " + ", ".join(FAILS),
                                 len(FAILS)))
    return 1 if FAILS else 0


def reset():
    CALLS.clear()


def run(prof, style):
    def go(text, math, **kw):
        reset()
        return eruku.render(prof, text, style, math=math, **kw)

    page_w = glyph_render.PAGE_PRESETS["a4"][0]

    print("0. Baseline estimate")
    strip, _ = fake_generate_line(style, "abc def")
    check("strip_baseline finds the foot of the word blocks",
          eruku.strip_baseline(strip) == BLOCK[1], eruku.strip_baseline(strip))
    check("strip_baseline of a blank strip is None",
          eruku.strip_baseline(Image.new("RGB", (100, 64), "white")) is None)

    print("1. Placeholders map to the right equation")
    m = [eq("A", 100), eq("B", 160)]
    r = go("the root %s and its %s twin" % (P[1], P[0]), m)
    check("drawn in document order, by index", [e["latex"] for e in r["math"]] == ["B", "A"],
          r["math"])
    check("sizes follow each layout", r["math"][0]["width"] > r["math"][1]["width"],
          [e["width"] for e in r["math"]])
    check("equations never reach the generator", CALLS == ["the root and its twin"], CALLS)
    check("result carries display flag and pixel size",
          all(set(e) >= {"latex", "display", "width", "height"} for e in r["math"]))

    print("2. A display equation has its own row, centred")
    m = [eq("D", 300, 60, display=True)]
    r = go("Some words before the equation. %s and some words after it." % P[0], m)
    pg = r["pages"][0]
    bs = bands(pg)
    check("three rows of ink", len(bs) == 3, bs)
    mid = runs(pg, *bs[1])
    check("middle row is just the equation", len(mid) == 1 and
          abs((mid[0][1] - mid[0][0]) - r["math"][0]["width"]) <= 8, (mid, r["math"]))
    centre = (mid[0][0] + mid[0][1]) / 2.0
    check("centred in the content width", abs(centre - page_w / 2.0) <= 3, centre)
    check("prose around it is generated in order",
          CALLS == ["Some words before the equation.", "and some words after it."], CALLS)
    check("display flag recorded", r["math"][0]["display"] is True)

    print("3. An inline equation lands between the right two words")
    m = [eq("I", 100)]
    r = go("the root %s and its twin" % P[0], m)
    pg = r["pages"][0]
    bs = bands(pg)
    rs = runs(pg, *bs[0])
    ew = r["math"][0]["width"] - 2 * eruku.MATH_PAD
    idx = [i for i, (a, b) in enumerate(rs) if abs((b - a) - ew) <= 3]
    check("one row, 5 words and one equation", len(bs) == 1 and len(rs) == 6, (bs, rs))
    check("equation is between 'root' and 'and'", idx == [2], (idx, rs))
    check("prose generated once, equation left out", CALLS == ["the root and its twin"], CALLS)
    check("inline is 0.82 of display size",
          abs(r["math"][0]["width"] - (100 * (22 * 2.15 * 0.82 / 64) + 2 * eruku.MATH_PAD)) <= 3,
          r["math"][0]["width"])
    eqx = rs[idx[0]]
    word_bottom = bottom_of(pg, rs[0][0], rs[0][1], *bs[0])
    eq_bottom = bottom_of(pg, eqx[0], eqx[1], *bs[0])
    check("equation sits on the writing's baseline", abs(word_bottom - eq_bottom) <= 2,
          (word_bottom, eq_bottom))
    check("the word map has the five words, not the equation",
          [w["text"] for w in r["words"]] == ["the", "root", "and", "its", "twin"],
          [w["text"] for w in r["words"]])

    print("4. Equation at line start and at line end")
    r = go("%s is the root" % P[0], m)
    pg = r["pages"][0]
    rs = runs(pg, *bands(pg)[0])
    ew = r["math"][0]["width"] - 2 * eruku.MATH_PAD
    check("start: equation is the first thing on the row",
          abs((rs[0][1] - rs[0][0]) - ew) <= 3 and len(rs) == 4, rs)
    check("start: generated without it", CALLS == ["is the root"], CALLS)
    r = go("it is the root %s" % P[0], m)
    pg = r["pages"][0]
    rs = runs(pg, *bands(pg)[0])
    check("end: equation is the last thing on the row",
          abs((rs[-1][1] - rs[-1][0]) - ew) <= 3 and len(rs) == 5, rs)
    check("end: generated without it", CALLS == ["it is the root"], CALLS)

    print("5. A unit whose word gaps cannot be found: the equation still sits between the right words")
    real_gaps = eruku.find_word_gaps
    WHOLE = "the root and its twin"
    ew = lambda r: r["math"][0]["width"] - 2 * eruku.MATH_PAD
    # (a) only the full unit cannot be cut: its runs are written separately
    eruku.find_word_gaps = lambda strip, text: None if text == WHOLE else real_gaps(strip, text)
    try:
        r = go("the root %s and its twin" % P[0], m)
    finally:
        eruku.find_word_gaps = real_gaps
    pg = r["pages"][0]
    rs = runs(pg, *bands(pg)[0])
    idx = [i for i, (a_, b_) in enumerate(rs) if abs((b_ - a_) - ew(r)) <= 3]
    check("runs before and after the equation are generated as units of their own",
          CALLS == [WHOLE, "the root", "and its twin"] and r["failed"] == 0, CALLS)
    check("equation between 'root' and 'and', five words in the map",
          len(rs) == 6 and idx == [2] and r["whole_units"] == 0
          and [w["text"] for w in r["words"]] == ["the", "root", "and", "its", "twin"]
          and r["words_placed"] == 5, (rs, idx, r["words"]))
    # (b) nothing can be cut: each run is placed whole, the equation is still between them
    eruku.find_word_gaps = lambda strip, text: None
    try:
        r = go("the root %s and its twin" % P[0], m)
    finally:
        eruku.find_word_gaps = real_gaps
    pg = r["pages"][0]
    rs = runs(pg, *bands(pg)[0])
    ew_ = ew(r)
    mid = [i for i, (a_, b_) in enumerate(rs) if abs((b_ - a_) - ew_) <= 3]
    check("uncut runs are placed whole with the equation between them",
          len(r["words"]) == 2 and all(w.get("whole") for w in r["words"])
          and [w["text"] for w in r["words"]] == ["the root", "and its twin"]
          and r["words_placed"] == 5 and r["whole_units"] == 0 and len(mid) == 1
          and 0 < mid[0] < len(rs) - 1
          and r["words"][0]["box"][2] <= rs[mid[0]][0] <= r["words"][1]["box"][0] + 1,
          (rs, mid, r["words"]))
    # (c) the runs cannot be written either: the unit stays whole, and the result says so
    eruku.find_word_gaps = lambda strip, text: None if text == WHOLE else real_gaps(strip, text)
    FAIL_TEXTS.add("and its twin")
    try:
        r = go("the root %s and its twin" % P[0], m)
    finally:
        eruku.find_word_gaps = real_gaps
        FAIL_TEXTS.clear()
    pg = r["pages"][0]
    rs = runs(pg, *bands(pg)[0])
    check("runs fail too: unit kept whole, equation after it, whole_units says so",
          r["whole_units"] == 1 and len(r["words"]) == 1 and r["words"][0].get("whole") is True
          and r["failed"] == 0 and r["words_placed"] == 5 and len(r["math"]) == 1
          and abs((rs[-1][1] - rs[-1][0]) - ew(r)) <= 3, (r["whole_units"], rs))
    # (d) no equation inside: a whole unit stays whole, nothing extra generated
    eruku.find_word_gaps = lambda strip, text: None
    try:
        r = go("the root and its twin", None)
    finally:
        eruku.find_word_gaps = real_gaps
    check("no equation inside: one generation, one whole item, not counted as displaced",
          CALLS == [WHOLE] and r["whole_units"] == 0 and len(r["words"]) == 1, CALLS)

    print("6. A line with only equations makes no generation call")
    r = go(P[0], m)
    check("inline equation alone: no call", CALLS == [] and len(r["math"]) == 1, CALLS)
    r = go(P[0], [eq("D", 200, 50, display=True)])
    check("display equation alone: no call", CALLS == [] and len(r["math"]) == 1, CALLS)
    check("something was drawn", len(bands(r["pages"][0])) == 1)

    print("7. Placeholders without an entry, or without maths")
    try:
        go("a b %s c" % P[3], m)
        check("missing entry raises ErukuError", False)
    except eruku.ErukuError as e:
        check("missing entry raises ErukuError with a plain message",
              "equation" in str(e) and "Traceback" not in str(e), str(e))
        check("nothing generated before the error", CALLS == [], CALLS)
    r = go("the root %s and its twin" % P[0], None)
    check("math=None strips private-use characters", CALLS == ["the root and its twin"]
          and r["math"] == [], CALLS)

    print("8. Text without maths")
    text = ("The first eigenvalue is found by substituting back into the matrix "
            "and solving the resulting system of equations by hand.\n\nThen we check it.")
    want = [u for para in text.split("\n") if para.strip()
            for u in eruku.split_units(para.split())]
    r0 = go(text, None)
    c0 = list(CALLS)
    r1 = go(text, [])
    c1 = list(CALLS)
    r2 = go(text, [eq("U", 100)])           # maths sent but the text has no placeholder
    c2 = list(CALLS)
    check("calls are exactly the units of the paragraphs", c0 == want, (c0, want))
    check("an empty math list changes nothing", c1 == c0 and c2 == c0)
    same = all(np.array_equal(np.asarray(a), np.asarray(b))
               for a, b in zip(r0["pages"], r1["pages"]))
    check("pages identical with and without an unused math list",
          same and len(r0["pages"]) == len(r1["pages"]) == len(r2["pages"]))
    check("no math reported", r0["math"] == [] and r2["math"] == [])
    check("the blank line between paragraphs is a row", r0["lines"] >= 4, r0["lines"])

    print("9. A tall inline equation makes a taller row; nothing overlaps")
    tall = [eq("T", 100, 220)]
    r = go("the root %s and its twin. And then another sentence follows here, and then "
           "yet another one comes along after that." % P[0], tall)
    pg = r["pages"][0]
    bs = bands(pg)
    check("rows do not touch", len(bs) >= 3 and all(bs[i + 1][0] > bs[i][1]
                                                    for i in range(len(bs) - 1)), bs)
    ink_h = int(220 * 0.78 * (22 * 2.15 * 0.82 / 64))
    check("first row is as tall as the equation's ink", bs[0][1] - bs[0][0] >= ink_h - 3,
          (bs[0], ink_h))
    pitches = [bs[i + 1][0] - bs[i][0] for i in range(1, len(bs) - 1)]
    check("later lines keep the normal line pitch",
          pitches and all(abs(p - 22 * 2.9) <= 3 for p in pitches), pitches)

    print("10. Pagination respects row height")
    many = chr(10).join(["word%d is here and %s" % (i, P[0]) for i in range(8)])
    r = go(many, [eq("T", 100, 300)], page="a5")
    n_rows = sum(len(bands(pg)) for pg in r["pages"])
    check("every equation drawn, spread over several pages",
          len(r["math"]) == 8 and len(r["pages"]) > 1 and n_rows == 8,
          (len(r["pages"]), len(r["math"]), n_rows))
    top_ok = all(bands(pg)[-1][1] <= glyph_render.PAGE_PRESETS["a5"][1] for pg in r["pages"])
    check("nothing runs off the bottom of a page", top_ok)

    global FAIL_ALL
    print("11. A failed unit never drops an equation")
    m2 = [eq("E0", 100), eq("E1", 160)]
    txt = "where %s and %s are real" % (P[0], P[1])
    ink_w = [100 * (22 * 2.15 * 0.82 / 64), 160 * (22 * 2.15 * 0.82 / 64)]

    def has_run(rs, w):
        return any(abs((b - a) - w) <= 4 for a, b in rs)

    FAIL_TEXTS.add("where and are real")
    r = go(txt, m2)
    rs = runs(r["pages"][0], *bands(r["pages"][0])[0])
    check("unit fails: both equations still drawn and reported, in order",
          [e["latex"] for e in r["math"]] == ["E0", "E1"]
          and has_run(rs, ink_w[0]) and has_run(rs, ink_w[1])
          and rs[0][1] - rs[0][0] < rs[-1][1] - rs[-1][0], (r["math"], rs))
    check("... one generation, recorded as failed", CALLS == ["where and are real"]
          and r["failed"] == 1 and r["words"] == [], (CALLS, r["failed"]))
    check("... a gap was left where the writing would have been",
          rs[0][0] > 4 * 22, rs)
    FAIL_TEXTS.clear()
    FAIL_ALL = True
    r = go(txt, m2)
    check("everything fails: equations kept, failures counted",
          len(r["math"]) == 2 and r["failed"] >= 1, (r["math"], r["failed"]))
    FAIL_ALL = False

    print("12. An equation taller than the page is scaled down, not cut off")
    page_h = glyph_render.PAGE_PRESETS["a4"][1]
    huge = [eq("H", 200, 3600, display=True)]
    r = go("Before the big one. %s And after it." % P[0], huge)
    inside = True
    n_bands = 0
    for pg in r["pages"]:
        for b0, b1 in bands(pg):
            n_bands += 1
            inside = inside and b0 >= 90 - 2 and b1 <= page_h - 90 + 2
    check("all ink inside the content area of every page", inside,
          [bands(pg) for pg in r["pages"]])
    check("the equation was drawn, smaller than its natural size",
          len(r["math"]) == 1 and r["math"][0]["height"] < page_h - 180 + 8, r["math"])
    check("the prose around it is still there", n_bands >= 3, n_bands)
    all_b = [(i, b) for i, pg in enumerate(r["pages"]) for b in bands(pg)]
    ok_gap = all(not (p[0] == q[0] and q[1][0] < p[1][1])
                 for p, q in zip(all_b, all_b[1:]))
    check("no later row overlaps it", ok_gap, all_b)

    print("13. A failed equation leaves a visible marker")
    bad = [{"display": False, "latex": "BAD", "layout": {"em": 64}}]   # no width/height
    r = go("the root %s and its twin" % P[0], bad)
    pg = r["pages"][0]
    rs = runs(pg, *bands(pg)[0])
    wd = [(b - a) for a, b in rs]
    check("error entry kept in the result", len(r["math"]) == 1 and "error" in r["math"][0],
          r["math"])
    check("a marker is drawn between 'root' and 'and', all five words kept",
          len(rs) >= 6 and abs(wd[0] - 86) <= 3 and abs(wd[1] - 114) <= 3
          and abs(wd[-3] - 86) <= 3 and abs(wd[-1] - 114) <= 3
          and rs[2][0] > rs[1][1] and rs[-3][0] > rs[-4][1] + 20, (wd, rs))


def flow_tests(prof, style):
    def go(text, math=None, **kw):
        reset()
        return eruku.render(prof, text, style, math=math, **kw)

    S1 = "The old river ran slowly past the mill and the garden wall."
    S2 = "Every morning the miller walked down to check the water level by the gate."
    S3 = "By evening the fields were quiet and the lamps came on in the village."
    TEXT = " ".join([S1, S2, S3])
    page_w = glyph_render.PAGE_PRESETS["a4"][0]

    print("15. Units depend on the text alone")
    r = go(TEXT)
    base_calls = list(CALLS)
    n_units = len(base_calls)
    check("a paragraph of three sentences is cut into 30-45 character units",
          n_units >= 5 and all(eruku.MIN_CHARS <= len(c) <= 62 for c in base_calls)
          and " ".join(base_calls) == TEXT, base_calls)
    check("every unit ends at a sentence end or at a word boundary",
          base_calls[0].endswith("wall.") or len(base_calls[0]) <= eruku.UNIT_MAX,
          base_calls[0])
    go(TEXT, x_height=28)
    c28 = list(CALLS)
    go(TEXT, page="a5")
    ca5 = list(CALLS)
    go(TEXT, page="a5", x_height=34, margin=50)
    cmix = list(CALLS)
    check("same generation calls for A4 at two sizes and for A5",
          c28 == base_calls and ca5 == base_calls and cmix == base_calls, (c28, ca5))
    check("the result reports units as generations", len(r["reports"]) == n_units
          and r["truncated"] is False and r["cancelled"] is False)

    print("16. An edit changes only the units up to the next sentence end")
    edited = " ".join([S1, S2.replace("miller", "old baker"), S3])
    go(edited)
    ce = list(CALLS)
    new = [c for c in ce if c not in base_calls]
    s2_units = eruku.split_units(S2.replace("miller", "old baker").split())
    check("some units changed, none outside the second sentence",
          0 < len(new) <= len(s2_units) and all(
              set(c.split()) <= set(S2.replace("miller", "old baker").split()) for c in new),
          (new, s2_units))
    s1_units = eruku.split_units(S1.split())
    s3_units = eruku.split_units(S3.split())
    check("the first and third sentences are unchanged units",
          ce[:len(s1_units)] == s1_units and ce[-len(s3_units):] == s3_units,
          (ce[:len(s1_units)], ce[-len(s3_units):]))

    print("17. Rows: words in order, none too wide, well filled")
    LONG = " ".join([S1, S2, S3, S1.replace("river", "stream"), S2.replace("miller", "farmer"),
                     S3.replace("village", "valley")])
    r = go(LONG)
    pg = r["pages"][0]
    bs = bands(pg)
    check("words are in document order, one map entry per word",
          [w["text"] for w in r["words"]] == LONG.split()
          and [w["index"] for w in r["words"]] == list(range(len(LONG.split()))),
          len(r["words"]))
    pos = [(w["page"], w["row"], w["box"][0]) for w in r["words"]]
    check("... and in reading order on the page (row, then left to right)",
          pos == sorted(pos), pos[:6])
    ext = [(runs(pg, *b)[0][0], runs(pg, *b)[-1][1]) for b in bs]
    check("no row is wider than the content width",
          all(a >= 90 - 1 and b <= page_w - 90 + 1 for a, b in ext), ext)
    fills = [(b - a) / float(page_w - 180) for a, b in ext[:-1]]
    check("rows are full: mean fill >= 0.9, every row >= 0.8 (all but the last)",
          fills and np.mean(fills) >= 0.9 and min(fills) >= 0.8,
          [round(f, 2) for f in fills])
    check("rows in the result are the rows on the page", r["lines"] == len(bs), (r["lines"], len(bs)))
    again = go(LONG)
    check("the same text gives the same page",
          np.array_equal(np.asarray(r["pages"][0]), np.asarray(again["pages"][0])))
    rows_of = {}
    for w in r["words"]:
        rows_of.setdefault(w["row"], []).append(w)
    gaps = [b["box"][0] - a["box"][2] for row in rows_of.values()
            for a, b in zip(row, row[1:])]
    check("word spaces are about one letter height (+-10%, within a pixel or two)",
          all(abs(g - 24 * SCALE22 * 1.0) <= 24 * SCALE22 * 0.10 + 3 for g in gaps),
          (min(gaps), max(gaps), 24 * SCALE22))

    print("18. The word map matches the page")
    a = np.asarray(pg.convert("L")) < 100
    boxes = [w["box"] for w in r["words"]]
    inside = sum(int(a[y0:y1, x0:x1].sum()) for x0, y0, x1, y1 in boxes)
    check("all the ink on the page lies inside word boxes", inside == int(a.sum()),
          (inside, int(a.sum())))
    tight = True
    for x0, y0, x1, y1 in boxes:
        sub = a[y0:y1, x0:x1]
        ys, xs = np.nonzero(sub)
        if not (xs.min() <= 1 and ys.min() <= 1 and sub.shape[1] - xs.max() <= 2
                and sub.shape[0] - ys.max() <= 2):
            tight = False
    check("boxes are ink-tight", tight)
    disjoint = all(not (a1[0] < b1[2] and b1[0] < a1[2] and a1[1] < b1[3] and b1[1] < a1[3])
                   for i, a1 in enumerate(boxes) for b1 in boxes[i + 1:])
    check("boxes do not overlap", disjoint)
    check("each entry carries text, unit, page, row and box",
          all({"text", "unit", "page", "row", "box", "index"} <= set(w) for w in r["words"])
          and max(w["unit"] for w in r["words"]) == len(r["reports"]) - 1)

    print("19. A different page or size re-flows the same words")
    r28 = go(LONG, x_height=28)
    check("larger text: more rows, same words, same units",
          r28["lines"] > r["lines"] and [w["text"] for w in r28["words"]] == LONG.split())
    ra5 = go(LONG, page="a5")
    check("A5 page: more rows, no ink outside the margins",
          ra5["lines"] > r["lines"] and all(
              w["box"][0] >= 64 - 1 and w["box"][2] <= glyph_render.PAGE_PRESETS["a5"][0] - 64 + 1
              for w in ra5["words"]), (ra5["lines"], r["lines"]))

    print("20. One hand: equalising stays inside its clamps")
    units = [{"ok": True, "xh": 15.0, "dark": 0.6, "rep": {}},
             {"ok": True, "xh": 20.0, "dark": 0.9, "rep": {}},
             {"ok": True, "xh": 25.0, "dark": 1.0, "rep": {}},
             {"ok": False, "rep": {}}]
    eruku._equalise(units)
    s = [u["s"] for u in units[:3]]
    g = [u["gain"] for u in units[:3]]
    check("small letters are scaled up, large ones down, within 0.85-1.18",
          abs(s[0] - 1.18) < 1e-6 and abs(s[1] - 1.0) < 1e-6 and abs(s[2] - 0.85) < 1e-6, s)
    check("a faint unit is darkened; a dark one is never lightened",
          abs(g[0] - 1.5) < 1e-6 and g[1] == 1.0 and g[2] == 1.0, g)
    units = [{"ok": True, "xh": 20.0, "dark": 0.2, "rep": {}},
             {"ok": True, "xh": 20.0, "dark": 0.9, "rep": {}},
             {"ok": True, "xh": 20.0, "dark": 0.9, "rep": {}}]
    eruku._equalise(units)
    check("darkening is capped at 1.6", abs(units[0]["gain"] - 1.6) < 1e-6, units[0]["gain"])
    eruku._equalise([{"ok": False, "rep": {}}])
    check("no good unit: nothing to equalise, no error", True)

    print("21. Limits and Stop")
    eq1 = [eq("Q", 100)]
    paras = LONG + "\n" + "Then one more paragraph with %s inside it and %s again." % (P[0], P[0])
    total_words = len(LONG.split()) + len("Then one more paragraph with inside it and again.".split())
    eruku.MAX_LINES = 3
    r = go(paras, eq1)
    done_words = " ".join(CALLS).split()
    check("MAX_LINES limits units: three generations, truncated",
          len(CALLS) == 3 and r["truncated"] is True and r["units_done"] == 3, CALLS)
    check("only their words are placed, in order",
          [w["text"] for w in r["words"]] == done_words and r["words_placed"] == len(done_words))
    check("the words and equations left out are counted, none silently lost",
          r["words_dropped"] == total_words - len(done_words) and r["equations_dropped"] == 2
          and r["words_placed"] + r["words_dropped"] == total_words and len(r["math"]) == 0,
          (r["words_placed"], r["words_dropped"], r["equations_dropped"], total_words))
    eruku.MAX_LINES = 60
    r = go(paras, eq1)
    check("under the limit nothing is dropped",
          r["words_dropped"] == 0 and r["equations_dropped"] == 0 and r["truncated"] is False
          and r["words_placed"] == total_words and len(r["math"]) == 2)
    check("the default limit covers about a page of text", saved_max_lines >= 30, saved_max_lines)

    eruku.is_cancelled = lambda job: len(CALLS) >= 2
    try:
        r = go(paras, eq1)
    finally:
        eruku.is_cancelled = saved_is_cancelled
    first2 = " ".join(CALLS).split()
    check("Stop after two units: exactly their words, in order, cancelled", r["cancelled"] is True
          and len(CALLS) == 2 and [w["text"] for w in r["words"]] == first2
          and r["units_done"] == 2 and len(r["reports"]) == 2, (CALLS, len(r["words"])))
    check("Stop: counts are consistent",
          r["words_placed"] == len(first2) and r["words_placed"] + r["words_dropped"] == total_words
          and r["equations_dropped"] == 2 and r["failed"] == 0,
          (r["words_placed"], r["words_dropped"], r["equations_dropped"]))
    check("Stop: the page holds ink", len(bands(r["pages"][0])) >= 1)

    # Stop pressed in the middle of the third unit: it is not drawn
    real_fake = eruku.generate_line

    def stopping(style_path, gen_text, *a, **k):
        img, rep = fake_generate_line(style_path, gen_text, *a, **k)
        if len(CALLS) == 3:
            rep.update({"ok": False, "stopped": "cancelled"})
        return img, rep
    eruku.generate_line = stopping
    try:
        r = go(LONG)
    finally:
        eruku.generate_line = real_fake
    first2 = " ".join(CALLS[:2]).split()
    check("Stop mid-unit: the unfinished unit is left out",
          r["cancelled"] is True and [w["text"] for w in r["words"]] == first2
          and r["units_done"] == 2 and r["words_placed"] + r["words_dropped"] == len(LONG.split()),
          (CALLS, r["words_placed"], r["words_dropped"]))

    print("22. A unit written but with no ink to cut has its own reason")
    reset()
    blank_ok = lambda sp, t, st="", use_cache=True, job=None, carrier=True: (
        Image.new("RGB", (300, 64), (245, 245, 245)),
        {"ok": True, "stopped": None, "seconds": 0.0, "cached": False, "width": 300, "carrier": False})
    eruku.generate_line = blank_ok
    try:
        r = eruku.render(prof, "the root and its twin", style, math=None)
    finally:
        eruku.generate_line = real_fake
    rep0 = r["reports"][0]
    check("reason 'uncut', not ok, counted as failed, a gap left",
          rep0["ok"] is False and rep0.get("reason") == "uncut" and r["failed"] == 1
          and r["words_placed"] == 0, rep0)
    FAIL_TEXTS.add("the root and its twin")
    r = go("the root and its twin")
    FAIL_TEXTS.clear()
    check("a real model failure carries no 'uncut' reason", r["reports"][0].get("reason") is None
          and r["failed"] == 1)

    print("23. A letter-spaced unit is retried once; the closer to the median is kept")
    import shutil
    import tempfile
    tmp = Path(tempfile.mkdtemp(dir=str(config.DATA_DIR / "_test_out" / "mixed")))
    seq = []

    def retry_gen(style_path, gen_text, style_text="", use_cache=True, job=None, carrier=True):
        key = eruku._cache_key(style_path.read_bytes(), gen_text, style_text)
        path = eruku.CACHE_DIR / (key + ".png")
        if use_cache:
            im = eruku._cache_get(path)
            if im is not None:
                return im, {"ok": True, "stopped": None, "seconds": 0.0, "cached": True,
                            "width": im.width, "carrier": False}
        ppc_, carrier_ = seq.pop(0)
        img, rep = fake_generate_line(style_path, gen_text)
        w = max(img.width, int(round(ppc_ * len(gen_text))))
        pad = Image.new("RGB", (w, 64), (245, 245, 245))
        pad.paste(img, (0, 0))
        rep.update({"width": w, "carrier": carrier_})
        eruku._cache_put(path, pad)             # as _direct_line does for good output
        return pad, rep

    old_dir = eruku.CACHE_DIR
    eruku.CACHE_DIR = tmp
    eruku.generate_line = retry_gen

    def cached_width(text):
        key = eruku._cache_key(style.read_bytes(), text, "")
        return eruku._cache_get(tmp / (key + ".png")).width

    try:
        t1 = "the quiet river runs slowly past the mill"        # 41 chars
        seq[:] = [(40.0, False), (29.0, False)]
        r = go(t1)
        rep1 = r["reports"][0]
        check("wide first, normal second: retried, second kept, cache holds the second",
              len(CALLS) == 2 and rep1["retry"]["kept"] == "second"
              and rep1["width"] == int(round(29.0 * len(t1)))
              and cached_width(t1) == int(round(29.0 * len(t1))), (CALLS, rep1.get("retry")))
        r = go(t1)
        check("the next render reads the kept strip from the cache, no new generation",
              CALLS == [] and r["cached_lines"] == 1)
        t2 = "the old mill stands beside the quiet garden"       # 42 chars
        seq[:] = [(40.0, False), (50.0, False)]
        r = go(t2)
        rep2 = r["reports"][0]
        check("wide first, even wider second: first kept, cache put back to the first",
              len(CALLS) == 2 and rep2["retry"]["kept"] == "first"
              and rep2["width"] == int(round(40.0 * len(t2)))
              and cached_width(t2) == int(round(40.0 * len(t2))), (CALLS, rep2.get("retry")))
        t3 = "a normal unit that needs no second try at all"
        seq[:] = [(30.0, False)]
        r = go(t3)
        check("within 20% of the median: one generation, no retry key",
              len(CALLS) == 1 and "retry" not in r["reports"][0])
        t4 = "this wide unit takes the carrier path instead"
        seq[:] = [(45.0, True)]
        r = go(t4)
        check("carrier-path units are exempt", len(CALLS) == 1 and "retry" not in r["reports"][0])
        t5 = "yet another wide unit retried only once"
        seq[:] = [(45.0, False), (45.0, False), (45.0, False)]
        go(t5)
        n1 = len(CALLS)
        r = go(t5)
        check("one retry only, and not again on the next render",
              n1 == 2 and CALLS == [], (n1, CALLS))
    finally:
        eruku.CACHE_DIR = old_dir
        eruku.generate_line = real_fake
        shutil.rmtree(tmp, ignore_errors=True)


saved_is_cancelled = eruku.is_cancelled
saved_max_lines = eruku.MAX_LINES


def race_test():
    """A load that migrates must not undo an update saved while it was reading."""
    import json
    import threading
    print("14. Migration on load does not lose a concurrent update")
    prof = profiles.create("Mixed Race Test")
    pid = prof["id"]
    try:
        path = profiles.profile_dir(pid) / "profile.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw.pop("settings_version", None)
        raw["settings"]["x_height"] = 34
        path.write_text(json.dumps(raw), encoding="utf-8")

        started, go_on = threading.Event(), threading.Event()
        real = profiles._migrate_settings
        state = {"first": True}

        def slow(data):
            out = real(data)
            if state["first"]:
                state["first"] = False
                started.set()           # the loader has read the old file ...
                go_on.wait(5)           # ... and is held until the update lands
            return out

        def updater():
            started.wait(5)
            with profiles.profile_lock(pid):
                p = profiles.load(pid)
                p["settings"]["tracking"] = 0.77
                profiles.save(p)
            go_on.set()

        profiles._migrate_settings = slow
        try:
            t = threading.Thread(target=updater)
            t.start()
            profiles.load(pid)
            t.join(10)
        finally:
            profiles._migrate_settings = real
        final = json.loads(path.read_text(encoding="utf-8"))
        check("the update survives", final["settings"].get("tracking") == 0.77,
              final["settings"].get("tracking"))
        check("migration still applied once",
              final.get("settings_version") == 2 and final["settings"]["x_height"] == 22,
              (final.get("settings_version"), final["settings"]["x_height"]))
    finally:
        profiles.delete(pid)


if __name__ == "__main__":
    sys.exit(main())
