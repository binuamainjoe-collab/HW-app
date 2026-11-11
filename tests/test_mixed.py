"""Equations mixed into Eruku handwriting: composition, cuts, baseline, fallback.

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


def check(label, cond, detail=""):
    line = "  [%s] %s%s" % ("PASS" if cond else "FAIL", label,
                            ("  -- " + str(detail)) if detail else "")
    print(line.encode("ascii", "replace").decode("ascii"))
    if not cond:
        FAILS.append(label)


CALLS = []
GAP_CALLS = []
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


real_gaps = eruku.find_word_gaps


def counting_gaps(strip, text):
    GAP_CALLS.append(text)
    return real_gaps(strip, text)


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
    saved = (eruku.generate_line, eruku.find_word_gaps, eruku._calib_get)
    saved_path = eruku.CALIB_PATH           # tidy ratios are recorded: not in the real store
    eruku.CALIB_PATH = out / "_throwaway_calibration.json"
    eruku.generate_line = fake_generate_line
    eruku.find_word_gaps = counting_gaps
    # Width is pinned so no probe runs; letter height reads the same store
    # under a suffixed key and must stay unknown, or equations are resized.
    eruku._calib_get = lambda sid: None if sid.endswith(eruku.XH_SUFFIX) else 29.0
    try:
        run(prof, style)
        race_test()
    finally:
        eruku.generate_line, eruku.find_word_gaps, eruku._calib_get = saved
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
    GAP_CALLS.clear()
    eruku.find_word_gaps = counting_gaps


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

    print("4. Equation at line start and at line end")
    r = go("%s is the root" % P[0], m)
    pg = r["pages"][0]
    rs = runs(pg, *bands(pg)[0])
    ew = r["math"][0]["width"] - 2 * eruku.MATH_PAD
    check("start: equation is the first thing on the row",
          abs((rs[0][1] - rs[0][0]) - ew) <= 3 and len(rs) == 4, rs)
    check("start: generated without it, no cut needed (only the tidy pass looks)",
          CALLS == ["is the root"] and GAP_CALLS == CALLS, (CALLS, GAP_CALLS))
    r = go("it is the root %s" % P[0], m)
    pg = r["pages"][0]
    rs = runs(pg, *bands(pg)[0])
    check("end: equation is the last thing on the row",
          abs((rs[-1][1] - rs[-1][0]) - ew) <= 3 and len(rs) == 5, rs)
    check("end: no cut needed (only the tidy pass looks)",
          CALLS == ["it is the root"] and GAP_CALLS == CALLS, (CALLS, GAP_CALLS))

    print("5. Fallback when the word gaps cannot be found")
    reset()
    eruku.find_word_gaps = lambda strip, text: (GAP_CALLS.append(text), None)[1]
    r = eruku.render(prof, "the root %s and its twin" % P[0], style, math=m)
    pg = r["pages"][0]
    bs = bands(pg)
    rs = runs(pg, *bs[0])
    check("each run between equations generated separately",
          CALLS == ["the root and its twin", "the root", "and its twin"], CALLS)
    check("equation still between 'root' and 'and'", len(rs) == 6 and
          abs((rs[2][1] - rs[2][0]) - (r["math"][0]["width"] - 2 * eruku.MATH_PAD)) <= 3, rs)
    check("failed count unaffected", r["failed"] == 0)
    eruku.find_word_gaps = counting_gaps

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

    print("8. Text without maths behaves as before")
    text = ("The first eigenvalue is found by substituting back into the matrix "
            "and solving the resulting system of equations by hand.\n\nThen we check it.")
    scale = 22 / eruku.XHEIGHT_IN_STRIP
    content_w = page_w - 2 * 90
    expected = [l for l in eruku._wrap_for(text, content_w, scale, 29.0)]
    r0 = go(text, None)
    c0 = list(CALLS)
    r1 = go(text, [])
    c1 = list(CALLS)
    r2 = go(text, [eq("U", 100)])           # maths sent but the text has no placeholder
    c2 = list(CALLS)
    want = [l for l in expected if l.strip()]
    check("calls are exactly the wrapped lines", c0 == want, (c0, want))
    check("an empty math list changes nothing", c1 == c0 and c2 == c0)
    same = all(np.array_equal(np.asarray(a), np.asarray(b))
               for a, b in zip(r0["pages"], r1["pages"]))
    check("pages identical with and without an unused math list",
          same and len(r0["pages"]) == len(r1["pages"]) == len(r2["pages"]))
    check("no math reported", r0["math"] == [] and r2["math"] == [])

    print("9. A tall inline equation makes a taller row; nothing overlaps")
    tall = [eq("T", 100, 220)]
    r = go("the root %s and its twin. And then another sentence follows here, and then "
           "yet another one comes along after that." % P[0], tall)
    pg = r["pages"][0]
    bs = bands(pg)
    check("tall row first, then the next lines, none touching",
          len(bs) == 3 and all(bs[i + 1][0] > bs[i][1] for i in range(2)), bs)
    ink_h = int(220 * 0.78 * (22 * 2.15 * 0.82 / 64))
    check("first row is as tall as the equation's ink", bs[0][1] - bs[0][0] >= ink_h - 3,
          (bs[0], ink_h))
    gap = bs[2][0] - bs[1][0]
    check("later lines keep the normal line pitch", abs(gap - 22 * 2.9) <= 3, gap)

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
    print("11. A failed generation never drops an equation")
    m2 = [eq("E0", 100), eq("E1", 160)]
    txt = "where %s and %s are real" % (P[0], P[1])
    ink_w = [100 * (22 * 2.15 * 0.82 / 64) , 160 * (22 * 2.15 * 0.82 / 64)]

    def has_run(rs, w):
        return any(abs((b - a) - w) <= 4 for a, b in rs)

    FAIL_TEXTS.add("where and are real")            # whole line fails, runs succeed
    r = go(txt, m2)
    rs = runs(r["pages"][0], *bands(r["pages"][0])[0])
    check("whole line fails: both equations still drawn and reported",
          len(r["math"]) == 2 and has_run(rs, ink_w[0]) and has_run(rs, ink_w[1]),
          (r["math"], rs))
    check("... and the runs were written between them",
          CALLS == ["where and are real", "where", "and", "are real"], CALLS)
    check("... the failed line is still recorded as failed", r["failed"] == 1, r["failed"])
    FAIL_TEXTS.clear()
    FAIL_ALL = True
    r = go(txt, m2)
    pg = r["pages"][0]
    rs = runs(pg, *bands(pg)[0])
    check("everything fails: equations kept, in order, with space left",
          len(r["math"]) == 2 and [e["latex"] for e in r["math"]] == ["E0", "E1"]
          and has_run(rs, ink_w[0]) and has_run(rs, ink_w[1]), (r["math"], rs))
    check("... failed lines are counted", r["failed"] >= 1, r["failed"])
    check("... equation order on the page", rs[0][1] - rs[0][0] < rs[-1][1] - rs[-1][0], rs)
    FAIL_ALL = False

    print("12. An equation taller than the page is scaled down, not cut off")
    page_h = glyph_render.PAGE_PRESETS["a4"][1]
    huge = [eq("H", 200, 3600, display=True)]
    r = go("Before the big one. %s And after it." % P[0], huge)
    inside = True
    n_bands = 0
    lows = []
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
    check("error entry kept in the result", len(r["math"]) == 1 and "error" in r["math"][0],
          r["math"])
    check("a marker is drawn between 'root' and 'and' (the whole line now fits on one row)",
          len(rs) == 7 and abs((rs[1][1] - rs[1][0]) - 114) <= 3
          and abs((rs[4][1] - rs[4][0]) - 86) <= 3 and rs[3][1] - rs[2][0] > 100, rs)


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
