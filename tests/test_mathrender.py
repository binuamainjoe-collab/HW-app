"""Equations mixed into handwritten prose: scan ends, render validation, glyph engine.

    python tests/test_mathrender.py

No GPU, no running server, no Eruku. Uses fastapi's TestClient and a throwaway
profile that this script creates and removes. The KaTeX layouts in
tests/fixtures/katex_layouts.json were captured from a real browser.
"""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from app import mathdoc, mathscan, profiles, render

FAILS = []
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "katex_layouts.json"


def check(label, cond, detail=""):
    line = "  [%s] %s%s" % ("PASS" if cond else "FAIL", label,
                            ("  -- " + str(detail)) if detail else "")
    print(line.encode("ascii", "replace").decode("ascii"))
    if not cond:
        FAILS.append(label)


def blob_mask():
    m = np.zeros((60, 40), np.float32)
    m[8:52, 14:20] = 1.0
    m[46:52, 14:34] = 1.0
    return m


def ink(page):
    """Number of clearly dark pixels on a white page."""
    return int((np.asarray(page.convert("L")) < 128).sum())


def entry(layout):
    return {"display": bool(layout["display"]), "latex": layout["latex"], "layout": layout}


def main():
    fx = json.loads(FIXTURES.read_text(encoding="utf-8"))
    inline, display = fx["inline"], fx["display"]
    P0, P1 = chr(0xE000), chr(0xE001)

    print("1. The scan reports where each equation ends")
    text = "Let $x^2$ be big, so\n\\[\\frac{a}{b}\\]\nand \\(y\\) too."
    rep = mathscan.scan(text, validate=False)
    segs = rep["segments"]
    check("three equations found", len(segs) == 3, len(segs))
    check("every segment has start and end",
          all("start" in s and "end" in s for s in segs), segs)
    check("start/end cut out the delimited equation",
          [text[s["start"]:s["end"]] for s in segs]
          == ["$x^2$", "\\[\\frac{a}{b}\\]", "\\(y\\)"],
          [text[s["start"]:s["end"]] for s in segs])
    astral = "\U0001F600 $z$"
    s = mathscan.scan(astral, validate=False)["segments"][0]
    check("offsets count code points, not UTF-16 units",
          "".join(list(astral)[s["start"]:s["end"]]) == "$z$", s)

    print("\n2. The shared layout -> mask helper")
    prov = mathdoc.make_provider(None)
    mask, base = mathdoc.layout_to_mask(inline, prov, scale=0.8)
    check("mask has ink", int(np.asarray(mask).max()) > 0)
    check("baseline lies inside the mask", 0 < base < mask.height, (base, mask.height))

    print("\n3. Glyph engine renders KaTeX layouts into the page")
    prof = profiles.create("mathrender-test-throwaway")
    pid = prof["id"]
    try:
        profiles.add_sample(pid, "a", blob_mask(), 50.0, 30.0)
        p = profiles.load(pid)
        body_text = "a a " + P0 + " a a\n" + P1 + "\na a"
        plain = render.render(p, "a a a a\n\na a", ink="#000000", seed=5)
        res = render.render(p, body_text, math=[entry(inline), entry(display)],
                            ink="#000000", seed=5)
        check("two equations reported", len(res["math"]) == 2, res["math"])
        check("reports carry no error", not any(r.get("error") for r in res["math"]),
              res["math"])
        check("report sizes are real", all(r.get("width", 0) > 10 and r.get("height", 0) > 10
                                           for r in res["math"]), res["math"])
        check("equations add ink beyond the letters alone",
              ink(res["pages"][0]) > ink(plain["pages"][0]) * 1.2,
              (ink(res["pages"][0]), ink(plain["pages"][0])))
        check("display equation has a line of its own", res["lines"] >= 3, res["lines"])
        check("placeholders are never reported as missing letters",
              not any(0xE000 <= ord(c) <= 0xF8FF for c in res["missing"]), res["missing"])
        # Without `math` the old path still reads LaTeX out of the text.
        old = render.render(p, "a $x$ a", ink="#000000", seed=5)
        check("old path still works without math", len(old["math"]) == 1, old["math"])

        print("\n4. api_render accepts and validates the equations")
        from fastapi.testclient import TestClient
        from app import main as appmain
        client = TestClient(appmain.app)
        url = "/api/profiles/%s/render" % pid
        ok_body = {"text": body_text, "ink": "#000000", "paper": "plain", "seed": 5,
                   "engine": "glyph", "math": [entry(inline), entry(display)],
                   "math_font": "", "math_use_profile": False}
        r = client.post(url, json=ok_body)
        check("valid request is accepted", r.status_code == 200, r.text[:200])
        if r.status_code == 200:
            check("response reports both equations", len(r.json()["math"]) == 2, r.json()["math"])

        r = client.post(url, json=dict(ok_body, text="a " + chr(0xE002) + " a"))
        check("placeholder with no entry -> 400", r.status_code == 400, r.status_code)
        r = client.post(url, json=dict(ok_body, math=[], text="a " + P0))
        check("placeholder with an empty list -> 400", r.status_code == 400, r.status_code)
        r = client.post(url, json=dict(ok_body, math=[entry(inline)] * 401, text="a a"))
        check("more than 400 equations -> 400", r.status_code == 400, r.status_code)
        r = client.post(url, json=dict(ok_body, math=[entry(inline)] * 400, text="a a"))
        check("exactly 400 equations is fine", r.status_code == 200, r.status_code)
        bad = copy.deepcopy(inline)
        bad["width"] = 10 ** 9
        r = client.post(url, json=dict(ok_body, math=[entry(bad), entry(display)]))
        check("oversized layout -> 400", r.status_code == 400, r.status_code)
        bad = copy.deepcopy(inline)
        bad["glyphs"][0]["fontSize"] = 10 ** 6
        r = client.post(url, json=dict(ok_body, math=[entry(bad), entry(display)]))
        check("absurd glyph size -> 400", r.status_code == 400, r.status_code)
        bad = copy.deepcopy(inline)
        bad["glyphs"][0] = "not a glyph"
        r = client.post(url, json=dict(ok_body, math=[entry(bad), entry(display)]))
        check("malformed glyph -> 400", r.status_code == 400, r.status_code)

        # The options dict must not carry the maths fields into sanitising,
        # and both fields must reach the engine under their exact names.
        seen = {}
        orig = appmain.render.render

        def spy(profile, text, **kw):
            seen.update(kw)
            return orig(profile, text, **kw)

        appmain.render.render = spy
        try:
            client.post(url, json=ok_body)
        finally:
            appmain.render.render = orig
        check("engine gets math, math_font, math_use_profile",
              {"math", "math_font", "math_use_profile"} <= set(seen), sorted(seen))
        check("math list reaches the engine intact",
              isinstance(seen.get("math"), list) and len(seen["math"]) == 2
              and seen["math"][0]["layout"]["glyphs"], type(seen.get("math")))
    finally:
        profiles.delete(pid)
    check("throwaway profile removed", not profiles.profile_dir(pid).exists())
    check("equation limit constant is 400", mathdoc.MAX_KATEX_EQUATIONS == 400)

    print("\n%s  (%d failed)" % ("ALL PASSED" if not FAILS else "FAILURES: " + ", ".join(FAILS),
                                 len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
