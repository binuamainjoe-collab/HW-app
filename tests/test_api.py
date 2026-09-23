"""HTTP-level test of the whole flow against a running server.

    python run.py                  (in one terminal)
    python tests/test_api.py       (in another)

Covers the paths the browser drives: create profile -> upload a sheet photo ->
review -> import -> render -> download PNG/PDF -> delete. The import step is
the one worth guarding: it re-derives the x-height unit from a cropped mask, and
getting that wrong records every glyph width in raw pixels instead of units.
"""
import base64
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests

BASE = "http://127.0.0.1:8000"
FAILS = []


def check(label, cond, detail=""):
    print("  [%s] %s%s" % ("PASS" if cond else "FAIL", label, ("  -- " + detail) if detail else ""))
    if not cond:
        FAILS.append(label)


def main():
    try:
        requests.get(BASE + "/api/meta", timeout=5)
    except Exception:
        print("Server not running. Start it with:  python run.py")
        return 2

    print("\n1. Meta + profile creation")
    meta = requests.get(BASE + "/api/meta", timeout=10).json()
    check("charset served", len(meta["charset"]) == 80, "%d chars" % len(meta["charset"]))
    pid = requests.post(BASE + "/api/profiles", json={"name": "API Test"}, timeout=10).json()["id"]
    check("profile created", bool(pid), pid)

    print("\n2. Capture sheet download")
    r = requests.get(BASE + "/api/sheet.pdf", timeout=60)
    check("sheet PDF served", r.content[:5] == b"%PDF-", "%.0f KB" % (len(r.content) / 1024))

    print("\n3. Upload a filled sheet photo")
    photo = Path(__file__).parent.parent / "data" / "_test_out" / "filled_photo.jpg"
    if not photo.exists():
        print("     (run tests/test_pipeline.py first to generate the test photo)")
        return 2
    r = requests.post(BASE + "/api/profiles/%s/scan" % pid,
                      files={"file": ("filled_photo.jpg", photo.read_bytes(), "image/jpeg")},
                      timeout=180)
    check("scan accepted", r.status_code == 200, r.text[:200])
    scan = r.json()
    check("corners registered", scan["registered"] is True)
    check("glyphs staged for review", len(scan["items"]) == 54, "%d items" % len(scan["items"]))
    check("previews are data URLs",
          all(i["preview"].startswith("data:image/png") for i in scan["items"]))

    print("\n4. Import the reviewed glyphs")
    keys = [i["key"] for i in scan["items"]]
    r = requests.post(BASE + "/api/profiles/%s/scan/%s/commit" % (pid, scan["scan_id"]),
                      json={"accept": keys, "replace": True}, timeout=180)
    check("import succeeded", r.status_code == 200, r.text[:200])
    check("all imported", r.json()["imported"] == 54, "%d imported" % r.json()["imported"])

    prof = requests.get(BASE + "/api/profiles/%s" % pid, timeout=10).json()
    a = prof["chars"]["a"][0]
    # Widths must be in x-height units (~0.5-1.5), NOT raw pixels (~50-150).
    check("widths stored in x-height units, not pixels", 0.2 < a["w"] < 2.5,
          "a.w=%.3fu h=%.3fu ascent=%.3fu" % (a["w"], a["h"], a["ascent"]))
    b = prof["chars"]["b"][0]
    check("ascender taller than x-height letter", b["ascent"] > a["ascent"] * 1.25,
          "b=%.2fu vs a=%.2fu" % (b["ascent"], a["ascent"]))
    check("style stats computed", prof["stats"]["samples"] == 54,
          "slant=%.1f deg stroke=%.3fu" % (prof["stats"]["slant_deg"], prof["stats"]["stroke_u"]))

    print("\n5. Render")
    body = {"text": "Handwriting studio renders text\nfrom your own letters.",
            "format": "json", "x_height": 28, "paper": "ruled", "page": "a4", "seed": 5}
    r = requests.post(BASE + "/api/profiles/%s/render" % pid, json=body, timeout=120)
    check("render ok", r.status_code == 200, r.text[:200])
    res = r.json()
    check("preview returned", res["previews"] and res["previews"][0].startswith("data:image/png"),
          "%d lines, %d page(s)" % (res["lines"], res["page_count"]))
    png = base64.b64decode(res["previews"][0].split(",", 1)[1])
    from PIL import Image
    im = Image.open(io.BytesIO(png))
    check("A4 at 150dpi", im.size == (1240, 1754), str(im.size))
    # Ink must actually be on the page, not a blank render.
    import numpy as np
    arr = np.asarray(im.convert("L"))
    check("page has ink", (arr < 128).sum() > 500, "%d dark pixels" % int((arr < 128).sum()))

    print("\n6. Downloads")
    r = requests.post(BASE + "/api/profiles/%s/render" % pid, json={**body, "format": "png"}, timeout=120)
    check("PNG download", r.content[:8] == b"\x89PNG\r\n\x1a\n", "%.0f KB" % (len(r.content) / 1024))
    r = requests.post(BASE + "/api/profiles/%s/render" % pid, json={**body, "format": "pdf"}, timeout=120)
    check("PDF download", r.content[:5] == b"%PDF-", "%.0f KB" % (len(r.content) / 1024))

    print("\n7. Error handling")
    r = requests.get(BASE + "/api/profiles/nope", timeout=10)
    check("unknown profile -> 404 + json error", r.status_code == 404 and "error" in r.json())
    empty = base64.b64encode(open(Path(__file__).parent.parent / "data" / "_test_out" / "filled_photo.jpg", "rb").read(10)).decode()
    r = requests.post(BASE + "/api/profiles/%s/glyphs" % pid,
                      json={"char": "z", "png": empty, "baseline_y": 100, "unit": 50}, timeout=30)
    check("garbage glyph upload -> 4xx, not 500", 400 <= r.status_code < 500,
          "status %d" % r.status_code)
    r = requests.post(BASE + "/api/profiles/%s/scan/deadbeef/commit" % pid,
                      json={"accept": ["000"]}, timeout=30)
    check("expired scan -> 404", r.status_code == 404)

    print("\n8. Cleanup")
    r = requests.delete(BASE + "/api/profiles/%s" % pid, timeout=10)
    check("profile deleted", r.status_code == 200)
    check("gone afterwards", requests.get(BASE + "/api/profiles/%s" % pid, timeout=10).status_code == 404)

    print("\n%s  (%d failed)" % ("ALL PASSED" if not FAILS else "FAILURES: " + ", ".join(FAILS), len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
