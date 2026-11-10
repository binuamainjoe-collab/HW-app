"""Input validation, limits and storage safety.

    python tests/test_safety.py

No GPU and no running server. Route-level checks use fastapi's TestClient
(needs httpx); the throwaway profile is created and removed by this script.

SAFETY: path-traversal handling is tested through the validator function
itself, and through routes only with ids that cannot resolve to anything real
(for example "..%5Cno-such-dir-zz9"). Nothing here sends a bare ".." path.
"""
import asyncio
import io
import os
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image

from app import config, docimport, mathcomposite, mathscan, profiles, render, sheet

FAILS = []
BAD = "..%5Cno-such-dir-zz9"          # decodes to ..\no-such-dir-zz9, resolves to nothing


def check(label, cond, detail=""):
    line = "  [%s] %s%s" % ("PASS" if cond else "FAIL", label,
                            ("  -- " + str(detail)) if detail else "")
    print(line.encode("ascii", "replace").decode("ascii"))
    if not cond:
        FAILS.append(label)


def raises(exc, fn, *a, **kw):
    try:
        fn(*a, **kw)
    except exc:
        return True
    except Exception:
        return False
    return False


def blob_mask():
    """A small L-shaped ink blob, enough for glyphs.analyse to accept."""
    m = np.zeros((60, 40), np.float32)
    m[8:52, 14:20] = 1.0
    m[46:52, 14:34] = 1.0
    return m


def main():
    try:
        from fastapi.testclient import TestClient
        from app import main as appmain
        client = TestClient(appmain.app)
        have_client = True
    except Exception as e:                       # httpx missing, usually
        print("  (route-level checks skipped: %s)" % e)
        appmain = None
        client = None
        have_client = False

    print("\n1. Id validator")
    ok = ["0123456789ab", "ffffffffffff"]
    check("accepts real profile ids", all(profiles.is_valid_id(i, "profile") for i in ok))
    check("accepts a generated id", profiles.is_valid_id(profiles.uuid.uuid4().hex[:12], "profile"))
    check("accepts sample/style ids", profiles.is_valid_id("0123456789", "sample")
          and profiles.is_valid_id("abcdef0123", "style"))
    check("accepts scan keys", profiles.is_valid_id("007", "scan_key"))
    bad = ["..", ".", "a\\b", "..\\x", "a/b", "../x", "", " ", "0123456789a",
           "0123456789abc", "0123456789AB", "x" * 200, "0123456789ab\n", None, 12]
    for b in bad:
        check("rejects %r" % (b if not isinstance(b, str) or len(b) < 20 else "long"),
              not profiles.is_valid_id(b, "profile"))
    check("sample id of wrong length rejected", not profiles.is_valid_id("0123456789ab", "sample"))
    check("scan key must be 3 digits", not profiles.is_valid_id("12", "scan_key")
          and not profiles.is_valid_id("abc", "scan_key"))
    check("path builders refuse bad ids",
          raises(profiles.InvalidId, profiles.profile_dir, "..\\x")
          and raises(profiles.InvalidId, profiles.glyph_path, "0123456789ab", "a", "..\\x")
          and raises(profiles.InvalidId, profiles.style_ref_path, "0123456789ab", "a\\b")
          and raises(profiles.InvalidId, profiles.style_src_path, "..\\no", "0123456789"))
    check("InvalidId reads as KeyError (not found)", issubclass(profiles.InvalidId, KeyError))

    print("\n2. Render option sanitising")
    s = render.sanitize_options
    check("zero x_height clamped up", s({"x_height": 0})["x_height"] == 8)
    check("zero line_height clamped up", s({"line_height": 0})["line_height"] == 1.0)
    check("huge width clamped", s({"width": 10 ** 9})["width"] == 4000)
    check("margin clamped", s({"margin": -5})["margin"] == 0 and s({"margin": 9999})["margin"] == 500)
    check("string rejected", raises(ValueError, s, {"x_height": "abc"}))
    check("bool rejected", raises(ValueError, s, {"x_height": True}))
    check("nan rejected", raises(ValueError, s, {"x_height": float("nan")}))
    check("bad ink rejected", raises(ValueError, s, {"ink": "red"}))
    check("bad paper rejected", raises(ValueError, s, {"paper": "../x"}))
    check("None passes through (not set)", s({"x_height": None}) == {"x_height": None})
    check("unknown keys dropped", s({"evil": 1}) == {})
    check("lenient mode replaces bad stored values with defaults",
          s({"x_height": "abc", "ink": 5}, strict=False)
          == {"x_height": render.DEFAULTS["x_height"], "ink": render.DEFAULTS["ink"]})

    print("\n3. Maths scanning limits")
    t0 = time.time()
    many = "$a$ " * 6000
    spans = mathscan.find_segments(many)
    check("segment collection stops at the cap", len(spans) == mathscan.MAX_SEGMENTS_FOUND,
          "%d spans in %.2fs" % (len(spans), time.time() - t0))
    check("capped scan is fast", time.time() - t0 < 5.0)
    big = "x" * (mathscan.MAX_SCAN_CHARS + 1)
    rep = mathscan.scan(big)
    check("oversized text refused with a problem entry",
          not rep["ok"] and rep["problems"] and rep["problems"][0]["kind"] == "too_long")
    normal = r"A $x+1$ and $$y^2$$ then \(z\) and \[w\] and \begin{bmatrix}1&2\end{bmatrix} end"
    segs = mathscan.find_segments(normal)
    check("normal text unchanged: 5 segments, no overlaps, sorted",
          len(segs) == 5 and all(a["end"] <= b["start"] for a, b in zip(segs, segs[1:])),
          [x["latex"][:8] for x in segs])
    nested = mathscan.find_segments(r"$$a$$ and \[b\]")
    check("display $$ is not also read as two inline spans", len(nested) == 2)

    print("\n4. Upload helpers")

    class FakeUpload:
        def __init__(self, n):
            self.buf = io.BytesIO(b"x" * n)

        async def read(self, size=-1):
            return self.buf.read(size)

    if have_client:
        from fastapi import HTTPException
        ok_data = asyncio.run(appmain.read_upload(FakeUpload(1000)))
        check("small upload read whole", len(ok_data) == 1000)
        try:
            asyncio.run(appmain.read_upload(FakeUpload(5000), limit=4096))
            check("over-limit upload refused", False)
        except HTTPException as e:
            check("over-limit upload refused with 400", e.status_code == 400, e.detail)
        check("limit is 25 MB", appmain.MAX_UPLOAD_BYTES == 25 * 1024 * 1024)

    png = io.BytesIO()
    Image.new("1", (8000, 8000), 1).save(png, format="PNG")      # 64 MP, tiny on disk
    check("image above the pixel limit refused before decoding",
          raises(ValueError, sheet.load_pages, png.getvalue(), "big.png"))
    small = io.BytesIO()
    Image.new("RGB", (64, 48), "white").save(small, format="PNG")
    check("normal image still loads", len(sheet.load_pages(small.getvalue(), "a.png")) == 1)
    pdf = sheet.sheet_pdf()
    check("PDF renders only the pages asked for",
          len(sheet.load_pages(pdf, "s.pdf", max_pages=1)) == 1
          and sheet.page_count() >= 2)
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("word/document.xml", bytes(docimport.MAX_DOCX_UNZIPPED + 1024 * 1024))
    check("docx that inflates past the limit refused",
          raises(ValueError, docimport.from_docx, zbuf.getvalue()))
    check("non-zip .docx refused", raises(ValueError, docimport.from_docx, b"not a zip"))

    print("\n5. Profile lock (many writers, one profile)")
    prof = profiles.create("safety-test-throwaway")
    pid = prof["id"]
    try:
        n_threads, per = 8, 6
        errors = []

        def work():
            try:
                for _ in range(per):
                    profiles.add_sample(pid, "a", blob_mask(), 50.0, 30.0)
            except Exception as e:                    # pragma: no cover
                errors.append(repr(e))

        threads = [threading.Thread(target=work) for _ in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        after = profiles.load(pid)
        ids = [x["id"] for x in after["chars"].get("a", [])]
        check("no writer raised", not errors, errors[:1])
        check("every sample is present", len(ids) == n_threads * per and len(set(ids)) == len(ids),
              "%d of %d" % (len(ids), n_threads * per))
        check("every sample file is on disk",
              all(profiles.glyph_path(pid, "a", i).exists() for i in ids))
        leftovers = list(profiles.profile_dir(pid).glob("profile.*.tmp"))
        check("no temp files left behind", not leftovers)

        print("\n6. Stored bad settings still render")
        after["settings"]["x_height"] = 0
        after["settings"]["line_height"] = 0
        profiles.save(after)
        stored = profiles.load(pid)
        try:
            res = render.render(stored, "aaa a aa", page="a5")
            check("render survives x_height=0 / line_height=0 in the profile",
                  len(res["pages"]) >= 1)
        except Exception as e:
            check("render survives x_height=0 / line_height=0 in the profile", False, repr(e))

        if have_client:
            print("\n7. Routes")
            base = "/api/profiles/" + pid
            r = client.get("/api/profiles/" + BAD)
            check("bad profile id -> 404", r.status_code == 404, r.status_code)
            r = client.get(base + "/glyphs/u0061/" + BAD + ".png")
            check("bad glyph id on GET -> 404", r.status_code == 404, r.status_code)
            r = client.get("/api/profiles/" + BAD + "/glyphs/u0061/0123456789.png")
            check("bad profile id on glyph GET -> 404", r.status_code == 404, r.status_code)
            r = client.get(base + "/style/" + BAD + ".png")
            check("bad style id on image GET -> 404", r.status_code == 404, r.status_code)
            r = client.get(base + "/style/" + BAD + "/source.png")
            check("bad style id on source GET -> 404", r.status_code == 404, r.status_code)
            r = client.get("/api/profiles/" + BAD + "/style/0123456789.png")
            check("bad profile id on style GET -> 404", r.status_code == 404, r.status_code)
            r = client.post(base + "/scan/" + BAD + "/commit", json={"accept": ["000"]})
            check("bad scan id on commit -> 404", r.status_code == 404, r.status_code)
            r = client.post(base + "/scan/0123456789ab/commit", json={"accept": [BAD]})
            check("bad accept key on commit -> 404", r.status_code == 404, r.status_code)
            r = client.post(base + "/scan/0123456789ab/commit", json={"accept": ["000"]})
            check("unknown but well-formed scan id -> 404", r.status_code == 404, r.status_code)
            r = client.delete(base + "/glyphs/u0061/" + BAD)
            check("bad sample id on DELETE -> 404", r.status_code == 404, r.status_code)

            print("   scan folder guard and sweep")
            outside = tempfile.mkdtemp(prefix="hw_safety_outside_")
            try:
                check("remove_scan_dir refuses SCANS_DIR itself",
                      raises(ValueError, appmain.remove_scan_dir, config.SCANS_DIR))
                check("remove_scan_dir refuses a folder outside SCANS_DIR",
                      raises(ValueError, appmain.remove_scan_dir, outside) and os.path.isdir(outside))
            finally:
                os.rmdir(outside)
            old = config.SCANS_DIR / "0a0a0a0a0a0a"
            new = config.SCANS_DIR / "0b0b0b0b0b0b"
            old.mkdir(exist_ok=True)
            new.mkdir(exist_ok=True)
            (old / "x.txt").write_text("x")
            two_hours = time.time() - 7200
            os.utime(old, (two_hours, two_hours))
            try:
                appmain.sweep_scans()
                check("sweep removes a scan older than an hour", not old.exists())
                check("sweep keeps a fresh scan", new.exists())
                check("sweep leaves SCANS_DIR itself", config.SCANS_DIR.exists())
            finally:
                for d in (old, new):
                    if d.exists():
                        appmain.remove_scan_dir(d)

            print("   render and settings")
            r = client.post(base + "/render", json={"text": "aa", "x_height": 0})
            check("x_height=0 is clamped, not a crash", r.status_code == 200, r.status_code)
            r = client.post(base + "/render", json={"text": "aa", "line_height": 0})
            check("line_height=0 is clamped, not a crash", r.status_code == 200, r.status_code)
            r = client.post(base + "/render", json={"text": "a" * (render.MAX_TEXT_CHARS + 1)})
            check("overlong text -> 400 mentioning split",
                  r.status_code == 400 and "split" in r.text.lower(), r.status_code)
            r = client.post(base + "/render", json={"text": "aa", "x_height": "abc"})
            check("wrong type -> 4xx", 400 <= r.status_code < 500, r.status_code)
            r = client.post(base + "/render", json={"text": "aa", "paper": "../../x"})
            check("unknown paper -> 400", r.status_code == 400, r.status_code)
            r = client.post(base + "/render", json={"text": "aa", "page": "a5", "x_height": 30})
            check("valid render -> 200", r.status_code == 200, r.status_code)
            r = client.patch(base, json={"settings": {"x_height": "abc"}})
            check("patch with wrong type -> 400", r.status_code == 400, r.status_code)
            r = client.patch(base, json={"settings": {"x_height": 0, "line_height": 99}})
            st = r.json().get("settings", {}) if r.status_code == 200 else {}
            check("patch clamps instead of storing bad values",
                  r.status_code == 200 and st.get("x_height") == 8 and st.get("line_height") == 6.0, st)
            # An existing profile whose JSON already holds bad values.
            raw = profiles.load(pid)
            raw["settings"]["x_height"] = 0
            profiles.save(raw)
            r = client.post(base + "/render", json={"text": "aa", "page": "a5"})
            check("profile with stored x_height=0 still renders via the route",
                  r.status_code == 200, r.status_code)

            print("   uploads over the limit")
            blob = b"x" * (appmain.MAX_UPLOAD_BYTES + 1024)
            r = client.post("/api/import", files={"file": ("big.txt", blob)})
            check("oversized /api/import -> 400", r.status_code == 400, r.status_code)
            r = client.post("/api/analyse", files={"file": ("big.png", blob)})
            check("oversized /api/analyse -> 400", r.status_code == 400, r.status_code)
            r = client.post(base + "/scan", files={"file": ("big.png", blob)})
            check("oversized scan -> 400", r.status_code == 400, r.status_code)
            r = client.post("/api/import", files={"file": ("a.txt", b"hello world")})
            check("small import still works", r.status_code == 200, r.status_code)

            print("   maths layouts")

            def layout(**kw):
                d = {"latex": "x", "width": 100, "height": 60, "em": 64,
                     "glyphs": [{"char": "x", "x": 5, "y": 5, "h": 40, "w": 20,
                                 "fontSize": 40, "italic": True}]}
                d.update(kw)
                return d

            r = client.post("/api/math/composite", json=layout())
            check("normal layout -> 200", r.status_code == 200, r.status_code)
            r = client.post("/api/math/composite", json=layout(width=6001))
            check("width over 6000 -> 400", r.status_code == 400, r.status_code)
            r = client.post("/api/math/composite", json=layout(height=99999))
            check("height over 6000 -> 400", r.status_code == 400, r.status_code)
            g = {"char": "x", "x": 1, "y": 1, "h": 10, "fontSize": 401}
            r = client.post("/api/math/composite", json=layout(glyphs=[g]))
            check("fontSize over 400 -> 400", r.status_code == 400, r.status_code)
            g = {"char": "x", "x": 1, "y": 1, "h": 10, "fontSize": 20}
            r = client.post("/api/math/composite", json=layout(glyphs=[g] * 4001))
            check("4001 glyphs -> 400", r.status_code == 400, r.status_code)
            r = client.post("/api/math/sheet", json={"layouts": [layout()] * 201})
            check("201 layouts -> 400", r.status_code == 400, r.status_code)
            r = client.post("/api/math/sheet", json={"layouts": [layout(width=7000)]})
            check("sheet layout width over 6000 -> 400", r.status_code == 400, r.status_code)
            r = client.post("/api/math/sheet", json={"layouts": [layout()]})
            check("sheet with one normal layout -> 200", r.status_code == 200, r.status_code)

            out = config.DATA_DIR / "_test_out" / "katex_zz9safetytest.png"
            out.unlink(missing_ok=True)
            prior = os.environ.pop("HW_DEBUG", None)
            try:
                r = client.post("/api/math/composite", json=layout(debug_save="zz9safetytest"))
                check("debug_save ignored without HW_DEBUG", r.status_code == 200 and not out.exists())
                os.environ["HW_DEBUG"] = "1"
                r = client.post("/api/math/composite", json=layout(debug_save="zz9safetytest"))
                check("debug_save works with HW_DEBUG=1", r.status_code == 200 and out.exists())
            finally:
                out.unlink(missing_ok=True)
                os.environ.pop("HW_DEBUG", None)
                if prior is not None:
                    os.environ["HW_DEBUG"] = prior

        print("\n8. Glyph memo")
        calls = []

        class Inner:
            name = "inner"

            def glyph(self, char, size, italic=False):
                calls.append((char, size))
                return Image.new("L", (8, 8), 255), 5.0

        cp = mathcomposite.CachedProvider(Inner())
        cp.glyph("a", 40)
        cp.glyph("a", 41)            # same size bucket
        cp2 = mathcomposite.CachedProvider(Inner())
        cp2.glyph("a", 40)
        check("memo hits within one object", cp.hits == 1 and cp.misses == 1, (cp.hits, cp.misses))
        check("a second object does not share the first one's glyphs",
              cp2.misses == 1 and len(calls) == 2)
    finally:
        profiles.delete(pid)
    check("throwaway profile removed", not profiles.profile_dir(pid).exists())

    print("\n%s  (%d failed)" % ("ALL PASSED" if not FAILS else "FAILURES: " + ", ".join(FAILS),
                                 len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
