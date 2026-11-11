"""FastAPI backend. Serves the responsive web UI and the whole capture/render API.

Character parameters travel in URLs as hex codepoints ("u0061"), never as raw
characters -- '/', '?', '%' and '#' in a path segment would otherwise be
mangled or rejected the moment punctuation glyphs were involved.
"""
import base64
import contextlib
import io
import json
import math
import os
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from . import (config, docimport, eruku, glyphs, mathcomposite, mathdoc, mathlayout,
               mathscan, profiles, render, sheet)

SCAN_MAX_AGE_S = 3600          # an unreviewed scan is dropped after an hour


def remove_scan_dir(sdir):
    """rmtree for a scan folder, refusing anything that is not a direct child
    of SCANS_DIR. A '..' or a symlink must never be able to point this at data."""
    root = config.SCANS_DIR.resolve()
    target = Path(sdir).resolve()
    if target == root or target.parent != root:
        raise ValueError("refusing to remove %s: not inside the scans folder" % target)
    shutil.rmtree(target, ignore_errors=True)


def sweep_scans(max_age=SCAN_MAX_AGE_S, now=None):
    """Remove scan folders older than `max_age` seconds. Returns how many."""
    now = time.time() if now is None else now
    removed = 0
    try:
        entries = list(config.SCANS_DIR.iterdir())
    except OSError:
        return 0
    for d in entries:
        try:
            if d.is_symlink() or not d.is_dir():
                continue
            if now - d.stat().st_mtime > max_age:
                remove_scan_dir(d)
                removed += 1
        except (OSError, ValueError):
            continue
    return removed


@contextlib.asynccontextmanager
async def lifespan(_app):
    sweep_scans()
    yield


app = FastAPI(title="Handwriting Studio", version="1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(config.WEB_DIR)), name="static")


@app.middleware("http")
async def no_store_static(request: Request, call_next):
    """Never let the browser cache the front-end.

    There is no build step and no hashed filenames, so a cached app.js silently
    runs yesterday's code -- which looks exactly like a broken feature.
    """
    response = await call_next(request)
    if request.url.path.startswith("/static") or request.url.path == "/":
        response.headers["Cache-Control"] = "no-store, must-revalidate"
    return response


MAX_UPLOAD_BYTES = 25 * 1024 * 1024


@app.middleware("http")
async def cap_multipart(request: Request, call_next):
    """Turn away an oversized upload by its declared length, before it is read."""
    if request.method == "POST" and             request.headers.get("content-type", "").startswith("multipart/"):
        try:
            declared = int(request.headers.get("content-length", "0"))
        except ValueError:
            declared = 0
        if declared > MAX_UPLOAD_BYTES + 256 * 1024:
            return JSONResponse({"detail": "That upload is larger than %d MB."
                                 % (MAX_UPLOAD_BYTES // (1024 * 1024))}, status_code=400)
    return await call_next(request)


@app.exception_handler(profiles.InvalidId)
async def invalid_id_handler(request: Request, exc: profiles.InvalidId):
    """An id this app could never have issued is simply not found."""
    return JSONResponse({"detail": "Not found"}, status_code=404)


async def read_upload(file, limit=MAX_UPLOAD_BYTES):
    """Read an uploaded file, refusing anything over `limit` bytes with a 400."""
    buf = bytearray()
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        buf += chunk
        if len(buf) > limit:
            raise HTTPException(400, "That file is larger than %d MB. Please upload a "
                                     "smaller one." % (limit // (1024 * 1024)))
    return bytes(buf)


# ------------------------------------------------------------------- helpers
def hex_to_char(h):
    try:
        return chr(int(str(h).lstrip("uU"), 16))
    except Exception:
        raise HTTPException(400, "Bad character code %r" % h)


def char_to_hex(ch):
    return "u%04x" % ord(ch)


def get_profile(pid):
    try:
        p = profiles.load(pid)
    except KeyError:
        raise HTTPException(404, "No such profile")
    # A bad value stored earlier must not break every later render.
    p["settings"] = render.sanitize_options(p["settings"], strict=False)
    return p


def decode_data_url(s):
    if not s:
        raise HTTPException(400, "Missing image data")
    if len(s) > MAX_UPLOAD_BYTES * 4 // 3 + 1024:
        raise HTTPException(400, "That image is larger than %d MB."
                            % (MAX_UPLOAD_BYTES // (1024 * 1024)))
    if "," in s and s.strip().startswith("data:"):
        s = s.split(",", 1)[1]
    try:
        return base64.b64decode(s)
    except Exception:
        raise HTTPException(400, "Image data is not valid base64")


def png_data_url(data):
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def mask_preview(mask, max_side=150):
    """Small black-on-white PNG so the UI can show what was captured."""
    a = (np.clip(mask, 0, 1) * 255).astype(np.uint8)
    img = Image.fromarray(255 - a, "L").convert("RGB")
    img.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return png_data_url(buf.getvalue())


def profile_public(p):
    """Profile with per-sample image URLs attached, ready for the UI."""
    out = json.loads(json.dumps(p))
    for ch, samples in out["chars"].items():
        for s in samples:
            s["url"] = "/api/profiles/%s/glyphs/%s/%s.png" % (p["id"], char_to_hex(ch), s["id"])
    out.update(profiles.coverage(p))
    return out


# ---------------------------------------------------------------------- pages
@app.get("/", response_class=HTMLResponse)
def index():
    """Serve the page with asset URLs versioned by file mtime.

    There is no build step, so without this the browser happily keeps running a
    stale app.js after an edit -- which is indistinguishable from a broken
    feature and wastes a lot of time before you suspect the cache.
    """
    html = (config.WEB_DIR / "index.html").read_text(encoding="utf-8")
    for asset in ("app.js", "katexglyphs.js", "style.css"):
        path = config.WEB_DIR / asset
        if path.exists():
            html = html.replace("/static/%s" % asset,
                                "/static/%s?v=%d" % (asset, int(path.stat().st_mtime)))
    return html


@app.get("/api/meta")
def meta():
    return {
        "charset": config.CHARSET,
        "groups": [{"name": n, "chars": c} for n, c in config.CHAR_GROUPS],
        "required": sorted(config.REQUIRED),
        "defaults": render.DEFAULTS,
        "pages": list(render.PAGE_PRESETS.keys()) + ["auto"],
        "papers": ["notebook", "plain", "cream", "ruled", "college", "wide",
                   "grid", "grid5", "blackboard", "transparent"],
        "sheet_pages": sheet.page_count(),
        "eruku": eruku.status(),
    }


# ------------------------------------------------------------------- profiles
class NewProfile(BaseModel):
    name: str = "Untitled"


class PatchProfile(BaseModel):
    name: str | None = None
    settings: dict | None = None


@app.get("/api/profiles")
def api_list():
    return profiles.list_all()


@app.post("/api/profiles")
def api_create(body: NewProfile):
    return profile_public(profiles.create(body.name))


@app.get("/api/profiles/{pid}")
def api_get(pid: str):
    return profile_public(get_profile(pid))


@app.patch("/api/profiles/{pid}")
def api_patch(pid: str, body: PatchProfile):
    incoming = {}
    if body.settings:
        try:
            incoming = {k: v for k, v in render.sanitize_options(body.settings).items()
                        if v is not None}
        except ValueError as e:
            raise HTTPException(400, str(e))
    with profiles.profile_lock(pid):
        p = get_profile(pid)
        if body.name:
            p["name"] = body.name.strip()[:60] or p["name"]
        p["settings"].update(incoming)
        return profile_public(profiles.save(p))


@app.delete("/api/profiles/{pid}")
def api_delete(pid: str):
    get_profile(pid)
    profiles.delete(pid)
    return {"deleted": pid}


# --------------------------------------------------------------------- glyphs
class GlyphPost(BaseModel):
    char: str
    png: str                 # data URL of the ink-only (transparent) canvas layer
    baseline_y: float
    unit: float
    replace: bool = False


@app.post("/api/profiles/{pid}/glyphs")
def api_add_glyph(pid: str, body: GlyphPost):
    get_profile(pid)
    if len(body.char) != 1:
        raise HTTPException(400, "Expected exactly one character")
    if body.unit <= 0:
        raise HTTPException(400, "unit (x-height in px) must be positive")
    try:
        mask = glyphs.rgba_png_to_mask(decode_data_url(body.png))
    except HTTPException:
        raise
    except Exception:
        # Truncated or non-image payloads must read back as a clear 400, not a
        # 500 traceback from inside PIL.
        raise HTTPException(400, "That image could not be read as a PNG.")
    if body.replace:
        for s in list(get_profile(pid)["chars"].get(body.char, [])):
            profiles.delete_sample(pid, body.char, s["id"])
    sample = profiles.add_sample(pid, body.char, mask, body.baseline_y, body.unit,
                                 source="canvas")
    if sample is None:
        raise HTTPException(400, "That canvas looks empty -- nothing to save.")
    return {"char": body.char, "sample": sample, **profiles.coverage(get_profile(pid))}


@app.get("/api/profiles/{pid}/glyphs/{chex}/{sid}.png")
def api_glyph_png(pid: str, chex: str, sid: str):
    path = profiles.glyph_path(pid, hex_to_char(chex), sid)
    if not path.exists():
        raise HTTPException(404, "No such glyph sample")
    return FileResponse(path, media_type="image/png",
                        headers={"Cache-Control": "public, max-age=31536000"})


@app.delete("/api/profiles/{pid}/glyphs/{chex}/{sid}")
def api_del_glyph(pid: str, chex: str, sid: str):
    get_profile(pid)
    if not profiles.delete_sample(pid, hex_to_char(chex), sid):
        raise HTTPException(404, "No such glyph sample")
    return {"deleted": sid, **profiles.coverage(get_profile(pid))}


# ---------------------------------------------------------------------- sheet
@app.get("/api/sheet.pdf")
def api_sheet_pdf(profile: str | None = None):
    name = ""
    if profile:
        try:
            name = profiles.load(profile)["name"]
        except KeyError:
            pass
    pdf = sheet.sheet_pdf(profile_name=name)
    return Response(pdf, media_type="application/pdf", headers={
        "Content-Disposition": 'attachment; filename="handwriting-capture-sheet.pdf"'})


@app.get("/api/sheet.png")
def api_sheet_png(page: int = 0):
    if not 0 <= page < sheet.page_count():
        raise HTTPException(404, "No such sheet page")
    img = sheet.render_page(page)
    img.thumbnail((1000, 1420), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png")


@app.post("/api/profiles/{pid}/scan")
async def api_scan(pid: str, file: UploadFile = File(...)):
    """Read an uploaded sheet photo/PDF and stage the glyphs for review."""
    get_profile(pid)
    data = await read_upload(file)
    if not data:
        raise HTTPException(400, "Empty upload")
    try:
        records, meta = sheet.scan(data, file.filename or "")
    except Exception as e:
        raise HTTPException(400, "Could not read that file: %s" % e)

    scan_id = uuid.uuid4().hex[:12]
    sdir = config.SCANS_DIR / profiles.check_id(scan_id, "scan")
    sdir.mkdir(parents=True, exist_ok=True)
    items = []
    for i, r in enumerate(records):
        m = glyphs.analyse(r["mask"], r["baseline_y"], r["unit"])
        if m is None:
            continue
        np.save(sdir / ("%03d.npy" % i), m["mask"].astype(np.float16))
        items.append({
            "key": "%03d" % i,
            "char": r["char"],
            "page": r["page"],
            "preview": mask_preview(m["mask"]),
            "w": round(m["w"], 3), "h": round(m["h"], 3),
            "ascent": round(m["ascent"], 3), "descent": round(m["descent"], 3),
            "slant": round(m["slant"], 1), "stroke": round(m["stroke"], 3),
        })
        # Store h + ascent in x-height units. The mask on disk is cropped to
        # its ink, so on commit the unit is recovered as (crop height / h).
        (sdir / ("%03d.json" % i)).write_text(json.dumps({
            "char": r["char"], "h": m["h"], "ascent": m["ascent"],
        }))
    (sdir / "meta.json").write_text(json.dumps({"pid": pid, "pages": meta}))
    return {
        "scan_id": scan_id,
        "registered": all(m["registered"] for m in meta) if meta else False,
        "pages": len(meta),
        "items": items,
    }


class CommitBody(BaseModel):
    accept: list[str]
    replace: bool = True


@app.post("/api/profiles/{pid}/scan/{scan_id}/commit")
def api_scan_commit(pid: str, scan_id: str, body: CommitBody):
    get_profile(pid)
    profiles.check_id(scan_id, "scan")
    keys = [profiles.check_id(k, "scan_key") for k in body.accept]
    sdir = config.SCANS_DIR / scan_id
    if not sdir.exists():
        raise HTTPException(404, "That scan has expired -- please upload again.")
    added, cleared = 0, set()
    for key in keys:
        npy, js = sdir / ("%s.npy" % key), sdir / ("%s.json" % key)
        if not (npy.exists() and js.exists()):
            continue
        info = json.loads(js.read_text())
        ch = info["char"]
        if body.replace and ch not in cleared:
            for s in list(get_profile(pid)["chars"].get(ch, [])):
                profiles.delete_sample(pid, ch, s["id"])
            cleared.add(ch)
        mask = np.load(npy).astype(np.float32)
        # Recover the x-height unit in this cropped mask's own pixel space:
        # h was measured in x-heights, so unit = crop_height / h. Passing
        # unit=1.0 here would silently record every width in raw pixels.
        h_u = max(1e-6, float(info["h"]))
        unit = mask.shape[0] / h_u
        if profiles.add_sample(pid, ch, mask, baseline_y=float(info["ascent"]) * unit,
                               unit=unit, source="sheet"):
            added += 1
    remove_scan_dir(sdir)
    return {"imported": added, **profiles.coverage(get_profile(pid))}


# ------------------------------------------------------------------- maths
class MathScan(BaseModel):
    text: str
    previews: bool = True
    profile: str | None = None
    engine: str = "mathtex"       # mathtex | katex -- katex validates in the browser


@app.get("/api/math/symbols")
def api_math_symbols():
    """Everything the renderer understands, for the Math tab's reference sheet."""
    from . import mathtex
    return {"groups": [
        {"name": "Structure",
         "items": [r"\frac{a}{b}", r"\sqrt{x}", r"\sqrt[3]{x}", "x^2", "x_i",
                   r"\binom{n}{k}", r"\left( \right)"]},
        {"name": "Matrices",
         "items": [r"\begin{bmatrix} a & b \\ c & d \end{bmatrix}",
                   "pmatrix", "vmatrix", "Vmatrix", "cases", "array"]},
        {"name": "Operators",
         "items": ["\\" + k for k in sorted(mathtex.BIG_OPS)]},
        {"name": "Functions",
         "items": ["\\" + k for k in mathtex.FUNCS]},
        {"name": "Greek",
         "items": ["\\" + k for k in sorted(mathtex.GREEK)]},
        {"name": "Symbols",
         "items": ["\\" + k for k in sorted(mathtex.SYMBOLS)]},
        {"name": "Accents",
         "items": ["\\" + k + "{v}" for k in sorted(mathtex.ACCENTS)]},
    ]}


class KatexLayout(BaseModel):
    """A layout measured by KaTeX in the browser."""
    latex: str = ""
    width: float
    height: float
    em: float = 64.0
    display: bool = True
    glyphs: list = []
    rules: list = []
    stretches: list = []
    boxes: list = []              # \boxed -- a border, not a character
    profile: str | None = None
    source: str = "font"          # font | profile
    hand_font: str | None = None  # a handwriting face for anything not captured
    scale: float = 1.0
    debug_save: str | None = None  # dev: also write the PNG to data/_test_out


def _math_provider(source, profile_id, hand_font=None):
    """The glyph source for the KaTeX compositor: the writer's hand, or a font.

    Returns (provider, bank). The bank comes back so the caller can report which
    characters the hand actually supplied -- the provider falls back silently,
    so without this "use my handwriting" gives no way to tell whether it did.
    """
    from .mathtex import ITALIC_FONT, MATH_FONT
    chain, bank = [], None
    if source == "profile" and profile_id:
        try:
            bank = render.GlyphBank(profiles.load(profile_id))
            chain.append(mathcomposite.ProfileProvider(bank))
        except Exception:
            bank = None
    paths = mathcomposite.hand_font_paths(hand_font) if hand_font else None
    if paths:
        chain.append(mathcomposite.FontProvider(*paths, name="hand:" + hand_font,
                                                  match_xheight=True))
    # Last resort, and the only one guaranteed to have every symbol: the maths
    # font. Handwriting faces vary -- Ink Free has no radical or summation.
    chain.append(mathcomposite.FontProvider(MATH_FONT, ITALIC_FONT, name="math"))
    return mathcomposite.CachedProvider(mathcomposite.ChainProvider(chain)), bank


def _hand_report(layouts, bank, provider=None):
    """Which characters came from the writer's own hand, and which did not."""
    used = set()
    for l in layouts:
        for g in l.get("glyphs", []):
            if g.get("char"):
                used.add(g["char"])
        for s in l.get("stretches", []):
            used.add(s.get("char", ""))
    # The chain knows which source won for each character, so ask it rather
    # than re-deriving the rule in two places.
    inner = getattr(provider, "inner", provider)
    if not hasattr(inner, "source_of"):
        return {}
    by = {}
    for c in sorted(used):
        if c:
            by.setdefault(inner.source_of(c) or "none", []).append(c)
    return {"sources": {k: "".join(v) for k, v in by.items()},
            "from_profile": "".join(by.get("profile", [])),
            "from_font": "".join(c for k, v in by.items()
                                 if k != "profile" for c in v)}


MAX_LAYOUT_DIM = 6000        # px, width or height of one measured equation
MAX_FONT_SIZE = 400
MAX_GLYPHS = 4000            # per layout (also the cap for rules, boxes, stretches)
MAX_LAYOUTS = 200            # per sheet
MAX_COORD = 1_000_000


def _debug_enabled():
    return os.environ.get("HW_DEBUG") == "1"


def _bad_layout(msg):
    return HTTPException(400, msg)


def _check_number(v, what, lo=-MAX_COORD, hi=MAX_COORD):
    if isinstance(v, bool) or not isinstance(v, (int, float)) \
            or not math.isfinite(v) or not lo <= v <= hi:
        raise _bad_layout("The equation layout has an invalid %s." % what)


def _check_layout(l):
    """Refuse a layout that would ask for an absurd canvas or font. Mutates `em`
    into a sane range; everything else is rejected with a 400, not clamped."""
    _check_number(l.width, "width", 0, MAX_LAYOUT_DIM)
    _check_number(l.height, "height", 0, MAX_LAYOUT_DIM)
    if not math.isfinite(l.em):
        raise _bad_layout("The equation layout has an invalid em size.")
    l.em = max(16.0, min(256.0, l.em))
    for name in ("glyphs", "rules", "stretches", "boxes"):
        items = getattr(l, name)
        if len(items) > MAX_GLYPHS:
            raise _bad_layout("That equation has too many parts (%d %s; the limit is %d)."
                              % (len(items), name, MAX_GLYPHS))
        for it in items:
            if not isinstance(it, dict):
                raise _bad_layout("The equation layout is malformed.")
            for k, v in it.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    _check_number(v, k)
            if name == "glyphs":
                if not isinstance(it.get("char"), str):
                    raise _bad_layout("The equation layout is malformed.")
                _check_number(it.get("fontSize"), "font size", 0, MAX_FONT_SIZE)
                _check_number(it.get("x"), "x position")
            elif name in ("stretches", "boxes"):
                for k in ("x", "y", "w", "h"):
                    _check_number(it.get(k), k)
            else:
                for k in ("x", "y", "w"):
                    _check_number(it.get(k), k)
            if name != "glyphs":
                for k in ("w", "h"):
                    if isinstance(it.get(k), (int, float)) and it[k] > MAX_LAYOUT_DIM:
                        raise _bad_layout("A part of that equation is too large.")


@app.post("/api/math/composite")
def api_math_composite(body: KatexLayout):
    """Draw handwriting glyphs at the positions KaTeX computed."""
    _check_layout(body)
    provider, bank = _math_provider(body.source, body.profile, body.hand_font)
    layout = body.model_dump()
    scale = max(0.2, min(3.0, body.scale))
    scale = max(0.2, min(scale, MAX_LAYOUT_DIM / max(1.0, body.width, body.height)))
    try:
        img, report = mathcomposite.composite(layout, provider,
                                              paper=(255, 255, 255), scale=scale)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except (KeyError, TypeError):
        raise HTTPException(400, "The equation layout is malformed.")
    report.update(_hand_report([layout], bank, provider))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    if body.debug_save and _debug_enabled():
        out = config.DATA_DIR / "_test_out"
        out.mkdir(parents=True, exist_ok=True)
        safe = "".join(c for c in body.debug_save if c.isalnum() or c in "-_")[:40]
        (out / ("katex_%s.png" % safe)).write_bytes(buf.getvalue())
    return {"image": png_data_url(buf.getvalue()), **report}


class KatexSheet(BaseModel):
    """Several measured equations, to be written onto one page of paper."""
    layouts: list[KatexLayout] = []
    paper: str = "notebook"
    page: str = "a4"
    ink: str | None = None
    em_px: float = mathcomposite.EM_PX
    profile: str | None = None
    source: str = "font"          # font | profile
    hand_font: str | None = None  # a handwriting face for anything not captured
    snap: bool = True             # sit equations on the paper's own rules
    debug_save: str | None = None  # dev: also write the PNGs to data/_test_out


@app.post("/api/math/sheet")
def api_math_sheet(body: KatexSheet):
    """The whole set of equations, written out on one sheet.

    The per-equation previews answer "is this symbol right?"; this answers
    "what will the page look like?", which is the only question that matters
    once the maths checks out.
    """
    if len(body.layouts) > MAX_LAYOUTS:
        raise HTTPException(400, "Too many equations for one sheet (%d; the limit is %d)."
                            % (len(body.layouts), MAX_LAYOUTS))
    for l in body.layouts:
        _check_layout(l)
    if not math.isfinite(body.em_px):
        raise HTTPException(400, "Invalid em size.")
    provider, bank = _math_provider(body.source, body.profile, body.hand_font)
    layouts = [l.model_dump() for l in body.layouts]
    try:
        pages, report = mathcomposite.compose_page(
            layouts, provider, paper=body.paper, page=body.page, ink=body.ink,
            em_px=max(16.0, min(120.0, body.em_px)), snap=body.snap)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except (KeyError, TypeError):
        raise HTTPException(400, "The equation layout is malformed.")
    report.update(_hand_report(layouts, bank, provider))
    blobs = [render.to_png(p) for p in pages]
    if body.debug_save and _debug_enabled():
        out = config.DATA_DIR / "_test_out"
        out.mkdir(parents=True, exist_ok=True)
        safe = "".join(c for c in body.debug_save if c.isalnum() or c in "-_")[:40]
        for i, b in enumerate(blobs):
            (out / ("sheet_%s_%d.png" % (safe, i))).write_bytes(b)
    return {
        "images": [png_data_url(b) for b in blobs],
        **report,
    }


@app.post("/api/math/scan")
def api_math_scan(body: MathScan):
    """Check every equation in the text BEFORE any page is drawn.

    A missing letter in prose is obvious; a dropped minus sign in an eigenvalue
    problem is not. So unsupported commands, unbalanced braces and unclosed
    environments are reported up front rather than rendered as nonsense.
    """
    bank = None
    if body.profile:
        try:
            bank = render.GlyphBank(profiles.load(body.profile))
        except Exception:
            bank = None
    katex = body.engine == "katex"
    report = mathscan.scan(body.text or "", bank=bank, validate=not katex)
    if body.previews and not katex:
        for seg in report["segments"][:24]:
            try:
                img, base, rep = mathlayout.render_latex(seg["latex"], size=44, bank=bank)
                inv = Image.eval(img.convert("L"), lambda v: 255 - v).convert("RGB")
                buf = io.BytesIO()
                inv.save(buf, format="PNG")
                seg["preview"] = png_data_url(buf.getvalue())
                seg["unsupported"] = rep["unsupported"]
            except Exception as e:
                seg["error"] = str(e)[:140]
    return report


# --------------------------------------------------------- document import
@app.post("/api/import")
async def api_import(file: UploadFile = File(...)):
    """Extract plain text from .txt/.md/.docx/.pdf so it can be handwritten."""
    data = await read_upload(file)
    try:
        text, meta = docimport.extract(data, file.filename or "")
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(400, "Could not read that document: %s" % e)
    return {"text": text, **meta, "filename": file.filename}


# ---------------------------------------------------- Eruku style references
@app.get("/api/eruku/status")
def api_eruku_status():
    return eruku.status()


def _score_info(img):
    """verdict/score/summary for a prepared style image, the same trio the
    upload route stores. Empty if the analyser cannot read it, so a caller
    merging this into stored info keeps what was there rather than zeroing it."""
    try:
        analysis = eruku.analyse_style(img)
        return {"verdict": analysis["verdict"],
                "score": eruku.score_style(analysis),
                "summary": analysis["summary"]}
    except Exception:
        return {}


def _analysis_payload(source):
    """Shared shape for both analyse endpoints."""
    r = eruku.analyse_style(source)
    buf = io.BytesIO()
    r["strip"].save(buf, format="PNG")
    return {
        "verdict": r["verdict"],
        "summary": r["summary"],
        "checks": r["checks"],
        "findings": [{"kind": k, "text": t} for k, t in r["findings"]],
        "metrics": r["metrics"],
        "raw_metrics": r["raw_metrics"],
        "info": r["info"],
        "strip": png_data_url(buf.getvalue()),
        "strip_size": list(r["strip"].size),
    }


@app.post("/api/eruku/analyse")
async def api_eruku_analyse(file: UploadFile = File(...)):
    """Run an image through every Eruku style check without storing anything."""
    data = await read_upload(file)
    if not data:
        raise HTTPException(400, "That file was empty.")
    try:
        pages = sheet.load_pages(data, file.filename or "", max_pages=1)
        import cv2
        source = Image.fromarray(cv2.cvtColor(pages[0], cv2.COLOR_BGR2RGB))
    except Exception as e:
        raise HTTPException(400, "Could not read that file as an image or PDF: %s" % e)
    source.thumbnail((1600, 1600), Image.LANCZOS)
    return _analysis_payload(source)


class AutoFix(BaseModel):
    allow_weight_change: bool = False   # the one step that alters the writing
    verify: bool = False                # spend one render to find out for real
    apply: bool = True                  # save the result over the stored strip


@app.post("/api/profiles/{pid}/style/{ref_id}/autofix")
def api_style_autofix(pid: str, ref_id: str, body: AutoFix):
    """Repair a style reference for Eruku without rewriting the handwriting."""
    get_profile(pid)
    src_path = profiles.style_src_path(pid, ref_id)
    if not src_path.exists():
        raise HTTPException(400, "The original image was not kept for this reference.")
    source = Image.open(src_path)
    r = eruku.autofix_style(source, allow_weight_change=body.allow_weight_change)

    buf = io.BytesIO()
    r["strip"].save(buf, format="PNG")
    payload = {
        "steps": r["steps"],
        "remaining": r["remaining"],
        "meets_checklist": r["meets_checklist"],
        "handwriting_altered": r["handwriting_altered"],
        "before": {k: round(v, 4) for k, v in r["before"].items()},
        "after": {k: round(v, 4) for k, v in r["after"].items()},
        "strip": png_data_url(buf.getvalue()),
        "strip_size": list(r["strip"].size),
        "applied": False,
        "verified": None,
    }
    if body.verify:
        try:
            _, rep = eruku.verify_style(r["strip"])
            payload["verified"] = rep
        except eruku.ErukuError as e:
            payload["verified"] = {"outcome": "error", "error": str(e)}

    if body.apply:
        info = dict(r["info"])
        info["source_size"] = list(source.size)
        info["autofixed"] = True
        info["handwriting_altered"] = r["handwriting_altered"]
        info.update(_score_info(r["strip"]))
        profiles.update_style_ref(pid, ref_id, png_bytes=buf.getvalue(), info=info)
        payload["applied"] = True
    return payload


@app.get("/api/profiles/{pid}/style/{ref_id}/analysis")
def api_style_analysis(pid: str, ref_id: str):
    """Analyse a style reference already stored on a profile."""
    get_profile(pid)
    src = profiles.style_src_path(pid, ref_id)
    if not src.exists():
        raise HTTPException(400, "The original image was not kept for this reference.")
    return _analysis_payload(Image.open(src))


@app.post("/api/eruku/cancel/{job}")
def api_eruku_cancel(job: str):
    """Stop a running render. Takes effect after the line in flight finishes."""
    return {"cancelled": eruku.cancel_job(job), "job": job}


@app.get("/api/eruku/progress/{job}")
def api_eruku_progress(job: str):
    """Where a running render has got to. Polled while the wait animation plays."""
    return eruku.get_progress(job)


@app.post("/api/profiles/{pid}/style")
async def api_add_style(pid: str, file: UploadFile = File(...),
                        label: str = Form(""), transcription: str = Form("")):
    """Store a handwriting photo as an Eruku style reference.

    The upload is always kept, even when no clean line is found -- the UI shows
    the original and lets you pick a different line, which is far more useful
    than refusing the file and leaving you with nothing to look at.
    """
    get_profile(pid)
    data = await read_upload(file)
    if not data:
        raise HTTPException(400, "That file was empty.")
    try:
        pages = sheet.load_pages(data, file.filename or "", max_pages=1)
        import cv2
        rgb = cv2.cvtColor(pages[0], cv2.COLOR_BGR2RGB)
        source = Image.fromarray(rgb)
    except Exception as e:
        raise HTTPException(400, "Could not read that file as an image or PDF: %s" % e)

    # Bound the stored copy first, then detect lines on THAT. The viewer draws
    # candidate boxes over this same image, so both must share one coordinate
    # space -- detecting on the full-size original would misplace every box.
    view = source.copy()
    view.thumbnail((1600, 1600), Image.LANCZOS)
    view = view.convert("RGB")
    sbuf = io.BytesIO()
    view.save(sbuf, format="PNG", optimize=True)

    prepared, info = eruku.prepare_style(view, return_info=True)
    info["source_size"] = [view.width, view.height]

    # Gate on the analyser: an outright failure is never stored, so a profile
    # cannot fill up with references that can only ever render badly. "warn" is
    # kept -- a real note scored warn on line length and still rendered fine.
    analysis = eruku.analyse_style(view)
    info["verdict"] = analysis["verdict"]
    info["score"] = eruku.score_style(analysis)
    info["summary"] = analysis["summary"]
    if analysis["verdict"] == "fail":
        raise HTTPException(400, "Not saved — %s Open it on the Eruku tab to pick a "
                                 "different line, or upload a clearer photo."
                                 % analysis["summary"])

    buf = io.BytesIO()
    prepared.save(buf, format="PNG")
    ref = profiles.add_style_ref(pid, buf.getvalue(),
                                 label or (file.filename or "Style reference"),
                                 transcription, src_bytes=sbuf.getvalue(), info=info)
    warning = None
    if info.get("verdict") == "warn":
        warning = analysis["summary"]
    return {"ref": ref, "size": list(prepared.size), "info": info,
            "verdict": info["verdict"], "score": info["score"], "warning": warning}


class BoardPost(BaseModel):
    png: str                    # data URL of the whiteboard canvas
    label: str = "Whiteboard"


@app.post("/api/profiles/{pid}/style/whiteboard")
def api_style_whiteboard(pid: str, body: BoardPost):
    """Turn whiteboard writing into a style reference.

    The board is multi-line because that is natural to write on, but Eruku
    copies style from ONE line -- so the lines are joined end to end into a
    single long strip. Nothing written is discarded, and a longer line is the
    best case for the model rather than a compromise.

    No analyser gate here: the board's ruling and preset pen already produce
    writing that meets the requirements.
    """
    get_profile(pid)
    try:
        img = Image.open(io.BytesIO(decode_data_url(body.png)))
    except Exception:
        raise HTTPException(400, "The whiteboard image could not be read.")
    if img.mode == "RGBA":                     # flatten onto white paper
        flat = Image.new("RGB", img.size, "white")
        flat.paste(img, (0, 0), img)
        img = flat
    strip, n_lines = eruku.stitch_board(img.convert("RGB"))
    if not n_lines:
        raise HTTPException(400, "The whiteboard looks empty — write a sentence first.")

    prepared, info = eruku.prepare_style(strip, return_info=True)
    info["source_size"] = [strip.width, strip.height]
    info["from_whiteboard"] = True
    info["lines_joined"] = n_lines
    analysis = eruku.analyse_style(strip)
    info["verdict"] = analysis["verdict"]
    info["score"] = eruku.score_style(analysis)
    info["summary"] = analysis["summary"]

    sbuf, buf = io.BytesIO(), io.BytesIO()
    strip.save(sbuf, format="PNG")
    prepared.save(buf, format="PNG")
    ref = profiles.add_style_ref(pid, buf.getvalue(), body.label, "",
                                 src_bytes=sbuf.getvalue(), info=info)
    return {"ref": ref, "size": list(prepared.size), "lines_joined": n_lines,
            "verdict": info["verdict"], "score": info["score"],
            "summary": info["summary"]}


@app.get("/api/profiles/{pid}/style/{ref_id}/source.png")
def api_style_source(pid: str, ref_id: str):
    """The original upload, for the viewer."""
    path = profiles.style_src_path(pid, ref_id)
    if not path.exists():
        raise HTTPException(404, "No stored original for this reference")
    return FileResponse(path, media_type="image/png")


class PickLine(BaseModel):
    index: int                      # zero-based, as listed in info["candidates"]


@app.post("/api/profiles/{pid}/style/{ref_id}/line")
def api_style_pick_line(pid: str, ref_id: str, body: PickLine):
    """Re-crop this reference to a different line of the original upload."""
    get_profile(pid)
    src = profiles.style_src_path(pid, ref_id)
    if not src.exists():
        raise HTTPException(400, "The original image was not kept for this reference. "
                                 "Upload it again to choose a line.")
    prepared, info = eruku.prepare_style(Image.open(src), return_info=True,
                                         pick=body.index)
    buf = io.BytesIO()
    prepared.save(buf, format="PNG")
    info.update(_score_info(prepared))
    ref = profiles.update_style_ref(pid, ref_id, png_bytes=buf.getvalue(), info=info)
    if ref is None:
        raise HTTPException(404, "No such style reference")
    return {"ref": ref, "size": list(prepared.size), "info": info}


@app.post("/api/profiles/{pid}/style/from-glyphs")
def api_style_from_glyphs(pid: str):
    """Build a style reference from the letters already captured in this profile.

    Lets someone who has only used the canvas try Eruku without photographing
    anything -- the strip is their own handwriting, just composed by the glyph
    engine.
    """
    p = get_profile(pid)
    if not p["chars"]:
        raise HTTPException(400, "Capture some letters first, or upload a photo instead.")
    line = "the quick brown fox jumps over the lazy dog"
    result = render.render(p, line, page="auto", width=2000, margin=20,
                           x_height=40, paper="plain", jitter_rotation=1.0, seed=7)
    prepared = eruku.prepare_style(result["pages"][0])
    buf = io.BytesIO()
    prepared.save(buf, format="PNG")
    ref = profiles.add_style_ref(pid, buf.getvalue(), "From my captured letters", line)
    return {"ref": ref, "size": list(prepared.size)}


@app.get("/api/profiles/{pid}/style/{ref_id}.png")
def api_style_png(pid: str, ref_id: str):
    path = profiles.style_ref_path(pid, ref_id)
    if not path.exists():
        raise HTTPException(404, "No such style reference")
    return FileResponse(path, media_type="image/png")


@app.delete("/api/profiles/{pid}/style/{ref_id}")
def api_del_style(pid: str, ref_id: str):
    get_profile(pid)
    if not profiles.delete_style_ref(pid, ref_id):
        raise HTTPException(404, "No such style reference")
    return {"deleted": ref_id}


# --------------------------------------------------------------------- render
class RenderMath(BaseModel):
    """One equation the browser already measured with KaTeX."""
    display: bool = False
    latex: str = Field("", max_length=5000)
    layout: KatexLayout


class RenderBody(BaseModel):
    text: str = ""
    format: str = "json"          # json | png | pdf
    x_height: float | None = None
    tracking: float | None = None
    word_space: float | None = None
    line_height: float | None = None
    jitter_baseline: float | None = None
    jitter_rotation: float | None = None
    jitter_scale: float | None = None
    ink: str | None = None
    paper: str | None = None
    page: str | None = None
    width: int | None = None
    margin: int | None = None
    seed: int | None = None
    save_settings: bool = False
    engine: str = "glyph"              # glyph | eruku
    style_ref: str | None = None       # which stored style image Eruku should copy
    use_transcription: bool = False    # see eruku.py: this can cause echo artifacts
    job: str | None = None             # lets the browser poll live progress
    # Equations: `text` holds chr(0xE000 + i) where math[i] belongs.
    math: list[RenderMath] | None = None
    math_font: str | None = None       # handwriting face for equations
    math_use_profile: bool = False     # try the profile's own glyphs first


def _check_render_math(body):
    """Validate the equations sent with a render; return them as plain dicts.

    Returns None when the request has no `math` field (the old, API-caller
    path). Every placeholder in the text must have an entry, and every layout
    passes the same limits as the Math tab.
    """
    if body.math is None:
        return None
    if len(body.math) > mathdoc.MAX_KATEX_EQUATIONS:
        raise HTTPException(400, "That text has %d equations; one render takes at most %d. "
                                 "Please split it into parts."
                                 % (len(body.math), mathdoc.MAX_KATEX_EQUATIONS))
    for m in body.math:
        _check_layout(m.layout)
    for cp in mathdoc.has_placeholders(body.text):
        if cp - mathdoc.PUA >= len(body.math):
            raise HTTPException(400, "The text refers to equation %d but only %d were sent."
                                % (cp - mathdoc.PUA + 1, len(body.math)))
    return [{"display": m.display, "latex": m.latex, "layout": m.layout.model_dump()}
            for m in body.math]


@app.post("/api/profiles/{pid}/render")
def api_render(pid: str, body: RenderBody):
    p = get_profile(pid)
    if len(body.text) > render.MAX_TEXT_CHARS:
        raise HTTPException(400, "That text is %d characters; one render takes at most "
                                 "%d. Please split it into parts and render each."
                                 % (len(body.text), render.MAX_TEXT_CHARS))
    maths = _check_render_math(body)
    opts = body.model_dump(exclude={"text", "format", "save_settings", "engine",
                                    "style_ref", "use_transcription", "job",
                                    "math", "math_font", "math_use_profile"})
    try:
        opts = render.sanitize_options(opts)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if body.save_settings:
        with profiles.profile_lock(pid):
            p = get_profile(pid)
            p["settings"].update({k: v for k, v in opts.items()
                                  if v is not None and k in render.DEFAULTS})
            profiles.save(p)

    extra = {}
    if body.engine == "eruku":
        refs = p.get("style_refs") or []
        if not refs:
            raise HTTPException(400, "Eruku needs a style reference. Upload a photo of "
                                     "your handwriting, or build one from your captured letters.")
        # Highest analyser score wins unless one was named explicitly.
        best = max(refs, key=lambda r: (r.get("info") or {}).get("score", 0))
        ref = next((r for r in refs if r["id"] == body.style_ref), best)
        path = profiles.style_ref_path(pid, ref["id"])
        if not path.exists():
            raise HTTPException(400, "That style reference image is missing from disk.")
        try:
            result = eruku.render(p, body.text, path,
                                  style_text=(ref.get("transcription") if body.use_transcription else ""),
                                  job=body.job, math=maths,
                                  math_font=body.math_font or None,
                                  math_use_profile=body.math_use_profile, **opts)
        except eruku.ErukuError as e:
            # Engine problems are reported as engine problems -- the glyph
            # renderer stays available, so this must never look like an outage.
            raise HTTPException(502, str(e))
        extra = {
            "engine": "eruku",
            "style_ref": ref["id"],
            "failed_lines": result["failed"],
            "cancelled": result["cancelled"],
            "cached_lines": result["cached_lines"],
            "seconds": result["seconds"],
            "truncated": result["truncated"],
            "reports": result["reports"],
            "math": result["math"],
            "units_done": result["units_done"],
            "words_placed": result["words_placed"],
            "words_dropped": result["words_dropped"],
            "equations_dropped": result["equations_dropped"],
            "whole_units": result["whole_units"],
        }
    else:
        if not p["chars"]:
            raise HTTPException(400, "This profile has no glyphs yet -- capture some first.")
        try:
            result = render.render(p, body.text, math=maths,
                                   math_font=body.math_font or None,
                                   math_use_profile=body.math_use_profile, **opts)
        except Exception as e:
            raise HTTPException(500, "Render failed: %s" % e)
        extra = {"engine": "glyph", "math": result.get("math", [])}

    if body.format == "pdf":
        return Response(render.to_pdf(result["pages"]), media_type="application/pdf",
                        headers={"Content-Disposition": 'attachment; filename="handwriting.pdf"'})
    if body.format == "png":
        return Response(render.to_png(result["pages"][0]), media_type="image/png",
                        headers={"Content-Disposition": 'attachment; filename="handwriting.png"'})
    return {
        "missing": result["missing"],
        "substituted": result["substituted"],
        "lines": result["lines"],
        "page_count": len(result["pages"]),
        "previews": [png_data_url(render.to_png(pg)) for pg in result["pages"][:4]],
        **extra,
    }


# ------------------------------------------------- free-form style analysis
@app.post("/api/analyse")
async def api_analyse(file: UploadFile = File(...)):
    """Style metrics from ANY handwriting photo -- no per-letter labelling.

    Deliberately does not guess which letter each blob is: that needs handwriting
    OCR and gets it wrong often enough to poison a profile. What it does measure
    is reliable -- slant, pen width, letter size and spacing.
    """
    data = await read_upload(file)
    if not data:
        raise HTTPException(400, "Empty upload")
    try:
        pages = sheet.load_pages(data, file.filename or "", max_pages=1)
    except Exception as e:
        raise HTTPException(400, "Could not read that file: %s" % e)

    import cv2
    gray = sheet.ink_channel(pages[0])
    gray = cv2.resize(gray, None, fx=min(1.0, 1600 / gray.shape[1]),
                      fy=min(1.0, 1600 / gray.shape[1]), interpolation=cv2.INTER_AREA)
    white = float(np.percentile(gray, 92))
    dark = float(np.percentile(gray, 2))
    if white - dark < 40:
        raise HTTPException(400, "That image has almost no visible ink.")
    t = white - 0.45 * (white - dark)
    mask = np.clip((t - gray.astype(np.float32)) / max(1.0, (t - dark) * 0.6), 0, 1)

    binary = (mask > 0.4).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    if n <= 1 or areas.size == 0:
        raise HTTPException(400, "No handwriting found in that image.")
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= max(20, areas.max() * 0.01)]
    heights = [float(stats[i, cv2.CC_STAT_HEIGHT]) for i in keep]
    widths = [float(stats[i, cv2.CC_STAT_WIDTH]) for i in keep]
    x_height = float(np.median(heights)) if heights else 0.0
    stroke = glyphs.stroke_width(mask)
    return {
        "components": len(keep),
        "slant_deg": round(glyphs.estimate_slant(mask), 1),
        "stroke_px": round(stroke, 2),
        "x_height_px": round(x_height, 1),
        "stroke_u": round(stroke / x_height, 3) if x_height else None,
        "mean_width_u": round(float(np.median(widths)) / x_height, 3) if x_height else None,
        "ink_coverage": round(float(binary.mean()), 4),
        "note": ("Style metrics only. To build a renderable profile, capture "
                 "letters on the canvas or fill in a capture sheet."),
        "preview": mask_preview(mask, 420),
    }


@app.exception_handler(HTTPException)
def http_err(request: Request, exc: HTTPException):
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)
