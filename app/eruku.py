"""Eruku render engine -- styled handwriting generation via the hosted Space.

Eruku (WACV 2026, https://huggingface.co/blowing-up-groundhogs/eruku) is a
*generation* model, not an analysis model. Given a style reference image plus
text, it produces an image of that text in that style. It never yields a stored,
editable set of letterforms -- so here it is a second RENDER ENGINE sitting
beside the glyph renderer, not a replacement for capture and storage.

Everything learned from probing the live Space is encoded below:

* The endpoint is /generate_handwriting(style_image: filepath, style_text: str,
  gen_text: str) and returns (image_path, status_string).
* Output is a single ~64px-tall strip. Multi-line text means one call per line,
  composed onto a page here.
* Healthy output runs ~15-16 px per character. A degenerate run balloons to
  100+ px/char, echoing the style text and fading out -- so output is checked
  before it is ever shown.
* Passing `style_text` triggered exactly that degenerate echo in testing, while
  an empty style_text was healthy every time. Transcription is therefore OFF by
  default, matching the model's own "works without transcription" claim.
* ZeroGPU quota is small and anonymous quota is tiny. A token is effectively
  required, and results are cached so repeat renders cost nothing.
"""
import hashlib
import io
import os
import threading
import time

import numpy as np
from pathlib import Path
from PIL import Image, ImageFilter, ImageOps

from . import config, render as glyph_render

SPACE = os.environ.get("ERUKU_SPACE", "carminezacc/eruku")
MODEL_ID = os.environ.get("ERUKU_MODEL", "blowing-up-groundhogs/eruku")
# auto -> run locally when a usable GPU build of torch is present, else the Space.
BACKEND = os.environ.get("ERUKU_BACKEND", "auto").lower()
DTYPE = os.environ.get("ERUKU_DTYPE", "auto").lower()
API_NAME = "/generate_handwriting"
CACHE_DIR = config.DATA_DIR / "eruku_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

STRIP_H = 64                # height the model emits
XHEIGHT_IN_STRIP = 20.0     # approx x-height within that strip, for scaling
PX_PER_CHAR = 15.5          # measured on healthy output
MAX_LINES = int(os.environ.get("ERUKU_MAX_LINES", "12"))
MIN_CHARS = 18              # below this the model tends to smear a line

# Generation bounds. The model emits one token per 8 px of strip width
# (modeling_eruku.py generate(): one latent column-group per pass of the loop,
# VAE stride 8; measured 149 tokens -> 1165 px, 104 tokens -> 801 px) and stops
# only when it predicts its EOG token (line ~276) -- otherwise it runs to
# max_new_tokens. Natural length is style dependent: 15.5 px/char on the
# reference PX_PER_CHAR came from, 27 px/char on a wider hand (profile
# c1c15dd1fafe). inspect_output rejects anything >= 40 px/char, so the cap sits
# at PX_PER_CHAR * TOKEN_MARGIN (~40 px/char): a line that needs more is
# already a failure. Runaways seen: "Goodbye" never hit EOG in 400 tokens.
PX_PER_TOKEN = 8
TOKEN_MARGIN = 2.6
TOKEN_SLACK = 16
TOKEN_FLOOR = 48
TOKEN_CEIL = 512
# Warm speed measured at ~0.08-0.2 s/token on an RTX 4050 (fp32); this budget
# is generous for that but bounds a runaway to about a minute or two. The first
# generation after load pays one-off warm-up (15 s up to ~2 min).
TIME_BASE_S = 30.0
TIME_PER_TOKEN_S = 0.15
TIME_FIRST_CALL_S = 120.0
_warmed = False

# Live progress for the UI. Generation is a long blocking call, so the render
# publishes where it is and the browser polls it -- the animation shown while
# waiting reflects real state instead of a decorative loop.
PROGRESS = {}
_progress_lock = threading.Lock()

_client = None
_client_lock = threading.Lock()
_model = None
_model_lock = threading.Lock()


def torch_info():
    """What local hardware is actually usable, without importing torch twice."""
    try:
        import torch
    except ImportError:
        return {"torch": None, "cuda": False, "gpu": None, "vram_gb": 0.0}
    cuda = bool(torch.cuda.is_available())
    gpu, vram = None, 0.0
    if cuda:
        try:
            gpu = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        except Exception:
            pass
    return {"torch": torch.__version__, "cuda": cuda, "gpu": gpu, "vram_gb": round(vram, 1)}


def active_backend():
    """Resolve 'auto' to whichever backend can actually serve a request."""
    if BACKEND in ("local", "space"):
        return BACKEND
    return "local" if torch_info()["cuda"] else "space"


def token():
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN") or None


def status():
    """What the UI needs to know before offering this engine."""
    try:
        import gradio_client  # noqa: F401
        client_ok = True
    except ImportError:
        client_ok = False
    ti = torch_info()
    backend = active_backend()
    local_ready = ti["cuda"] and _weights_present()

    if backend == "local":
        note = ("Running locally on %s — no token, no quota." % ti["gpu"]
                if local_ready else
                "Local backend selected; weights download on first use (~3 GB)."
                if ti["cuda"] else
                "Local backend selected but no CUDA GPU is visible to torch.")
    else:
        note = ("Using the hosted Space." if token() else
                "No HF_TOKEN set — anonymous ZeroGPU quota is only a few minutes "
                "per day and runs out fast. Set HF_TOKEN, or run locally.")
    return {
        "installed": client_ok or ti["cuda"],
        "backend": backend,
        "space": SPACE,
        "model": MODEL_ID,
        "has_token": bool(token()),
        "gpu": ti["gpu"],
        "vram_gb": ti["vram_gb"],
        "torch": ti["torch"],
        "weights_present": _weights_present(),
        "max_lines": MAX_LINES,
        "ready": local_ready if backend == "local" else client_ok,
        "note": note,
    }


# Everything a local run pulls from the Hub, so we can tell when it is safe to
# go fully offline. The T5 entry is a config only -- Eruku builds its backbone
# from that config and takes the actual weights from its own checkpoint.
_REQUIRED_CACHE = [
    (None, "pytorch_model.bin"),                    # None -> MODEL_ID
    ("blowing-up-groundhogs/emuru_vae", "config.json"),
    ("google/byt5-small", "tokenizer_config.json"),
    ("google-t5/t5-large", "config.json"),
]


def _weights_present():
    """True once everything is cached, so nothing large downloads mid-render."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    for repo, fname in _REQUIRED_CACHE:
        if not isinstance(try_to_load_from_cache(repo or MODEL_ID, fname), str):
            return False
    return True


def set_progress(job, **fields):
    if not job:
        return
    with _progress_lock:
        cur = PROGRESS.setdefault(job, {"started": time.time()})
        cur.update(fields)
        cur["t"] = time.time()
        if len(PROGRESS) > 40:                 # never grow without bound
            for k in sorted(PROGRESS, key=lambda k: PROGRESS[k].get("t", 0))[:20]:
                PROGRESS.pop(k, None)


def cancel_job(job):
    """Ask a running render to stop.

    Checked between lines and, on the local backend, between tokens of the line
    in flight (see _StopGuard), so Stop lands within a fraction of a second.
    Lines that completed are still returned rather than thrown away.
    """
    if not job:
        return False
    with _progress_lock:
        if job not in PROGRESS:
            return False
        PROGRESS[job]["cancel"] = True
        return True


def is_cancelled(job):
    if not job:
        return False
    with _progress_lock:
        return bool((PROGRESS.get(job) or {}).get("cancel"))


def get_progress(job):
    with _progress_lock:
        p = dict(PROGRESS.get(job) or {})
    if p:
        p["elapsed"] = round(time.time() - p.get("started", time.time()), 1)
    return p


class ErukuError(RuntimeError):
    pass


def get_client():
    global _client
    with _client_lock:
        if _client is None:
            try:
                from gradio_client import Client
            except ImportError:
                raise ErukuError("gradio_client is not installed. Run: pip install gradio_client")
            try:
                _client = Client(SPACE, token=token(), verbose=False)
            except Exception as e:
                raise ErukuError("Could not reach the Eruku Space (%s): %s" % (SPACE, e))
        return _client


def reset_client():
    global _client
    with _client_lock:
        _client = None


def _resolve_dtype(vram_gb):
    """fp32 unless the card is genuinely too small.

    Measured on an RTX 4050 (6 GB): fp32 generates a line in 14.9s, autocast
    fp16 in 160-179s -- 11x SLOWER. Generation is hundreds of tiny sequential
    steps, so per-op cast overhead dominates and tensor cores never pay off at
    this batch size. fp32 peaks at 2.8 GB, so it fits any 4 GB+ card; fp16 is
    kept only as a last resort for smaller ones.
    """
    if DTYPE in ("float32", "fp32"):
        return "float32"
    if DTYPE in ("float16", "fp16", "half"):
        return "float16"
    return "float32" if vram_gb >= 4.0 else "float16"


def load_local(force_dtype=None):
    """Load the weights once and keep them resident. First call downloads ~3 GB."""
    global _model
    with _model_lock:
        if _model is not None and not force_dtype:
            return _model
        try:
            import torch
            from transformers import AutoModel
        except ImportError as e:
            raise ErukuError("Local backend needs torch + transformers: %s" % e)

        # Cached already? Then never touch the network. Hub HEAD requests can
        # hang for minutes on a flaky connection even when nothing needs
        # downloading, which defeats the point of running locally.
        if _weights_present():
            os.environ.setdefault("HF_HUB_OFFLINE", "1")

        ti = torch_info()
        if not ti["cuda"]:
            raise ErukuError(
                "No CUDA GPU visible to torch (installed build: %s). Install a CUDA "
                "build of torch, or set ERUKU_BACKEND=space." % ti["torch"])
        dtype_name = force_dtype or _resolve_dtype(ti["vram_gb"])
        dtype = torch.float16 if dtype_name == "float16" else torch.float32
        try:
            model = AutoModel.from_pretrained(MODEL_ID, trust_remote_code=True,
                                              token=token())
            model.eval()
            model.to(device="cuda", dtype=dtype)
        except Exception as e:
            if "out of memory" in str(e).lower() and dtype_name == "float32":
                torch.cuda.empty_cache()
                return load_local(force_dtype="float16")
            raise _friendly(e)
        _model = {"model": model, "dtype": dtype_name, "device": "cuda", "gpu": ti["gpu"]}
        return _model


def unload_local():
    global _model
    with _model_lock:
        _model = None
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def max_tokens_for(gen_text):
    """Token cap for a line: expected width x margin, clamped. Pure logic."""
    expected = len(gen_text or "") * PX_PER_CHAR / PX_PER_TOKEN
    return int(max(TOKEN_FLOOR, min(TOKEN_CEIL, expected * TOKEN_MARGIN + TOKEN_SLACK)))


def time_limit_for(max_new_tokens, first_call=False):
    """Wall-clock budget in seconds for one line. Pure logic."""
    return (TIME_BASE_S + TIME_PER_TOKEN_S * max_new_tokens
            + (TIME_FIRST_CALL_S if first_call else 0.0))


class _StopGuard:
    """Forward hook on the model's special-token head.

    generate_handwriting forwards no kwargs (no StoppingCriteria / max_time), but
    its loop calls t5_to_special once per token and ends cleanly when the argmax
    is EOG. This hook counts tokens and, on cancel or timeout, rewrites the
    output so EOG wins -- the loop then stops itself and still decodes whatever
    was generated. Nothing in the Hugging Face cache is touched.
    """
    EOG = 1

    def __init__(self, max_new_tokens, limit_s, job=None):
        self.cap, self.limit_s, self.job = max_new_tokens, limit_s, job
        self.t0 = time.time()
        self.steps = 0
        self.last = None
        self.reason = None

    def __call__(self, module, args, output):
        self.steps += 1
        if self.reason is None:
            if is_cancelled(self.job):
                self.reason = "cancelled"
            elif time.time() - self.t0 > self.limit_s:
                self.reason = "time_limit"
        if self.reason:
            forced = output.new_full(output.shape, -1e4)
            forced[..., self.EOG] = 1e4
            return forced
        self.last = int(output.argmax(dim=-1).reshape(-1)[0].item())
        return None

    @property
    def stopped(self):
        if self.reason:
            return self.reason
        if self.steps >= self.cap and self.last != self.EOG:
            return "token_cap"
        return None


def _local_generate(style_path, gen_text, style_text="", job=None, info=None,
                    max_new_tokens=None):
    """Generate one strip. `info`, if given, receives stopped/tokens/max_new_tokens."""
    global _warmed
    import torch
    state = load_local()
    cap = int(max_new_tokens or max_tokens_for(gen_text))
    guard = _StopGuard(cap, time_limit_for(cap, first_call=not _warmed), job)
    style = Image.open(style_path).convert("RGB")
    if style.height != STRIP_H:
        style = prepare_style(style)
    # The model builds its input tensors in fp32 internally, so fp16 weights
    # would hit a dtype mismatch. autocast casts op inputs to match instead.
    half = state["dtype"] == "float16"
    handle = state["model"].t5_to_special.register_forward_hook(guard)
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=half):
            out = state["model"].generate_handwriting(
                style_image=style, gen_text=gen_text,
                style_text=style_text or "", cfg_scale=1.25, max_new_tokens=cap)
    except Exception as e:
        if "out of memory" in str(e).lower():
            torch.cuda.empty_cache()
            if state["dtype"] == "float32":
                load_local(force_dtype="float16")     # retry smaller, once
                return _local_generate(style_path, gen_text, style_text, job, info,
                                       max_new_tokens)
        raise _friendly(e)
    finally:
        handle.remove()
    _warmed = True
    if info is not None:
        info.update({"stopped": guard.stopped, "tokens": guard.steps,
                     "max_new_tokens": cap})
    return out.convert("RGB") if isinstance(out, Image.Image) else Image.open(out).convert("RGB")


def _friendly(err):
    """Turn Space/network failures into something a user can act on."""
    text = str(err)
    low = text.lower()
    if "out of memory" in low or "cuda oom" in low:
        return ErukuError(
            "The GPU ran out of memory. Try ERUKU_DTYPE=float16, close other GPU "
            "programs, or set ERUKU_BACKEND=space to use the hosted model.")
    if "quota" in low:
        return ErukuError(
            "Eruku's ZeroGPU quota is used up. " +
            ("Wait for it to reset, or use a PRO account for more."
             if token() else
             "Set an HF_TOKEN environment variable for a much larger allowance — "
             "anonymous quota is only a few minutes a day.")
        )
    if "429" in low or "rate" in low:
        return ErukuError("Eruku is rate-limited right now. Try again shortly.")
    if "timeout" in low or "timed out" in low:
        return ErukuError("Eruku timed out. The Space may be cold-starting — try again.")
    if "connect" in low or "resolve" in low or "network" in low:
        return ErukuError("Could not reach the Eruku Space. Check your internet connection.")
    return ErukuError("Eruku failed: %s" % text[:300])


def _find_lines(ink, min_gap=4):
    """Split an ink mask into horizontal text bands by row projection."""
    rows = ink.sum(axis=1)
    if not rows.any():
        return []
    active = rows > max(1.0, 0.004 * ink.shape[1])   # a row with real ink on it
    bands, start = [], None
    gap = 0
    for y, on in enumerate(active):
        if on:
            if start is None:
                start = y
            gap = 0
        elif start is not None:
            gap += 1
            if gap >= min_gap:                        # band ended
                bands.append((start, y - gap + 1))
                start = None
    if start is not None:
        bands.append((start, len(active)))
    # drop specks: a real text line is more than a couple of pixels tall
    return [(a, b) for a, b in bands if b - a >= 6]


# Retuned from the calibration sweep: ink fraction alone predicts nothing (the
# reference renders fine at 0.035). What fails is faint ink, or too little ink
# spread over too short a line.
MAX_STYLE_DARKNESS = 105.0   # p2 luminance; above this renders faint or blank
MIN_STYLE_MASS = 0.45        # ink coverage x aspect


def _boost_thin(img):
    """Thicken and stretch a hairline style strip.

    A stylus note is a 1-2px hairline; scaled down to a 64px-tall strip those
    strokes anti-alias almost to nothing, and Eruku faithfully reproduces
    "almost nothing" -- output so faint the quality check reads it as blank.
    Measured on a real note: style ink 0.048 produced a fully blank render;
    boosted to 0.134 the same style rendered cleanly.
    """
    m = _measure_strip(img)
    if m["darkness"] <= MAX_STYLE_DARKNESS and m["ink_mass"] >= MIN_STYLE_MASS:
        return img, False                      # already strong enough
    g = img.convert("L")
    g = g.filter(ImageFilter.MinFilter(3))     # grow strokes by a pixel
    g = ImageOps.autocontrast(g, cutoff=(0.5, 2))
    return g.convert("RGB"), True


def _lift_faint(img):
    """Rescue output that generated correctly but came back nearly invisible.

    Only stretches when there IS structure -- a genuinely empty generation must
    stay empty so the quality check can still reject it.
    """
    a = np.asarray(img.convert("L")).astype(np.float32)
    if a.min() <= 140 or (a < 250).mean() < 0.02:
        return img, False
    lo, hi = float(np.percentile(a, 0.3)), float(np.percentile(a, 99.7))
    if hi - lo < 12:
        return img, False
    out = np.clip((a - lo) / (hi - lo) * 245.0, 0, 255)
    return Image.fromarray(out.astype(np.uint8), "L").convert("RGB"), True


def _split_blocks(band, height, min_gap_ratio=1.6, min_gap_px=40):
    """Split one row-band into blocks separated by large horizontal gaps.

    Without this, two stickers at opposite corners of a page count as a single
    band spanning the full width -- sparse (all that empty space between them),
    thin-stroked, and very wide, so it passes every "is this writing?" test and
    out-widths any real line. Splitting first makes each sticker a small block
    that loses to the handwriting.

    The threshold is tied to the band's own height: a word space runs about one
    line-height, while unrelated objects sit several line-heights apart.
    """
    cols = band.any(axis=0)
    if not cols.any():
        return []
    thr = max(min_gap_px, int(height * min_gap_ratio))
    out, start, gap = [], None, 0
    for x, on in enumerate(cols):
        if on:
            if start is None:
                start = x
            gap = 0
        elif start is not None:
            gap += 1
            if gap >= thr:
                out.append((start, x - gap))
                start = None
    if start is not None:
        out.append((start, len(cols) - 1))
    return [(s, e) for s, e in out if e - s >= 8]


def prepare_style(img, return_info=False, pick=None, boost=True, pad_ratio=0.25):
    """Normalise a style reference to the single 64px line the model expects.

    Real uploads are rarely a tidy one-line strip. This handles the two cases
    that broke on a genuine phone note:

    * **White ink on dark paper** -- a dark-theme notes app or chalkboard photo.
      Ink detection assumes dark-on-light, so the image is inverted first.
    * **A whole page of several lines** -- squashing a portrait page into 64px
      high produced a 64x64 smudge. Instead the lines are located and the one
      with the widest ink is used, since Eruku copies style from ONE line.
    """
    if img.mode != "RGB":
        img = img.convert("RGB")
    g = np.asarray(img.convert("L")).astype(np.float32)

    inverted = float(np.median(g)) < 110.0
    if inverted:                                     # light ink on dark paper
        g = 255.0 - g
        img = ImageOps.invert(img)

    bg = float(np.percentile(g, 85))
    fg = float(np.percentile(g, 2))
    thr = bg - 0.45 * (bg - fg) if bg - fg > 25 else bg - 20.0
    ink = g < thr

    # Printed rules are ink too, and they span the whole width -- which would
    # make every line score as "full width" and defeat the pick below. Drop any
    # row that is almost entirely ink; handwriting never is.
    ruled = ink.mean(axis=1) > 0.8
    if ruled.any():
        ink = ink.copy()
        ink[ruled] = False

    bands = []
    for (a, b) in _find_lines(ink):
        for (x0, x1) in _split_blocks(ink[a:b], max(1, b - a)):
            bands.append((a, b, x0, x1))
    picked = None
    rejected = 0
    fallback = False
    candidates = []
    if bands:
        # Pick the band that looks like WRITING, not merely the one with the
        # most ink. Real notes carry stickers, doodles and photos, and a solid
        # graphic outweighs any line of text -- picking by ink volume handed
        # Eruku a sticker to imitate.
        scored = []
        for i, (a, b, x0, x1) in enumerate(bands):
            sub = ink[a:b, x0:x1 + 1]
            w = x1 - x0 + 1
            h = max(1, b - a)
            density = float(sub.mean())
            runs = _run_p90(sub)
            texty = (density < 0.38 and          # writing is mostly blank space
                     runs < h * 0.75 and          # strokes are thin, not solid
                     w > h * 2.5)                 # a line is wide, not blocky
            scored.append((i, w, texty))
            candidates.append({"index": i, "box": [int(x0), int(a), int(x1), int(b)],
                               "width": int(w), "looks_like_writing": bool(texty)})
            if not texty:
                rejected += 1
        text_bands = [(i, w) for i, w, t in scored if t]
        if pick is not None and 0 <= pick < len(bands):
            picked = int(pick)                    # the user chose this line
        elif text_bands:                          # widest line of actual writing
            picked = max(text_bands, key=lambda t: t[1])[0]
        elif scored:                              # nothing text-like; best effort
            picked = max(scored, key=lambda t: t[1])[0]
            fallback = True
        if picked is not None:
            a, b, x0, x1 = bands[picked]
            pad_y = max(2, int((b - a) * pad_ratio))  # breathing room above/below
            pad_x = 8
            img = img.crop((max(0, int(x0) - pad_x), max(0, a - pad_y),
                            min(img.width, int(x1) + pad_x),
                            min(img.height, b + pad_y)))

    w = max(STRIP_H, int(STRIP_H * img.width / max(1, img.height)))
    w = min(w, 2400)                           # keep the encoder input sane
    out = img.resize((w, STRIP_H), Image.LANCZOS)
    out, boosted = _boost_thin(out) if boost else (out, False)
    if return_info:
        return out, {"inverted": bool(inverted), "boosted": bool(boosted),
                     "lines_found": len(bands),
                     "line_used": (picked + 1) if picked is not None else None,
                     "skipped_graphics": int(rejected), "fallback": bool(fallback),
                     "candidates": candidates, "width": w}
    return out


def _run_p90(ink):
    """90th-percentile horizontal ink run, in pixels.

    Legible handwriting is thin strokes separated by gaps, so runs stay short.
    When the model collapses a line into a smear the letters merge and runs grow.
    Measured: clean lines 6-11, a short-but-legible line 17, an unreadable blob
    30.5 -- so the threshold below only catches egregious cases.
    """
    runs = []
    for row in ink:
        idx = np.nonzero(np.diff(np.concatenate(([0], row.view(np.int8), [0]))))[0]
        if idx.size:
            runs.extend((idx[1::2] - idx[0::2]).tolist())
    return float(np.percentile(runs, 90)) if runs else 0.0


def inspect_output(img, gen_text):
    """Detect degenerate output before the user ever sees it.

    Two distinct failure modes, both observed for real:
      1. echo + fade -- runs far past the text, then trails off to nothing
      2. smear -- the whole line collapses into an unreadable blob
    """
    a = np.asarray(img.convert("L")).astype(np.float32) / 255.0
    ink = a < 0.6
    n = max(1, len(gen_text))
    ppc = img.width / n
    cols = ink.any(axis=0)
    last = int(np.nonzero(cols)[0][-1]) if cols.any() else 0
    ends_at = last / max(1, img.width)
    p90 = _run_p90(ink)
    smeared = p90 > 24.0
    ok = ppc < 40.0 and ink.mean() > 0.01 and ends_at > 0.75 and not smeared
    return {
        "ok": bool(ok),
        "px_per_char": round(float(ppc), 1),
        "ink": round(float(ink.mean()), 4),
        "ink_ends_at": round(float(ends_at), 3),
        "run_p90": round(p90, 1),
        "smeared": bool(smeared),
    }


def _cache_key(style_bytes, gen_text, style_text):
    h = hashlib.sha256()
    h.update(style_bytes)
    h.update(b"\x00" + gen_text.encode("utf-8"))
    h.update(b"\x00" + (style_text or "").encode("utf-8"))
    return h.hexdigest()[:24]


def generate_line(style_path, gen_text, style_text="", use_cache=True, job=None):
    """One generation, local or hosted. Returns (PIL strip, report dict).

    report["stopped"] is None for a natural finish, else "token_cap",
    "time_limit" or "cancelled" (local backend); such output is never cached.
    """
    if active_backend() != "local":
        from gradio_client import handle_file
    else:
        handle_file = None

    style_bytes = style_path.read_bytes()
    key = _cache_key(style_bytes, gen_text, style_text)
    cached = CACHE_DIR / (key + ".png")
    if use_cache and cached.exists():
        img = Image.open(cached).convert("RGB")
        rep = inspect_output(img, gen_text)
        rep.update({"cached": True, "seconds": 0.0})
        return img, rep

    t0 = time.time()
    gen_info = {}
    if active_backend() == "local":
        img = _local_generate(style_path, gen_text, style_text, job=job, info=gen_info)
    else:
        client = get_client()
        try:
            result = client.predict(style_image=handle_file(str(style_path)),
                                    style_text=style_text or "",
                                    gen_text=gen_text,
                                    api_name=API_NAME)
        except Exception as e:
            reset_client()      # a broken client must not be reused
            raise _friendly(e)
        if not isinstance(result, (list, tuple)) or not result or not result[0]:
            raise ErukuError("Eruku returned no image. Space said: %s" % str(result)[:200])
        img = Image.open(result[0]).convert("RGB")
    img, lifted = _lift_faint(img)
    rep = inspect_output(img, gen_text)
    rep.update({"cached": False, "seconds": round(time.time() - t0, 1),
                "lifted": bool(lifted), "backend": active_backend(),
                "stopped": gen_info.get("stopped"),
                "tokens": gen_info.get("tokens"),
                "max_new_tokens": gen_info.get("max_new_tokens")})
    if rep["stopped"]:
        rep["ok"] = False       # truncated or cut short: never show it as good
    if rep["ok"]:
        img.save(cached)        # only cache good output
    return img, rep


def _rebalance(lines, max_chars):
    """Even out the last two lines rather than orphaning a tiny one.

    The model degrades badly on very short input -- a lone five-letter word came
    back as an unreadable smear -- so "...Studio runs" / "Eruku" gets evened out
    into two fuller lines before anything is generated.
    """
    # Tied to MIN_CHARS, not a fraction of the width: an 11-character orphan
    # still comes back heavy and smeared even on a wide page.
    if len(lines) < 2 or len(lines[-1]) >= max(MIN_CHARS, max_chars * 0.35):
        return lines
    merged = lines[-2] + " " + lines[-1]

    # Prefer one slightly-too-long line over two short ones. The composer scales
    # any overflow down to the content width, and a few percent smaller is
    # invisible -- whereas a short line comes back as an unreadable smear.
    if len(merged) <= max_chars * 1.25:
        lines[-2:] = [merged]
        return lines

    # Otherwise split so the SHORTER of the two is as long as possible.
    words = merged.split()
    best = None
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        if len(a) > max_chars or len(b) > max_chars:
            continue
        score = min(len(a), len(b))
        if best is None or score > best[0]:
            best = (score, a, b)
    if best:
        lines[-2:] = [best[1], best[2]]
    return lines


def wrap_text(text, max_chars):
    """Greedy wrap. Eruku gives no way to measure before generating, so this
    estimates from the measured ~15.5 px/char and the page width."""
    lines = []
    for para in (text or "").replace("\t", "    ").split("\n"):
        if not para.strip():
            lines.append("")
            continue
        para_lines, cur = [], ""
        for w in para.split(" "):
            if not w:
                continue
            trial = (cur + " " + w).strip()
            if len(trial) > max_chars and cur:
                para_lines.append(cur)
                cur = w
            else:
                cur = trial
        if cur:
            para_lines.append(cur)
        lines.extend(_rebalance(para_lines, max_chars))
    return lines or [""]


def render(profile, text, style_path, style_text="", job=None, **overrides):
    """Render text with Eruku, composed onto pages like the glyph engine."""
    opts = dict(glyph_render.DEFAULTS)
    opts.update({k: v for k, v in (profile.get("settings") or {}).items()
                 if k in glyph_render.DEFAULTS})
    opts.update({k: v for k, v in overrides.items() if v is not None})

    x_height = float(opts["x_height"])
    margin = int(opts["margin"])
    scale = x_height / XHEIGHT_IN_STRIP           # strip px -> output px
    line_h = opts["line_height"] * x_height

    if opts["page"] in glyph_render.PAGE_PRESETS:
        page_w, page_h = glyph_render.PAGE_PRESETS[opts["page"]]
    else:
        page_w, page_h = int(opts["width"]), None
    content_w = max(80, page_w - 2 * margin)

    # Floor of MIN_CHARS even if the page is narrow or the letters large: the
    # model smears anything much shorter, and an over-long line is merely
    # scaled down to fit when it is composed.
    max_chars = max(MIN_CHARS, int(content_w / max(1.0, PX_PER_CHAR * scale)))
    lines = wrap_text(text, max_chars)
    truncated = len(lines) > MAX_LINES
    lines = lines[:MAX_LINES]

    to_draw = sum(1 for l in lines if l.strip())
    set_progress(job, stage="load", total=to_draw, done=0,
                 backend=active_backend(), model_ready=_model is not None)

    strips, reports = [], []
    done = 0
    cancelled = False
    for ln in lines:
        if is_cancelled(job):
            cancelled = True
            set_progress(job, stage="cancelled", done=done, total=to_draw)
            break
        if not ln.strip():
            strips.append(None)
            continue
        set_progress(job, stage="generate", done=done, total=to_draw, line=ln)
        img, rep = generate_line(style_path, ln, style_text, job=job)
        if rep.get("stopped") == "cancelled":       # Stop pressed mid-line
            cancelled = True
            set_progress(job, stage="cancelled", done=done, total=to_draw)
            break
        done += 1
        set_progress(job, stage="generate", done=done, total=to_draw,
                     line=ln, last_ok=rep["ok"], cached=rep.get("cached", False))
        rep["text"] = ln
        reports.append(rep)
        strips.append(img if rep["ok"] else None)

    if page_h is None:
        page_h = int(margin * 2 + max(1, len(lines)) * line_h)
    lines_per_page = max(1, int((page_h - 2 * margin) // line_h))

    paper_rgb = glyph_render.PAPER_COLORS.get(opts["paper"], (255, 255, 255))
    ink_rgb = glyph_render._hex_to_rgb(glyph_render.resolve_ink(opts))
    pages = []
    for start in range(0, max(1, len(strips)), lines_per_page):
        chunk = strips[start:start + lines_per_page]
        page = glyph_render._paper((page_w, page_h), opts["paper"], x_height,
                                   margin, line_h, len(chunk))
        if opts["paper"] == "transparent":
            page = Image.new("RGBA", (page_w, page_h), (0, 0, 0, 0))
        for i, strip in enumerate(chunk):
            if strip is None:
                continue
            h = max(1, int(STRIP_H * scale))
            w = max(1, int(strip.width * scale))
            if w > content_w:                     # never overflow the margin
                h = max(1, int(h * content_w / w))
                w = content_w
            s = strip.resize((w, h), Image.LANCZOS)
            # The model returns dark-on-white; convert luminance to an alpha
            # mask so the ink colour and paper choice still apply.
            lum = np.asarray(s.convert("L")).astype(np.float32) / 255.0
            alpha = Image.fromarray((np.clip(1.0 - lum, 0, 1) * 255).astype(np.uint8), "L")
            layer = Image.new("RGB", (w, h), ink_rgb)
            y = int(margin + i * line_h)
            page.paste(layer, (margin, y), alpha)
        pages.append(page)

    if not cancelled:
        set_progress(job, stage="compose", done=done, total=to_draw)
    failed = [r for r in reports if not r["ok"]]
    set_progress(job, stage="cancelled" if cancelled else "done",
                 done=done, total=to_draw)
    # Only the lines that actually ran should be reported or laid out.
    lines = lines[:len(strips)]
    return {
        "pages": pages or [Image.new("RGB", (page_w, page_h or 400), paper_rgb)],
        "lines": len(lines),
        "reports": reports,
        "failed": len(failed),
        "cancelled": cancelled,
        "truncated": truncated,
        "cached_lines": sum(1 for r in reports if r.get("cached")),
        "seconds": round(sum(r.get("seconds", 0) for r in reports), 1),
        "missing": [],
        "substituted": [],
    }


# ---------------------------------------------------------------- analyser
# Every threshold below comes from measured samples, not guesswork:
#
#   sample                 ink     thick  contrast  aspect   outcome
#   IAM reference          0.092   3.0    200       20.6     renders cleanly
#   built from glyphs      0.153   5.0    216       18.6     renders cleanly
#   real note, boosted     0.134   5.0    239        5.5     renders cleanly
#   real note, as uploaded 0.048   2.0    169        5.5     RENDERED BLANK
#
# The ink and thickness rows are the ones that decide blank-vs-legible.
# Thresholds below are calibrated by sweeping one variable at a time against
# real generation outcomes (sweep_calibrate.py, 36 renders). Summary:
#
#   variable        swept range        stays usable        fails at
#   ink darkness    24 -> 174 (p2)     <= 105              >= 151  (blank)
#   stroke width    1.0 -> 5.0 px      all of it           not reached
#   contrast        200 -> 67          all of it           NOT a driver
#   line length     20.6 -> 1.0 asp    >= 5.2              <= 1.0  (blank)
#   coverage        0.67 -> 0.14       >= 0.67             <= 0.45 (blank/runaway)
#   source height   88 -> 14 px        >= 22               14      (blank)
#
# Two corrections to earlier guesses worth remembering:
#   * CONTRAST is not a failure driver. With the ink kept dark and only the
#     paper darkened, output stayed clean down to contrast 67. What actually
#     matters is how dark the ink itself is.
#   * INK COVERAGE alone predicts nothing: the reference renders fine at 0.035.
#     It only matters combined with length, so "ink mass" (coverage x aspect)
#     is checked instead.
#
# `basis` marks how far each threshold is trusted: "measured" has a failing
# sample either side; "heuristic" never failed in any sweep.
CHECKS = [
    # id,          label,                    good,   warn,   higher_better, basis
    ("darkness",   "Ink darkness",           105.0,  130.0,  False, "measured"),
    ("ink_mass",   "Ink mass (amount x length)", 0.45, 0.25,  True,  "measured"),
    ("aspect",     "Style line length",      5.0,    2.5,    True,  "measured"),
    ("coverage",   "Ink spread across line", 0.60,   0.50,   True,  "measured"),
    ("source_h",   "Source resolution",      22.0,   18.0,   True,  "measured"),
    ("thickness",  "Stroke thickness",       1.0,    0.8,    True,  "measured"),
    ("contrast",   "Ink/paper contrast",     60.0,   40.0,   True,  "heuristic"),
]
CHECK_HELP = {
    "darkness": ("How dark the ink actually is (2nd-percentile luminance, 0=black). "
                 "Swept 24 -> 174: clean to 105, blank from 151. This is what makes "
                 "a hairline stylus note render blank.",
                 "Use a darker or heavier pen, or improve the lighting."),
    "ink_mass": ("Ink coverage multiplied by line length -- the total amount of "
                 "writing the model gets to look at. Coverage alone predicts "
                 "nothing (the reference works at 0.035); short AND sparse is what "
                 "fails.",
                 "Write a longer line, or use a pen that lays down more ink."),
    "aspect": ("Length of the style line relative to its height. Swept 20.6 -> 1.0: "
               "fine to 5.2, faint by 3.1, blank at 1.0.",
               "Write a longer sentence on one line."),
    "coverage": ("Fraction of the strip's columns containing ink. Below ~0.45 the "
                 "model produced blank output or ran away entirely -- one padded "
                 "case took 66 minutes for a single line.",
                 "Crop tightly to the writing; trim trailing blank space."),
    "source_h": ("Height of the chosen line in the uploaded image. Swept 88 -> 14px: "
                 "fine to 22px, blank at 14px.",
                 "Photograph closer, or upload a higher-resolution image."),
    "thickness": ("Median horizontal ink run in the 64px strip. Swept 5.0 -> 1.0px "
                  "with no failure, so this is a weak signal on its own -- the "
                  "upper bound is a guess, since over-thick strokes were never "
                  "made to smear.",
                  "Only worth acting on if strokes are so thick letters merge."),
    "contrast": ("Paper-to-ink brightness gap. Kept for information: sweeping it "
                 "from 200 down to 67 changed nothing, so it is NOT a failure "
                 "driver on its own.",
                 "Usually safe to ignore; check ink darkness instead."),
}


def _measure_strip(strip):
    a = np.asarray(strip.convert("L")).astype(np.float32)
    mask = a < 128
    runs = []
    for row in mask:
        idx = np.nonzero(np.diff(np.concatenate(([0], row.view(np.int8), [0]))))[0]
        if idx.size:
            runs.extend((idx[1::2] - idx[0::2]).tolist())
    runs = np.array(runs) if runs else np.array([0])
    ink = float(mask.mean())
    aspect = float(strip.width / max(1, strip.height))
    return {
        "ink": ink,
        # p2 rather than min: one stray dark pixel should not read as "dark ink".
        "darkness": float(np.percentile(a, 2)),
        "ink_mass": ink * aspect,
        "thickness": float(np.median(runs)),
        "thickness_p90": float(np.percentile(runs, 90)),
        "contrast": float(np.percentile(a, 98) - np.percentile(a, 2)),
        "aspect": aspect,
        "coverage": float(mask.any(axis=0).mean()),
    }


def analyse_style(img):
    """Run a style reference through every check Eruku actually cares about.

    Returns the prepared strip plus a pass/warn/fail line per check, with the
    measured value and the threshold it was judged against, so a failure points
    straight at what to change.
    """
    strip, info = prepare_style(img, return_info=True)
    m = _measure_strip(strip)
    # What the upload looked like BEFORE any automatic correction -- a developer
    # needs to see the source quality, not just the rescued result.
    raw_strip = prepare_style(img, boost=False)
    raw = _measure_strip(raw_strip)

    chosen = None
    for c in info.get("candidates", []):
        if c["index"] == (info.get("line_used") or 0) - 1:
            chosen = c
    m["source_h"] = float(chosen["box"][3] - chosen["box"][1]) if chosen else 0.0
    raw["source_h"] = m["source_h"]
    # If the upload is already a prepared strip, "height of the line in the
    # source" has nothing to say -- it would fail every correctly cropped strip.
    prepped = img.height <= STRIP_H * 1.25

    checks = []
    for cid, label, good, warn, higher, basis in CHECKS:
        if cid == "source_h" and prepped:
            continue                          # not applicable to a ready-made strip
        v = m.get(cid, 0.0)
        if higher:
            verdict = "pass" if v >= good else ("warn" if v >= warn else "fail")
        else:
            verdict = "pass" if v <= good else ("warn" if v <= warn else "fail")
        why, fix = CHECK_HELP[cid]
        rv = raw.get(cid, v)
        checks.append({"id": cid, "label": label, "value": round(v, 4),
                       "raw": round(rv, 4), "corrected": abs(rv - v) > 1e-6,
                       "good": good, "warn": warn, "verdict": verdict,
                       "basis": basis, "why": why, "fix": fix})

    # Thickness has an upper bound too: over-thick strokes merge into a smear.
    # Upper bound on thickness: never reproduced in a sweep, so it stays a
    # guess and is only allowed to warn, not fail.
    for c in checks:
        if c["id"] == "thickness" and m["thickness"] > 14.0 and c["verdict"] == "pass":
            c["verdict"] = "warn"
            c["basis"] = "heuristic"
            c["fix"] = "Strokes may be thick enough to merge. Untested — a guess."

    findings = []
    if info.get("inverted"):
        findings.append(("info", "Light writing on dark paper — inverted automatically."))
    if info.get("skipped_graphics"):
        findings.append(("info", "%d block(s) looked like pictures, not writing, and were skipped."
                         % info["skipped_graphics"]))
    if info.get("boosted"):
        findings.append(("warn", "Strokes were too thin to render, so they were thickened "
                                 "and contrast-stretched. A thicker pen would work better."))
    if info.get("fallback"):
        findings.append(("fail", "No block looked like handwriting — this may be a picture. "
                                 "Pick a different line or upload a crop of one written line."))
    if (info.get("lines_found") or 0) > 1:
        findings.append(("info", "%d blocks found; using block %s. Change it in the viewer."
                         % (info["lines_found"], info.get("line_used"))))

    fails = [c for c in checks if c["verdict"] == "fail"]
    warns = [c for c in checks if c["verdict"] == "warn"]
    if info.get("fallback"):
        fails.append({"label": "line detection"})
    if fails:
        verdict, summary = "fail", ("Likely to fail: " +
                                    ", ".join(c["label"].lower() for c in fails) + ".")
    elif warns:
        verdict, summary = "warn", ("Should render, but quality is limited by " +
                                    ", ".join(c["label"].lower() for c in warns) + ".")
    else:
        verdict, summary = "pass", "Good style reference — should render cleanly."

    return {"strip": strip, "info": info, "metrics": m, "raw_metrics": raw,
            "checks": checks, "findings": findings,
            "verdict": verdict, "summary": summary}


# ------------------------------------------------------------------- auto-fix
# Ordered so that the handwriting itself is touched as late as possible:
#   1-2 change only framing and tone -- every stroke pixel survives unaltered
#   3   changes stroke weight, which is a real change to the writing, so it is
#       applied only when the shape-preserving steps left it failing, and it is
#       always reported.
TIGHT_PAD = 0.04


def _failing_ids(m, skip=("source_h",)):
    bad = []
    for cid, label, good, warn, higher, basis in CHECKS:
        if cid in skip:
            continue
        v = m.get(cid, 0.0)
        if not ((v >= good) if higher else (v <= good)):
            bad.append(cid)
    return bad


def _normalise_tone(img):
    """Pull paper to white and ink to black without moving a single stroke.

    Pure per-pixel tone mapping: geometry, stroke width and letterforms are
    bit-for-bit the same shapes, only lighter/darker.
    """
    a = np.asarray(img.convert("L")).astype(np.float32)
    lo, hi = float(np.percentile(a, 1)), float(np.percentile(a, 97))
    if hi - lo < 10:
        return img, False
    out = np.clip((a - lo) / (hi - lo) * 250.0, 0, 255)
    return Image.fromarray(out.astype(np.uint8), "L").convert("RGB"), True


def autofix_style(img, allow_weight_change=False):
    """Bring a style reference up to spec without rewriting the handwriting.

    Everything is framing and tone by default: the strokes keep their exact
    shapes. Growing stroke weight is the one operation that genuinely changes
    the writing, so it is off unless explicitly allowed, and is reported when
    it runs.

    Returns the fixed strip plus exactly what was done and what could not be
    fixed. Anything that would require inventing handwriting -- a line that is
    simply too short, or detail lost to low resolution -- is reported rather
    than faked.
    """
    strip, info = prepare_style(img, return_info=True, boost=False)
    before = _measure_strip(strip)
    cur, m = strip, before
    steps, altered = [], False

    def note(label, detail, m_old, m_new, changes_writing=False):
        steps.append({
            "label": label, "detail": detail,
            "changes_handwriting": changes_writing,
            "mass": [round(m_old["ink_mass"], 3), round(m_new["ink_mass"], 3)],
            "darkness": [round(m_old["darkness"]), round(m_new["darkness"])],
            "aspect": [round(m_old["aspect"], 1), round(m_new["aspect"], 1)],
        })

    # 1. Framing only. Trimming blank margins raises ink mass and aspect at once,
    #    because the writing then fills more of the 64px strip.
    if _failing_ids(m):
        tight, tinfo = prepare_style(img, return_info=True, boost=False,
                                     pick=(info.get("line_used") or 1) - 1,
                                     pad_ratio=TIGHT_PAD)
        tm = _measure_strip(tight)
        if tm["ink_mass"] > m["ink_mass"] * 1.02:
            note("Tightened the crop",
                 "Trimmed blank space around the line so the writing fills the strip. "
                 "No stroke was altered.", m, tm)
            cur, m, info = tight, tm, tinfo

    # 2. Tone only. Fixes faint ink, which the sweep showed is what turns a
    #    render blank -- and it moves no geometry.
    if "darkness" in _failing_ids(m) or "ink_mass" in _failing_ids(m):
        toned, did = _normalise_tone(cur)
        if did:
            nm = _measure_strip(toned)
            if nm["darkness"] <= m["darkness"]:
                note("Normalised the tone",
                     "Stretched paper to white and ink to black. Same strokes, "
                     "same shapes -- only lighter and darker.", m, nm)
                cur, m = toned, nm

    # 3. Last resort: stroke weight. This genuinely changes the writing, so it
    #    is opt-in and never runs on its own.
    if allow_weight_change and "ink_mass" in _failing_ids(m):
        heavier = cur.convert("L").filter(ImageFilter.MinFilter(3))
        heavier = ImageOps.autocontrast(heavier, cutoff=(0.5, 2)).convert("RGB")
        hm = _measure_strip(heavier)
        if hm["ink_mass"] > m["ink_mass"]:
            note("Thickened the strokes",
                 "Only step that alters the writing: strokes were grown about a "
                 "pixel, like using a slightly heavier pen. Letterforms are "
                 "unchanged.", m, hm, changes_writing=True)
            cur, m, altered = heavier, hm, True

    remaining = []
    for cid in _failing_ids(m):
        label = next(c[1] for c in CHECKS if c[0] == cid)
        if cid == "aspect":
            remaining.append({"id": cid, "label": label, "reason":
                              "The line is too short. Nothing can fix this without "
                              "inventing handwriting -- write a longer line."})
        elif cid == "ink_mass":
            short_by = 1.0 - m["ink_mass"] / 0.45
            remaining.append({"id": cid, "label": label, "reason":
                              ("Short of the target by %.0f%%. Framing and tone are "
                               "already maxed out; the only remaining lever is "
                               "thickening the strokes, which changes the writing -- "
                               "enable it deliberately if you want that. Otherwise "
                               "write a longer line." % (100 * short_by))})
        elif cid == "darkness":
            remaining.append({"id": cid, "label": label, "reason":
                              "The writing is too faint to recover; detail is simply "
                              "not in the image."})
        else:
            remaining.append({"id": cid, "label": label, "reason":
                              "Still outside the measured safe range."})

    return {"strip": cur, "info": info, "steps": steps, "remaining": remaining,
            "handwriting_altered": altered,
            "before": before, "after": m,
            # "meets the checklist", NOT "will render well". The checklist is a
            # predictor calibrated on one hand; a very fine hand has passed it
            # and still rendered faint. Use verify_style() to actually find out.
            "meets_checklist": not _failing_ids(m)}


def verify_style(strip, text="The quick brown fox jumps over"):
    """Actually generate one line and report what came back.

    The only honest way to know a style works. Costs one render (~8s local).
    """
    import tempfile, os as _os
    fd, path = tempfile.mkstemp(suffix=".png")
    _os.close(fd)
    try:
        strip.save(path)
        t0 = time.time()
        gen = _local_generate(Path(path), text, "") if active_backend() == "local"             else generate_line(Path(path), text, "", use_cache=False)[0]
        rep = inspect_output(gen, text)
        a = np.asarray(gen.convert("L")).astype(np.float32)
        rep["darkest"] = float(a.min())
        rep["seconds"] = round(time.time() - t0, 1)
        # Calibrated on the sweep: darker than 105 read as clean, 105-150 faint,
        # above 150 blank. Generation is not bit-reproducible -- the same strip
        # measured 100 and 106 on consecutive runs -- so a style sitting on the
        # boundary can flip verdicts. Treat a "faint" result as borderline, not
        # as a precise measurement.
        rep["outcome"] = ("blank" if rep["ink"] < 0.005 or a.min() > 150 else
                          "faint" if a.min() > 105 else "clean")
        rep["borderline"] = bool(95 <= a.min() <= 120)
        return gen, rep
    finally:
        try:
            _os.unlink(path)
        except OSError:
            pass


def stitch_board(img, gap_ratio=0.35):
    """Join every written line into one long strip, keeping all of it.

    The whiteboard is multi-line because that is natural to write on, but Eruku
    copies style from ONE line -- squashing a multi-line page into a 64px strip
    produced an unreadable smudge. Concatenating the lines end to end keeps
    every stroke and yields a very long line, which the calibration sweep showed
    is the best case rather than a compromise.
    """
    if img.mode != "RGB":
        img = img.convert("RGB")
    g = np.asarray(img.convert("L")).astype(np.float32)
    if float(np.median(g)) < 110.0:
        g = 255.0 - g
        img = ImageOps.invert(img)

    bg = float(np.percentile(g, 85))
    fg = float(np.percentile(g, 2))
    thr = bg - 0.45 * (bg - fg) if bg - fg > 25 else bg - 20.0
    ink = g < thr

    bands = []
    for (a, b) in _find_lines(ink):
        # A generous gap ratio keeps a whole written line together instead of
        # breaking it at every wide word space.
        for (x0, x1) in _split_blocks(ink[a:b], max(1, b - a), min_gap_ratio=6.0):
            bands.append((a, b, x0, x1))
    if not bands:
        return img, 0

    crops = []
    for (a, b, x0, x1) in bands:
        pad_y = max(2, int((b - a) * 0.06))
        crops.append(img.crop((max(0, x0 - 6), max(0, a - pad_y),
                               min(img.width, x1 + 6), min(img.height, b + pad_y))))
    h = max(c.height for c in crops)
    scaled = [c.resize((max(1, int(c.width * h / c.height)), h), Image.LANCZOS)
              for c in crops]
    gap = int(h * gap_ratio)
    total = sum(c.width for c in scaled) + gap * (len(scaled) - 1)
    strip = Image.new("RGB", (max(1, total), h), "white")
    x = 0
    for c in scaled:
        strip.paste(c, (x, 0))
        x += c.width + gap
    return strip, len(scaled)


def score_style(analysis):
    """0-100, used only to rank references against each other."""
    checks = analysis.get("checks") or []
    if not checks:
        return 0
    points = sum({"pass": 1.0, "warn": 0.55}.get(c["verdict"], 0.0) for c in checks)
    base = 100.0 * points / len(checks)
    if analysis.get("verdict") == "fail":
        base *= 0.5
    return int(round(base))
