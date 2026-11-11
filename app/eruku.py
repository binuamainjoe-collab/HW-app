"""Eruku render engine -- styled handwriting generation via the hosted Space.

Eruku (WACV 2026, https://huggingface.co/blowing-up-groundhogs/eruku) is a
*generation* model, not an analysis model. Given a style reference image plus
text, it produces an image of that text in that style. It never yields a stored,
editable set of letterforms -- so here it is a second RENDER ENGINE sitting
beside the glyph renderer, not a replacement for capture and storage.

Everything learned from probing the live Space is encoded below:

* The endpoint is /generate_handwriting(style_image: filepath, style_text: str,
  gen_text: str) and returns (image_path, status_string).
* Output is a single ~64px-tall strip. The text is cut into line-sized units,
  one call per unit; the units are cut into words and the words flowed onto
  pages here (see split_units and render).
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
import json
import os
import random
import statistics
import threading
import time
import uuid
import zlib

import numpy as np
from pathlib import Path
from PIL import Image, ImageChops, ImageFilter, ImageOps

from . import config, mathdoc, render as glyph_render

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
# Units per render (about one full A4 page of text at the default size).
MAX_LINES = int(os.environ.get("ERUKU_MAX_LINES", "30"))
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

# Only one generation runs at a time (local or hosted): the GPU is shared, a
# second concurrent forward pass can run it out of memory, and the OOM fallback
# below reloads the model in slow fp16 for the whole process. A second request
# waits here; a cancelled job gives up waiting.
_gen_lock = threading.Lock()

# Line cache housekeeping. Strips are small PNGs; keep the folder bounded.
CACHE_MAX_BYTES = 300 * 1024 * 1024
CACHE_SWEEP_EVERY = 25          # writes between sweeps (plus once per process)
_sweep_lock = threading.Lock()
_sweep_state = {"done": False, "writes": 0}

# Per-style width calibration: observed px per character of finished lines.
CALIB_KEEP = 12                 # observations kept per style (median of these)
CALIB_STYLES = 200              # styles remembered in the file
CALIB_RANGE = (8.0, 45.0)       # observations outside this are not trusted
CALIB_PATH = CACHE_DIR / "calibration.json"
_calib_lock = threading.Lock()

# Short lines are generated inside a longer carrier phrase and cropped after
# the real words (see _generate_carrier). Bumping the tag invalidates old
# carrier cache entries.
CARRIER_PHRASE = "and then we went home"
CARRIER_TAG = "carrier1"
CARRIER_PAD = 6                 # px of blank kept right of the cropped words

# Live progress for the UI. Generation is a long blocking call, so the render
# publishes where it is and the browser polls it -- the animation shown while
# waiting reflects real state instead of a decorative loop.
PROGRESS = {}
_progress_lock = threading.Lock()

_client = None
_client_lock = threading.Lock()
_model = None
_model_lock = threading.RLock()     # load_local re-enters itself on the OOM path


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


_full_speed_done = False


def _full_speed():
    """Ask Windows not to power-throttle THIS process. Once, best effort.

    Generation is one small GPU operation after another -- about 770 per token
    -- so its speed is set by how fast a single CPU core can issue them, not by
    the GPU (which sits at 30-50%). The server runs without a window, and
    Windows 11 treats such a process as background work: it is throttled and
    tends to land on the slow efficiency cores. Measured on an i7-13700HX:
    0.18 s per token throttled, 0.08 s per token after opting out -- the same
    line in 10 s instead of 23 s. This changes nothing outside this process.
    """
    global _full_speed_done
    if _full_speed_done or os.name != "nt":
        return
    _full_speed_done = True
    try:
        import ctypes
        from ctypes import wintypes

        class _Throttle(ctypes.Structure):
            _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG),
                        ("StateMask", wintypes.ULONG)]

        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                            ctypes.c_void_p, wintypes.DWORD]
        # ProcessPowerThrottling = 4; control EXECUTION_SPEED (0x1), state 0 = off.
        state = _Throttle(1, 0x1, 0x0)
        k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(state),
                                ctypes.sizeof(state))
    except Exception:
        pass                    # older Windows, or not allowed: just run slower


def load_local(force_dtype=None):
    """Load the weights once and keep them resident. First call downloads ~3 GB."""
    global _model
    _full_speed()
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


def max_tokens_for(gen_text, px_per_char=None):
    """Token cap for a line: expected width x margin, clamped. Pure logic.

    `px_per_char` is the calibrated width of the style; the cap is never lower
    than what that width needs (1.6x of it, since inspect_output rejects lines
    past 40 px/char anyway) and never lower than the default allowance.
    """
    px = max(PX_PER_CHAR * TOKEN_MARGIN, 1.6 * float(px_per_char or 0.0))
    expected = len(gen_text or "") * px / PX_PER_TOKEN
    return int(max(TOKEN_FLOOR, min(TOKEN_CEIL, expected + TOKEN_SLACK)))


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
                    max_new_tokens=None, _oom=0):
    """Generate one strip. `info`, if given, receives stopped/tokens/max_new_tokens.

    Callers hold _gen_lock (see _generate_raw), so the OOM fallback below can
    never race another generation.
    """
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
            if _oom == 0:                             # fragmentation: retry as is
                return _local_generate(style_path, gen_text, style_text, job, info,
                                       max_new_tokens, _oom=1)
            if _oom == 1 and state["dtype"] == "float32":
                load_local(force_dtype="float16")     # retry smaller, once
                return _local_generate(style_path, gen_text, style_text, job, info,
                                       max_new_tokens, _oom=2)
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
    # Two kinds of faint: nearly invisible (lightest ink above 140), or strokes
    # drawn at a light grey that leave under 1.2% of pixels dark enough to count
    # (a healthy line has 3-4%; measured 0.8% on a line that failed for this alone).
    thin = a.min() > 85 and (a < 153).mean() < 0.012
    if (a.min() <= 140 and not thin) or (a < 250).mean() < 0.02:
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


def inspect_output(img, gen_text, max_ppc=40.0):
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
    ok = ppc < max_ppc and ink.mean() > 0.01 and ends_at > 0.75 and not smeared
    return {
        "ok": bool(ok),
        "px_per_char": round(float(ppc), 1),
        "ink": round(float(ink.mean()), 4),
        "ink_ends_at": round(float(ends_at), 3),
        "run_p90": round(p90, 1),
        "smeared": bool(smeared),
    }


def _cache_key(style_bytes, gen_text, style_text, variant=""):
    h = hashlib.sha256()
    h.update(style_bytes)
    h.update(b"\x00" + gen_text.encode("utf-8"))
    h.update(b"\x00" + (style_text or "").encode("utf-8"))
    if variant:                     # direct results keep their original key
        h.update(b"\x00" + variant.encode("utf-8"))
    return h.hexdigest()[:24]


# ------------------------------------------------------------------ line cache
_sweep_run_lock = threading.Lock()


def _cache_get(path):
    """The cached strip, or None. A half-written or corrupt file is a miss."""
    try:
        with Image.open(path) as im:
            img = im.convert("RGB")           # convert() forces a full decode
    except FileNotFoundError:
        return None
    except Exception:
        try:
            path.unlink()                     # unreadable: drop it and regenerate
        except OSError:
            pass
        return None
    try:
        os.utime(path)                        # recently used survives the sweep
    except OSError:
        pass
    return img


def _cache_put(path, img):
    """Write through a temp file so a reader never sees half a PNG."""
    tmp = path.with_name("%s.%s.tmp" % (path.stem, uuid.uuid4().hex[:8]))
    try:
        img.save(tmp, format="PNG")
        os.replace(tmp, path)
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass
        return False
    _maybe_sweep(wrote=True)
    return True


def sweep_cache(max_bytes=None):
    """Delete the oldest cached strips until the folder fits. Returns count deleted."""
    limit = CACHE_MAX_BYTES if max_bytes is None else max_bytes
    removed = 0
    with _sweep_run_lock:
        entries, total, now = [], 0, time.time()
        try:
            listing = list(os.scandir(CACHE_DIR))
        except OSError:
            return 0
        for e in listing:
            try:
                st = e.stat()
            except OSError:
                continue
            if e.name.endswith(".tmp"):
                if now - st.st_mtime > 3600:  # abandoned by a crashed writer
                    try:
                        os.unlink(e.path)
                    except OSError:
                        pass
            elif e.name.endswith(".png"):
                entries.append((st.st_mtime, st.st_size, e.path))
                total += st.st_size
        entries.sort()
        for _, size, p in entries:
            if total <= limit:
                break
            try:
                os.unlink(p)
                removed += 1
            except OSError:
                pass
            total -= size
    return removed


def _maybe_sweep(wrote=False):
    """Once per process, then every CACHE_SWEEP_EVERY writes."""
    with _sweep_lock:
        if wrote:
            _sweep_state["writes"] += 1
        due = (not _sweep_state["done"]
               or (wrote and _sweep_state["writes"] % CACHE_SWEEP_EVERY == 0))
        _sweep_state["done"] = True
    if due:
        sweep_cache()


# ---------------------------------------------------------- width calibration
XH_SUFFIX = "-xh"       # calibration key for a style's letter height


def _style_id(style_bytes):
    return hashlib.sha256(style_bytes).hexdigest()[:16]


def _calib_read():
    try:
        data = json.loads(CALIB_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _calib_get(style_id):
    """Median of the last CALIB_KEEP observed px/char for this style, or None."""
    with _calib_lock:
        obs = _calib_read().get(style_id)
    obs = [float(v) for v in (obs if isinstance(obs, list) else [])
           if isinstance(v, (int, float))]
    return round(statistics.median(obs[-CALIB_KEEP:]), 2) if obs else None


def _calib_add(style_id, px_per_char, rng=CALIB_RANGE):
    """Record one observation (atomic file replace). False if not trusted."""
    if not rng[0] <= px_per_char <= rng[1]:
        return False
    with _calib_lock:
        data = _calib_read()
        prev = data.pop(style_id, [])         # re-insert so recent styles sit last
        obs = [float(v) for v in (prev if isinstance(prev, list) else [])
               if isinstance(v, (int, float))]
        obs.append(round(float(px_per_char), 2))
        data[style_id] = obs[-CALIB_KEEP:]
        while len(data) > CALIB_STYLES:
            data.pop(next(iter(data)))
        tmp = CALIB_PATH.with_name("calibration.%s.tmp" % uuid.uuid4().hex[:8])
        try:
            tmp.write_text(json.dumps(data), encoding="utf-8")
            os.replace(tmp, CALIB_PATH)
        except OSError:
            try:
                tmp.unlink()
            except OSError:
                pass
            return False
    return True


def style_calibration(style_path):
    """Calibrated px/char for a style image, or None before any good line."""
    return _calib_get(_style_id(Path(style_path).read_bytes()))


# ------------------------------------------------------------------ word gaps
MIN_GAP_PX = 3          # a gap narrower than this is never a word space


def find_word_gaps(strip, text):
    """Column ranges (x_start, x_end) -- end exclusive -- of each space in `text`.

    One range per inter-word space, in order; [] for a single word; None when it
    cannot be done reliably (too few candidate gaps, blank or low-contrast strip,
    or a pick that lands far from where the word lengths say it should).

    Empty-column runs inside the ink extent are the candidates (a column with
    fewer than 2 ink pixels counts as empty, so specks do not split a gap). If
    there are more candidates than spaces -- gaps inside words -- the best
    increasing assignment wins, where a candidate scores for being wide and is
    penalised for sitting far from the position implied by character counts.
    """
    t = (text or "").strip()
    words = t.split()
    if len(words) < 2:
        return []
    need = len(words) - 1

    a = np.asarray(strip.convert("L")).astype(np.float32)
    lo, hi = float(np.percentile(a, 0.5)), float(np.percentile(a, 99.5))
    if hi - lo < 30:
        return None
    cols = (a < lo + 0.6 * (hi - lo)).sum(axis=0) >= 2
    idx = np.nonzero(cols)[0]
    if idx.size == 0:
        return None
    x0, x1 = int(idx[0]), int(idx[-1])
    empty = (~cols[x0:x1 + 1]).astype(np.int8)
    d = np.diff(np.concatenate(([0], empty, [0])))
    cands = [(x0 + int(s), x0 + int(e))
             for s, e in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0])
             if e - s >= MIN_GAP_PX]
    if len(cands) < need:
        return None

    extent = x1 - x0 + 1
    char_w = extent / len(t)
    exp, pos = [], 0
    for w in words[:need]:
        pos = t.index(w, pos) + len(w)
        exp.append(x0 + extent * (pos + 0.5) / len(t))
        pos += 1
    cen = [(s + e) / 2.0 for s, e in cands]
    wid = [(e - s) / char_w for s, e in cands]

    def cost(i, j):
        return ((cen[j] - exp[i]) / char_w) ** 2 / 16.0 - min(wid[j], 3.0)

    C = len(cands)
    INF = float("inf")
    dp = [[INF] * C for _ in range(need)]
    back = [[-1] * C for _ in range(need)]
    for j in range(C):
        dp[0][j] = cost(0, j)
    for i in range(1, need):
        best, arg = INF, -1
        for j in range(C):
            if j > 0 and dp[i - 1][j - 1] < best:
                best, arg = dp[i - 1][j - 1], j - 1
            if arg >= 0:
                dp[i][j] = best + cost(i, j)
                back[i][j] = arg
    j = min(range(C), key=lambda c: dp[need - 1][c])
    if dp[need - 1][j] == INF:
        return None
    chosen = []
    for i in range(need - 1, -1, -1):
        chosen.append(j)
        j = back[i][j]
    chosen.reverse()
    if any(abs(cen[c] - exp[i]) > 8.0 * char_w for i, c in enumerate(chosen)):
        return None
    return [cands[c] for c in chosen]


# ----------------------------------------------------------------- generation
def _acquire_slot(job):
    """Take the single generation slot, or give up if the job is cancelled."""
    while not _gen_lock.acquire(timeout=0.25):
        if is_cancelled(job):
            return False
    if is_cancelled(job):
        _gen_lock.release()
        return False
    return True


def _generate_raw(style_path, gen_text, style_text="", job=None, px_per_char=None):
    """One generation (local or hosted) under the single-slot lock.

    Returns (strip, info). A job cancelled before its turn never starts: it gets
    a blank strip and info["stopped"] == "cancelled".
    """
    info = {}
    if not _acquire_slot(job):
        info.update({"stopped": "cancelled", "tokens": 0, "max_new_tokens": 0})
        return Image.new("RGB", (STRIP_H, STRIP_H), "white"), info
    try:
        if active_backend() == "local":
            img = _local_generate(style_path, gen_text, style_text, job=job, info=info,
                                  max_new_tokens=max_tokens_for(gen_text, px_per_char))
        else:
            from gradio_client import handle_file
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
    finally:
        _gen_lock.release()
    return img, info


def _gen_fields(info, seconds, lifted):
    return {"cached": False, "seconds": round(seconds, 1), "lifted": bool(lifted),
            "backend": active_backend(), "stopped": info.get("stopped"),
            "tokens": info.get("tokens"), "max_new_tokens": info.get("max_new_tokens")}


def _direct_line(style_path, gen_text, style_text, use_cache, job, ppc, key, sid):
    cached = CACHE_DIR / (key + ".png")
    if use_cache:
        img = _cache_get(cached)
        if img is not None:
            rep = inspect_output(img, gen_text)
            rep.update({"cached": True, "seconds": 0.0, "stopped": None,
                        "width": img.width})
            # Lines cached before letter height was tracked can still teach
            # it, once, so equations are sized right without a new generation.
            if (rep["ok"] and len(gen_text) >= MIN_CHARS
                    and _calib_get(sid + XH_SUFFIX) is None):
                xh = strip_xheight(img)
                if xh:
                    _calib_add(sid + XH_SUFFIX, xh)
            return img, rep
    t0 = time.time()
    img, info = _generate_raw(style_path, gen_text, style_text, job, ppc)
    img, lifted = _lift_faint(img)
    rep = inspect_output(img, gen_text)
    rep.update(_gen_fields(info, time.time() - t0, lifted))
    rep["width"] = img.width
    if rep["stopped"]:
        rep["ok"] = False       # truncated or cut short: never show it as good
    if rep["ok"]:
        _cache_put(cached, img)  # only cache good output
        if len(gen_text) >= MIN_CHARS:
            _calib_add(sid, img.width / len(gen_text))
            xh = strip_xheight(img)
            if xh:
                _calib_add(sid + XH_SUFFIX, xh)   # letter height, for equations
    return img, rep


def _carrier_max_ppc(gen_text):
    # A lone glyph is legitimately wider than 40 px per character.
    return 40.0 if len(gen_text.strip()) >= 4 else 90.0


def _carrier_line(style_path, gen_text, style_text, job, ppc):
    """Generate gen_text followed by a carrier phrase, crop after the real words.

    Returns (strip, report, status): status "ok", "cancelled", or "failed" (no
    reliable gap, generation did not finish, or the crop failed inspection).
    """
    real = gen_text.strip()
    text = real + " " + CARRIER_PHRASE
    t0 = time.time()
    img, info = _generate_raw(style_path, text, style_text, job, ppc)
    img, lifted = _lift_faint(img)
    fields = _gen_fields(info, time.time() - t0, lifted)
    if info.get("stopped") == "cancelled":
        rep = {"ok": False, "carrier": False}
        rep.update(fields)
        return img, rep, "cancelled"
    if info.get("stopped"):
        return None, None, "failed"
    gaps = find_word_gaps(img, text)
    k = len(real.split())
    if gaps is None or len(gaps) < k:
        return None, None, "failed"
    xs, xe = gaps[k - 1]
    crop = img.crop((0, 0, min(xe, xs + CARRIER_PAD), img.height))
    rep = inspect_output(crop, gen_text, max_ppc=_carrier_max_ppc(gen_text))
    rep.update(fields)
    rep.update({"carrier": True, "carrier_text": text, "width": crop.width})
    if not rep["ok"]:
        return None, None, "failed"
    return crop, rep, "ok"


# Per-process memory of attempts that already failed, so a re-render does not
# repeat them: short-line keys whose carrier AND direct results were both bad.
_CARRIER_FAILED = set()


def generate_line(style_path, gen_text, style_text="", use_cache=True, job=None,
                  carrier=True):
    """One generation, local or hosted. Returns (PIL strip, report dict).

    report["stopped"] is None for a natural finish, else "token_cap",
    "time_limit" or "cancelled" (local backend); such output is never cached.
    One generation runs at a time process-wide; a second caller waits.

    Text shorter than MIN_CHARS is not sent alone: it is generated inside a
    longer carrier phrase and cropped after the real words, and the report says
    "carrier": True. If no gap can be found the text is generated directly and
    the report says "carrier": "failed". carrier=False skips this.
    Good natural-length lines also feed the per-style width calibration.
    """
    style_bytes = style_path.read_bytes()
    sid = _style_id(style_bytes)
    _maybe_sweep()
    ppc = _calib_get(sid)

    if not (carrier and 0 < len(gen_text.strip()) < MIN_CHARS):
        key = _cache_key(style_bytes, gen_text, style_text)
        return _direct_line(style_path, gen_text, style_text, use_cache, job, ppc,
                            key, sid)

    k_ok = _cache_key(style_bytes, gen_text, style_text, CARRIER_TAG)
    k_fail = _cache_key(style_bytes, gen_text, style_text, CARRIER_TAG + "-failed")
    if use_cache:
        for key, label in ((k_ok, True), (k_fail, "failed")):
            img = _cache_get(CACHE_DIR / (key + ".png"))
            if img is not None:
                rep = inspect_output(img, gen_text,
                                     max_ppc=_carrier_max_ppc(gen_text) if label is True else 40.0)
                rep.update({"cached": True, "seconds": 0.0, "stopped": None,
                            "width": img.width, "carrier": label})
                return img, rep
    if k_fail in _CARRIER_FAILED:       # both attempts were bad before: go direct
        img, rep = _direct_line(style_path, gen_text, style_text, use_cache, job, ppc,
                                k_fail, sid)
        rep["carrier"] = "failed"
        return img, rep
    img, rep, status = _carrier_line(style_path, gen_text, style_text, job, ppc)
    if status == "ok":
        _cache_put(CACHE_DIR / (k_ok + ".png"), img)
        return img, rep
    if status == "cancelled":
        return img, rep
    img, rep = _direct_line(style_path, gen_text, style_text, use_cache, job, ppc,
                            k_fail, sid)
    rep["carrier"] = "failed"
    if not rep["ok"] and rep.get("stopped") != "cancelled":
        _CARRIER_FAILED.add(k_fail)
    return img, rep


# --------------------------------------------------------------- mixed maths
# Equations arrive as one private-use character each inside the prose. They are
# drawn from KaTeX layouts (mathdoc) and spliced into rows of Eruku handwriting.
MATH_SIZE_RATIO = 2.15      # display equation font size, in x-heights (glyph engine's)
MATH_INLINE_SCALE = 0.82    # inline equations are this much smaller
MATH_PAD = 3                # px of padding round an equation mask
MATH_LITERAL_EM = 1.21      # KaTeX text font size / em, for punctuation beside an equation
BASE_FRAC = 0.66            # fallback baseline row as a fraction of strip height


def _ink_weights(strip):
    """Ink coverage 0..1 of a dark-on-light strip, or None if it is blank."""
    a = np.asarray(strip.convert("L")).astype(np.float32)
    lo, hi = float(np.percentile(a, 0.5)), float(np.percentile(a, 99.5))
    if hi - lo < 30:
        return None
    return np.clip((hi - a) / (hi - lo), 0.0, 1.0)


def ink_extent(strip):
    """(x_first, x_end_exclusive) of the ink columns, or None."""
    w = _ink_weights(strip)
    if w is None:
        return None
    idx = np.nonzero((w > 0.4).sum(axis=0) >= 2)[0]
    if idx.size == 0:
        return None
    return int(idx[0]), int(idx[-1]) + 1


def strip_baseline(strip):
    """Row (in strip pixels) the handwriting sits on, estimated from its ink.

    The x-height band is the densest part of a line of writing; ascenders and
    descenders are thin. So: find the densest row, grow downwards while the
    density stays above 40% of it, and the first row below that band is the
    baseline. Returns None for a blank strip.
    """
    w = _ink_weights(strip)
    if w is None:
        return None
    prof = w.sum(axis=1)
    prof = np.convolve(prof, np.ones(3) / 3.0, mode="same")
    peak = float(prof.max())
    if peak <= 0:
        return None
    y = int(np.argmax(prof))
    thr = 0.4 * peak
    while y + 1 < len(prof) and prof[y + 1] >= thr:
        y += 1
    return float(y + 1)


def strip_xheight(strip):
    """Height (in strip pixels) of the body of the letters, or None.

    Same reading of the ink as `strip_baseline`: the dense band is the x-height,
    so its top and bottom are found by growing out from the densest row.
    """
    w = _ink_weights(strip)
    if w is None:
        return None
    prof = np.convolve(w.sum(axis=1), np.ones(3) / 3.0, mode="same")
    peak = float(prof.max())
    if peak <= 0:
        return None
    top = bot = int(np.argmax(prof))
    thr = 0.4 * peak
    while bot + 1 < len(prof) and prof[bot + 1] >= thr:
        bot += 1
    while top - 1 >= 0 and prof[top - 1] >= thr:
        top -= 1
    return float(bot - top + 1)


# ----------------------------------------------------------------- tidy a line
TIDY_GAP_XH = 1.0       # natural space between words, in letter heights
TIDY_JITTER = 0.10      # +-this share of variation in each space
TIDY_SHIFT_XH = 0.5     # no word moves further than this many letter heights
TIDY_EDGE = 4           # px of blank kept either side of the writing
TIDY_FALLBACK_XH = 17.0


def _paper_colour(strip):
    """The strip's own background colour: median of the pixels with no ink."""
    a = np.asarray(strip.convert("RGB"))
    w = _ink_weights(strip)
    px = a[w < 0.1] if w is not None else a.reshape(-1, 3)
    if px.size == 0:
        px = a.reshape(-1, 3)
    return tuple(int(v) for v in np.median(px, axis=0))


def tidy_line(strip, text, xh=None):
    """Straighten a generated line and give it natural word spacing.

    The model leaves words 2-3 letter heights apart and lets them drift up and
    down. The strip is cut into words at the gaps found by `find_word_gaps`,
    each word is trimmed to its ink, moved vertically onto the line's common
    baseline (the median of the words' own; a shift is limited to half a letter
    height, and words too small to measure -- a lone "." -- stay where the line
    is), and the words are re-joined about one letter height (`xh`, measured from
    the strip if not given) apart, each space varying +-10% deterministically
    with the text. A space already tighter than that is never widened. Height
    and paper colour are kept.

    Returns (strip, info). When the gaps cannot be found the strip is returned
    unchanged and info["tidied"] is False; info["baseline"] is the row the
    writing sits on in the returned strip (None for a blank strip).
    """
    info = {"tidied": False, "words": 0, "width_before": strip.width,
            "width_after": strip.width, "max_shift": 0.0, "baseline": None,
            "spread_before": 0.0, "spread_after": 0.0, "reason": ""}
    info["baseline"] = strip_baseline(strip)
    gaps = find_word_gaps(strip, text)
    if gaps is None:
        info["reason"] = "word gaps not found"
        return strip, info
    img = strip.convert("RGB")
    w = _ink_weights(img)
    if w is None:
        info["reason"] = "blank strip"
        return strip, info
    if xh is None:
        xh = strip_xheight(img) or TIDY_FALLBACK_XH
    xh = float(xh)
    H = img.height
    ink = w > 0.25
    colink = (w > 0.4).sum(axis=0) >= 2        # as find_word_gaps: specks are not ink

    # Cut into words and trim each to its ink.
    bounds = [0] + [v for g in gaps for v in g] + [img.width]
    tw = text.split()
    words = []
    for i in range(len(gaps) + 1):
        xa, xb = bounds[2 * i], bounds[2 * i + 1]
        cols = np.nonzero(colink[xa:xb])[0]
        if cols.size == 0:
            continue
        xa, xb = xa + int(cols[0]), xa + int(cols[-1]) + 1
        rows = np.nonzero(ink[:, xa:xb].any(axis=1))[0]
        crop = img.crop((xa, 0, xb, H))
        reliable = (xb - xa >= 1.2 * xh and i < len(tw)
                    and sum(c.isalnum() for c in tw[i]) >= 2)
        words.append({"img": crop, "x0": xa, "x1": xb, "top": int(rows[0]),
                      "bot": int(rows[-1]),
                      "base": strip_baseline(crop) if reliable else None})
    info["words"] = len(words)
    if not words:
        info["reason"] = "no ink"
        return strip, info

    # A word's own estimate is only trusted if it is near the line's: a capital
    # with a long crossbar ("The") puts the densest row at the top of the word.
    measured = [wd["base"] for wd in words if wd["base"] is not None]
    if measured:
        mid = float(np.median(measured))
        for wd in words:
            if wd["base"] is not None and abs(wd["base"] - mid) > 0.75 * xh:
                wd["base"] = None
        measured = [wd["base"] for wd in words if wd["base"] is not None]
    common = float(np.median(measured)) if measured else (info["baseline"] or 0.0)
    limit = TIDY_SHIFT_XH * xh
    for wd in words:
        if wd["base"] is None:
            wd["dy"] = 0
        else:
            dy = int(round(max(-limit, min(limit, common - wd["base"]))))
            wd["dy"] = max(-wd["top"], min(H - 1 - wd["bot"], dy))   # never cut ink off
    after = [wd["base"] + wd["dy"] for wd in words if wd["base"] is not None]
    info["max_shift"] = float(max(abs(wd["dy"]) for wd in words))
    info["spread_before"] = round(max(measured) - min(measured), 2) if measured else 0.0
    info["spread_after"] = round(max(after) - min(after), 2) if after else 0.0

    # Re-join: a natural space, never wider than the one it replaces.
    rng = random.Random(zlib.crc32(text.encode("utf-8")))
    xs, x = [], TIDY_EDGE
    before_gaps, after_gaps = [], []
    for i, wd in enumerate(words):
        if i:
            old = wd["x0"] - words[i - 1]["x1"]
            target = xh * TIDY_GAP_XH * (1.0 + rng.uniform(-TIDY_JITTER, TIDY_JITTER))
            gap = int(round(min(old, target)))
            before_gaps.append(old)
            after_gaps.append(gap)
            x += gap
        xs.append(x)
        x += wd["x1"] - wd["x0"]
    W = x + TIDY_EDGE
    out = Image.new("RGB", (W, H), _paper_colour(img))
    for wd, xo in zip(words, xs):
        out.paste(wd["img"], (xo, wd["dy"]))
    info.update({"tidied": True, "width_after": W, "baseline": common,
                 "gaps_before": before_gaps, "gaps_after": after_gaps})
    return out, info


def math_size_factor(style_path):
    """How much to scale equations so they match THIS hand's letter size.

    Equation size is derived from the nominal x-height, which assumes every
    style writes letters XHEIGHT_IN_STRIP pixels tall in the model's strip.
    Measured on real output, one hand wrote 11-18px (median 17), so equations
    sized by the nominal value stood taller than the words beside them. The
    letter height of each good line is recorded next to the width calibration
    and the median is used here. The style IMAGE is no use for this: it is
    cropped tight to the writing, so its letters fill the strip.

    Returns 1.0 until a line has been generated with this style.
    """
    try:
        xh = _calib_get(_style_id(Path(style_path).read_bytes()) + XH_SUFFIX)
    except Exception:
        xh = None
    if not xh:
        return 1.0
    return max(0.6, min(1.2, xh / XHEIGHT_IN_STRIP))


def _paste_max(canvas, img, x, y):
    """Add `img` (an ink mask) to `canvas` without one stroke erasing another."""
    box = (x, y, x + img.width, y + img.height)
    canvas.paste(ImageChops.lighter(canvas.crop(box), img), box)


def _hcat(parts, gap):
    """Join (mask, baseline) pieces left to right on a shared baseline."""
    if len(parts) == 1:
        return parts[0]
    asc = max(b for _, b in parts)
    desc = max(m.height - b for m, b in parts)
    w = sum(m.width for m, _ in parts) + gap * (len(parts) - 1)
    canvas = Image.new("L", (max(1, w), max(1, int(np.ceil(asc + desc)) + 1)), 0)
    x = 0
    for m, b in parts:
        _paste_max(canvas, m, x, int(round(asc - b)))
        x += m.width + gap
    return canvas, asc


class _MathKit:
    """Equations of one request, drawn lazily and cached, plus their pieces."""

    def __init__(self, profile, math, math_font, use_profile, x_height, content_w,
                 max_h=None, size_k=1.0):
        self.max_h = max_h
        self.size_k = float(size_k)
        self.items = math
        self.provider = mathdoc.make_provider(profile, math_font, bool(use_profile))
        self.x_height = float(x_height)
        self.content_w = int(content_w)
        self._eq = {}

    def _font_size(self, display):
        fs = max(14.0, self.x_height * MATH_SIZE_RATIO * self.size_k)
        return fs if display else fs * MATH_INLINE_SCALE

    def equation(self, idx, display):
        """{"mask", "base", "entry"} or {"error", "entry"} for equation idx."""
        key = (idx, bool(display))
        if key in self._eq:
            return self._eq[key]
        item = self.items[idx]
        latex = str(item.get("latex", ""))[:80]
        try:
            layout = item["layout"]
            em = max(1.0, float(layout.get("em") or 64.0))
            sc = max(0.05, min(mathdoc.MAX_KATEX_SCALE, self._font_size(display) / em))
            mask, base = mathdoc.layout_to_mask(layout, self.provider, scale=sc,
                                                padding=MATH_PAD)
            k = min(1.0, self.content_w / float(mask.width),
                    (self.max_h / float(mask.height)) if self.max_h else 1.0)
            if k < 1.0:                           # shrink to fit, re-drawn sharp
                sc *= k * 0.99
                mask, base = mathdoc.layout_to_mask(layout, self.provider, scale=sc,
                                                    padding=MATH_PAD)
            got = {"mask": mask, "base": base,
                   "entry": {"latex": latex, "display": bool(display),
                             "width": mask.width, "height": mask.height}}
        except Exception as e:
            got = {"error": True,
                   "entry": {"latex": latex, "display": bool(display),
                             "error": str(e)[:120]}}
        self._eq[key] = got
        return got

    def piece(self, tok):
        """One whitespace-delimited token that holds equations.

        Equations and any text typed directly against them ("E," or "(x)") are
        drawn together, left to right on one baseline, by the same glyph
        provider. Returns {"display", "mask", "base", "entries"}.
        """
        runs, txt = [], ""
        for c in tok:
            if mathdoc.PUA <= ord(c) <= mathdoc.PUA_END:
                if txt:
                    runs.append(("t", txt))
                    txt = ""
                runs.append(("e", ord(c) - mathdoc.PUA))
            else:
                txt += c
        if txt:
            runs.append(("t", txt))
        display = any(k == "e" and self.items[v].get("display") for k, v in runs)
        lit = self._font_size(display) * MATH_LITERAL_EM
        parts, entries = [], []
        for kind, val in runs:
            if kind == "e":
                eq = self.equation(val, bool(self.items[val].get("display")))
                entries.append(eq["entry"])
                if not eq.get("error"):
                    parts.append((eq["mask"], eq["base"]))
                else:               # as the glyph engine does: say it failed
                    for ch in "[maths error]":
                        got = self.provider.glyph(ch, lit, False)
                        if got is not None:
                            parts.append(got)
            else:
                for ch in val:
                    got = self.provider.glyph(ch, lit, False)
                    if got is not None:
                        parts.append(got)
        if not parts:
            parts = [(Image.new("L", (1, 1), 0), 0.0)]
        mask, base = _hcat(parts, max(1, int(round(lit * 0.05))))
        return {"display": display, "mask": mask, "base": float(base),
                "entries": entries}


def _strip_placeholders(text):
    return "".join(c for c in text
                   if not (mathdoc.PUA <= ord(c) <= mathdoc.PUA_END))


def _check_placeholders(text, math):
    count = len(math)
    if count > mathdoc.MAX_KATEX_EQUATIONS:
        raise ErukuError("Too many equations in one page (%d; the limit is %d)."
                         % (count, mathdoc.MAX_KATEX_EQUATIONS))
    for cp in mathdoc.has_placeholders(text):
        if cp - mathdoc.PUA >= count:
            raise ErukuError("The text refers to equation %d but only %d came with "
                             "it." % (cp - mathdoc.PUA + 1, count))




# ------------------------------------------------------- units, words and flow
# A page is laid out by flowing WORD images. The text is cut into generation
# units from the text alone (never from the page), each unit is generated once
# and cut into words, and the words are then placed by their real widths. So an
# edit regenerates only the units it touches, and the page width or text size
# changes nothing that was generated.
UNIT_MIN = 30               # a unit may end at a sentence end once it is this long
UNIT_MAX = 45               # ... and is broken at a word boundary before this
SPACE_JITTER = 0.10         # +-this share of variation in each word space
EQUALISE_SCALE = (0.85, 1.18)   # a unit is scaled to the median letter height within this
EQUALISE_GAIN = (1.0, 1.6)      # faint units are darkened within this; never lightened
INK_FLOOR = 0.25            # alpha above this is ink
BLANK_WIDTH_RATIO = 0.83    # tidied width / raw width of a line, for the gap a failed unit leaves
_CLOSERS = "\"')]}”’"


def _ends_sentence(word):
    w = word.rstrip(_CLOSERS)
    return w.endswith((".", "!", "?", "…"))


def _chars(words):
    return len(" ".join(words))


def _halve(words):
    """Two parts of nearly equal length, split at a word boundary."""
    if len(words) < 2:
        return [words]
    i = min(range(1, len(words)),
            key=lambda k: abs(_chars(words[:k]) - _chars(words[k:])))
    return [words[:i], words[i:]]


def _split_group(words):
    """Words that must be broken up (longer than UNIT_MAX) into units: filled
    greedily to UNIT_MAX, the last two units evened out if the last is short."""
    parts, cur = [], []
    for w in words:
        if cur and _chars(cur + [w]) > UNIT_MAX:
            parts.append(cur)
            cur = []
        cur.append(w)
    parts.append(cur)
    if len(parts) > 1 and _chars(parts[-1]) < UNIT_MIN:
        parts[-2:] = _halve(parts[-2] + parts[-1])
    return parts


def split_units(words):
    """Group a paragraph's prose words into generation units of roughly
    UNIT_MIN-UNIT_MAX characters, as strings.

    Pure function of the words: the page, the text size and the style play no
    part, so the line cache keeps hitting when they change. Units end at sentence
    ends: short sentences are gathered until a unit is UNIT_MIN long, a longer
    one is cut at word boundaries (_split_group), so an edit is contained up to
    the next sentence end. A unit shorter than MIN_CHARS is merged into the
    next one when the result stays within UNIT_MAX + MIN_CHARS, else into the
    previous one (only the short tail of a paragraph has to); only a paragraph
    that is itself short stays short.
    """
    sentences, cur = [], []
    for w in words:
        cur.append(w)
        if _ends_sentence(w):
            sentences.append(cur)
            cur = []
    if cur:
        sentences.append(cur)
    units, pend = [], []
    for sent in sentences:
        cand = pend + sent
        n = _chars(cand)
        if n <= UNIT_MAX:
            if n >= UNIT_MIN:
                units.append(cand)
                pend = []
            else:
                pend = cand
        else:
            units += _split_group(cand)
            pend = []
    if pend:
        units.append(pend)
    i = 0
    while len(units) > 1 and i < len(units):
        if _chars(units[i]) < MIN_CHARS:
            # Forward when that stays within bounds, so a unit that is already
            # generated (and cached) before the short one keeps its text.
            fwd = (i + 1 < len(units)
                   and _chars(units[i] + units[i + 1]) <= UNIT_MAX + MIN_CHARS)
            j = i + 1 if fwd or i == 0 else i - 1
            a, b = min(i, j), max(i, j)
            units[a:b + 1] = [units[a] + units[b]]
            i = a
        else:
            i += 1
    return [" ".join(u) for u in units]


def _parse_blocks(text, kit):
    """Text -> ("blank", None) | ("prose", items) | ("display", piece).

    A prose block is one paragraph (broken at a display equation); its items are
    ("w", word) and ("m", piece) for an inline equation with any text typed
    against it.
    """
    blocks = []
    for para in (text or "").replace("\t", "    ").split("\n"):
        if not para.strip():
            blocks.append(("blank", None))
            continue
        items = []
        for tok in para.split():
            if kit is not None and any(mathdoc.PUA <= ord(c) <= mathdoc.PUA_END for c in tok):
                piece = kit.piece(tok)
                if piece["display"]:
                    if items:
                        blocks.append(("prose", items))
                        items = []
                    blocks.append(("display", piece))
                else:
                    items.append(("m", piece))
            else:
                items.append(("w", tok))
        if items:
            blocks.append(("prose", items))
    return blocks


def _build_stream(blocks):
    """Blocks -> (stream, units): the items in document order and the units.

    Stream items: word {text, unit, pos, i}, eq {piece}, display {piece},
    break (a paragraph ends), blankrow. Each unit is {"text", "n", "cuts"}; cuts
    are the word positions inside it where an inline equation sits.
    """
    stream, units, index = [], [], 0
    for kind, val in blocks:
        if kind == "blank":
            stream.append({"kind": "blankrow"})
        elif kind == "display":
            stream.append({"kind": "display", "piece": val})
        else:
            texts = split_units([v for k, v in val if k == "w"])
            first = len(units)
            owner = []
            for ui, t in enumerate(texts):
                units.append({"text": t, "n": len(t.split()), "cuts": set()})
                owner += [(first + ui, p) for p in range(units[-1]["n"])]
            wi = 0
            for k, v in val:
                if k == "m":
                    if 0 < wi < len(owner) and owner[wi - 1][0] == owner[wi][0]:
                        # inside a unit: where its words must be split if they cannot be cut
                        units[owner[wi][0]]["cuts"].add(owner[wi][1])
                    stream.append({"kind": "eq", "piece": v})
                else:
                    stream.append({"kind": "word", "text": v, "unit": owner[wi][0],
                                   "pos": owner[wi][1], "i": index})
                    wi += 1
                    index += 1
            stream.append({"kind": "break"})
    return stream, units


def _unit_alpha(strip):
    """Ink coverage 0..1 of a strip on a FIXED scale, so a faint unit stays faint.

    (_ink_weights stretches each strip to its own range, which would hide the
    differences between units that the one-hand step has to correct.)
    """
    lum = np.asarray(strip.convert("L")).astype(np.float32) / 255.0
    bg = float(np.percentile(lum, 70))
    return np.clip((bg - lum - 0.05) / 0.70, 0.0, 1.0)


def _cut_words(strip, alpha, text, base):
    """Ink-tight word images of a tidied strip, or None if the gaps cannot be found."""
    words = text.split()
    gaps = find_word_gaps(strip, text)
    w = _ink_weights(strip)
    if gaps is None or w is None or len(gaps) != len(words) - 1:
        return None
    colink = (w > 0.4).sum(axis=0) >= 2
    ink = alpha > INK_FLOOR
    bounds = [0] + [v for g in gaps for v in g] + [strip.width]
    out = []
    for i, word in enumerate(words):
        cols = np.nonzero(colink[bounds[2 * i]:bounds[2 * i + 1]])[0]
        if cols.size == 0:
            return None
        xa = bounds[2 * i] + int(cols[0])
        xb = bounds[2 * i] + int(cols[-1]) + 1
        rows = np.nonzero(ink[:, xa:xb].any(axis=1))[0]
        if rows.size == 0:
            return None
        top, bot = int(rows[0]), int(rows[-1]) + 1
        out.append({"text": word, "alpha": alpha[top:bot, xa:xb], "base": base - top})
    return out


def _whole_unit(strip, alpha, text, base):
    """The whole unit as one ink-tight image (when its words cannot be cut), or None."""
    x0, x1 = ink_extent(strip) or (0, strip.width)
    rows = np.nonzero((alpha[:, x0:x1] > INK_FLOOR).any(axis=1))[0]
    if rows.size == 0:
        return None
    top, bot = int(rows[0]), int(rows[-1]) + 1
    return {"text": text, "alpha": alpha[top:bot, x0:x1], "base": base - top}


WIDE_RETRY = 1.20           # a unit this much wider per character than the style's median is redone
_RETRIED = set()            # cache keys already retried in this process (one retry only)


def _width_per_char(img, text):
    return img.width / float(max(1, len(text)))


def _generate_unit(text, style_path, style_text, job, cal):
    """generate_line for one unit, with one retry if it came out letter-spaced.

    The model is not deterministic: a unit sometimes comes out far wider per
    character than the style's usual (`cal`, the calibrated median). Then it is
    generated once more, and whichever of the two is closer to the median is kept
    and left in the line cache (the retry itself overwrites the cache, so the
    first strip is put back if it wins). Carrier-path units are exempt.
    """
    img, rep = generate_line(style_path, text, style_text, job=job)
    rep["text"] = text
    if not (cal and rep["ok"] and not rep.get("carrier")):
        return img, rep
    first = _width_per_char(img, text)
    if first <= WIDE_RETRY * cal:
        return img, rep
    key = _cache_key(style_path.read_bytes(), text, style_text)
    if key in _RETRIED:
        return img, rep
    _RETRIED.add(key)
    img2, rep2 = generate_line(style_path, text, style_text, use_cache=False, job=job)
    rep2["text"] = text
    if rep2.get("stopped") == "cancelled":
        return img2, rep2
    second = _width_per_char(img2, text) if rep2["ok"] else None
    keep2 = second is not None and abs(second - cal) < abs(first - cal)
    if not keep2 and rep2["ok"]:
        _cache_put(CACHE_DIR / (key + ".png"), img)
    kept, krep = (img2, rep2) if keep2 else (img, rep)
    krep["retry"] = {"first_px_per_char": round(first, 1),
                     "second_px_per_char": None if second is None else round(second, 1),
                     "median_px_per_char": cal, "kept": "second" if keep2 else "first"}
    krep["seconds"] = round(rep.get("seconds", 0) + rep2.get("seconds", 0), 1)
    return kept, krep


def _make_unit(u, style_path, style_text, job, style_xh, cal=None):
    """Generate one unit (cache and carrier as for any line), tidy it, cut it into
    words. Fills u: rep, ok, cancelled, and for a good unit xh, dark, base and
    either words or whole. A unit written fine but with no ink to cut is not ok
    and its report says reason "uncut" (the style image is not the problem)."""
    img, rep = _generate_unit(u["text"], style_path, style_text, job, cal)
    u.update({"rep": rep, "ok": False, "words": None, "whole": None, "s": 1.0,
              "gain": 1.0, "cancelled": rep.get("stopped") == "cancelled",
              "runs": None, "displaced": False, "run_reps": None})
    if u["cancelled"] or not rep["ok"]:
        return
    strip, tinfo = tidy_line(img, u["text"], style_xh)
    rep["tidy"] = tinfo
    base = tinfo["baseline"]
    if base is None:
        base = BASE_FRAC * strip.height
    alpha = _unit_alpha(strip)
    ink = alpha[alpha > INK_FLOOR]
    if ink.size == 0:
        rep.update({"ok": False, "reason": "uncut"})
        return
    u["words"] = _cut_words(strip, alpha, u["text"], base)
    if u["words"] is None:
        u["whole"] = _whole_unit(strip, alpha, u["text"], base)
        if u["whole"] is None:
            rep.update({"ok": False, "reason": "uncut"})
            return
    u.update({"ok": True, "base": float(base), "dark": float(np.median(ink)),
              "xh": float(strip_xheight(strip) or TIDY_FALLBACK_XH)})


def _make_runs(u, style_path, style_text, job, style_xh, cal):
    """A unit that could not be cut but has an inline equation inside: write the
    runs of words before, between and after the equations as units of their own,
    so the equation can sit between them. u["runs"] = [(first word position,
    unit)] if every run was written; otherwise the unit stays whole and
    u["displaced"] says its equations land after it. u["run_reps"] holds the
    reports (flagged "run")."""
    words = u["text"].split()
    edges = [0] + sorted(u["cuts"]) + [len(words)]
    runs = []
    for a, b in zip(edges, edges[1:]):
        sub = {"text": " ".join(words[a:b]), "n": b - a, "cuts": set()}
        _make_unit(sub, style_path, style_text, job, style_xh, cal)
        sub["rep"]["run"] = True
        runs.append((a, sub))
        if sub["cancelled"]:
            u["cancelled"] = True
            break
        if not sub["ok"]:
            break
    u["run_reps"] = [sub["rep"] for _, sub in runs]
    if len(runs) == len(edges) - 1 and all(sub["ok"] for _, sub in runs):
        u["runs"] = runs
    elif not u["cancelled"]:
        u["displaced"] = True
        u["rep"]["displaced"] = True


def _equalise(units):
    """One hand: scale each good unit to the median letter height and darken the
    units fainter than the median. Measured on the unit, not per word."""
    good = [u for u in units if u["ok"]]
    if not good:
        return
    mxh = float(np.median([u["xh"] for u in good]))
    mdk = float(np.median([u["dark"] for u in good]))
    for u in good:
        u["s"] = min(EQUALISE_SCALE[1], max(EQUALISE_SCALE[0], mxh / u["xh"]))
        u["gain"] = min(EQUALISE_GAIN[1], max(EQUALISE_GAIN[0], mdk / u["dark"]))
        u["rep"]["scale"] = round(u["s"], 3)
        u["rep"]["gain"] = round(u["gain"], 3)


def _word_image(wd, s, gain, max_w):
    """(ink mask, baseline row) of a word at scale s, no wider than max_w."""
    a = wd["alpha"]
    if a.shape[1] * s > max_w:
        s = max_w / float(a.shape[1])
    tw = max(1, min(int(max_w), int(round(a.shape[1] * s))))
    th = max(1, int(round(a.shape[0] * s)))
    m = Image.fromarray((np.clip(a * gain, 0, 1) * 255).astype(np.uint8), "L")
    return m.resize((tw, th), Image.LANCZOS), wd["base"] * s


def _piece_image(piece, max_w):
    m, base = piece["mask"], piece["base"]
    if m.width > max_w:                         # shrink to fit the row
        k = max_w / float(m.width)
        m = m.resize((max(1, int(max_w)), max(1, int(m.height * k))), Image.LANCZOS)
        base *= k
    return m, base


def _flow(atoms, content_w, space):
    """Place atoms greedily, by real width, into rows no wider than content_w.

    atoms: ink / blank ({"kind", "w", "key"}), "display" (its own centred row),
    "break" (end the row), "blankrow" (an empty row). The space before an atom is
    `space` +-SPACE_JITTER, seeded from the previous atom's key, so the same text
    always gets the same spacing. Returns rows {"atoms": [(atom, x)], "centre"}.
    """
    rows, cur, x, prev = [], [], 0, None

    def close():
        nonlocal cur, x, prev
        if cur:
            rows.append({"atoms": cur, "centre": False})
        cur, x, prev = [], 0, None

    for a in atoms:
        k = a["kind"]
        if k == "break":
            close()
        elif k == "blankrow":
            close()
            rows.append({"atoms": [], "centre": False})
        elif k == "display":
            close()
            rows.append({"atoms": [(a, 0)], "centre": True})
        else:
            gap = 0.0
            if cur:
                r = random.Random(zlib.crc32(prev.encode("utf-8")))
                gap = space * (1.0 + r.uniform(-SPACE_JITTER, SPACE_JITTER))
                if x + gap + a["w"] > content_w:
                    close()
                    gap = 0.0
            px = int(x + gap)
            cur.append((a, px))
            x = px + a["w"]
            prev = a["key"]
    close()
    return rows


def _compose_row(row):
    """A flowed row -> its ink canvas on one baseline, or None if nothing to draw.

    {"alpha", "A" (baseline from top), "D" (below it), "Aq" and "Dq" (the same for
    the equations alone: only they can make a row need more than one line slot),
    "boxes": [(map entry, box)]} with boxes in canvas pixels.
    """
    inks = [(a, x) for a, x in row["atoms"] if a["kind"] != "blank"]
    if not inks:
        return None
    A = max(0.0, max(a["base"] for a, _ in inks))
    D = max(0.0, max(a["img"].height - a["base"] for a, _ in inks))
    eqs = [a for a, _ in inks if a["map"] is None]
    Aq = max([0.0] + [a["base"] for a in eqs])
    Dq = max([0.0] + [a["img"].height - a["base"] for a in eqs])
    W = max(x + a["w"] for a, x in row["atoms"])
    canvas = Image.new("L", (max(1, W), max(1, int(np.ceil(A + D)) + 1)), 0)
    boxes = []
    for a, x in inks:
        y = int(round(A - a["base"]))
        _paste_max(canvas, a["img"], x, y)
        if a["map"] is not None:
            boxes.append((a["map"], (x, y, x + a["img"].width, y + a["img"].height)))
    return {"alpha": canvas, "A": A, "D": D, "Aq": Aq, "Dq": Dq, "boxes": boxes,
            "centre": row["centre"]}


def _shrink_row(c, f):
    """Scale a composed row by f, keeping its boxes on its ink."""
    al = c["alpha"]
    nw, nh = max(1, int(al.width * f)), max(1, int(al.height * f))
    c["boxes"] = [(m, (int(x0 * nw / al.width), int(y0 * nh / al.height),
                       int(np.ceil(x1 * nw / al.width)), int(np.ceil(y1 * nh / al.height))))
                  for m, (x0, y0, x1, y1) in c["boxes"]]
    c["alpha"] = al.resize((nw, nh), Image.LANCZOS)
    for k in ("A", "D", "Aq", "Dq"):
        c[k] *= f


def render(profile, text, style_path, style_text="", job=None, math=None,
           math_font=None, math_use_profile=False, **overrides):
    """Render text with Eruku, laid out like the glyph engine by flowing words.

    The text is cut into generation units (see split_units), each unit is
    generated once, tidied and cut into word images, the units are matched to one
    hand (_equalise), and the words are flowed into rows by their real widths
    (_flow). With `math` (a list of {"display", "latex", "layout"}) the text holds
    one private-use character per equation; they are drawn from the KaTeX layouts
    and flow as items among the words, display equations on a row of their own.

    The result has `lines` (rows on the pages) and `words`: for each word drawn,
    {"index", "text", "unit", "page", "row", "box": [x0, y0, x1, y1]} in page
    pixels. A unit whose words could not be cut is one entry with "whole": True.
    `words_placed` counts the words drawn; `words_dropped` and
    `equations_dropped` count what a limit or Stop left out; `whole_units`
    counts uncut units that had an equation inside whose runs could not be
    written either, so the equation sits after the unit instead of inside it.
    """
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

    kit = None
    if math is None:
        text = _strip_placeholders(text or "")
    elif mathdoc.has_placeholders(text):
        _check_placeholders(text, math)
        kit = _MathKit(profile, math, math_font, math_use_profile, x_height, content_w,
                       max_h=None if page_h is None else page_h - 2 * margin,
                       size_k=math_size_factor(style_path))

    sid = _style_id(style_path.read_bytes())
    cal = _calib_get(sid)
    ppc = cal or PX_PER_CHAR
    style_xh = _calib_get(sid + XH_SUFFIX)

    stream, units = _build_stream(_parse_blocks(text, kit))
    truncated = len(units) > MAX_LINES
    todo = units[:MAX_LINES]
    set_progress(job, stage="load", total=len(todo), done=0,
                 backend=active_backend(), model_ready=_model is not None)

    reports = []
    done = 0
    cancelled = False
    for u in todo:
        if is_cancelled(job):
            cancelled = True
            set_progress(job, stage="cancelled", done=done, total=len(todo))
            break
        set_progress(job, stage="generate", done=done, total=len(todo), line=u["text"])
        _make_unit(u, style_path, style_text, job, style_xh, cal)
        if u["ok"] and u["words"] is None and u["cuts"]:
            _make_runs(u, style_path, style_text, job, style_xh, cal)
        if u["cancelled"]:                          # Stop pressed mid-unit
            cancelled = True
            set_progress(job, stage="cancelled", done=done, total=len(todo))
            break
        reports.append(u["rep"])
        reports.extend(u["run_reps"] or [])
        done += 1
        set_progress(job, stage="generate", done=done, total=len(todo),
                     line=u["text"], last_ok=u["rep"]["ok"],
                     cached=u["rep"].get("cached", False))
    made = units[:done]
    # The units that are drawn: a unit written as runs is drawn by its runs.
    drawn = [x for u in made for x in ([sub for _, sub in u["runs"]] if u["runs"] else [u])]
    _equalise(drawn)
    good = [u for u in drawn if u["ok"]]

    # Items in document order -> atoms to flow. Only what was generated is laid
    # out: the stream stops at the first word of a unit that never ran.
    atoms, math_out, placed, cut_at = [], [], 0, None
    for si, s in enumerate(stream):
        k = s["kind"]
        if k == "word":
            if s["unit"] >= done:
                cut_at = si
                break
            u, pos = units[s["unit"]], s["pos"]
            if u["runs"]:
                start, u = [r for r in u["runs"] if r[0] <= pos][-1]
                pos -= start
            if not u["ok"]:            # failed writing: leave the space it would have taken
                w = min(content_w, max(1, int(len(s["text"]) * ppc * BLANK_WIDTH_RATIO * scale)))
                atoms.append({"kind": "blank", "w": w, "key": s["text"]})
                continue
            placed += 1
            if u["words"] is not None:
                wd = u["words"][pos]
                entry = {"index": s["i"], "text": s["text"], "unit": s["unit"]}
            elif pos == 0:             # gaps not found: the unit is one unbreakable item
                wd = u["whole"]
                entry = {"index": s["i"], "text": u["text"], "unit": s["unit"], "whole": True}
            else:
                continue
            img, base = _word_image(wd, scale * u["s"], u["gain"], content_w)
            atoms.append({"kind": "ink", "img": img, "base": base, "w": img.width,
                          "key": entry["text"], "map": entry})
        elif k in ("eq", "display"):
            img, base = _piece_image(s["piece"], content_w)
            math_out.extend(s["piece"]["entries"])
            atoms.append({"kind": "display" if k == "display" else "ink", "img": img,
                          "base": base, "w": img.width, "key": "\0eq", "map": None})
        else:
            atoms.append({"kind": k})

    rest = stream[cut_at:] if cut_at is not None else []
    words_dropped = sum(1 for x in rest if x["kind"] == "word")
    equations_dropped = sum(1 for x in rest if x["kind"] in ("eq", "display"))

    strip_h = max(1, int(STRIP_H * scale))
    if good:
        space = float(np.median([u["xh"] * u["s"] for u in good])) * scale
        default_asc = float(np.median([u["base"] * u["s"] for u in good])) * scale
    else:
        space, default_asc = x_height, BASE_FRAC * strip_h

    # Rows are not all one line tall: an equation makes a row taller, and then it
    # takes extra line slots so the lines after it stay on the paper's rules.
    rows = []
    for fr in _flow(atoms, content_w, space):
        c = _compose_row(fr)
        rows.append({"alpha": None if c is None else c["alpha"], "slots": 1, "dy": 0,
                     "x": 0, "c": c})
    fixed_lpp = (None if page_h is None
                 else max(1, int((page_h - 2 * margin) // line_h)))
    for r in rows:
        c = r["c"]
        if c is None:
            continue
        while True:
            # Handwriting always fits its slot (loops may touch the next line, as
            # they do on paper); only an equation can need more room.
            up = max(0.0, c["Aq"] - default_asc)
            down = max(0.0, c["Dq"] - (max(strip_h, line_h) - default_asc))
            # An equation that sticks out gets a little air beyond its own
            # extent, so it never touches the neighbouring lines. The baseline
            # itself stays a whole number of slots down, on the paper's rule.
            air = 0.2 * line_h
            up_slots = int(np.ceil((up + air) / line_h - 1e-9)) if up > 0 else 0
            down_slots = int(np.ceil((down + air) / line_h - 1e-9)) if down > 0 else 0
            slots = 1 + up_slots + down_slots
            if fixed_lpp is None or slots <= fixed_lpp or c["A"] + c["D"] < 8:
                break
            _shrink_row(c, 0.92)              # taller than a page: scale it, aspect kept
        r["alpha"] = c["alpha"]
        r["x"] = max(0, (content_w - c["alpha"].width) // 2) if c["centre"] else 0
        r["slots"] = slots
        r["dy"] = up_slots * line_h + default_asc - c["A"]

    total_slots = sum(r["slots"] for r in rows)
    if page_h is None:
        page_h = int(margin * 2 + max(1, total_slots) * line_h)
    lines_per_page = max(1, int((page_h - 2 * margin) // line_h))

    # Paginate by slots: a tall row moves whole to the next page.
    page_rows, cur, used = [], [], 0
    for r in rows:
        r["slots"] = min(r["slots"], lines_per_page)
        if cur and used + r["slots"] > lines_per_page:
            page_rows.append(cur)
            cur, used = [], 0
        cur.append((used, r))
        used += r["slots"]
    page_rows.append(cur)

    paper_rgb = glyph_render.PAPER_COLORS.get(opts["paper"], (255, 255, 255))
    ink_rgb = glyph_render._hex_to_rgb(glyph_render.resolve_ink(opts))
    pages, word_map = [], []
    for pi, chunk in enumerate(page_rows):
        page = glyph_render._paper((page_w, page_h), opts["paper"], x_height,
                                   margin, line_h,
                                   sum(r["slots"] for _, r in chunk))
        if opts["paper"] == "transparent":
            page = Image.new("RGBA", (page_w, page_h), (0, 0, 0, 0))
        for ri, (slot, r) in enumerate(chunk):
            if r["alpha"] is None:
                continue
            a = r["alpha"]
            # The model returns dark-on-white; the alpha is its ink, so the ink
            # colour and paper choice still apply.
            layer = Image.new("RGB", a.size, ink_rgb)
            ox, oy = margin + r["x"], int(margin + slot * line_h + r["dy"])
            page.paste(layer, (ox, oy), a)
            for m, (x0, y0, x1, y1) in r["c"]["boxes"]:
                word_map.append(dict(m, page=pi, row=ri, box=[ox + x0, oy + y0, ox + x1, oy + y1]))
        pages.append(page)
    word_map.sort(key=lambda m: m["index"])

    if not cancelled:
        set_progress(job, stage="compose", done=done, total=len(todo))
    unit_reps = [r for r in reports if not r.get("run")]
    failed = [r for r in unit_reps if not r["ok"]]
    set_progress(job, stage="cancelled" if cancelled else "done",
                 done=done, total=len(todo))
    return {
        "pages": pages or [Image.new("RGB", (page_w, page_h or 400), paper_rgb)],
        "lines": len(rows),
        "reports": reports,
        "failed": len(failed),
        "cancelled": cancelled,
        "truncated": truncated,
        "cached_lines": sum(1 for r in unit_reps if r.get("cached")),
        "units_done": done,
        "words_placed": placed,
        "words_dropped": words_dropped,
        "equations_dropped": equations_dropped,
        "whole_units": sum(1 for u in made if u["displaced"]),
        "seconds": round(sum(r.get("seconds", 0) for r in reports), 1),
        "missing": [],
        "substituted": [],
        "math": math_out,
        "words": word_map,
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
        gen = _generate_raw(Path(path), text, "")[0]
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
