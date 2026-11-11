"""Compose arbitrary text out of a profile's stored glyphs.

Everything is driven by the x-height unit. Pick a target x-height in output
pixels and each stored glyph scales to it, landing at its recorded ascent above
the baseline -- which is what makes 'p' hang and 'b' rise correctly regardless
of whether the sample came from a phone canvas or a 300dpi scan.

Naturalness comes from three cheap tricks, not from a model:
  * a different stored sample each time a letter repeats,
  * per-glyph scale/rotation jitter,
  * a slow random-walk drift of the baseline across each line.
"""
import io
import math
import math as _math    # render() has a `math` parameter that shadows the module
import random
import re

import numpy as np
from PIL import Image, ImageChops, ImageDraw

from . import profiles

PAGE_PRESETS = {                 # width, height in px
    "a4": (1240, 1754),          # A4 at 150 dpi
    "letter": (1275, 1650),
    "a5": (874, 1240),
}
RULE_STEP_MM = {"college": 7.1, "wide": 8.7, "grid5": 5.0}

DPI = 150.0                      # PAGE_PRESETS are sized at this
MM = DPI / 25.4                  # pixels per millimetre

PAPER_COLORS = {
    "plain": (255, 255, 255),
    "cream": (252, 247, 233),
    "ruled": (255, 255, 255),
    "grid": (255, 255, 255),
    "college": (255, 255, 255),  # 7.1mm rule + red margin, US college ruled
    "wide": (255, 255, 255),     # 8.7mm rule
    "grid5": (255, 255, 255),    # 5mm squares, the European maths pad
    # Dark note-taking app pages. Ink defaults to white on these -- see
    # DARK_PAPERS below, which the renderer uses to flip the default ink.
    "notebook": (30, 30, 33),
    "blackboard": (22, 28, 25),
}

# Papers whose ink should default to light rather than dark.
DARK_PAPERS = {"notebook", "blackboard"}

DEFAULTS = {
    "x_height": 22,
    "tracking": 0.10,
    "word_space": 0.55,
    "line_height": 2.9,
    "jitter_baseline": 0.05,
    "jitter_rotation": 1.8,
    "jitter_scale": 0.05,
    "ink": "#1a2b6d",
    "paper": "plain",
    "page": "a4",
    "width": 1000,
    "margin": 90,
    "seed": None,
}


# Allowed range for each numeric option. Values outside are clamped, not
# refused, so a slider dragged too far still renders something sensible.
OPTION_RANGES = {
    "x_height": (8, 200),
    "tracking": (-0.5, 2.0),
    "word_space": (0.0, 5.0),
    "line_height": (1.0, 6.0),
    "jitter_baseline": (0.0, 1.0),
    "jitter_rotation": (0.0, 30.0),
    "jitter_scale": (0.0, 1.0),
    "width": (200, 4000),
    "margin": (0, 500),
    "seed": (-2 ** 31, 2 ** 31 - 1),
}
INT_OPTIONS = {"width", "margin", "seed"}
PAPER_NAMES = set(PAPER_COLORS) | {"transparent"}
MAX_TEXT_CHARS = 20000        # one render; roughly a dozen pages of handwriting
_INK_RE = re.compile(r"#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})")


def sanitize_options(opts, strict=True):
    """Range-check and coerce render options. Returns a new dict.

    Only keys in DEFAULTS are kept. A value of None means "not set" and is
    passed through. With strict=True a wrong type or an unknown paper/page/ink
    raises ValueError (for requests); with strict=False the option falls back
    to its default instead (for settings already stored on a profile).
    """
    out = {}
    for key, val in (opts or {}).items():
        if key not in DEFAULTS:
            continue
        try:
            if val is None:
                if strict:
                    out[key] = None
                else:
                    out[key] = DEFAULTS[key]
                continue
            if key in OPTION_RANGES:
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ValueError("%s must be a number" % key)
                if isinstance(val, float) and not math.isfinite(val):
                    raise ValueError("%s must be a finite number" % key)
                lo, hi = OPTION_RANGES[key]
                val = max(lo, min(hi, val))
                if key in INT_OPTIONS:
                    val = int(round(val))
            elif key == "ink":
                if not isinstance(val, str) or not _INK_RE.fullmatch(val.strip()):
                    raise ValueError("ink must be a colour like #1a2b6d")
                val = val.strip()
            elif key == "paper":
                if val not in PAPER_NAMES:
                    raise ValueError("unknown paper %r" % (val,))
            elif key == "page":
                if val not in PAGE_PRESETS and val != "auto":
                    raise ValueError("unknown page size %r" % (val,))
            out[key] = val
        except ValueError:
            if strict:
                raise
            out[key] = DEFAULTS[key]
    return out


def _hex_to_rgb(s):
    s = (s or "#000000").lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    try:
        return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        return (0, 0, 0)


class GlyphBank:
    """Loads and caches a profile's glyph images, and handles substitutions."""

    def __init__(self, profile):
        self.profile = profile
        self.pid = profile["id"]
        self.chars = profile["chars"]
        self._cache = {}
        self._last = {}          # per-character: last sample used, to avoid repeats
        self.missing = set()
        self.substituted = set()

    def image(self, ch, sample_id):
        key = (ch, sample_id)
        if key not in self._cache:
            mask = profiles.load_glyph_mask(self.pid, ch, sample_id)
            self._cache[key] = Image.fromarray((mask * 255).astype(np.uint8), "L")
        return self._cache[key]

    def pick(self, ch, rng):
        """Return (source_char, sample, height_scale) or None if unrenderable."""
        samples = self.chars.get(ch)
        scale = 1.0
        src = ch
        if not samples:
            # Case fallback: a capital drawn from a lowercase sample reads far
            # better than a hole in the middle of a word.
            alt = ch.swapcase()
            if ch != alt and self.chars.get(alt):
                samples, src = self.chars[alt], alt
                scale = 1.38 if ch.isupper() else 0.74
                self.substituted.add(ch)
            else:
                self.missing.add(ch)
                return None
        if len(samples) > 1:
            pool = [s for s in samples if s["id"] != self._last.get(src)] or samples
            sample = rng.choice(pool)
        else:
            sample = samples[0]
        self._last[src] = sample["id"]
        return src, sample, scale


def _plan_word(word, bank, unit, opts, rng):
    """Choose the actual samples for a word up front, so measured width == drawn width."""
    glyphs, width = [], 0.0
    tracking = opts["tracking"] * unit
    for ch in word:
        got = bank.pick(ch, rng)
        if got is None:
            continue
        src, sample, hscale = got
        jscale = 1.0 + rng.uniform(-opts["jitter_scale"], opts["jitter_scale"])
        sc = unit * hscale * jscale
        # A font knows its own advance width; captured glyphs are bare ink, so
        # they fall back to the ink width plus tracking.
        adv = sample.get("adv", sample["w"]) * sc + tracking
        glyphs.append({
            "char": ch, "src": src, "sample": sample, "sc": sc,
            "rot": rng.uniform(-opts["jitter_rotation"], opts["jitter_rotation"]),
            "dx": width,
        })
        width += adv
    return glyphs, width


def layout(text, bank, opts):
    """Word-wrap into lines of positioned glyphs."""
    unit = float(opts["x_height"])
    rng = random.Random(opts.get("seed"))
    space = opts["word_space"] * unit
    max_w = opts["_content_w"]

    lines = []
    for para in (text or "").replace("\t", "    ").split("\n"):
        words = [w for w in para.split(" ")]
        cur, cur_w = [], 0.0
        for word in words:
            if word == "":
                cur_w += space
                continue
            glyphs, w = _plan_word(word, bank, unit, opts, rng)
            if not glyphs:
                continue
            if cur and cur_w + w > max_w:
                lines.append(cur)
                cur, cur_w = [], 0.0
            for g in glyphs:
                g = dict(g)
                g["x"] = cur_w + g["dx"]
                cur.append(g)
            cur_w += w + space
        lines.append(cur)          # keeps blank lines in the output
    return lines


def resolve_ink(opts):
    """White ink on a dark page, unless a colour was chosen deliberately.

    Both engines call this so a notebook page looks the same either way.
    """
    ink = opts.get("ink") or DEFAULTS["ink"]
    if opts.get("paper") in DARK_PAPERS and ink == DEFAULTS["ink"]:
        return "#f4f4f2"
    return ink


def _paper(size, kind, unit, margin, line_h, n_lines):
    bg = PAPER_COLORS.get(kind, (255, 255, 255))
    img = Image.new("RGB", size, bg)
    if kind in DARK_PAPERS:
        # Faint rules across the whole page, the way a tablet notes app draws
        # them -- they continue past the writing rather than stopping at it.
        d = ImageDraw.Draw(img)
        w, h = size
        rule = (58, 58, 62) if kind == "notebook" else (52, 64, 56)
        step = max(18.0, float(line_h))
        y = margin * 0.5
        while y < h - 4:
            d.line([(0, y), (w, y)], fill=rule, width=1)
            y += step
        return img
    # Real stationery rulings: spacing is set in millimetres and does not move
    # when the text size changes, unlike "ruled", which follows the baselines.
    if kind in ("college", "wide", "grid5"):
        d = ImageDraw.Draw(img)
        w, h = size
        if kind == "grid5":
            step = 5.0 * MM
            x = 0.0
            while x < w:
                d.line([(x, 0), (x, h)], fill=(205, 220, 234), width=1)
                x += step
            y = 0.0
            while y < h:
                d.line([(0, y), (w, y)], fill=(205, 220, 234), width=1)
                y += step
        else:
            step = (7.1 if kind == "college" else 8.7) * MM
            top = 3.0 * MM
            y = top
            while y < h - 4:
                d.line([(margin * 0.35, y), (w - margin * 0.35, y)],
                       fill=(168, 199, 226), width=1)
                y += step
            mx = margin - 0.35 * margin
            d.line([(mx, 0), (mx, h)], fill=(226, 150, 150), width=2)
        return img
    if kind not in ("ruled", "grid"):
        return img
    d = ImageDraw.Draw(img)
    w, h = size
    if kind == "ruled":
        # Rules land exactly on the text baselines -- the point of ruled paper.
        for i in range(n_lines + 2):
            y = margin + unit + i * line_h
            if y < h - 8:
                d.line([(margin * 0.5, y), (w - margin * 0.5, y)], fill=(198, 218, 236), width=1)
        d.line([(margin - 22, 0), (margin - 22, h)], fill=(232, 176, 176), width=2)
    else:
        step = max(12, int(unit))
        for x in range(0, w, step):
            d.line([(x, 0), (x, h)], fill=(226, 234, 242), width=1)
        for y in range(0, h, step):
            d.line([(0, y), (w, y)], fill=(226, 234, 242), width=1)
    return img


def render(profile, text, font_path=None, render_math=True, math=None,
           math_font=None, math_use_profile=False, **overrides):
    """Render `text` in the profile's handwriting. Returns pages + a report.

    With `font_path`, a handwriting font stands in for captured glyphs. Layout,
    jitter and pagination are identical either way, so a font gets the same
    realism treatment instead of looking like typed text.
    """
    opts = dict(DEFAULTS)
    opts.update({k: v for k, v in (profile.get("settings") or {}).items() if k in DEFAULTS})
    opts.update({k: v for k, v in overrides.items() if v is not None})
    opts = {**opts, **sanitize_options(opts, strict=False)}     # never divide by a bad stored value

    unit = float(opts["x_height"])
    margin = int(opts["margin"])
    line_h = opts["line_height"] * unit

    # On real stationery the writing sits ON the rules, so the ruling sets the
    # line height rather than the other way round. If the text is too big for
    # one rule, it takes every second (or third) line, like people do.
    rule_mm = RULE_STEP_MM.get(opts["paper"])
    baseline0 = margin + unit
    if rule_mm:
        step = rule_mm * MM
        while step < unit * 1.75:
            step += rule_mm * MM
        line_h = step
        top = 3.0 * MM
        n = _math.ceil((margin + unit - top) / step)
        baseline0 = top + n * step

    if opts["page"] in PAGE_PRESETS:
        page_w, page_h = PAGE_PRESETS[opts["page"]]
    else:
        page_w, page_h = int(opts["width"]), None      # auto-height single page
    opts["_content_w"] = max(40, page_w - 2 * margin)

    if font_path:
        from .fonts import FontBank
        bank = FontBank(font_path)
        # Use the font's own metrics unless the caller asked for something else,
        # otherwise tracking is applied twice and words run together.
        if "tracking" not in overrides:
            opts["tracking"] = bank.native_tracking
        if "word_space" not in overrides:
            opts["word_space"] = bank.space_adv
    else:
        bank = GlyphBank(profile)

    # Equations become private-use glyphs the bank can draw, so wrapping,
    # line breaking and pagination below need no special cases.
    math_report = []
    if math is not None:
        # Equations already laid out by KaTeX in the browser: text holds one
        # private-use character per equation (see mathdoc.prepare_katex).
        from . import mathdoc
        provider = mathdoc.make_provider(profile, math_font, math_use_profile)
        text, bank, math_report = mathdoc.prepare_katex(
            text, math, bank, unit, provider)
    elif render_math:
        from . import mathdoc
        text, bank, math_report = mathdoc.prepare(text, bank, unit)

    lines = layout(text, bank, opts)

    if page_h is None:
        lines_per_page = len(lines) or 1
        page_h = int(margin * 2 + max(1, len(lines)) * line_h)
    else:
        lines_per_page = max(1, int((page_h - 2 * margin) // line_h))

    ink = _hex_to_rgb(resolve_ink(opts))
    rng = random.Random((opts.get("seed") or 0) + 991)
    pages = []

    for pstart in range(0, max(1, len(lines)), lines_per_page):
        chunk = lines[pstart:pstart + lines_per_page]
        canvas = Image.new("L", (page_w, page_h), 0)       # accumulated ink alpha
        for li, line in enumerate(chunk):
            baseline = baseline0 + li * line_h
            # Slow random walk: a human's line sags and recovers, it doesn't
            # jitter independently at every letter.
            drift, dv = 0.0, 0.0
            amp = opts["jitter_baseline"] * unit
            for g in line:
                dv += rng.uniform(-amp, amp) * 0.35
                dv = max(-amp * 0.5, min(amp * 0.5, dv))
                drift = max(-amp * 2, min(amp * 2, drift + dv))

                s, sc = g["sample"], g["sc"]
                gw = max(1, int(round(s["w"] * sc)))
                gh = max(1, int(round(s["h"] * sc)))
                img = bank.image(g["src"], s["id"]).resize((gw, gh), Image.LANCZOS)
                ox = oy = 0
                if abs(g["rot"]) > 0.05:
                    img = img.rotate(g["rot"], resample=Image.BICUBIC, expand=True)
                    ox, oy = (img.width - gw) // 2, (img.height - gh) // 2
                x = int(round(margin + g["x"] - ox))
                y = int(round(baseline - s["ascent"] * sc + drift - oy))
                if x + img.width <= 0 or y + img.height <= 0 or x >= page_w or y >= page_h:
                    continue
                box = (x, y, x + img.width, y + img.height)
                # `lighter` so overlapping strokes merge instead of darkening.
                canvas.paste(ImageChops.lighter(canvas.crop(box), img), box)

        paper = _paper((page_w, page_h), opts["paper"], unit, margin, line_h, len(chunk))
        layer = Image.new("RGB", (page_w, page_h), ink)
        if opts["paper"] == "transparent":
            out = Image.new("RGBA", (page_w, page_h), (0, 0, 0, 0))
            out.paste(layer.convert("RGBA"), (0, 0), canvas)
        else:
            out = paper.convert("RGB")
            out.paste(layer, (0, 0), canvas)
        pages.append(out)

    return {
        "math": math_report,
        "pages": pages,
        "missing": sorted(bank.missing),
        "substituted": sorted(bank.substituted),
        "lines": len(lines),
    }


def to_png(page):
    buf = io.BytesIO()
    page.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def to_pdf(pages):
    buf = io.BytesIO()
    flat = [p.convert("RGB") for p in pages]
    flat[0].save(buf, format="PDF", resolution=150, save_all=True, append_images=flat[1:])
    return buf.getvalue()
