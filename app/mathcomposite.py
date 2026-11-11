"""Paint glyphs at KaTeX's computed positions.

Step 2 of the KaTeX pipeline. KaTeX does the layout in the browser and hands
over a flat list of {char, x, y, w, h, fontSize, italic}; this pastes a glyph
image at each of those positions and returns the finished equation.

Where the glyph images come from is deliberately swappable. A provider only has
to answer `glyph(char, size, italic) -> (mask, ascent)`, so the same compositor
serves a font, a captured profile, or a generative model without knowing which.
Results are memoised in memory by (char, size bucket, italic), because an
equation repeats characters constantly.
"""
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import config

# Glyph images are cached per size bucket rather than per exact pixel size --
# rendering at 76px and 77px would otherwise be two separate expensive calls.
SIZE_BUCKET = 8


def _bucket(size):
    return max(SIZE_BUCKET, int(round(size / SIZE_BUCKET) * SIZE_BUCKET))


# Handwriting faces shipped with Windows, with what they actually cover.
# Checked against a codepoint no font defines, because PIL silently draws
# .notdef for a missing glyph and every character otherwise looks present.
HAND_FONTS = {
    "segoe_print":  ("Segoe Print",  "segoepr.ttf", "segoeprb.ttf"),
    "segoe_script": ("Segoe Script", "segoesc.ttf", "segoescb.ttf"),
    "gabriola":     ("Gabriola",     "Gabriola.ttf", None),
    "comic":        ("Comic Sans MS", "comic.ttf",  "comici.ttf"),
    "ink_free":     ("Ink Free",     "Inkfree.ttf", None),
}
FONT_DIR = "C:/Windows/Fonts"
NOTDEF_PROBE = 0xE123           # private use: nothing defines this
KATEX_XHEIGHT = 0.431           # x-height of KaTeX_Main, as a share of font size


def hand_font_paths(key):
    """(regular, italic) for a handwriting face, or None if it is not installed.

    Most handwriting faces have no italic. Maths sets variables in italic, but a
    handwritten equation does not distinguish the two, so the upright face is
    used for both rather than faking a slant.
    """
    import os
    entry = HAND_FONTS.get(key)
    if not entry:
        return None
    _, reg, ital = entry
    p = os.path.join(FONT_DIR, reg)
    if not os.path.exists(p):
        return None
    return p, p


class FontProvider:
    """Baseline provider: draws from a font file. Fast, always available."""

    def __init__(self, regular, italic=None, name="font", match_xheight=False):
        self.regular = str(regular)
        self.italic = str(italic or regular)
        self.name = name
        self._fonts = {}
        self._has = {}
        self._k = None if match_xheight else 1.0

    def size_factor(self):
        """How much to shrink this face so its letters match KaTeX's.

        KaTeX lays an equation out for its own fonts, whose x-height is 0.431
        of the font size. Handwriting faces have much taller lowercase (Segoe
        Print is about 0.6), so drawn at KaTeX's nominal size every letter is
        roughly 40% too big: equations tower over the writing around them and
        glyphs spill out of the boxes KaTeX reserved. Matching x-heights fixes
        both at once.
        """
        if self._k is None:
            try:
                probe = ImageFont.truetype(self.regular, 200)
                top = -probe.getbbox("x", anchor="ls")[1]
                self._k = max(0.55, min(1.0, KATEX_XHEIGHT / (top / 200.0)))
            except Exception:
                self._k = 1.0
        return self._k

    def _font(self, size, italic):
        key = (size, italic)
        if key not in self._fonts:
            self._fonts[key] = ImageFont.truetype(
                self.italic if italic else self.regular, max(6, int(size)))
        return self._fonts[key]

    def has(self, char):
        """Whether the face really defines this character."""
        if char not in self._has:
            try:
                f = self._font(40, False)
                m = f.getmask(char, mode="L")
                nd = f.getmask(chr(NOTDEF_PROBE), mode="L")
                self._has[char] = (m.size, bytes(m)) != (nd.size, bytes(nd))
            except Exception:
                self._has[char] = False
        return self._has[char]

    def glyph(self, char, size, italic=False):
        f = self._font(size * self.size_factor(), italic)
        try:
            x0, y0, x1, y1 = f.getbbox(char, anchor="ls")
        except Exception:
            return None
        w, h = max(1, x1 - x0), max(1, y1 - y0)
        img = Image.new("L", (w, h), 0)
        ImageDraw.Draw(img).text((-x0, -y0), char, font=f, fill=255, anchor="ls")
        return img, float(-y0)          # mask, ink height above the baseline


class ChainProvider:
    """Most-handwritten source that actually has the character wins.

    The writer's own captured glyphs first, then a handwriting font, then a
    maths font that covers everything else. Eruku is deliberately absent: it
    generates a styled *line*, and asking it for one character runs away --
    a single-glyph request did not return in twelve minutes on a 4050.
    """

    def __init__(self, providers):
        self.providers = [p for p in providers if p is not None]
        self.name = "+".join(getattr(p, "name", "?") for p in self.providers)

    def has(self, char):
        return any(p.has(char) for p in self.providers if hasattr(p, "has"))

    def source_of(self, char):
        for p in self.providers:
            if not hasattr(p, "has") or p.has(char):
                return getattr(p, "name", "?")
        return None

    def glyph(self, char, size, italic=False):
        for p in self.providers:
            if hasattr(p, "has") and not p.has(char):
                continue
            got = p.glyph(char, size, italic)
            if got is not None:
                return got
        return None


# KaTeX uses the typographically correct characters, which are not the ones
# anyone writes on a capture sheet: a minus sign is U+2212, not the hyphen on
# the keyboard. Without folding, every minus in an equation falls back to the
# font while the writer's own stroke sits unused in their profile.
FOLD = {
    "−": "-",        # − minus sign
    "‐": "-", "–": "-", "—": "-",   # ‐ – — dashes
    "∗": "*",        # ∗ asterisk operator
    "⋅": ".",        # ⋅ dot operator
    "′": "'",        # ′ prime
    "⁄": "/",        # ⁄ fraction slash
    "∣": "|",        # ∣ divides
    "×": "x",        # × times -- a written x is closer than the font's
}


class ProfileProvider:
    """Draws from a captured profile -- the writer's own hand.

    `fallback` is optional: inside a ChainProvider the chain does the falling
    back, and this simply reports that it has nothing for the character.
    """

    name = "profile"

    def __init__(self, bank, fallback=None):
        self.bank = bank
        self.fallback = fallback

    def has(self, char):
        chars = getattr(self.bank, "chars", {}) if self.bank else {}
        return bool(chars.get(char) or chars.get(FOLD.get(char, "")))

    def glyph(self, char, size, italic=False):
        chars = getattr(self.bank, "chars", {}) if self.bank else {}
        samples = chars.get(char)
        if not samples and char in FOLD:
            samples = chars.get(FOLD[char])
            char = FOLD[char]
        if not samples:
            return self.fallback.glyph(char, size, italic) if self.fallback else None
        s = samples[0]
        unit = size * 0.46                      # x-height as a share of the em
        w = max(1, int(round(s["w"] * unit)))
        h = max(1, int(round(s["h"] * unit)))
        try:
            im = self.bank.image(char, s["id"]).resize((w, h), Image.LANCZOS)
        except Exception:
            return self.fallback.glyph(char, size, italic) if self.fallback else None
        return im, float(s["ascent"] * unit)


class CachedProvider:
    """Memoises another provider in memory, for the life of this object only.

    Keyed by char, size bucket and slant. Nothing is written to disk: a disk
    key built from the provider name alone served one profile's letters to
    another and never showed a recaptured letter. Fonts and profile glyphs are
    cheap to draw, so a per-request memo is all that is needed.
    """

    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name
        self.hits = 0
        self.misses = 0
        self._memo = {}

    def glyph(self, char, size, italic=False):
        b = _bucket(size)
        key = (char, b, bool(italic))
        if key in self._memo:
            self.hits += 1
            got = self._memo[key]
            return None if got is None else (got[0].copy(), got[1])
        self.misses += 1
        got = self.inner.glyph(char, b, italic)
        self._memo[key] = got
        return None if got is None else (got[0].copy(), got[1])


# Backstops against a hostile or broken layout asking for a gigantic canvas.
MAX_CANVAS_PX = 40_000_000       # one equation's mask
MAX_SHEET_PX = 120_000_000       # all masks of one sheet together


def _draw_mask(layout, provider, scale=1.0, padding=6):
    """Draw every glyph where KaTeX put it, as an ink mask.

    `layout` is what extractKatexGlyphs() produced. Returns (mask, report).
    The mask is greyscale coverage, not colour, so a caller can tint it once --
    the same shape `render.render` uses, which is what lets a page of equations
    take its ink from the paper.
    """
    W = max(1, int(round(layout["width"] * scale)) + padding * 2)
    H = max(1, int(round(layout["height"] * scale)) + padding * 2)
    if W * H > MAX_CANVAS_PX:
        raise ValueError("That equation would be drawn too large (%d x %d px)." % (W, H))
    # A handwriting face can be wider than the box KaTeX reserved, and the last
    # glyph of an equation then hangs past the right edge: "= 0" came out as
    # "= C". Draw on a canvas with slack on the right and trim it afterwards,
    # so the mask only grows when ink really went past the edge.
    slack = int(max([float(g.get("fontSize") or 0) for g in layout.get("glyphs", [])]
                    + [0.0]) * scale) + padding
    base_w, W = W, W + slack
    canvas = Image.new("L", (W, H), 0)          # accumulated ink

    drawn, missing = 0, []
    for g in layout.get("glyphs", []):
        size = float(g["fontSize"]) * scale
        got = provider.glyph(g["char"], size, bool(g.get("italic")))
        if got is None:
            missing.append(g["char"])
            continue
        mask, ascent = got
        # Draw at the glyph's own font size and sit it ON the baseline. Scaling
        # to KaTeX's box height instead inflates every glyph -- those boxes are
        # line boxes, so an operator's is taller than a letter's at the same
        # size, and the result overlaps badly.
        # Stretch ONLY genuine stretchy delimiters. KaTeX signals those by
        # switching to its Size1-4 fonts; every other glyph has a line box far
        # taller than its ink (an "=" sits in a 90px box around 20px of ink),
        # so keying off box height alone inflates the entire equation.
        box_h = float(g.get("h") or 0) * scale
        stretchy = str(g.get("font", "")).startswith("KaTeX_Size")
        if stretchy and box_h > mask.height * 1.2 and mask.height > 1:
            k = box_h / mask.height
            mask = mask.resize((max(1, int(mask.width * min(1.6, k ** 0.3))),
                                max(1, int(round(box_h)))), Image.LANCZOS)
        x = int(round(g["x"] * scale)) + padding
        box_w = float(g.get("w") or 0) * scale
        if not stretchy and box_w > 0:
            # Centre the glyph in its box. Left-aligning a narrower or wider
            # face makes every gap in the equation lopsided.
            x = max(0, int(round(g["x"] * scale + (box_w - mask.width) / 2.0))
                    + padding)
        if stretchy:
            # A stretched delimiter fills the box KaTeX reserved for it, top to
            # bottom. Sitting it on the baseline instead pushes a tall bracket
            # off the top of the canvas, where it is silently clipped.
            y = int(round(float(g.get("y") or 0) * scale)) + padding
        else:
            baseline = float(g.get("baseline", g["y"] + g.get("h", 0) * 0.78)) * scale
            y = int(round(baseline - ascent)) + padding
        box = (x, y, x + mask.width, y + mask.height)
        if box[0] >= W or box[1] >= H:
            continue
        region = canvas.crop(box)
        canvas.paste(Image.fromarray(
            np.maximum(np.asarray(region), np.asarray(mask))), box)
        drawn += 1

    # Radicals and assembled delimiters: KaTeX draws these as SVG or as stacked
    # pieces, so there is no character for the glyph walk to find. A real one is
    # stretched into the box KaTeX reserved.
    for st in layout.get("stretches", []):
        ch = st.get("char", "√")
        tw = max(1, int(round(st["w"] * scale)))
        th = max(1, int(round(st["h"] * scale)))
        if tw * th > MAX_CANVAS_PX or max(tw, th) > 20000:
            raise ValueError("That equation has a stretched symbol that is too large.")
        got = provider.glyph(ch, max(8.0, st["h"] * scale * 0.9))
        if not got:
            missing.append(ch)
            continue
        mask, _ = got
        # A radical fills its box; a bracket must not. Stretching a bracket to
        # the full reserved width turns a 3-row matrix delimiter into a slab,
        # so its own proportions are kept and it is only made taller.
        if ch != "√" and mask.width > 0:
            tw = max(1, min(tw, int(round(mask.width * (th / max(1, mask.height))
                                          ** 0.35))))
        mask = mask.resize((tw, th), Image.LANCZOS)
        x = int(round(st["x"] * scale)) + padding
        y = int(round(st["y"] * scale)) + padding
        box = (x, y, x + tw, y + th)
        if box[0] < W and box[1] < H:
            region = canvas.crop(box)
            canvas.paste(Image.fromarray(
                np.maximum(np.asarray(region), np.asarray(mask))), box)
            drawn += 1

    # Fraction bars, radical overbars, \hline and array column separators carry
    # no character of their own.
    d = ImageDraw.Draw(canvas)
    for r in layout.get("rules", []):
        x0 = int(round(r["x"] * scale)) + padding
        y0 = int(round(r["y"] * scale)) + padding
        d.rectangle([x0, y0,
                     x0 + max(1, int(round(r["w"] * scale))),
                     y0 + max(1, int(round(r.get("h", 1) * scale)))], fill=255)

    # \boxed draws a CSS border, which is an outline rather than a glyph.
    for b in layout.get("boxes", []):
        x0 = int(round(b["x"] * scale)) + padding
        y0 = int(round(b["y"] * scale)) + padding
        d.rectangle([x0, y0,
                     x0 + max(1, int(round(b["w"] * scale))),
                     y0 + max(1, int(round(b["h"] * scale)))],
                    outline=255, width=max(1, int(round(b.get("lw", 2) * scale))))

    # Give back the slack that nothing was drawn into.
    cols = np.nonzero(np.asarray(canvas).max(axis=0))[0]
    right = int(cols[-1]) + 1 + padding if len(cols) else base_w
    canvas = canvas.crop((0, 0, max(base_w, min(W, right)), H))

    return canvas, {
        "drawn": drawn,
        "missing": "".join(sorted(set(missing))),
        "rules": len(layout.get("rules", [])),
        "cache_hits": getattr(provider, "hits", 0),
        "cache_misses": getattr(provider, "misses", 0),
        "size": [canvas.width, canvas.height],
    }


def composite(layout, provider, ink=(26, 43, 109), paper=None, scale=1.0,
              padding=6):
    """One equation, tinted and on its own background. Returns (image, report)."""
    mask, report = _draw_mask(layout, provider, scale=scale, padding=padding)
    W, H = mask.size
    if paper is None:
        out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        out.paste(Image.new("RGBA", (W, H), tuple(ink) + (255,)), (0, 0), mask)
    else:
        out = Image.new("RGB", (W, H), tuple(paper))
        out.paste(Image.new("RGB", (W, H), tuple(ink)), (0, 0), mask)
    return out, report


# --------------------------------------------------------------- whole sheet
EM_PX = 46.0            # one em, on the page -- roughly a comfortable hand
BLOCK_PAD = 4           # breathing room so an italic overhang is not clipped


def _rule_ys(kind, size, margin, line_h):
    """Where `render._paper` put its rules, so equations can sit on them.

    Mirrors that function deliberately: the geometry has to agree exactly, or
    the writing floats a few pixels off every line and looks subtly wrong.
    Returns None for papers whose rules follow the text rather than the page.
    """
    from . import render
    w, h = size
    if kind in render.DARK_PAPERS:
        step = max(18.0, float(line_h))
        start = margin * 0.5
    elif kind in ("college", "wide"):
        step = (7.1 if kind == "college" else 8.7) * render.MM
        start = 3.0 * render.MM
    elif kind == "grid5":
        step = 5.0 * render.MM
        start = 0.0
    else:
        return None                     # plain, cream, ruled, grid: nothing fixed
    ys, y = [], start
    while y < h - 4:
        ys.append(y)
        y += step
    return ys


def _dominant_baseline(layout):
    """The line most of the glyphs sit on -- a matrix has several."""
    bl = [round(float(g["baseline"])) for g in layout.get("glyphs", [])
          if g.get("baseline") is not None]
    return Counter(bl).most_common(1)[0][0] if bl else None


def compose_page(layouts, provider, paper="notebook", page="a4", ink=None,
                 em_px=EM_PX, gap_em=0.9, min_fit=0.62, snap=True):
    """Every equation on sheets of real paper, in order. Returns (pages, report).

    One scale is chosen for the whole set, so a wide matrix and a short inline
    term keep the same hand -- scaling each to fit on its own would make the
    page look like a ransom note. If the set is slightly too tall it shrinks to
    fit one sheet; if it is far too tall it spills onto more, because shrinking
    without limit produces something no one can read.
    """
    from . import render
    layouts = [l for l in layouts if l and l.get("glyphs")]
    page_w, page_h = render.PAGE_PRESETS.get(page, render.PAGE_PRESETS["a4"])
    margin = int(round(page_w * 0.075))
    content_w = page_w - 2 * margin
    content_h = page_h - 2 * margin

    ink_rgb = render._hex_to_rgb(render.resolve_ink({"ink": ink, "paper": paper}))
    if not layouts:
        blank = _blank_page(page_w, page_h, paper, margin, em_px)
        return [blank], {"pages": 1, "equations": 0, "scale": 1.0,
                         "missing": "", "shrunk": False}

    em = float(layouts[0].get("em") or 64.0)
    widest = max(float(l.get("width") or 1) for l in layouts)
    scale = min(em_px / em, content_w / max(1.0, widest))

    gap = gap_em * em * scale
    total = sum(float(l.get("height") or 0) * scale for l in layouts) \
        + gap * (len(layouts) - 1)
    shrunk = False
    if total > content_h:
        k = content_h / total
        if k >= min_fit:                # close enough to fit -- take it in
            scale *= k
            gap *= k
            shrunk = True

    # Draw each equation once, then place the finished masks.
    blocks, missing, spent = [], [], 0
    for l in layouts:
        mask, rep = _draw_mask(l, provider, scale=scale, padding=BLOCK_PAD)
        spent += mask.width * mask.height
        if spent > MAX_SHEET_PX:
            raise ValueError("Those equations together are too large to draw.")
        missing.append(rep["missing"])
        base = _dominant_baseline(l)
        blocks.append({
            "mask": mask,
            "display": bool(l.get("display", True)),
            "baseline": None if base is None else base * scale + BLOCK_PAD,
        })

    line_h = em_px * 2.0                # only used by papers that follow text
    pages, cur, y = [], [], float(margin)
    rules = _rule_ys(paper, (page_w, page_h), margin, line_h) if snap else None

    def flush():
        if cur:
            pages.append(_paint(cur, page_w, page_h, paper, ink_rgb, margin,
                                em_px, line_h))
        cur.clear()

    for b in blocks:
        h = b["mask"].height
        if cur and y + h > margin + content_h:
            flush()
            y = float(margin)
        top = y
        if rules and b["baseline"] is not None:
            # Drop the equation's own baseline onto the nearest printed rule,
            # the way anyone writing on lined paper would.
            want = y + b["baseline"]
            near = min(rules, key=lambda r: abs(r - want))
            if margin <= near - b["baseline"] <= margin + content_h - h:
                top = near - b["baseline"]
        x = margin + (content_w - b["mask"].width) // 2 if b["display"] else margin
        cur.append((b["mask"], int(round(max(margin, x))), int(round(top))))
        y = top + h + gap
    flush()

    return pages, {
        "pages": len(pages),
        "equations": len(blocks),
        "scale": round(scale, 4),
        "shrunk": shrunk,
        "snapped": bool(rules),
        "missing": "".join(sorted(set("".join(missing)))),
        "size": [page_w, page_h],
    }


def _blank_page(w, h, paper, margin, em_px):
    from . import render
    if paper == "transparent":
        return Image.new("RGBA", (w, h), (0, 0, 0, 0))
    return render._paper((w, h), paper, em_px, margin, em_px * 2.0, 0).convert("RGB")


def _paint(placed, w, h, paper, ink_rgb, margin, em_px, line_h):
    """Merge one sheet's masks, then tint the whole thing once."""
    from . import render
    canvas = Image.new("L", (w, h), 0)
    for mask, x, y in placed:
        box = (x, y, x + mask.width, y + mask.height)
        if box[0] >= w or box[1] >= h:
            continue
        region = canvas.crop(box)
        canvas.paste(Image.fromarray(
            np.maximum(np.asarray(region), np.asarray(mask))), box)
    layer = Image.new("RGB", (w, h), tuple(ink_rgb))
    if paper == "transparent":
        out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        out.paste(layer.convert("RGBA"), (0, 0), canvas)
        return out
    out = render._paper((w, h), paper, em_px, margin, line_h,
                        len(placed)).convert("RGB")
    out.paste(layer, (0, 0), canvas)
    return out
