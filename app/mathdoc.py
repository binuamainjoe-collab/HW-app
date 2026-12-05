"""Mixing rendered equations into handwritten prose.

Each maths segment is replaced by one private-use character and the glyph bank
is taught to draw that character as the rendered equation. Everything that
already works -- word wrapping, line breaking, pagination, baseline drift --
then applies to equations without a single change to the layout code, because
as far as it can tell an equation is just an unusually wide letter.

Display equations are given a line of their own; inline ones stay in the
sentence.
"""
from . import mathlayout, mathscan

PUA = 0xE000            # private use area: never appears in real text
MAX_SEGMENTS = 400


class MathBank:
    """Wraps a glyph bank so private-use codepoints draw equations."""

    def __init__(self, inner, unit):
        self.inner = inner
        self.unit = float(unit)
        self.chars = getattr(inner, "chars", {})
        self.missing = getattr(inner, "missing", set())
        self.substituted = getattr(inner, "substituted", set())
        self._math = {}                  # char -> (mask, sample dict)

    def add(self, ch, mask, baseline):
        h = float(mask.height)
        self._math[ch] = {
            "id": "math", "w": mask.width / self.unit, "h": h / self.unit,
            "ascent": baseline / self.unit,
        }
        self._math[ch]["_mask"] = mask

    def pick(self, ch, rng):
        if ch in self._math:
            return ch, self._math[ch], 1.0
        return self.inner.pick(ch, rng)

    def image(self, ch, sample_id):
        if ch in self._math:
            return self._math[ch]["_mask"]
        return self.inner.image(ch, sample_id)


def prepare(text, bank, unit, size_ratio=2.15):
    """Replace maths with private-use glyphs the bank can draw.

    `unit` is the x-height in pixels; equations are rendered at a font size
    proportional to it so they sit correctly beside the writing.
    """
    segments = mathscan.find_segments(text)
    if not segments:
        return mathscan.unescape_dollars(text), bank, []

    mb = MathBank(bank, unit)
    out, last, used, reports = [], 0, 0, []
    size = max(14.0, unit * size_ratio)

    for seg in segments[:MAX_SEGMENTS]:
        out.append(mathscan.unescape_dollars(text[last:seg["start"]]))
        try:
            mask, baseline, rep = mathlayout.render_latex(
                seg["latex"], size=size if seg["display"] else size * 0.82,
                bank=getattr(bank, "chars", None) and bank or None)
        except Exception as e:
            out.append("[maths error]")
            reports.append({"latex": seg["latex"][:80], "error": str(e)[:120]})
            last = seg["end"]
            continue
        ch = chr(PUA + used)
        used += 1
        mb.add(ch, mask, baseline)
        # A display equation gets its own line; an inline one stays put.
        out.append("\n" + ch + "\n" if seg["display"] else ch)
        reports.append({"latex": seg["latex"][:80], "display": seg["display"],
                        "width": mask.width, "height": mask.height,
                        "unsupported": rep["unsupported"]})
        last = seg["end"]

    out.append(mathscan.unescape_dollars(text[last:]))
    joined = "".join(out)
    # A display equation on its own line can leave doubled blank lines behind.
    while "\n\n\n" in joined:
        joined = joined.replace("\n\n\n", "\n\n")
    return joined, mb, reports


# ---------------------------------------------------------------- KaTeX path
MAX_KATEX_EQUATIONS = 400
PUA_END = 0xF8FF
MAX_KATEX_SCALE = 4.0


def has_placeholders(text):
    """Every private-use character in `text`, as code points."""
    return [ord(c) for c in (text or "") if PUA <= ord(c) <= PUA_END]


def layout_to_mask(layout, provider, scale=1.0, padding=6):
    """One measured KaTeX equation as (ink mask, baseline in mask pixels).

    `layout` is what the browser's extractKatexGlyphs() produced; `scale`
    multiplies layout units into pixels. The mask is greyscale ink coverage
    (an "L" image, white = ink) with `padding` pixels all round, and the
    baseline is measured from the TOP of that mask. Shared by the glyph engine
    and the Eruku engine so both place equations the same way.
    """
    from . import mathcomposite
    mask, _ = mathcomposite._draw_mask(layout, provider, scale=scale, padding=padding)
    base = mathcomposite._dominant_baseline(layout)
    if base is None:
        baseline = mask.height * 0.78
    else:
        baseline = float(base) * scale + padding
    return mask, baseline


def make_provider(profile, hand_font=None, use_profile=False):
    """The glyph source for equations: captured glyphs, a hand font, a maths font."""
    from . import mathcomposite, render
    from .mathtex import ITALIC_FONT, MATH_FONT
    chain = []
    if use_profile and profile and profile.get("chars"):
        chain.append(mathcomposite.ProfileProvider(render.GlyphBank(profile)))
    paths = mathcomposite.hand_font_paths(hand_font) if hand_font else None
    if paths:
        chain.append(mathcomposite.FontProvider(*paths, name="hand:" + hand_font,
                                                  match_xheight=True))
    chain.append(mathcomposite.FontProvider(MATH_FONT, ITALIC_FONT, name="math"))
    return mathcomposite.CachedProvider(mathcomposite.ChainProvider(chain))


def prepare_katex(text, math, bank, unit, provider, size_ratio=2.15):
    """Like `prepare`, but the equations arrive already laid out by KaTeX.

    `text` holds chr(PUA + i) where equation i belongs; `math[i]` is
    {"display", "latex", "layout"}. Each equation is scaled so its letters
    match the handwriting, and a display equation is put on its own line.
    """
    mb = MathBank(bank, unit)
    size = max(14.0, unit * size_ratio)
    reports, ok = [], {}
    for i, item in enumerate(math or []):
        layout, display = item["layout"], bool(item.get("display"))
        latex = str(item.get("latex", ""))[:80]
        fs = size if display else size * 0.82
        scale = max(0.05, min(MAX_KATEX_SCALE, fs / max(1.0, float(layout.get("em") or 64.0))))
        try:
            mask, baseline = layout_to_mask(layout, provider, scale=scale)
        except Exception as e:
            reports.append({"latex": latex, "display": display, "error": str(e)[:120]})
            continue
        ch = chr(PUA + i)
        mb.add(ch, mask, baseline)
        ok[ch] = display
        reports.append({"latex": latex, "display": display,
                        "width": mask.width, "height": mask.height})

    out = []
    for c in text or "":
        if PUA <= ord(c) <= PUA_END:
            if c in ok:
                out.append("\n" + c + "\n" if ok[c] else c)
            else:
                out.append("[maths error]")
        else:
            out.append(c)
    joined = "".join(out)
    while "\n\n\n" in joined:
        joined = joined.replace("\n\n\n", "\n\n")
    return joined, mb, reports
