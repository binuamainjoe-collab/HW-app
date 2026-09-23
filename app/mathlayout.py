"""TeX-style box layout for the parsed maths tree, drawn as an ink mask.

Every fragment becomes a Box carrying width, ascent and descent. That is what
lets a fraction sit inside a superscript inside a matrix cell and still land on
the correct baseline -- the same model TeX itself uses.

Glyphs come from the writer's own captured letters where the profile has them,
and from a maths font for everything else (radicals, big operators, stretched
brackets, Greek). A profile of 80 Latin characters has no summation sign, and
pretending otherwise would produce silent nonsense.
"""
from PIL import Image, ImageChops, ImageDraw, ImageFont

from .mathtex import (BIN_CHARS, ITALIC_FONT, MATH_FONT, REL_CHARS,
                      _flatten_text, parse)


class Box:
    """A laid-out fragment. `items` are (mask, x, y) with y from the baseline,
    negative upwards, so a box can be shifted without inspecting its contents."""

    __slots__ = ("w", "asc", "desc", "items")

    def __init__(self, w=0.0, asc=0.0, desc=0.0, items=None):
        self.w, self.asc, self.desc = float(w), float(asc), float(desc)
        self.items = items or []

    def shifted(self, dx, dy):
        return Box(self.w, self.asc - dy, self.desc + dy,
                   [(im, x + dx, y + dy) for im, x, y in self.items])

    def render(self, pad=3):
        h = max(1, int(round(self.asc + self.desc)) + pad * 2)
        w = max(1, int(round(self.w)) + pad * 2)
        canvas = Image.new("L", (w, h), 0)
        base = self.asc + pad
        for im, x, y in self.items:
            px, py = int(round(x + pad)), int(round(base + y))
            if px >= w or py >= h or px + im.width <= 0 or py + im.height <= 0:
                continue
            box = (px, py, px + im.width, py + im.height)
            canvas.paste(ImageChops.lighter(canvas.crop(box), im), box)
        return canvas, base


def hcat(boxes, gaps=None):
    items, x, asc, desc = [], 0.0, 0.0, 0.0
    for i, b in enumerate(boxes):
        if gaps and i:
            x += gaps[i - 1]
        items.extend((im, ix + x, iy) for im, ix, iy in b.items)
        asc, desc = max(asc, b.asc), max(desc, b.desc)
        x += b.w
    return Box(x, asc, desc, items)


def rule(w, thickness, y):
    t = max(1, int(round(thickness)))
    im = Image.new("L", (max(1, int(round(w))), t), 255)
    return Box(w, max(0.0, -y), max(0.0, y + t), [(im, 0.0, y)])


class MathGlyphs:
    """The writer's hand first, a maths font for everything it cannot supply."""

    def __init__(self, bank=None):
        self.bank = bank
        self._fonts, self._cache = {}, {}
        self.from_profile, self.from_font = set(), set()

    def font(self, size, italic=False):
        key = (int(size), italic)
        if key not in self._fonts:
            try:
                self._fonts[key] = ImageFont.truetype(
                    ITALIC_FONT if italic else MATH_FONT, max(6, int(size)))
            except Exception:
                self._fonts[key] = ImageFont.truetype(MATH_FONT, max(6, int(size)))
        return self._fonts[key]

    def _profile_glyph(self, ch, size):
        if self.bank is None or not ch.strip():
            return None
        samples = getattr(self.bank, "chars", {}).get(ch)
        if not samples:
            return None
        s = samples[0]
        unit = size * 0.46                       # x-height as a share of the em
        w = max(1, int(round(s["w"] * unit)))
        h = max(1, int(round(s["h"] * unit)))
        try:
            im = self.bank.image(ch, s["id"]).resize((w, h), Image.LANCZOS)
        except Exception:
            return None
        self.from_profile.add(ch)
        asc = float(s["ascent"] * unit)
        return im, float(w) * 1.06, asc, float(h) - asc

    def glyph(self, ch, size, italic=False, prefer_font=False):
        key = (ch, int(size), italic, prefer_font)
        if key in self._cache:
            return self._cache[key]
        got = None if prefer_font else self._profile_glyph(ch, size)
        if got is None:
            f = self.font(size, italic)
            try:
                x0, y0, x1, y1 = f.getbbox(ch, anchor="ls")
            except Exception:
                x0 = y0 = x1 = y1 = 0
            w_px, h_px = max(1, x1 - x0), max(1, y1 - y0)
            im = Image.new("L", (w_px, h_px), 0)
            ImageDraw.Draw(im).text((-x0, -y0), ch, font=f, fill=255, anchor="ls")
            adv = float(f.getlength(ch)) or float(w_px)
            got = (im, adv, float(-y0), float(max(0, y1)))
            self.from_font.add(ch)
        self._cache[key] = got
        return got

    def stretch(self, ch, size, height):
        """A delimiter grown to fit what it encloses."""
        im, adv, asc, desc = self.glyph(ch, size, prefer_font=True)
        natural = max(1.0, float(im.height))
        if height <= natural * 1.05:
            return im
        f = height / natural
        return im.resize((max(1, int(im.width * min(1.9, f ** 0.32))),
                          max(1, int(natural * f))), Image.LANCZOS)


def _class_of(ch):
    if ch in REL_CHARS:
        return "rel"
    if ch in BIN_CHARS:
        return "bin"
    if ch in ",;":
        return "punct"
    return "ord"


def _node_class(n):
    if not n:
        return "ord"
    if n[0] == "sym":
        return _class_of(n[1])
    if n[0] == "func":
        return "func"
    if n[0] == "bigop":
        return "op"
    return "ord"


def layout(node, size, g, style="display"):
    if node is None:
        return Box()
    kind = node[0]

    if kind == "row":
        boxes, classes = [], []
        for n in node[1]:
            boxes.append(layout(n, size, g, style))
            classes.append(_node_class(n))
        gaps = []
        for i in range(len(boxes) - 1):
            a, b = classes[i], classes[i + 1]
            if "rel" in (a, b):
                gaps.append(size * 0.26)
            elif "bin" in (a, b):
                gaps.append(size * 0.19)
            elif a == "punct":
                gaps.append(size * 0.15)
            elif a in ("func", "op"):
                gaps.append(size * 0.12)
            else:
                gaps.append(size * 0.02)
        return hcat(boxes, gaps)

    if kind == "sym":
        ch = node[1]
        if ch == " ":
            return Box(size * 0.3, 0, 0)
        italic = ch.isalpha() and ch.isascii()   # variables lean; digits do not
        im, adv, asc, desc = g.glyph(ch, size, italic=italic)
        return Box(adv, asc, desc, [(im, 0.0, -asc)])

    if kind == "space":
        return Box(size * float(node[1]), 0, 0)
    if kind == "upright":
        return _text(_flatten_text(node[1]), size, g)
    if kind == "func":
        return _text(node[1], size, g)
    if kind == "frac":
        return _stack(node[1], node[2], size, g, True, style)
    if kind == "binom":
        return _fence(_stack(node[1], node[2], size, g, False, style), "(", ")", size, g)
    if kind == "sqrt":
        return _sqrt(node[1], node[2], size, g, style)
    if kind == "script":
        return _script(layout(node[1], size, g, style), node[2], node[3], size, g)
    if kind == "bigop":
        return _bigop(node, size, g, style)
    if kind == "matrix":
        return _matrix(node[1], node[2], node[3], size, g)
    if kind == "fence":
        return _fence(layout(node[2], size, g, style), node[1], node[3], size, g)
    if kind == "accent":
        return _accent(node[1], node[2], size, g, style)
    return Box()


def _text(s, size, g):
    boxes = []
    for ch in s:
        if ch == " ":
            boxes.append(Box(size * 0.26, 0, 0))
            continue
        im, adv, asc, desc = g.glyph(ch, size, italic=False)
        boxes.append(Box(adv, asc, desc, [(im, 0.0, -asc)]))
    return hcat(boxes)


def _stack(top, bottom, size, g, bar, style):
    s2 = size if style == "display" else size * 0.86
    tb, bb = layout(top, s2, g, style), layout(bottom, s2, g, style)
    w = max(tb.w, bb.w) + size * 0.26
    axis = size * 0.27                        # height of the fraction bar
    gap = size * 0.16
    thick = max(1.0, size * 0.052)
    items = []
    items += tb.shifted((w - tb.w) / 2, -(axis + thick + gap + tb.desc)).items
    items += bb.shifted((w - bb.w) / 2, -axis + thick + gap + bb.asc).items
    box = Box(w,
              axis + thick + gap + tb.desc + tb.asc,
              -axis + thick + gap + bb.asc + bb.desc,
              items)
    if bar:
        box.items.extend(rule(w, thick, -axis - thick).items)
    return box


def _sqrt(index, body, size, g, style):
    inner = layout(body, size, g, style)
    pad = size * 0.12
    h = inner.asc + inner.desc + pad * 2
    sign = g.stretch("√", size, h)
    thick = max(1.0, size * 0.05)
    mid = (inner.asc - inner.desc) / 2
    items = [(sign, 0.0, -(sign.height / 2) - mid)]
    sx = float(sign.width) * 0.92
    items += inner.shifted(sx + size * 0.08, 0).items
    top = -(inner.asc + pad)
    items += [(im, x + sx, y) for im, x, y in
              rule(inner.w + size * 0.22, thick, top - thick).items]
    asc = max(inner.asc + pad + thick, sign.height / 2 + mid)
    desc = max(inner.desc, sign.height / 2 - mid)
    box = Box(sx + inner.w + size * 0.24, asc, desc, items)
    if index is not None:
        ib = layout(index, size * 0.55, g, "text")
        box.items += ib.shifted(size * 0.05, -(asc * 0.5)).items
    return box


def _script(bb, sub, sup, size, g):
    ssize = max(7.0, size * 0.62)
    items, w = list(bb.items), bb.w
    asc, desc = bb.asc, bb.desc
    x = bb.w + size * 0.03
    if sup is not None:
        sb = layout(sup, ssize, g, "text")
        shift = -(max(bb.asc * 0.70, size * 0.40) + sb.desc)
        items += sb.shifted(x, shift).items
        asc = max(asc, sb.asc - shift)
        w = max(w, x + sb.w)
    if sub is not None:
        sb = layout(sub, ssize, g, "text")
        shift = max(bb.desc * 0.9, size * 0.20) + sb.asc
        items += sb.shifted(x, shift).items
        desc = max(desc, sb.desc + shift)
        w = max(w, x + sb.w)
    return Box(w + size * 0.03, asc, desc, items)


def _bigop(node, size, g, style):
    _, sym, name, above, sub, sup = node
    opsize = size * (1.55 if style == "display" else 1.15)
    if sym:
        im, adv, asc, desc = g.glyph(sym, opsize, prefer_font=True)
        opbox = Box(adv, asc, desc, [(im, 0.0, -asc)])
    else:
        opbox = _text(name, size, g)              # lim, max, min, det ...
    if sub is None and sup is None:
        return opbox
    if not above or style != "display":
        return _script(opbox, sub, sup, size, g)

    ssize = max(7.0, size * 0.6)
    sb_up = layout(sup, ssize, g, "text") if sup is not None else None
    sb_dn = layout(sub, ssize, g, "text") if sub is not None else None
    w = max(opbox.w, sb_up.w if sb_up else 0, sb_dn.w if sb_dn else 0)
    items = opbox.shifted((w - opbox.w) / 2, 0).items
    asc, desc = opbox.asc, opbox.desc
    if sb_up is not None:
        shift = -(opbox.asc + size * 0.12 + sb_up.desc)
        items += sb_up.shifted((w - sb_up.w) / 2, shift).items
        asc = max(asc, sb_up.asc - shift)
    if sb_dn is not None:
        shift = opbox.desc + size * 0.12 + sb_dn.asc
        items += sb_dn.shifted((w - sb_dn.w) / 2, shift).items
        desc = max(desc, sb_dn.desc + shift)
    return Box(w, asc, desc, items)


def _fence(inner, left, right, size, g):
    h = (inner.asc + inner.desc) * 1.08
    mid = (inner.asc - inner.desc) / 2
    items, x = [], 0.0
    asc, desc = inner.asc, inner.desc
    if left:
        im = g.stretch(left, size, h)
        items.append((im, 0.0, -(im.height / 2) - mid))
        asc = max(asc, im.height / 2 + mid)
        desc = max(desc, im.height / 2 - mid)
        x += im.width + size * 0.07
    items += inner.shifted(x, 0).items
    x += inner.w
    if right:
        im = g.stretch(right, size, h)
        items.append((im, x + size * 0.07, -(im.height / 2) - mid))
        asc = max(asc, im.height / 2 + mid)
        desc = max(desc, im.height / 2 - mid)
        x += im.width + size * 0.14
    return Box(x, asc, desc, items)


def _matrix(rows, left, right, size, g):
    cell = size * 0.95
    grid = [[layout(c, cell, g, "text") for c in row] for row in rows]
    grid = [r for r in grid if r]
    if not grid:
        return Box()
    ncols = max(len(r) for r in grid)
    colw = [0.0] * ncols
    for r in grid:
        for i, c in enumerate(r):
            colw[i] = max(colw[i], c.w)
    rowh = [(max((c.asc for c in r), default=0.0),
             max((c.desc for c in r), default=0.0)) for r in grid]
    vgap, hgap = size * 0.40, size * 0.60
    total_h = sum(a + d for a, d in rowh) + vgap * (len(grid) - 1)
    total_w = sum(colw) + hgap * (ncols - 1)

    items, y = [], -total_h / 2
    for r, (a, d) in zip(grid, rowh):
        y += a
        x = 0.0
        for i in range(ncols):
            c = r[i] if i < len(r) else Box()
            items += c.shifted(x + (colw[i] - c.w) / 2, y).items
            x += colw[i] + hgap
        y += d + vgap
    # Centre the block on the maths axis. The items must actually move --
    # claiming the shifted ascent/descent without shifting them clipped the
    # bottom row straight off the image.
    axis = size * 0.27
    items = [(im, x, y - axis) for im, x, y in items]
    inner = Box(total_w, total_h / 2 + axis, total_h / 2 - axis, items)
    return _fence(inner, left, right, size, g) if (left or right) else inner


def _accent(mark, body, size, g, style):
    bb = layout(body, size, g, style)
    im, adv, asc, desc = g.glyph(mark, size * 0.75, prefer_font=True)
    if im.width and bb.w > im.width * 1.1:
        im = im.resize((max(1, int(bb.w * 0.88)), max(1, im.height)), Image.LANCZOS)
    items = list(bb.items)
    y = -(bb.asc + size * 0.10 + im.height)
    items.append((im, max(0.0, (bb.w - im.width) / 2), y))
    return Box(bb.w, bb.asc + size * 0.10 + im.height, bb.desc, items)


def render_latex(latex, size=110, bank=None):
    """LaTeX -> (ink mask, baseline y, report).

    White ink on black, ready to be tinted and pasted like any other glyph;
    `baseline` is the y within the image that must sit on the text line.
    """
    tree, unsupported = parse(latex)
    g = MathGlyphs(bank)
    box = layout(tree, size, g, "display")
    img, baseline = box.render()
    return img, baseline, {
        "unsupported": sorted(set(unsupported)),
        "from_profile": "".join(sorted(g.from_profile)),
        "from_font": "".join(sorted(g.from_font)),
        "width": img.width, "height": img.height, "baseline": round(baseline, 1),
    }
