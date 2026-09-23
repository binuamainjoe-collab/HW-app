"""Handwriting fonts as a third render engine.

A .ttf/.otf file made from someone's handwriting drops straight into the glyph
renderer by presenting the same interface a captured profile does. Everything
downstream -- wrapping, pagination, baseline drift, per-letter rotation and
scale jitter -- is shared, so font output gets the same realism treatment as
captured glyphs rather than looking like typed text.

Metrics are normalised by the font's own x-height, which is exactly how captured
glyphs are stored, so `x_height` in the settings means the same thing whichever
engine is running.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

RENDER_PX = 220          # rasterise big, then scale down: keeps curves smooth


class FontBank:
    """Presents a font file through the same interface as a captured profile.

    Mirrors GlyphBank: `pick()` returns metrics normalised to x-height units and
    `image()` returns an ink mask, so `render.layout()` and `render.render()`
    need no special cases.
    """

    def __init__(self, font_path, jitter_variants=3):
        self.path = str(font_path)
        try:
            self.font = ImageFont.truetype(self.path, RENDER_PX)
        except Exception as e:
            raise ValueError("That font file could not be read: %s" % e)

        # x-height straight from the font, so a font and a captured profile at
        # the same `x_height` setting come out the same physical size.
        xb = self.font.getbbox("x", anchor="ls")
        self.x_height_px = float(abs(xb[1])) or float(RENDER_PX) * 0.5
        if self.x_height_px < 4:
            raise ValueError("That font has no usable x-height.")

        # The font already knows its own spacing; the renderer should not add
        # letter tracking on top of advances that are already correct.
        self.space_adv = float(self.font.getlength(" ")) / self.x_height_px
        self.native_tracking = 0.0
        self.variants = max(1, int(jitter_variants))
        self._metrics = {}
        self._cache = {}
        self.missing = set()
        self.substituted = set()

    # -- GlyphBank interface -------------------------------------------------
    def _measure(self, ch):
        if ch in self._metrics:
            return self._metrics[ch]
        try:
            x0, y0, x1, y1 = self.font.getbbox(ch, anchor="ls")
        except Exception:
            self._metrics[ch] = None
            return None
        w_px, h_px = x1 - x0, y1 - y0
        if w_px <= 0 or h_px <= 0:
            self._metrics[ch] = None          # blank glyph (space, control char)
            return None
        m = {
            "id": "f",                        # one sample per character
            # advance is what the font designer intended between characters;
            # the ink box is only how much of it is actually marked.
            "adv": float(self.font.getlength(ch)) / self.x_height_px,
            "w": w_px / self.x_height_px,
            "h": h_px / self.x_height_px,
            "ascent": -y0 / self.x_height_px,  # ink above the baseline
            "_box": (x0, y0, x1, y1),
        }
        self._metrics[ch] = m
        return m

    def pick(self, ch, rng):
        m = self._measure(ch)
        if m is None:
            # Fall back across case the same way captured profiles do.
            alt = ch.swapcase()
            if alt != ch and self._measure(alt):
                self.substituted.add(ch)
                return alt, dict(self._measure(alt)), 1.0
            self.missing.add(ch)
            return None
        return ch, m, 1.0

    def image(self, ch, sample_id):
        key = (ch, sample_id)
        if key in self._cache:
            return self._cache[key]
        m = self._measure(ch)
        if m is None:
            img = Image.new("L", (1, 1), 0)
        else:
            x0, y0, x1, y1 = m["_box"]
            img = Image.new("L", (max(1, x1 - x0), max(1, y1 - y0)), 0)
            # Draw white ink on black: the renderer treats this as an alpha mask.
            ImageDraw.Draw(img).text((-x0, -y0), ch, font=self.font, fill=255,
                                     anchor="ls")
        self._cache[key] = img
        return img


def font_info(font_path):
    """Name, x-height and a coverage check, for showing after an upload."""
    bank = FontBank(font_path)
    try:
        name = bank.font.getname()
        family = " ".join(str(p) for p in name if p)
    except Exception:
        family = "Unknown"
    sample = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?'\"-"
    have = [c for c in sample if bank._measure(c)]
    return {
        "family": family[:80],
        "x_height_px": round(bank.x_height_px, 1),
        "covered": len(have),
        "total": len(sample),
        "missing": "".join(c for c in sample if not bank._measure(c))[:40],
    }


def preview(font_path, text="The quick brown fox jumps over the lazy dog", height=90):
    """A single-line PNG preview of the font, for the picker."""
    bank = FontBank(font_path)
    scale = height * 0.42 / bank.x_height_px * bank.x_height_px
    font = ImageFont.truetype(str(font_path), int(height * 0.62))
    x0, y0, x1, y1 = font.getbbox(text, anchor="ls")
    img = Image.new("RGB", (max(1, x1 - x0) + 24, height), "white")
    ImageDraw.Draw(img).text((12 - x0, int(height * 0.72)), text, font=font,
                             fill=(26, 43, 109), anchor="ls")
    return img
