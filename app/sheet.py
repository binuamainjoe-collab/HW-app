"""Printable capture sheet, and the scanner that reads a filled one back in.

Two design choices carry most of the reliability here:

1. Guides are printed in non-photo blue. Read the RED channel of a colour scan
   and they vanish, while pen ink stays dark -- no fragile "erase the printed
   lines" step is needed.
2. Four black registration squares let us perspective-correct a phone photo
   back to the exact canonical page, after which every cell is located by
   *computed* coordinates. We generated the layout, so box detection is never
   required -- which is exactly where sheet scanners normally fall apart.
"""
import io
import math

import cv2
import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageDraw, ImageFont

from . import config

FONT_PATH = "C:/Windows/Fonts/arial.ttf"
FONT_BOLD = "C:/Windows/Fonts/arialbd.ttf"


def _font(size, bold=False):
    try:
        return ImageFont.truetype(FONT_BOLD if bold else FONT_PATH, size)
    except Exception:
        return ImageFont.load_default()


def page_count(chars=None):
    chars = chars or config.CHARSET
    return max(1, math.ceil(len(chars) / config.PER_PAGE))


def _dashed(draw, x0, x1, y, fill, width=2, dash=14, gap=10):
    x = x0
    while x < x1:
        draw.line([(x, y), (min(x + dash, x1), y)], fill=fill, width=width)
        x += dash + gap


def render_page(page_idx, chars=None, profile_name=""):
    """Draw one capture sheet page at 300 dpi."""
    chars = chars or config.CHARSET
    img = Image.new("RGB", (config.PAGE_W, config.PAGE_H), "white")
    d = ImageDraw.Draw(img)

    # Registration squares -- black, so they survive any scan or photo.
    for cx, cy in config.fiducials():
        h = config.FID_SIZE / 2
        d.rectangle([cx - h, cy - h, cx + h, cy + h], fill=(0, 0, 0))

    total = page_count(chars)
    d.text((config.MARGIN, 150), "Handwriting Capture Sheet",
           font=_font(58, True), fill=(40, 44, 52))
    sub = "Page %d of %d" % (page_idx + 1, total)
    if profile_name:
        sub += "   |   profile: " + profile_name
    d.text((config.MARGIN, 224), sub, font=_font(34), fill=(90, 96, 104))
    d.text((config.MARGIN, 276),
           "Write each character once, sitting on the solid line. "
           "Keep all 4 black corner squares visible in your photo.",
           font=_font(30), fill=(120, 126, 134))

    start = page_idx * config.PER_PAGE
    page_chars = chars[start:start + config.PER_PAGE]
    for i, ch in enumerate(page_chars):
        g = config.writing_area(i)
        wx0, wy0, wx1, wy1 = g["box"]
        cx0, cy0, _, _ = config.cell_rect(i)

        # The hint character sits in the strip ABOVE the box, so it can be
        # printed dark for readability yet never touch the writing area.
        d.text((cx0 + config.CELL_INSET + 4, cy0 + 2), ch,
               font=_font(40, True), fill=(88, 92, 98))

        d.rectangle([wx0, wy0, wx1, wy1], outline=config.BORDER_RGB, width=2)
        _dashed(d, wx0 + 6, wx1 - 6, g["asc"], config.GUIDE_RGB)
        _dashed(d, wx0 + 6, wx1 - 6, g["mean"], config.GUIDE_RGB)
        d.line([(wx0 + 2, g["base"]), (wx1 - 2, g["base"])],
               fill=config.BORDER_RGB, width=4)
        _dashed(d, wx0 + 6, wx1 - 6, g["desc"], config.GUIDE_RGB)
    return img


def sheet_pdf(chars=None, profile_name=""):
    chars = chars or config.CHARSET
    pages = [render_page(i, chars, profile_name) for i in range(page_count(chars))]
    buf = io.BytesIO()
    pages[0].save(buf, format="PDF", resolution=config.DPI,
                  save_all=True, append_images=pages[1:])
    return buf.getvalue()


# --------------------------------------------------------------------- reading
MAX_PIXELS = 60_000_000      # ~60 megapixels; a 48 MP phone photo still fits


def load_pages(data, filename="", max_pages=None):
    """Return a list of BGR numpy pages from an uploaded PDF or image.

    `max_pages` limits how many PDF pages are rendered (None = all). Images
    whose pixel count exceeds MAX_PIXELS are refused before being decoded.
    """
    lower = (filename or "").lower()
    if lower.endswith(".pdf") or data[:5] == b"%PDF-":
        pdf = pdfium.PdfDocument(data)
        out = []
        try:
            n = len(pdf) if max_pages is None else min(len(pdf), max(1, int(max_pages)))
            scale = config.DPI / 72
            for i in range(n):
                page = pdf[i]
                w, h = page.get_size()
                if w * scale * h * scale > MAX_PIXELS:
                    raise ValueError("That PDF page is too large to read safely.")
                pil = page.render(scale=scale).to_pil().convert("RGB")
                out.append(cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR))
        finally:
            pdf.close()
        return out
    try:
        with Image.open(io.BytesIO(data)) as probe:      # reads the header only
            w, h = probe.size
    except Exception:
        raise ValueError("Could not decode that file as an image or PDF.")
    if w * h > MAX_PIXELS:
        raise ValueError("That image is too large (%d megapixels; the limit is %d)."
                         % (w * h // 1_000_000, MAX_PIXELS // 1_000_000))
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise ValueError("Could not decode that file as an image or PDF.")
    return [arr]


def ink_channel(bgr):
    """Red channel suppresses non-photo-blue guides; grey if the scan is mono."""
    b, g, r = cv2.split(bgr)
    if abs(float(r.mean()) - float(b.mean())) < 6.0:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return r


def find_fiducials(gray):
    """Locate the 4 black corner squares. Returns TL, TR, BR, BL or None."""
    h, w = gray.shape
    norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, th = cv2.threshold(norm, 100, 255, cv2.THRESH_BINARY_INV)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    page_area = float(h * w)
    cands = []
    for c in cnts:
        area = cv2.contourArea(c)
        if not (0.0004 * page_area <= area <= 0.02 * page_area):
            continue                          # excludes header text (far smaller)
        x, y, bw, bh = cv2.boundingRect(c)
        if bh == 0 or not (0.65 <= bw / float(bh) <= 1.55):
            continue                          # must be roughly square
        if area / float(bw * bh) < 0.75:
            continue                          # solid block, not an outline
        cands.append((x + bw / 2.0, y + bh / 2.0))
    if len(cands) < 4:
        return None

    picked, used = [], set()
    for cx, cy in [(0, 0), (w, 0), (w, h), (0, h)]:
        best, bd = None, None
        for i, (px, py) in enumerate(cands):
            if i in used:
                continue
            dist = (px - cx) ** 2 + (py - cy) ** 2
            if bd is None or dist < bd:
                best, bd = i, dist
        if best is None:
            return None
        px, py = cands[best]
        # A genuine registration mark sits in the outer third of the page.
        if abs(px - cx) > w * 0.34 or abs(py - cy) > h * 0.34:
            return None
        used.add(best)
        picked.append((px, py))
    return picked


def to_canonical(bgr):
    """Perspective-correct a photo/scan to the exact canonical page size."""
    pts = find_fiducials(ink_channel(bgr))
    if pts is None:
        # Graceful fallback: treat the upload as an already-cropped page.
        resized = cv2.resize(bgr, (config.PAGE_W, config.PAGE_H),
                             interpolation=cv2.INTER_AREA)
        return resized, False
    M = cv2.getPerspectiveTransform(np.float32(pts), np.float32(config.fiducials()))
    return cv2.warpPerspective(bgr, M, (config.PAGE_W, config.PAGE_H),
                               flags=cv2.INTER_CUBIC,
                               borderValue=(255, 255, 255)), True


CROP_INSET = 8          # keeps the printed writing-area border out of the crop


def cell_ink(gray_page, index, white):
    """Extract a soft ink mask for one cell, or None if the cell is empty."""
    g = config.writing_area(index)
    wx0, wy0, wx1, wy1 = [int(round(v)) for v in g["box"]]
    x0, y0 = wx0 + CROP_INSET, wy0 + CROP_INSET
    x1, y1 = wx1 - CROP_INSET, wy1 - CROP_INSET
    crop = gray_page[y0:y1, x0:x1].astype(np.float32)
    if crop.size == 0:
        return None
    dark = float(np.percentile(crop, 1))
    # An absolute darkness test rather than Otsu: Otsu on an empty cell will
    # happily split the faint printed guides into "ink" and import 80 blanks.
    if white - dark < 50:
        return None
    t = white - 0.45 * (white - dark)
    span = max(1.0, (t - dark) * 0.6)
    mask = np.clip((t - crop) / span, 0.0, 1.0)      # soft edges, not hard binary
    return {"mask": mask, "baseline_y": g["base"] - y0, "unit": g["unit"]}


def scan(data, filename="", chars=None):
    """Read a filled sheet. Returns (records, page_meta) for non-empty cells."""
    chars = chars or config.CHARSET
    results, meta = [], []
    for pno, bgr in enumerate(load_pages(data, filename,
                                         max_pages=page_count(chars))):
        canon, registered = to_canonical(bgr)
        gray = ink_channel(canon)
        white = float(np.percentile(gray, 92))       # the paper's own white level
        meta.append({"page": pno, "registered": registered})
        start = pno * config.PER_PAGE
        for i in range(config.PER_PAGE):
            idx = start + i
            if idx >= len(chars):
                break
            cell = cell_ink(gray, i, white)
            if cell is None:
                continue
            cell.update({"char": chars[idx], "page": pno, "cell": i})
            results.append(cell)
    return results, meta
