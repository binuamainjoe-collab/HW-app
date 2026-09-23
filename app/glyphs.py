"""Turn a raw ink mask into a stored glyph + scale-free measurements.

Everything is measured in *x-height units* (`unit` = baseline-to-meanline in
source pixels). That makes a glyph captured on a phone canvas at 200px and one
scanned from paper at 300dpi directly interchangeable -- which is the whole
reason the same profile can mix capture sources.
"""
import io
import math

import cv2
import numpy as np
from PIL import Image

MIN_INK_PIXELS = 12          # below this a cell is treated as empty
SPECK_FRAC = 0.004           # drop blobs smaller than this fraction of the mask


def _as_u8(mask):
    return (np.clip(mask, 0, 1) * 255).astype(np.uint8)


def despeckle(mask):
    """Remove dust/JPEG noise but keep the dots of i, j, :, ; and accents."""
    binary = (mask > 0.35).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    biggest = areas.max()
    keep = np.zeros(n, dtype=bool)
    for i, a in enumerate(areas, start=1):
        # Keep anything that is a decent share of the largest blob: an i-dot is
        # small in absolute terms but not tiny relative to its stem.
        keep[i] = a >= max(MIN_INK_PIXELS, biggest * SPECK_FRAC)
    return np.where(keep[labels], mask, 0.0)


def bbox_of(mask, thresh=0.2):
    ys, xs = np.nonzero(mask > thresh)
    if xs.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def estimate_slant(mask):
    """Shear the glyph until its vertical strokes are sharpest; return degrees.

    Maximising the variance of the column-ink profile is the standard trick --
    when the shear cancels the writer's slant, stems stack into tall narrow
    columns and that variance peaks.
    """
    h, w = mask.shape
    if h < 8 or w < 4:
        return 0.0
    scale = min(1.0, 48.0 / h)
    small = cv2.resize(mask, (max(4, int(w * scale)), max(8, int(h * scale))))
    sh, sw = small.shape
    best, best_ang = -1.0, 0.0
    for deg in range(-45, 46, 3):
        k = math.tan(math.radians(deg))
        pad = int(abs(k) * sh) + 2
        M = np.float32([[1, k, pad if k > 0 else 0], [0, 1, 0]])
        warped = cv2.warpAffine(small, M, (sw + 2 * pad, sh), flags=cv2.INTER_LINEAR)
        col = warped.sum(axis=0)
        score = float(np.square(col).sum())
        if score > best:
            best, best_ang = score, float(deg)
    # best_ang is the shear that CANCELS the slant, which for a right-leaning
    # glyph is positive -- so return it directly: + = leaning right.
    return best_ang


def stroke_width(mask):
    """Pen thickness in pixels, from the distance transform of the ink."""
    binary = (mask > 0.4).astype(np.uint8)
    if binary.sum() < MIN_INK_PIXELS:
        return 0.0
    # The zero border is required, not cosmetic: given an image with no
    # background pixels at all, distanceTransform returns huge sentinel values
    # and the stroke width comes out as inf. The crop is already tight to the
    # ink, so padding with "no ink" is also the correct reading.
    binary = cv2.copyMakeBorder(binary, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    dt = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
    vals = dt[dt > 0]
    if vals.size == 0:
        return 0.0
    w = float(2.0 * np.percentile(vals.astype(np.float64), 80))
    return w if np.isfinite(w) else 0.0


def entry_exit(mask, box):
    """Leftmost and rightmost ink points, normalised inside the bbox (0..1).

    Not used by the print renderer, but recorded now so cursive joining can be
    added later without re-capturing a single glyph.
    """
    x0, y0, x1, y1 = box
    sub = mask[y0:y1, x0:x1] > 0.3
    if not sub.any():
        return (0.0, 1.0), (1.0, 1.0)
    cols = np.nonzero(sub.any(axis=0))[0]
    lo, hi = int(cols[0]), int(cols[-1])
    w = max(1, x1 - x0 - 1)
    h = max(1, y1 - y0 - 1)
    ly = float(np.mean(np.nonzero(sub[:, lo])[0])) / h
    ry = float(np.mean(np.nonzero(sub[:, hi])[0])) / h
    return (lo / w, ly), (hi / w, ry)


def analyse(mask, baseline_y, unit):
    """Measure an ink mask against its baseline. Returns None if effectively empty.

    `mask` is float 0..1, `baseline_y` and `unit` are in the same pixel space.
    """
    mask = despeckle(np.asarray(mask, dtype=np.float32))
    if (mask > 0.35).sum() < MIN_INK_PIXELS or unit <= 0:
        return None
    box = bbox_of(mask)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    sub = mask[y0:y1, x0:x1]
    ent, ext = entry_exit(mask, box)
    return {
        "mask": sub,
        # Geometry in x-height units: `ascent` is how far the top of the ink
        # rises above the baseline, so 'p' gets a negative-ish descent naturally.
        "w": (x1 - x0) / unit,
        "h": (y1 - y0) / unit,
        "ascent": (baseline_y - y0) / unit,
        "descent": (y1 - baseline_y) / unit,
        "slant": estimate_slant(sub),
        "stroke": stroke_width(sub) / unit,
        "coverage": float((sub > 0.35).mean()),
        "entry": list(ent),
        "exit": list(ext),
    }


def mask_to_png_bytes(mask):
    """Store the glyph as black RGBA with the ink in the alpha channel.

    Alpha-only storage means the renderer can recolour ink (blue/black/pencil)
    and composite onto any paper without halos or refitting.
    """
    a = _as_u8(mask)
    rgba = np.zeros((*a.shape, 4), dtype=np.uint8)
    rgba[..., 3] = a
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def rgba_png_to_mask(data):
    """Read a canvas-drawn PNG (transparent background) back into a mask."""
    img = Image.open(io.BytesIO(data))
    if img.mode != "RGBA":
        img = img.convert("RGBA")
    arr = np.asarray(img).astype(np.float32)
    alpha = arr[..., 3] / 255.0
    # Ink is dark: fold luminance in so an opaque white background can't read
    # as ink if a client ever sends a flattened image.
    lum = arr[..., :3].mean(axis=2) / 255.0
    if alpha.max() < 0.02:
        return np.clip(1.0 - lum, 0, 1)
    return np.clip(alpha * (1.0 - 0.6 * lum), 0, 1)


def gray_to_mask(gray, invert=True):
    """Threshold a scanned/photographed region into an ink mask."""
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    g = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY)
    _, th = cv2.threshold(g, 0, 255, (cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY) + cv2.THRESH_OTSU)
    return th.astype(np.float32) / 255.0
