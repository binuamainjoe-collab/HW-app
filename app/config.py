"""Shared constants.

The template-sheet generator (sheet.py) and the scanner that reads a filled
sheet back in both derive their geometry from THIS file only. If they ever
disagree about where a cell or a baseline is, every imported glyph lands at the
wrong vertical offset -- so there is exactly one source of truth.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PROFILES_DIR = DATA_DIR / "profiles"
SCANS_DIR = DATA_DIR / "scans"
WEB_DIR = BASE_DIR / "web"

for _d in (DATA_DIR, PROFILES_DIR, SCANS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- character set
LOWER = "abcdefghijklmnopqrstuvwxyz"
UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGITS = "0123456789"
PUNCT = ".,'\"!?-:;()"
EXTRA = "&@/#%+="

# Order matters: it is the order cells appear on the printed sheet and the
# order the "write each letter" UI walks through.
CHARSET = list(LOWER + UPPER + DIGITS + PUNCT + EXTRA)
# A profile is "usable" once these exist; the rest are nice-to-have.
REQUIRED = set(LOWER + UPPER + DIGITS + ".,'!?-")

CHAR_GROUPS = [
    ("Lowercase", list(LOWER)),
    ("Uppercase", list(UPPER)),
    ("Digits", list(DIGITS)),
    ("Punctuation", list(PUNCT)),
    ("Extra", list(EXTRA)),
]

# ------------------------------------------------------------- sheet geometry
DPI = 300
PAGE_W, PAGE_H = 2480, 3508          # A4 at 300 dpi
MARGIN = 170
HEADER_H = 210
COLS, ROWS = 6, 9
PER_PAGE = COLS * ROWS
LABEL_H = 52                          # printed hint char sits ABOVE the box,
CELL_INSET = 9                        # never inside the writing area

FID_SIZE = 96                         # black registration squares
FID_OUTER = 60                        # distance from page edge to outer corner

# Guide lines as fractions of writing-area height.
ASC_F, MEAN_F, BASE_F, DESC_F = 0.08, 0.40, 0.78, 0.97
UNIT_F = BASE_F - MEAN_F              # x-height as a fraction of the box

# Non-photo blue: bright in the RED channel, so reading the red channel of a
# colour scan makes the printed guides vanish while pen ink survives.
GUIDE_RGB = (168, 214, 246)
BORDER_RGB = (120, 176, 220)
LABEL_RGB = (150, 196, 232)


def fiducials():
    """Canonical centres of the 4 registration squares: TL, TR, BR, BL."""
    h = FID_OUTER + FID_SIZE / 2
    return [(h, h), (PAGE_W - h, h), (PAGE_W - h, PAGE_H - h), (h, PAGE_H - h)]


def cell_rect(index):
    """Outer rect (x0, y0, x1, y1) of cell `index` within a page (0..PER_PAGE-1)."""
    r, c = divmod(index, COLS)
    gx0, gy0 = MARGIN, MARGIN + HEADER_H
    gw = PAGE_W - 2 * MARGIN
    gh = PAGE_H - gy0 - MARGIN
    cw, ch = gw / COLS, gh / ROWS
    return (gx0 + c * cw, gy0 + r * ch, gx0 + (c + 1) * cw, gy0 + (r + 1) * ch)


def writing_area(index):
    """Inner rect the user actually writes in, plus its guide-line positions."""
    x0, y0, x1, y1 = cell_rect(index)
    wx0, wy0 = x0 + CELL_INSET, y0 + LABEL_H
    wx1, wy1 = x1 - CELL_INSET, y1 - CELL_INSET
    h = wy1 - wy0
    return {
        "box": (wx0, wy0, wx1, wy1),
        "asc": wy0 + ASC_F * h,
        "mean": wy0 + MEAN_F * h,
        "base": wy0 + BASE_F * h,
        "desc": wy0 + DESC_F * h,
        "unit": UNIT_F * h,          # x-height in pixels -> the scale unit
    }
