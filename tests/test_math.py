"""LaTeX maths: parsing, layout and the pre-flight analyser.

    python tests/test_math.py

Written as a file rather than an inline script on purpose -- backslashes do not
survive a shell heredoc intact, which silently turned row separators into
something else while this was being built.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image, ImageOps

from app import mathlayout, mathtex

FAILS = []
OUT = Path("data/_test_out")


def check(label, cond, detail=""):
    # The Windows console is cp1252, and half of this file's subject matter is
    # outside it -- printing a raw sum sign would crash the run.
    line = "  [%s] %s%s" % ("PASS" if cond else "FAIL", label,
                            ("  -- " + str(detail)) if detail else "")
    print(line.encode("ascii", "replace").decode("ascii"))
    if not cond:
        FAILS.append(label)


def find(node, kind):
    """Depth-first search for a node of the given kind."""
    if isinstance(node, tuple):
        if node and node[0] == kind:
            return node
        for x in node:
            got = find(x, kind)
            if got:
                return got
    elif isinstance(node, list):
        for x in node:
            got = find(x, kind)
            if got:
                return got
    return None


def katex_layout(width, height, glyphs, stretches=(), rules=(), boxes=()):
    """A layout shaped exactly like extractKatexGlyphs() returns.

    The numbers below were captured from the browser, so these exercise the
    real shipping path rather than something invented to pass.
    """
    return {
        "latex": "", "display": True, "em": 64.0,
        "width": float(width), "height": float(height),
        "glyphs": [{"char": c, "x": x, "y": y, "baseline": bl, "w": w, "h": h,
                    "fontSize": 77.0, "font": f, "italic": False}
                   for c, x, y, bl, w, h, f in glyphs],
        "stretches": list(stretches), "rules": list(rules), "boxes": list(boxes),
    }


def ink_rows(img, x0=None, x1=None):
    """Top and bottom of the ink in a column range, for measuring heights."""
    import numpy as np
    a = 255 - np.asarray(img.convert("L"))
    a = a[:, x0:x1] if (x0 is not None or x1 is not None) else a
    rows = np.where((a > 40).sum(axis=1) > 0)[0]
    return (int(rows[0]), int(rows[-1])) if len(rows) else (None, None)


def katex_composite():
    """The KaTeX compositor: baselines, stretched delimiters, \\boxed."""
    from app import mathcomposite
    from app.mathtex import ITALIC_FONT, MATH_FONT
    prov = mathcomposite.FontProvider(MATH_FONT, ITALIC_FONT)

    # Past ~2 rows KaTeX stops emitting a delimiter character and assembles one
    # from SVG or stacked pieces, leaving only a zero-width space behind. The
    # extractor records those as `stretches`; if that path breaks, a 3-row
    # matrix silently loses its brackets -- which is exactly what happened.
    lay = katex_layout(290, 279, [
        ("1", 90, 0, 65, 39, 90, "KaTeX_Main"),
        ("2", 90, 95, 160, 39, 90, "KaTeX_Main"),
        ("3", 90, 189, 254, 39, 90, "KaTeX_Main"),
    ], stretches=[{"char": "(", "x": 24, "y": 0, "w": 43, "h": 279},
                  {"char": ")", "x": 200, "y": 0, "w": 43, "h": 279}])
    img, rep = mathcomposite.composite(lay, prov, paper=(255, 255, 255), scale=1.0)
    top, bot = ink_rows(img, 24, 70)
    check("an assembled delimiter is drawn at all", top is not None)
    check("a 3-row delimiter spans its whole box",
          top is not None and (bot - top) > 250, "height %s" % (
              None if top is None else bot - top))
    check("no delimiter is reported missing", not rep["missing"], rep["missing"])

    # A bracket must keep its own proportions rather than being stretched to
    # fill its box. Measured left of x=90, where the digits start.
    import numpy as np
    a = 255 - np.asarray(img.convert("L"))
    cols = np.where((a[:, 0:90] > 40).sum(axis=0) > 0)[0]
    width = (cols[-1] - cols[0] + 1) if len(cols) else None
    check("a stretched bracket keeps its own width",
          width is not None and 20 <= width <= 60, "width %s of 43 reserved" % width)

    # \boxed is a CSS border in KaTeX, not a character.
    lay = katex_layout(200, 100, [("x", 40, 20, 70, 30, 60, "KaTeX_Math")],
                       boxes=[{"x": 4, "y": 4, "w": 190, "h": 90, "lw": 3}])
    img, _ = mathcomposite.composite(lay, prov, paper=(255, 255, 255), scale=1.0)
    top, bot = ink_rows(img)
    check("\\boxed draws its border", top is not None and (bot - top) > 80,
          "height %s" % (None if top is None else bot - top))

    # A whole page, which is what the Math tab shows.
    pages, rep = mathcomposite.compose_page([lay, lay], prov, paper="college")
    check("a sheet is one page of the right size",
          len(pages) == 1 and pages[0].size == (1240, 1754), str(rep))
    check("equations sit on the paper's rules", rep["snapped"], str(rep))
    pages[0].save(OUT / "katex_sheet.png")


def main():
    print("\n1. Parsing")
    tree, un = mathtex.parse("x_i^2")
    sc = find(tree, "script")
    check("sub and sup merge into one script node",
          sc is not None and sc[2] is not None and sc[3] is not None
          and sc[1][0] == "sym" and sc[1][1] == "x", str(sc))

    tree, un = mathtex.parse(r"\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}")
    mat = find(tree, "matrix")
    check("bmatrix parses as 2 rows x 2 columns",
          mat is not None and len(mat[1]) == 2 and all(len(r) == 2 for r in mat[1]),
          str([[len(r) for r in mat[1]]]) if mat else "no matrix node")
    check("bmatrix keeps square brackets", mat and mat[2] == "[" and mat[3] == "]")

    tree, _ = mathtex.parse(r"\begin{pmatrix} a & b \\ c & d \end{pmatrix}")
    mat = find(tree, "matrix")
    check("pmatrix uses round brackets", mat and mat[2] == "(" and mat[3] == ")")

    tree, _ = mathtex.parse(r"\frac{a+b}{c-d}")
    fr = find(tree, "frac")
    check("fraction has numerator and denominator", fr is not None and len(fr) == 3)

    tree, _ = mathtex.parse(r"\sum_{i=1}^{n} x_i")
    big = find(tree, "bigop")
    check("sum takes its limits", big is not None and big[4] is not None and big[5] is not None,
          str(big[:4]) if big else "none")

    tree, _ = mathtex.parse(r"\sqrt[3]{x}")
    sq = find(tree, "sqrt")
    check("nth root keeps its index", sq is not None and sq[1] is not None)

    _, un = mathtex.parse(r"\frobnicate{x}")
    check("an unknown command is reported, not silently dropped",
          un == ["\\frobnicate"], str(un))

    _, un = mathtex.parse(r"\begin{align} x &= 1 \end{align}")
    check("an unsupported environment is reported",
          any("align" in u for u in un), str(un))

    print("\n2. Layout")
    cases = {
        "sum":      r"\sum_{i=1}^{n} x_i^2",
        "frac":     r"\frac{a+b}{c-d}",
        "sqrt":     r"\sqrt{x^2 + y^2}",
        "bmatrix":  r"A = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}",
        "eigen":    r"\det(A - \lambda I) = 0",
        "dot":      r"\vec{v} \cdot \vec{w} = 0",
        "integral": r"\int_0^1 x^2 dx = \frac{1}{3}",
        "inverse":  r"\begin{pmatrix} a & b \\ c & d \end{pmatrix}^{-1}",
        "system":   r"\begin{cases} x + y = 2 \\ x - y = 0 \end{cases}",
        "norm":     r"\|Av\| \leq \|A\| \|v\|",
    }
    tiles = []
    for name, tex in cases.items():
        img, base, rep = mathlayout.render_latex(tex, size=58)
        ink = sum(1 for p in img.getdata() if p > 40) / float(img.width * img.height)
        check("%-9s renders" % name,
              img.width > 20 and img.height > 10 and ink > 0.01 and not rep["unsupported"],
              "%dx%d ink=%.3f %s" % (img.width, img.height, ink, rep["unsupported"] or ""))
        tiles.append((name, ImageOps.invert(img.convert("L")).convert("RGB")))

    # A 2x2 matrix must be taller than one line -- if rows are not splitting it
    # comes out as a single wide strip, which is exactly what went wrong first.
    m1, _, _ = mathlayout.render_latex(r"\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}", size=58)
    m2, _, _ = mathlayout.render_latex(r"\begin{bmatrix} 1 & 2 \end{bmatrix}", size=58)
    check("a 2-row matrix is taller than a 1-row matrix",
          m1.height > m2.height * 1.5, "%dpx vs %dpx" % (m1.height, m2.height))

    # x_i^2 must not draw the subscript twice.
    a, _, _ = mathlayout.render_latex("x_i^2", size=58)
    b, _, _ = mathlayout.render_latex("x^2", size=58)
    check("a sub+sup pair does not duplicate the subscript",
          a.width < b.width * 2.0, "%dpx vs %dpx" % (a.width, b.width))

    if tiles:
        W = max(t.width for _, t in tiles) + 24
        H = sum(t.height + 16 for _, t in tiles) + 12
        sheet = Image.new("RGB", (W, H), "white")
        y = 8
        for _, t in tiles:
            sheet.paste(t, (12, y))
            y += t.height + 16
        OUT.mkdir(parents=True, exist_ok=True)
        sheet.save(OUT / "math_cases.png")

    print("\n3. Pre-flight analyser")
    from app import mathscan
    text = ("Let $A$ be a matrix. Then\n\n"
            r"$$\det(A - \lambda I) = 0$$" "\n\n"
            "and the inverse is \\( \\frac{1}{ad-bc} \\).")
    rep = mathscan.scan(text)
    check("inline and display maths are both found", rep["count"] == 3, str(rep["count"]))
    check("no false problems on valid input", rep["ok"] and not rep["problems"],
          str(rep["problems"]))

    bad = mathscan.scan(r"$\frac{a}{b$ and $\begin{bmatrix} 1 & 2$")
    check("unbalanced braces are caught", not bad["ok"] and bad["problems"],
          str([p["kind"] for p in bad["problems"]]))

    unk = mathscan.scan(r"$\frobnicate{x}$")
    check("unknown commands are surfaced",
          any(p["kind"] == "unsupported" for p in unk["problems"]), str(unk["problems"]))

    plain = mathscan.scan("There is no mathematics in this sentence at all.")
    check("plain prose reports no maths", plain["count"] == 0 and plain["ok"])

    # B1: prices must not be read as maths.
    price = mathscan.scan("It costs $5 and $10 today.")
    check("two prices are not an equation", price["count"] == 0 and price["ok"],
          str(price["segments"]) + str(price["problems"]))
    price3 = mathscan.scan("Tickets are $5, $20 or $1,200.50 each.")
    check("three prices are not an equation", price3["count"] == 0 and price3["ok"],
          str(price3["segments"]) + str(price3["problems"]))
    esc = mathscan.scan(r"Pay \$5 and \$10 now.")
    check("escaped dollars are not delimiters", esc["count"] == 0 and esc["ok"],
          str(esc["segments"]) + str(esc["problems"]))
    check("unescape turns \\$ into $",
          mathscan.unescape_dollars(r"Pay \$5") == "Pay $5")
    mixed = mathscan.scan("A $5 ticket, where $x+1$ is the count.")
    check("a price beside real maths leaves the maths found",
          [s["latex"] for s in mixed["segments"]] == ["x+1"], str(mixed["segments"]))
    cut = mathscan.scan(r"Half a formula $\frac{a}{b and nothing more")
    check("a cut-off formula is still warned about",
          any(p["kind"] == "stray_dollar" for p in cut["problems"]), str(cut["problems"]))

    katex_composite()

    print("\n%s  (%d failed)" % ("ALL PASSED" if not FAILS else "FAILURES: " + ", ".join(FAILS),
                                 len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
