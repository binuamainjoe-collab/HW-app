"""Pre-flight check for pasted text that contains LaTeX.

Someone pastes a linear-algebra answer out of a chat window and presses
Generate. Before a single page is drawn, this finds every maths segment, parses
it, and reports anything that would come out wrong -- unbalanced braces, an
unclosed environment, a command this renderer does not know.

The point is that a wrong equation must never be produced silently. A missing
letter in prose is obvious; a dropped minus sign in an eigenvalue problem is
not.
"""
import bisect
import re

from . import mathtex

# $$...$$ and \[...\] are display; $...$ and \(...\) are inline. Order matters:
# the display forms must be tried first or "$$" reads as two empty inline spans.
SEGMENT_PATTERNS = [
    # mode, pattern, how many '$' characters the delimiters themselves use --
    # display maths spends four, inline two, and the \[ \( forms none.
    ("display", re.compile(r"\$\$(.+?)\$\$", re.DOTALL), 4),
    ("display", re.compile(r"\\\[(.+?)\\\]", re.DOTALL), 0),
    ("inline", re.compile(r"\\\((.+?)\\\)", re.DOTALL), 0),
    # Inline $...$ follows the TeX/pandoc rule so prices are not read as maths:
    # the opening $ is not escaped and has no space after it, the closing $ has
    # no space before it and no digit after it. "costs $5 and $10" therefore
    # has no maths: the second $ follows a space.
    # The body may not contain a bare $, so "$5 ... $x$" pairs the second and
    # third dollar, not the first and third.
    ("inline", re.compile(r"(?<![$\\])\$(?![$\s])((?:\\.|[^$\\])+?)(?<![$\s\\])\$(?![$\d])",
                          re.DOTALL), 2),
]

# A $ that is part of a price ("$5", "$1,200.50"), not a half-copied formula.
PRICE_DOLLAR = re.compile(r"(?<![\\$])\$(?=\d[\d,]*(?:\.\d+)?(?![\w^_{}\\+\-*/=]))")


def unescape_dollars(prose):
    """Turn \\$ in plain text into $ -- the writer meant a dollar sign."""
    return (prose or "").replace("\\$", "$")

# A bare environment pasted without $$ around it is still maths.
BARE_ENV = re.compile(r"\\begin\{(\w+\*?)\}(.+?)\\end\{\1\}", re.DOTALL)

KNOWN = (set(mathtex.GREEK) | set(mathtex.SYMBOLS) | set(mathtex.BIG_OPS)
         | set(mathtex.FUNCS) | set(mathtex.ACCENTS) | set(mathtex.SPACES)
         | {"frac", "dfrac", "tfrac", "cfrac", "sqrt", "binom", "choose", "left",
            "right", "begin", "end", "text", "mathrm", "textrm", "operatorname",
            "mathbf", "mathit", "mathsf", "mathtt", "mbox", "mathbb", "mathcal",
            "mathfrak", "boldsymbol", "displaystyle", "textstyle", "scriptstyle",
            "limits", "nolimits", "big", "Big", "bigg", "Bigg", "bigl", "bigr",
            "Bigl", "Bigr", "over", "mathstrut", "strut", "notag", "nonumber"})


MAX_SEGMENTS_FOUND = 2000      # stop collecting here; callers use far fewer
MAX_SCAN_CHARS = 100_000       # scan() refuses longer text rather than hang


def find_segments(text, limit=MAX_SEGMENTS_FOUND):
    """Locate every maths span, without overlaps. Stops after `limit` spans.

    Taken spans never overlap each other, so their starts and ends are both in
    sorted order, and a new span can only collide with its two neighbours. That
    makes each overlap test a binary search instead of a scan of every span.
    """
    text = text or ""
    spans = []
    starts, ends = [], []          # parallel, sorted, of the spans taken so far

    def take(a, b):
        i = bisect.bisect_right(starts, a)
        if i > 0 and ends[i - 1] > a:
            return False           # the span before it runs into this one
        if i < len(starts) and starts[i] < b:
            return False           # this one runs into the span after it
        starts.insert(i, a)
        ends.insert(i, b)
        return True

    def matches():
        for mode, pat, dollars in SEGMENT_PATTERNS:
            for m in pat.finditer(text):
                yield m, mode == "display", dollars, m.group(1).strip()
        for m in BARE_ENV.finditer(text):
            yield m, True, 0, m.group(0).strip()

    for m, display, dollars, latex in matches():
        if len(spans) >= limit:
            break
        if take(m.start(), m.end()):
            spans.append({"start": m.start(), "end": m.end(), "dollars": dollars,
                          "latex": latex, "display": display})
    spans.sort(key=lambda s: s["start"])
    return spans


def _balanced(latex):
    """Check braces and \\left/\\right pairing."""
    problems = []
    depth = 0
    for i, ch in enumerate(latex):
        if ch == "{" and (i == 0 or latex[i - 1] != "\\"):
            depth += 1
        elif ch == "}" and (i == 0 or latex[i - 1] != "\\"):
            depth -= 1
            if depth < 0:
                problems.append("a closing brace with nothing to close")
                depth = 0
    if depth > 0:
        problems.append("%d brace%s left open" % (depth, "s" if depth > 1 else ""))

    lefts = len(re.findall(r"\\left\b", latex))
    rights = len(re.findall(r"\\right\b", latex))
    if lefts != rights:
        problems.append("\\left and \\right do not pair (%d vs %d)" % (lefts, rights))

    begins = re.findall(r"\\begin\{(\w+\*?)\}", latex)
    ends = re.findall(r"\\end\{(\w+\*?)\}", latex)
    for env in set(begins) | set(ends):
        if begins.count(env) != ends.count(env):
            problems.append("\\begin{%s} and \\end{%s} do not pair" % (env, env))
    return problems


def scan(text, bank=None, validate=True):
    """Report on every maths segment before anything is rendered.

    `validate=False` finds the segments but leaves judging them to the caller.
    That is what the KaTeX path wants: finding maths inside prose is this
    module's job, but deciding whether the LaTeX is *valid* belongs to the
    engine that will actually lay it out, or the two disagree -- KaTeX accepts
    a great deal that the hand-written parser never learned.
    """
    if len(text or "") > MAX_SCAN_CHARS:
        return {
            "count": 0, "segments": [], "ok": False,
            "display_count": 0, "inline_count": 0,
            "problems": [{"kind": "too_long", "where": "in the text",
                          "detail": "The text is %d characters; the maths check "
                                    "handles at most %d. Split it into parts."
                                    % (len(text), MAX_SCAN_CHARS),
                          "latex": ""}],
        }
    segments = find_segments(text)
    problems, detail = [], []

    for seg in segments:
        latex = seg["latex"]
        where = "%s maths at character %d" % (
            "display" if seg["display"] else "inline", seg["start"])
        if not latex:
            problems.append({"kind": "empty", "where": where,
                             "detail": "Empty maths segment.", "latex": ""})
            continue

        if not validate:
            detail.append({"latex": latex, "display": seg["display"], "end": seg["end"],
                           "start": seg["start"]})
            continue

        for msg in _balanced(latex):
            problems.append({"kind": "unbalanced", "where": where, "detail": msg,
                             "latex": latex[:90]})

        try:
            tree, unsupported = mathtex.parse(latex)
        except Exception as e:
            problems.append({"kind": "parse_error", "where": where,
                             "detail": "Could not be parsed: %s" % e,
                             "latex": latex[:90]})
            continue

        # Anything the parser did not recognise, plus anything it swallowed.
        used = set(re.findall(r"\\([A-Za-z]+)", latex))
        unknown = sorted((used - KNOWN) | {u.lstrip("\\") for u in unsupported})
        if unknown:
            problems.append({
                "kind": "unsupported", "where": where,
                "detail": "Not supported, would be drawn as '?': "
                          + ", ".join("\\" + u for u in unknown[:8]),
                "latex": latex[:90]})

        entry = {"latex": latex, "display": seg["display"], "start": seg["start"],
                 "end": seg["end"]}
        if bank is not None:
            try:
                from . import mathlayout
                _, _, rep = mathlayout.render_latex(latex, size=48, bank=bank)
                entry["from_profile"] = rep["from_profile"]
                entry["from_font"] = rep["from_font"]
            except Exception:
                pass
        detail.append(entry)

    # A lone $ usually means a formula was only half-copied. Only the text
    # outside the found segments is checked, so the dollars a segment's own
    # delimiters use (display maths spends four) are never counted. Prices
    # such as "$5" are not a cut-off formula either.
    rest, last = [], 0
    for s in segments:
        rest.append((text or "")[last:s["start"]])
        last = s["end"]
    rest.append((text or "")[last:])
    rest = " ".join(rest)               # the space keeps neighbours from fusing
    stray = (len(re.findall(r"(?<!\\)\$", rest)) - len(PRICE_DOLLAR.findall(rest)))
    if stray > 0:
        problems.append({"kind": "stray_dollar", "where": "in the text",
                         "detail": "%d unmatched '$' — a formula may be cut off." % stray,
                         "latex": ""})

    return {
        "count": len(segments),
        "segments": detail,
        "problems": problems,
        "ok": not problems,
        "display_count": sum(1 for s in segments if s["display"]),
        "inline_count": sum(1 for s in segments if not s["display"]),
    }
