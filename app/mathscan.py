"""Pre-flight check for pasted text that contains LaTeX.

Someone pastes a linear-algebra answer out of a chat window and presses
Generate. Before a single page is drawn, this finds every maths segment, parses
it, and reports anything that would come out wrong -- unbalanced braces, an
unclosed environment, a command this renderer does not know.

The point is that a wrong equation must never be produced silently. A missing
letter in prose is obvious; a dropped minus sign in an eigenvalue problem is
not.
"""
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
    ("inline", re.compile(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)", re.DOTALL), 2),
]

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


def find_segments(text):
    """Locate every maths span, without overlaps."""
    spans, taken = [], []

    def free(a, b):
        return all(b <= s or a >= e for s, e in taken)

    for mode, pat, dollars in SEGMENT_PATTERNS:
        for m in pat.finditer(text or ""):
            if free(m.start(), m.end()):
                taken.append((m.start(), m.end()))
                spans.append({"start": m.start(), "end": m.end(), "dollars": dollars,
                              "latex": m.group(1).strip(), "display": mode == "display"})
    for m in BARE_ENV.finditer(text or ""):
        if free(m.start(), m.end()):
            taken.append((m.start(), m.end()))
            spans.append({"start": m.start(), "end": m.end(), "dollars": 0,
                          "latex": m.group(0).strip(), "display": True})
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
            detail.append({"latex": latex, "display": seg["display"],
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

        entry = {"latex": latex, "display": seg["display"], "start": seg["start"]}
        if bank is not None:
            try:
                from . import mathlayout
                _, _, rep = mathlayout.render_latex(latex, size=48, bank=bank)
                entry["from_profile"] = rep["from_profile"]
                entry["from_font"] = rep["from_font"]
            except Exception:
                pass
        detail.append(entry)

    # A lone $ usually means a formula was only half-copied. Each segment must
    # be credited with the dollars its own delimiters used -- counting two for
    # every segment reported perfectly good documents as broken, because
    # display maths spends four.
    stray = (len(re.findall(r"(?<!\\)\$", text or ""))
             - sum(s.get("dollars", 0) for s in segments))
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
