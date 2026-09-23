"""LaTeX maths, laid out and drawn in handwriting.

Pasting an answer out of a chat window means real LaTeX -- `\\frac`, `\\sum`,
`\\begin{bmatrix}` -- so the generator has to parse it properly rather than
pattern-match. Three stages:

    tokenise  ->  parse into a node tree  ->  lay out as TeX-style boxes

A box carries width, ascent and descent, which is what lets a fraction sit
inside a superscript inside a matrix cell and still land on the right baseline.

**Where the glyphs come from.** Most of an equation is letters and digits, and a
captured profile already has those in the writer's own hand -- so those are used
first and only structural symbols (radicals, big operators, stretched brackets)
fall back to a maths font. That keeps the writing personal without pretending a
profile contains a summation sign.

Anything unsupported is recorded in `.unsupported` rather than silently dropped,
so the analyser can warn before a page is generated.
"""
import re

from PIL import Image, ImageDraw, ImageFont

MATH_FONT = "C:/Windows/Fonts/cambria.ttc"      # full maths coverage
ITALIC_FONT = "C:/Windows/Fonts/cambriai.ttf"   # variables are conventionally italic
BASE_PX = 128                                   # rasterise big, scale at the end

# ------------------------------------------------------------------ symbols
GREEK = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε",
    "varepsilon": "ε", "zeta": "ζ", "eta": "η", "theta": "θ", "vartheta": "ϑ",
    "iota": "ι", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ",
    "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ", "upsilon": "υ", "phi": "φ",
    "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω",
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π",
    "Sigma": "Σ", "Upsilon": "Υ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
}

SYMBOLS = {
    # relations
    "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥", "neq": "≠", "ne": "≠",
    "approx": "≈", "equiv": "≡", "sim": "∼", "simeq": "≃", "cong": "≅",
    "propto": "∝", "ll": "≪", "gg": "≫", "doteq": "≐",
    # binary operators
    "times": "×", "div": "÷", "cdot": "⋅", "pm": "±", "mp": "∓", "ast": "∗",
    "star": "⋆", "circ": "∘", "bullet": "∙", "oplus": "⊕", "otimes": "⊗",
    "wedge": "∧", "vee": "∨", "setminus": "∖",
    # sets and logic
    "in": "∈", "notin": "∉", "ni": "∋", "subset": "⊂", "subseteq": "⊆",
    "supset": "⊃", "supseteq": "⊇", "cup": "∪", "cap": "∩", "emptyset": "∅",
    "varnothing": "∅", "forall": "∀", "exists": "∃", "neg": "¬", "lnot": "¬",
    # arrows
    "to": "→", "rightarrow": "→", "leftarrow": "←", "leftrightarrow": "↔",
    "Rightarrow": "⇒", "Leftarrow": "⇐", "Leftrightarrow": "⇔", "mapsto": "↦",
    "implies": "⟹", "iff": "⟺", "longrightarrow": "⟶",
    # misc
    "infty": "∞", "partial": "∂", "nabla": "∇", "hbar": "ℏ", "ell": "ℓ",
    "prime": "′", "degree": "°", "angle": "∠", "perp": "⊥", "parallel": "∥",
    "dots": "…", "ldots": "…", "cdots": "⋯", "vdots": "⋮", "ddots": "⋱",
    "therefore": "∴", "because": "∵", "surd": "√", "top": "⊤", "bot": "⊥",
}

BIG_OPS = {                     # symbol, whether limits go above/below
    "sum": ("∑", True), "prod": ("∏", True), "coprod": ("∐", True),
    "int": ("∫", False), "iint": ("∬", False), "iiint": ("∭", False),
    "oint": ("∮", False), "bigcup": ("⋃", True), "bigcap": ("⋂", True),
    "bigoplus": ("⨁", True), "bigotimes": ("⨂", True),
    "lim": (None, True), "max": (None, True), "min": (None, True),
    "sup": (None, True), "inf": (None, True), "argmax": (None, True),
    "argmin": (None, True),
}

FUNCS = ["sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan",
         "sinh", "cosh", "tanh", "log", "ln", "exp", "det", "dim", "ker", "deg",
         "gcd", "lcm", "tr", "rank", "span", "proj", "adj", "diag", "Re", "Im"]

MATRIX_DELIMS = {
    "matrix": ("", ""), "bmatrix": ("[", "]"), "Bmatrix": ("{", "}"),
    "pmatrix": ("(", ")"), "vmatrix": ("|", "|"), "Vmatrix": ("‖", "‖"),
    "smallmatrix": ("", ""), "array": ("", ""), "cases": ("{", ""),
}

DELIM_CHARS = {"(": "(", ")": ")", "[": "[", "]": "]", "\\{": "{", "\\}": "}",
               "|": "|", "\\|": "‖", "\\langle": "⟨", "\\rangle": "⟩",
               "/": "/", "\\backslash": "\\", ".": ""}

ACCENTS = {"vec": "→", "hat": "^", "bar": "‾", "overline": "‾", "tilde": "~",
           "dot": "˙", "ddot": "¨", "widehat": "^", "overrightarrow": "→"}

SPACES = {",": 0.17, ":": 0.22, ";": 0.28, "quad": 1.0, "qquad": 2.0, "!": -0.17}

# Relation and operator classes drive the spacing between atoms, the way TeX
# does it -- without this, "a+b" and "a b" look identical.
REL_CHARS = set("=<>≤≥≠≈≡∼≃≅∝∈∉⊂⊆⊃⊇→←↔⇒⇐⇔↦⟹⟺")
BIN_CHARS = set("+−-±∓×÷⋅∗⋆∘∙⊕⊗∧∨∪∩∖")


class MathError(ValueError):
    pass


# ---------------------------------------------------------------- tokenise
TOKEN_RE = re.compile(r"""
    (?P<cmd>\\[A-Za-z]+\s?)      |
    (?P<esc>\\[^A-Za-z])         |
    (?P<open>\{)                 |
    (?P<close>\})                |
    (?P<sup>\^)                  |
    (?P<sub>_)                   |
    (?P<amp>&)                   |
    (?P<space>\s+)               |
    (?P<char>.)
""", re.VERBOSE | re.DOTALL)


def tokenise(src):
    out = []
    for m in TOKEN_RE.finditer(src):
        kind = m.lastgroup
        val = m.group()
        if kind == "cmd":
            out.append(("cmd", val.strip()[1:]))
        elif kind == "esc":
            out.append(("esc", val))
        elif kind == "space":
            continue                      # LaTeX collapses whitespace
        else:
            out.append((kind, val))
    return out


# ------------------------------------------------------------------- parse
class Parser:
    def __init__(self, tokens):
        self.t = tokens
        self.i = 0
        self.unsupported = []

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else (None, None)

    def next(self):
        tok = self.peek()
        self.i += 1
        return tok

    def expect_group(self):
        """Read one argument: a braced group, or a single token."""
        kind, val = self.peek()
        if kind == "open":
            self.next()
            body = self.parse_row(stop_close=True)
            return body
        if kind is None:
            return ("row", [])
        self.next()
        return self.atom(kind, val)

    def parse_row(self, stop_close=False, stop_cmds=()):
        items = []
        while True:
            kind, val = self.peek()
            if kind is None:
                break
            if kind == "close":
                self.next()
                if stop_close:
                    break
                continue                  # stray brace: ignore rather than fail
            if kind == "cmd" and val in stop_cmds:
                break
            if kind == "amp" or (kind == "esc" and val == "\\\\"):
                break                     # handled by the matrix parser
            self.next()
            node = self.atom(kind, val)
            if node is None:
                continue
            # Scripts bind to whatever came before. x_i^2 must MERGE into one
            # script node -- wrapping a second one around the first repeats the
            # subscript, which is how "x_i^2" ended up drawing i twice.
            while True:
                k2, v2 = self.peek()
                if k2 not in ("sup", "sub"):
                    break
                self.next()
                arg = self.expect_group()
                if node and node[0] == "script":
                    base, sub, sup = node[1], node[2], node[3]
                else:
                    base, sub, sup = node, None, None
                if k2 == "sup":
                    sup = arg
                else:
                    sub = arg
                node = ("script", base, sub, sup)
            items.append(node)
        return ("row", items)

    @staticmethod
    def _script_of(node, which):
        if node and node[0] == "script":
            return node[2] if which == "sub" else node[3]
        return None

    def atom(self, kind, val):
        if kind == "char":
            return ("sym", val)
        if kind == "esc":
            ch = val[1]
            if ch in "{}%$&#_":
                return ("sym", ch)
            if val == "\\\\":
                return None
            if ch == " ":
                return ("space", 0.33)
            return ("sym", ch)
        if kind == "open":
            return self.parse_row(stop_close=True)
        if kind == "cmd":
            return self.command(val)
        return None

    def command(self, name):
        if name in ("frac", "dfrac", "tfrac", "cfrac"):
            return ("frac", self.expect_group(), self.expect_group())
        if name == "binom" or name == "choose":
            return ("binom", self.expect_group(), self.expect_group())
        if name == "sqrt":
            index = None
            if self.peek()[0] == "char" and self.peek()[1] == "[":
                self.next()
                idx = []
                while self.peek()[0] is not None and self.peek()[1] != "]":
                    k, v = self.next()
                    idx.append(self.atom(k, v))
                self.next()
                index = ("row", [n for n in idx if n])
            return ("sqrt", index, self.expect_group())
        if name in BIG_OPS:
            sym, above = BIG_OPS[name]
            return ("bigop", sym, name, above, None, None)
        if name in FUNCS:
            return ("func", name)
        if name in GREEK:
            return ("sym", GREEK[name])
        if name in SYMBOLS:
            return ("sym", SYMBOLS[name])
        if name in SPACES:
            return ("space", SPACES[name])
        if name in ACCENTS:
            return ("accent", ACCENTS[name], self.expect_group())
        if name in ("text", "mathrm", "textrm", "operatorname", "mathbf",
                    "mathit", "mathsf", "mathtt", "mbox"):
            return ("upright", self.expect_group(), name in ("mathbf",))
        if name in ("mathbb", "mathcal", "mathfrak", "boldsymbol"):
            return ("upright", self.expect_group(), True)
        if name == "begin":
            return self.environment()
        if name == "end":
            self.expect_group()
            return None
        if name == "left":
            return self.fenced()
        if name == "right":
            return None
        if name in ("displaystyle", "textstyle", "scriptstyle", "limits",
                    "nolimits", "big", "Big", "bigg", "Bigg", "bigl", "bigr",
                    "Bigl", "Bigr", "mathstrut", "strut", "notag", "nonumber"):
            return None                       # styling hints: safe to ignore
        if name == "over":                    # legacy {a \over b}
            return ("sym", "/")
        self.unsupported.append("\\" + name)
        return ("sym", "?")

    def fenced(self):
        left = self._delim()
        body = self.parse_row(stop_cmds=("right",))
        right = ""
        if self.peek() == ("cmd", "right"):
            self.next()
            right = self._delim()
        return ("fence", left, body, right)

    def _delim(self):
        kind, val = self.next()
        if kind == "cmd":
            return DELIM_CHARS.get("\\" + val, val)
        if kind == "esc":
            return DELIM_CHARS.get(val, val[1])
        return DELIM_CHARS.get(val, val or "")

    def environment(self):
        name_node = self.expect_group()
        name = _flatten_text(name_node)
        if name not in MATRIX_DELIMS:
            self.unsupported.append("\\begin{%s}" % name)
            # Still consume to the matching \end so the rest parses.
            self._skip_to_end(name)
            return ("sym", "?")
        left, right = MATRIX_DELIMS[name]
        rows, row = [], []
        while True:
            kind, val = self.peek()
            if kind is None:
                break
            if kind == "cmd" and val == "end":
                self.next()
                self.expect_group()
                break
            if kind == "amp":
                self.next()
                continue
            if kind == "esc" and val == "\\\\":
                self.next()
                rows.append(row)
                row = []
                continue
            cell = self.parse_row(stop_cmds=("end",))
            row.append(cell)
            k2, v2 = self.peek()
            if k2 == "amp":
                self.next()
            elif k2 == "esc" and v2 == "\\\\":
                self.next()
                rows.append(row)
                row = []
            elif k2 == "cmd" and v2 == "end":
                continue
            else:
                break
        if row:
            rows.append(row)
        if name == "array":               # drop the column spec argument
            rows = [[c for c in r] for r in rows]
        return ("matrix", rows, left, right)

    def _skip_to_end(self, name):
        depth = 1
        while self.peek()[0] is not None:
            kind, val = self.next()
            if kind == "cmd" and val == "begin":
                depth += 1
                self.expect_group()
            elif kind == "cmd" and val == "end":
                depth -= 1
                self.expect_group()
                if depth <= 0:
                    return


def _flatten_text(node):
    if node is None:
        return ""
    if node[0] == "sym":
        return node[1]
    if node[0] == "row":
        return "".join(_flatten_text(n) for n in node[1])
    if node[0] == "upright":
        return _flatten_text(node[1])
    return ""


def parse(latex):
    """LaTeX string -> (node tree, list of unsupported commands)."""
    p = Parser(tokenise(latex))
    tree = p.parse_row()
    # A big operator directly followed by scripts takes them as its limits.
    tree = _attach_limits(tree)
    return tree, p.unsupported


def _attach_limits(node):
    if not isinstance(node, tuple):
        return node
    if node[0] == "row":
        items = [_attach_limits(n) for n in node[1]]
        out = []
        for n in items:
            if (n and n[0] == "script" and n[1] and n[1][0] == "bigop"):
                _, sym, name, above, _, _ = n[1]
                out.append(("bigop", sym, name, above, n[2], n[3]))
            else:
                out.append(n)
        return ("row", out)
    return tuple(_attach_limits(x) if isinstance(x, tuple) else
                 ([_attach_limits(i) for i in x] if isinstance(x, list) else x)
                 for x in node)
