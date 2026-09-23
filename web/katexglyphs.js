
/* ------------------------------------------------- KaTeX glyph extraction */
/* Step 1 of the KaTeX pipeline.
 *
 * KaTeX does not hand out per-glyph coordinates: it emits HTML whose positions
 * come from CSS (inline-block runs, vlist offsets, vertical-align). The layout
 * only becomes numeric once a browser resolves it -- so the equation is
 * rendered off-screen and every glyph is measured with getBoundingClientRect.
 *
 * The result is a flat list of {char, x, y, w, h, fontSize, italic, baseline},
 * in pixels relative to the equation's own top-left, which is everything the
 * compositor needs to paste handwriting in the same places.
 */
const KATEX_PX = 64;          // render size; positions scale linearly from this

/* A glyph's box top is not its baseline: KaTeX boxes are line boxes, so an
   operator's box is taller than a letter's at the same size. Compositing on box
   height inflates glyphs until they overlap. The browser positions inline text
   on the font's ascent, so that is measured here and the baseline travels with
   each glyph. */
/* Measured from the DOM, not from canvas metrics. `measureText` cannot see
   KaTeX's own webfonts and quietly returns a fallback font's ascent, which made
   KaTeX_Main and KaTeX_Math report the same baseline when they sit 14px apart.
   A zero-sized inline-block aligned to the baseline has its box exactly ON the
   baseline, so the browser answers the question directly. */
function baselineOf(node, fallbackTop, fallbackSize) {
  const probe = document.createElement("span");
  probe.style.cssText =
    "display:inline-block;width:0;height:0;vertical-align:baseline;";
  node.appendChild(probe);
  const top = probe.getBoundingClientRect().top;
  node.removeChild(probe);
  return isFinite(top) && top !== 0 ? top : fallbackTop + fallbackSize * 0.78;
}

/* A leaf can hold several characters ("sin", "det", a whole \text{...} run).
   Sharing the run's width equally between them assumes every letter is the same
   width, which turned "Eigenvalue" into "Ei genval ue". A Range over the text
   node gives each character its real box instead. */
function charRects(node) {
  const t = node.firstChild;
  if (!t || t.nodeType !== 3 || node.childNodes.length !== 1) return null;
  const range = document.createRange();
  const rects = [];
  for (let i = 0; i < t.data.length; i++) {
    range.setStart(t, i);
    range.setEnd(t, i + 1);
    const r = range.getBoundingClientRect();
    if (!r || !isFinite(r.left)) return null;
    rects.push(r);
  }
  return rects.length ? rects : null;
}

function katexStage() {
  let stage = document.getElementById("katexStage");
  if (!stage) {
    stage = document.createElement("div");
    stage.id = "katexStage";
    // Off-screen but still laid out -- display:none would give zero rects.
    stage.style.cssText =
      "position:absolute;left:-10000px;top:0;visibility:hidden;" +
      "font-size:" + KATEX_PX + "px;line-height:normal;";
    document.body.appendChild(stage);
  }
  return stage;
}

/* KaTeX marks the pieces that actually carry glyphs; everything else is
   structure (struts, rules, spacing) that must not be treated as a character. */
function isGlyphNode(node) {
  if (node.nodeType !== 1) return false;
  const cls = node.className || "";
  if (typeof cls !== "string") return false;
  if (/\b(vlist|vlist-r|vlist-s|vlist-t|strut|mspace|katex-html|base)\b/.test(cls)) return false;
  if (!node.textContent || !node.textContent.trim()) return false;
  // A glyph node is a leaf: no element children left to descend into.
  return !Array.from(node.children).some((c) => c.textContent.trim());
}

/* Past about two rows, KaTeX stops using a single big character for a
   delimiter and *assembles* one. The wrapper it leaves behind,
   `<span class="delimsizing mult">`, contains only a zero-width space: the real
   shape is either an SVG path or a stack of ⎛ ⎜ ⎝ pieces inside vlist spans,
   which the glyph walk skips. So a 3-row matrix loses its brackets entirely
   unless these are collected separately -- and nothing reports them missing,
   because as far as the walk is concerned there was never a character there. */
const BRACE_PIECES = {
  0x23a7: "{", 0x23a8: "{", 0x23a9: "{",   // ⎧ ⎨ ⎩
  0x23ab: "}", 0x23ac: "}", 0x23ad: "}",   // ⎫ ⎬ ⎭
  0x239b: "(", 0x239c: "(", 0x239d: "(",   // ⎛ ⎜ ⎝
  0x239e: ")", 0x239f: ")", 0x23a0: ")",   // ⎞ ⎟ ⎠
  0x23a1: "[", 0x23a2: "[", 0x23a3: "[",   // ⎡ ⎢ ⎣
  0x23a4: "]", 0x23a5: "]", 0x23a6: "]",   // ⎤ ⎥ ⎦
};

function multDelimiter(node) {
  // The stacked variant names itself: each piece is a real character.
  for (const piece of node.querySelectorAll(".delimsizinginner")) {
    const t = (piece.textContent || "").trim();
    if (t && BRACE_PIECES[t.codePointAt(0)]) return BRACE_PIECES[t.codePointAt(0)];
  }
  // The SVG variant does not. Its width in em is fixed per delimiter family,
  // and .mopen / .mclose says which end it is.
  const svg = node.querySelector("svg");
  const w = svg ? parseFloat(svg.getAttribute("width")) || 0 : 0;
  const open = !!node.closest(".mopen");
  if (w >= 0.8) return open ? "(" : ")";
  if (w >= 0.5) return open ? "[" : "]";
  return "|";
}

function multBox(node) {
  // The wrapper's own rect is a line box, not the delimiter: it reports ~90px
  // for a bracket 280px tall. The vlist inside holds the true extent, and the
  // SVG (when there is one) is the drawn shape itself.
  const vlist = node.querySelector(".vlist-t");
  let r = (vlist || node).getBoundingClientRect();
  const svg = node.querySelector("svg");
  if (svg) {
    const s = svg.getBoundingClientRect();
    if (s.height > r.height * 0.8) r = s;
  }
  return r;
}

function extractKatexGlyphs(latex, displayMode) {
  const stage = katexStage();
  stage.innerHTML = "";
  katex.render(latex, stage, {
    displayMode: !!displayMode,
    throwOnError: false,
    strict: false,
    output: "html",
  });

  const root = stage.querySelector(".katex-html") || stage;
  const base = root.getBoundingClientRect();
  const glyphs = [];
  const walk = (node) => {
    if (isGlyphNode(node)) {
      const r = node.getBoundingClientRect();
      if (r.width > 0 && r.height > 0) {
        const cs = getComputedStyle(node);
        const text = node.textContent;
        const chars = Array.from(text);
        const rects = charRects(node);       // real per-character boxes
        const per = r.width / chars.length;  // fallback: an equal share
        const fs = parseFloat(cs.fontSize) || KATEX_PX;
        const slanted = cs.fontStyle === "italic"
                        || /\bmathit\b|\bmathnormal\b/.test(node.className || "");
        // The baseline, not the box top, is what the compositor aligns to.
        const baseline = baselineOf(node, r.top, fs) - base.top;
        chars.forEach((ch, i) => {
          if (!ch.trim()) return;
          const cr = rects && rects[i];
          glyphs.push({
            char: ch,
            x: (cr ? cr.left : r.left + per * i) - base.left,
            y: (cr ? cr.top : r.top) - base.top,
            baseline: baseline,
            w: cr ? cr.width : per,
            h: cr ? cr.height : r.height,
            fontSize: fs,
            italic: slanted,
            font: cs.fontFamily.split(",")[0].replace(/["']/g, ""),
          });
        });
      }
      return;
    }
    Array.from(node.children).forEach(walk);
  };
  walk(root);

  // A radical is an SVG path in KaTeX, not a character, so there is nothing for
  // the glyph walk to find. Its box is recorded instead and the compositor
  // draws a real surd stretched to fit.
  const stretches = [];
  const rulesFromSqrt = [];
  const seen = new Set();
  root.querySelectorAll(".sqrt .hide-tail, .sqrt svg").forEach((n) => {
    const r = n.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return;
    // .hide-tail and its <svg> are the same box; only emit it once.
    const key = [r.left, r.top, r.width, r.height].map(Math.round).join(",");
    if (seen.has(key)) return;
    seen.add(key);
    // That box spans the surd AND the overbar, because KaTeX draws both as one
    // SVG path. Split it: the hook keeps its own proportions on the left, and
    // the bar becomes a rule across the rest.
    const surdW = Math.min(r.width, r.height * 0.55);
    stretches.push({
      char: "√", x: r.left - base.left, y: r.top - base.top,
      w: surdW, h: r.height,
    });
    rulesFromSqrt.push({
      x: r.left - base.left + surdW * 0.92,
      y: r.top - base.top,
      w: Math.max(0, r.width - surdW * 0.92),
      h: Math.max(1, r.height * 0.045),
    });
  });

  // Assembled delimiters: recorded like the radical, as a box for the
  // compositor to stretch a real bracket into.
  root.querySelectorAll(".delimsizing.mult").forEach((n) => {
    const r = multBox(n);
    if (r.width <= 0 || r.height <= 0) return;
    stretches.push({
      char: multDelimiter(n),
      x: r.left - base.left, y: r.top - base.top,
      w: r.width, h: r.height,
    });
  });

  // Rules (fraction bars, radical overbars, \hline) carry no text but must be
  // drawn. So must the column separators in array environments.
  const rules = rulesFromSqrt.slice();
  root.querySelectorAll(".frac-line, .overline-line, .underline-line, .rule, "
                        + ".katex-hline, .hline, .vertical-separator")
      .forEach((n) => {
        const r = n.getBoundingClientRect();
        if (r.width > 0 && r.height > 0) {
          rules.push({
            x: r.left - base.left, y: r.top - base.top,
            w: Math.max(1, r.width), h: Math.max(1, r.height),
          });
        }
      });

  // \boxed is a CSS border, not a character -- an outline to be stroked.
  const boxes = [];
  root.querySelectorAll(".fbox, .boxpad").forEach((n) => {
    if (!/\bfbox\b/.test(n.className || "")) return;
    const r = n.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return;
    boxes.push({
      x: r.left - base.left, y: r.top - base.top,
      w: r.width, h: r.height,
      lw: Math.max(1, parseFloat(getComputedStyle(n).borderTopWidth) || 2),
    });
  });

  return {
    latex,
    display: !!displayMode,
    width: base.width,
    height: base.height,
    em: KATEX_PX,
    glyphs,
    rules,
    stretches,
    boxes,
  };
}
