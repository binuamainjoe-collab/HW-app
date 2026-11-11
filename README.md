# Handwriting Studio

Capture your handwriting, analyse and store it as a reusable profile, then turn
any text into an image or PDF written in that hand.

Generation uses [Eruku](#eruku), a hosted handwriting model — give it one photo
of your handwriting and it writes any text in that hand. A second engine builds
type from letters you capture individually, and runs fully offline.

```bash
python run.py
```

Then open **http://localhost:8000**. The terminal also prints a `http://192.168.x.x:8000`
address — open that on your phone or tablet on the same wifi to write on the
whiteboard with a finger or stylus.

Four tabs: **Profiles** (handwriting samples), **Eruku** (the engine and its
analyser), **Math** (check pasted equations), **Generate** (write the page).

---

## How it works

The default path uses no generative model at all. Capture is real measurement,
and synthesis is composition — every stage is inspectable, so when output looks
wrong you can see which stage caused it. (The optional Eruku engine is a model,
and is kept strictly behind the same render interface so a failure there can
never take the rest of the app down.)

```
capture ──► analyse ──────────────► store ──────────► render
canvas      x-height, ascent,       PNG per sample    place glyphs on a
or sheet    descent, slant,         + profile.json    baseline, jitter,
photo/PDF   stroke width, bearings                    wrap, paginate
```

**The x-height unit.** Every measurement is stored relative to the distance
between the baseline and the mean line, never in pixels. A letter drawn on a
phone canvas at 200 px and one scanned from paper at 300 dpi produce identical
numbers, which is why one profile can freely mix both capture sources.

**Baseline anchoring.** Each sample records how far its ink rises above and
drops below the baseline. That is what makes `p` hang and `b` rise correctly at
render time, instead of every letter being centred in a box.

## Pages that mix writing and maths

Paste text that contains LaTeX into the Generate tab. The browser finds each equation, checks it with KaTeX and measures it. The handwriting model (Eruku) writes the prose, and each equation is drawn at KaTeX's positions in a handwriting font, on the same page.

Display equations (`$$...$$`, `\[...\]`, or a bare `\begin{...}` environment) get a row of their own, centred. Inline equations (`$...$`, `\(...\)`) stay in the sentence. The paragraph's prose is generated without the equation, as units, and cut into words; the equation is flowed in among the words at its position, on the writing's baseline.

An equation that KaTeX rejects is left as typed and flagged before generating, so a wrong formula is never written out silently.

Eruku does not draw the equations itself. It writes whole lines of English prose and needs roughly 18 or more characters to write cleanly. Asked for a single symbol, it does not stop.

The equation font is chosen on the Math tab ("Hand"). Captured glyphs from the profile are used first when that box is ticked.

## Capturing your handwriting

Three routes, all feeding the same profile:

| Route | Where | Notes |
|---|---|---|
| **Draw on canvas** | Write tab | Most reliable. Guide lines show where the baseline is. Pressure-sensitive with a stylus. |
| **Printed sheet** | Sheet tab | Download the PDF, fill it in with a real pen, photograph or scan it, upload. Review the detected glyphs, then import. |
| **Style analysis** | Sheet tab | Upload any handwritten page to measure slant, pen width and letter size. Measurement only — see the limitation below. |

Write **more than one sample per letter** where you can. The renderer rotates
between them, which is the single biggest factor in output not looking like a
font.

### About the printed sheet

Two details make sheet scanning reliable rather than flaky:

- Guides print in **non-photo blue**. The scanner reads the red channel, where
  that blue is nearly white — so the printed lines vanish and only pen ink
  survives. No fragile line-removal step.
- Four **black corner squares** let a tilted phone photo be perspective-corrected
  back to the exact canonical page. After that, cells are located by computed
  coordinates rather than by detecting boxes — box detection is where sheet
  scanners normally fail.

Keep all four corner squares in frame. If they can't be found the app falls back
to treating the upload as an already-cropped page and tells you so.

### Known limitation: free-form pages

Uploading an arbitrary handwritten page and having the app work out which letter
each mark is would need handwriting OCR plus character segmentation. It is
unreliable enough that a few wrong labels silently poison a profile. So
`/api/analyse` reports **style metrics only** and does not guess letters. Use the
canvas or the sheet to build a renderable profile.

## Two render engines

Eruku is the default. The glyph engine renders the letters you captured. Both
share the same layout, wrapping, pagination and realism jitter.

| | **Eruku** (default) | **Glyph engine** |
|---|---|---|
| Setup effort | **one photo** | capture ~80 characters |
| Speed | seconds per line | instant |
| Needs internet | no, once weights are cached | no |
| Joined-up writing | yes | no (print only) |
| Control | style image only | full — spacing, jitter, size |
| Editable afterwards | no | yes, per letter |
| Quota limits | ZeroGPU, see below | none |

Pick the engine in the Generate tab. Eruku gets you writing from a single
photograph; the glyph engine is there when you want offline use, fine control,
or per-letter editing.

Note: the HTTP API still defaults to `engine: "glyph"` when the field is
omitted, so scripted calls never spend GPU quota by accident. Pass
`"engine": "eruku"` explicitly.

### Eruku

[Eruku](https://huggingface.co/blowing-up-groundhogs/eruku) (WACV 2026) takes a
style image plus text and produces an image of that text in that style. It is a
*generation* model, not an analysis model — it never yields stored, editable
letterforms, so what the profile stores for it is a **style reference** image.

**Getting started takes one photo.** Write a sentence on paper, photograph it,
and upload it on the Eruku tab. That is the whole setup — no per-letter capture.
If you have already captured letters, *Build from my captured letters* composes
a reference line from them instead.

The upload is always kept, and **View / change line** opens it: every detected
block is boxed over the original, the chosen one highlighted, anything that
looks like a picture rather than writing marked as such. Click any box to use
that line instead. This matters because a real note carries stickers and
doodles, and Eruku copies whatever it is shown — hand it a sticker and you get
an unreadable blob.

### Running it locally (default) or hosted

Eruku runs **on your own GPU** by default. The app auto-detects: if torch can see
a CUDA GPU it runs locally, otherwise it falls back to the hosted Space.

| | **Local** | **Hosted Space** |
|---|---|---|
| Token needed | no | yes, in practice |
| Quota | none | ZeroGPU, small |
| Internet | only for the first download | every render |
| Privacy | handwriting never leaves the machine | uploaded to HF |
| Setup | CUDA torch + ~3 GB weights | nothing |

Local needs a **CUDA build of torch** — the plain `pip install torch` gives you a
CPU-only build that cannot see your GPU. This project keeps that in `.venv` so it
does not disturb any other Python environment:

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

Match the CUDA version to your driver (`nvidia-smi`). Weights (~3 GB) download
once on first use and are cached in `~/.cache/huggingface`.

Then run the app with that interpreter:

```bash
.venv\Scripts\python.exe run.py
```

The Eruku tab shows which backend is live, the GPU it found, and whether the
weights are cached.

**For the hosted Space instead**, set `ERUKU_BACKEND=space` and a token —
anonymous quota is only a few minutes of GPU per day:

```bash
setx HF_TOKEN hf_your_token_here
```

Restart the terminal afterwards. Get a token at
<https://huggingface.co/settings/tokens>.

**Things learned from probing the live Space**, all encoded in `app/eruku.py`:

- Healthy output runs ~15–16 px per character. A degenerate run balloons past
  100 px/char, echoes the style text and fades to nothing. Output is checked
  before you ever see it, and bad lines are reported rather than shown.
- **Hairline writing renders blank.** A stylus note is a 1-2px stroke; scaled to
  the 64px strip the model wants, it anti-aliases to almost nothing, and Eruku
  faithfully reproduces almost nothing. Measured on a real note: style ink 0.048
  gave a completely blank render; the same style boosted to 0.134 rendered fine.
  Faint strips are now thickened and contrast-stretched automatically, and
  output that comes back faint-but-real is lifted rather than discarded — a
  genuinely empty render is still rejected.
- **Short lines smear.** Anything under roughly 15 characters can come back as
  an unreadable blob — a lone "Eruku" did exactly that. Two defences: the text
  is cut into units that are never shorter than 18 characters unless the whole
  paragraph is, and a second check measures
  horizontal ink runs to catch a smear that slips through. Clean lines run 6–11,
  a short-but-legible one 17, the blob 30.
- Passing the style transcription *caused* that degenerate echo in testing,
  while an empty transcription was healthy every time — matching the model's own
  "works without transcription" claim. So transcription is **off by default**;
  the checkbox is there if you want to experiment.
- Style images are normalised to the single 64 px line the model expects.
- Results are cached on disk, so re-rendering the same text costs no quota.
- Text is one call per unit of about 30-45 characters, capped at `ERUKU_MAX_LINES` (default 30, about one A4 page of text at the default size). What the cap leaves out is counted and reported: the number of words and equations not written
  to protect your quota. Set it higher if you have PRO.

Environment: `ERUKU_BACKEND` (`auto` | `local` | `space`), `ERUKU_DTYPE`
(`auto` | `float32` | `float16`), `HF_TOKEN`, `ERUKU_SPACE`
(default `carminezacc/eruku`), `ERUKU_MODEL`, `ERUKU_MAX_LINES`.

### Speed

Measured on an RTX 4050 (6 GB), one line of ~29 characters:

| render | per line |
|---|---|
| 1st in a fresh process (model load + CUDA warm-up) | 15-145 s |
| 2nd | 8 s |
| 3rd onward | **~7.5 s** |

The first render or two are much slower than the rest: the weights load, CUDA
kernels compile lazily, and a laptop GPU idling at 210 MHz has to ramp its
clocks. Once warm it settles at about 7.5 s per line and stays there. Identical
text re-renders instantly from the on-disk cache.

If it feels slow, check nothing else is holding the GPU — two server processes
sharing 6 GB roughly halved throughput during testing.

**Use fp32 — fp16 is dramatically slower here.** Measured on an RTX 4050 (6 GB):

| | load | one line | peak VRAM |
|---|---|---|---|
| fp32 | 7.6 s | **14.9 s** | 2.76 GB |
| fp16 (autocast) | 17.7 s | 160-179 s | 1.39 GB |

Generation is hundreds of tiny sequential steps, so autocast's per-op casting
overhead dominates and tensor cores never pay off at this batch size. Output
quality is indistinguishable. `auto` therefore picks fp32 on any card with 4 GB
or more, and only drops to fp16 below that.

### Style analyser

The Eruku tab has an analyser that runs an image through every check the model
actually depends on, **before** spending a render on it. Each row shows the value
as uploaded, the value after automatic correction, and the threshold.

Thresholds come from `sweep_calibrate.py`, which varies one property at a time
and records what Eruku actually produced (36 renders, GPU to itself):

| variable | swept | stays usable | fails at | basis |
|---|---|---|---|---|
| Ink darkness (p2 luminance) | 24 → 174 | ≤ 105 | ≥ 151 blank | measured |
| Ink mass (coverage × length) | 1.9 → 0.08 | ≥ 0.45 | ≤ 0.08 blank | measured |
| Style line length (aspect) | 20.6 → 1.0 | ≥ 5.2 | ≤ 1.0 blank | measured |
| Ink spread (coverage) | 0.67 → 0.14 | ≥ 0.67 | ≤ 0.45 blank/runaway | measured |
| Source resolution | 88 → 14 px | ≥ 22 px | 14 px blank | measured |
| Stroke thickness | 5.0 → 1.0 px | all of it | never failed | measured (lower only) |
| Ink/paper contrast | 200 → 67 | all of it | **not a driver** | heuristic |

Three results overturned earlier guesses, and are worth keeping in mind:

- **Contrast does not cause failures.** Darkening only the paper while keeping
  the ink dark stayed clean all the way down to contrast 67. What matters is how
  dark the *ink* is, not the gap between ink and paper.
- **Ink coverage alone predicts nothing.** The reference renders fine at 0.035
  coverage. Only *short and sparse together* fails, which is why coverage is
  checked multiplied by length ("ink mass").
- **Blank space is dangerous.** Padding a style line with trailing whitespace
  produced blank output, runaway generation, and in the worst case a single line
  that took **66 minutes**. Tight cropping is not cosmetic.

Run it yourself with the app server stopped, so the sweep has the GPU alone:

```bash
.venv\Scripts\python.exe sweep_calibrate.py
```

### The profile panel

Tap a profile on the Profiles tab to open it. Two sub-tabs:

**Style images** — every reference saved for that profile, each with its
analyser verdict and a 0-100 score. The **highest scoring** one is what Eruku
actually uses to generate, and it is labelled as such. Upload straight into this
tab, or tap any image to open the viewer and re-pick its line.

**Whiteboard** — write a few lines the way you normally would. The board is
preset for Eruku: the ruling sets the writing size and the pen width is derived
from it, so a stroke can never be the hairline that renders blank. On submit the
lines are **joined end to end into one long strip** rather than stacked --
Eruku copies style from a single line, and squashing a multi-line page into a
64px strip produces an unreadable smudge. Nothing written is discarded, and a
longer line is the best case rather than a compromise.

### What gets saved

An upload is stored only if the analyser does not fail it. `pass` and `warn` are
both kept -- a real note scored `warn` on line length (5.5:1 against a 10:1
target) and rendered perfectly well, so a strict pass-only gate would have been
wrong. An outright failure is refused with the reason, so a profile cannot fill
up with references that could only ever render badly.

Whiteboard submissions skip the gate: the board's own ruling and preset pen
already produce writing that meets the requirements.

### Auto-fix

**Auto-fix the saved reference** repairs a style for Eruku without rewriting the
handwriting. Steps run in order, and the writing is touched as late as possible:

| step | what it changes | strokes altered |
|---|---|---|
| 1. Tighten the crop | framing only — trims blank space so the writing fills the strip | no |
| 2. Normalise the tone | paper to white, ink to black | no |
| 3. Thicken the strokes | grows strokes ~1px, like a heavier pen | **yes — opt-in only** |

Step 1 does most of the work, because ink mass and line length both improve when
blank margins go: on a real note it lifted mass 0.263 → 0.465 and length 5.5 →
7.7 with every stroke pixel untouched. Step 3 is off by default and never runs
unless you tick the box.

Anything needing handwriting that is not in the image — a line that is simply too
short, or resolution that is gone — is **reported, not faked**.

**Verify with a test render** spends one render (~9s) to find out for real
instead of trusting the metrics. This matters: a reference can pass the whole
checklist and still render faint, which is exactly what happened on a very fine
stylus hand. The checklist predicts; only a render proves.

Generation is not bit-reproducible — the same strip measured a darkest pixel of
100 on one run and 106 on the next, straddling the clean/faint line. Near the
boundary, treat the verdict as "borderline" rather than exact.

`POST /api/profiles/{pid}/style/{ref}/autofix` takes
`{allow_weight_change, verify, apply}`.

`POST /api/eruku/analyse` analyses an upload without storing it;
`GET /api/profiles/{pid}/style/{ref}/analysis` analyses a saved reference. The
analyser also runs automatically after every upload.

### Local troubleshooting

Two real incompatibilities, both already handled in the code — listed here
because they are hard to diagnose from the traceback alone.

**`AttributeError: Identity has no attribute 'weight'`**
You are on transformers 5.x. Eruku swaps T5's output head for `nn.Identity`
(`modeling_eruku.py:89`), but 5.x finalises tied weights by calling
`get_parameter("lm_head.weight")` on it. Pin to 4.x — `requirements.txt` does.

**`Input type (float) and bias type (struct c10::Half) should be the same`**
fp16 weights meeting fp32 inputs: `generate_handwriting` builds its tensors in
fp32 internally. The engine runs fp16 under `torch.autocast`, which casts op
inputs to match. Setting `ERUKU_DTYPE=float32` also avoids it.

**Loading stalls for minutes with `ConnectionResetError`**
The Hub is checked for updates even when everything is cached. `app/__init__.py`
sets `HF_HUB_OFFLINE=1` when it finds the weights already downloaded — it has to
happen there, before anything imports `huggingface_hub`, because that library
reads the flag into a constant at import time. Setting it later has no effect.
Turned a two-minute stall into a 7-second load. Set `HF_HUB_OFFLINE=0` if you
ever need it to fetch something new.

**`torch.cuda.is_available()` is False**
You have the CPU build. `pip install torch` defaults to CPU on Windows — install
from the CUDA index as shown above. Check with `nvidia-smi`.

## Importing documents

**Import a document** on the Generate tab accepts `.txt`, `.md`, `.csv`, `.docx`
and `.pdf`, up to **700,000 characters**. Headings and paragraphs come through as
lines, bullets as dashes, table rows as space-separated lines. A scanned PDF with
no text layer is reported as such rather than silently producing nothing.
`POST /api/import`.

## Paper

| paper | ruling |
|---|---|
| `notebook` | dark tablet-style page, ink flips to white |
| `college` | 7.1 mm rule + red margin |
| `wide` | 8.7 mm rule + red margin |
| `grid5` | 5 mm squares |
| `ruled` / `grid` | follows the text size rather than a fixed measure |
| `plain`, `cream`, `blackboard`, `transparent` | no ruling |

`college`, `wide` and `grid5` are ruled in real millimetres at 150 dpi and do not
move when the text size changes — and the writing **snaps onto the rules**, taking
every second or third line when the letters are too big for one.

## Mathematics

### KaTeX pipeline (in progress)

Layout is moving from hand-written box code to KaTeX, which is far better
tested. KaTeX is vendored locally in `web/vendor/katex` (no CDN, works offline)
and runs **in the browser**, because it is JavaScript and there is no Node here.

**Where it came from.** KaTeX is MIT-licensed and needs no key, account or
network: there is no "KaTeX API". With no npm on this machine, version **0.18.4**
came from the published tarball at
`https://registry.npmjs.org/katex/-/katex-0.18.4.tgz` (1.5 MB), unpacked in
Python. Only `katex.min.js`, `katex.min.css` and the 20 `.woff2` fonts were kept
— 0.6 MB — plus `LICENSE`, which must travel with a redistributed copy. To
upgrade, fetch the new tarball and keep the same four things.

Running it in the browser is not a workaround for the missing Node. KaTeX emits
HTML whose positions live in CSS, so a headless run would return the same HTML
and still no coordinates.

```
LaTeX ─► KaTeX renders off-screen ─► measure every glyph
      ─► {char, x, y, baseline, fontSize, italic, font}
      ─► POST /api/math/composite ─► glyph provider (memoised for one request)
      ─► paste at KaTeX's coordinates ─► finished equation
```

Three things that were not obvious and cost a rebuild each:

- **KaTeX gives no per-glyph coordinates.** Position comes from CSS, so it only
  becomes numeric once a browser resolves it. `getBoundingClientRect` per glyph
  is the way in.
- **A glyph's box top is not its baseline.** KaTeX boxes are line boxes -- an
  `=` sits in a 90px box around 20px of ink -- so compositing on box height
  inflates everything until it overlaps. Canvas `measureText` cannot help
  either: it cannot see KaTeX's webfonts and returns a fallback ascent, which
  made two fonts on the same line report baselines 14px apart. A zero-sized
  inline-block with `vertical-align: baseline` gets the answer from the browser
  directly.
- **`\sqrt` has no character at all.** KaTeX draws the radical as one SVG path
  covering the surd *and* the overbar, so it is split back into a stretched surd
  plus a rule.

- **Past about two rows, a delimiter stops being a character.** KaTeX assembles
  tall brackets instead, leaving `<span class="delimsizing mult">` whose only
  text is a zero-width space; the real shape is an SVG path or a stack of
  `⎛ ⎜ ⎝` pieces inside vlist spans the glyph walk skips. A 3-row matrix
  therefore lost its brackets *and* reported nothing missing, because as far as
  the walk was concerned there was never a character there. These are collected
  separately and recorded as boxes to stretch a real bracket into. The wrapper's
  own rect is useless for this -- it is a line box, reporting ~90px for a
  bracket 280px tall -- so the inner vlist or SVG is measured instead.
- **`\boxed` is a CSS border**, not a glyph, and so is an array's `\hline` or
  column separator. Those are recorded as rectangles and strokes.

Only genuine stretchy delimiters are scaled to their box, detected by KaTeX
switching to its `KaTeX_Size1-4` fonts -- keying off box height alone stretched
every glyph in the equation. A stretched delimiter is placed by its *box*, not
its baseline: a tall bracket has an ascent far above the line, and sitting it on
the baseline pushed it off the top of the canvas, where it was silently clipped.
It also keeps its own width rather than filling the box, or it becomes a slab.

### The sheet

The per-equation previews answer "is this symbol right?". `compose_page` answers
"what will the page look like?", which is the only question left once the maths
checks out: every equation written onto one sheet of real paper, in order.

One scale is chosen for the whole set, so a wide matrix and a short inline term
keep the same hand -- scaling each to fit on its own reads like a ransom note.
A set slightly too tall shrinks to fit one sheet; one far too tall spills onto
more, because shrinking without limit produces something no one can read.
Equations land on the paper's own rules, which means `_rule_ys` has to mirror
`render._paper`'s geometry exactly or the writing floats a few pixels off every
line and looks subtly wrong.

Glyph images are memoised in memory for one request only, since
an equation repeats characters constantly and a miss may be an expensive call. The disk cache was removed because it let one profile's letters appear in another profile's equations.



Paste LaTeX straight out of a chat window — `$...$`, `$$...$$`, `\[...\]`, or a
bare `\begin{bmatrix}` — and it is parsed, laid out and drawn into the page.

**Hand-written fallback.** The browser now sends KaTeX layouts and both engines draw from them; the hand-written engine remains only for callers that send no layouts. There, `app/mathtex.py` tokenises and parses into a
node tree; `app/mathlayout.py` turns that into TeX-style boxes carrying width,
ascent and descent. That box model is what lets a fraction sit inside a
superscript inside a matrix cell and still land on the right baseline.

Supported: fractions, roots (including `\sqrt[n]`), superscripts and subscripts,
`\sum` `\prod` `\int` `\lim` with limits, `bmatrix` `pmatrix` `vmatrix`
`Vmatrix` `cases` `array`, `\left`/`\right` with delimiters stretched to fit,
Greek, set and logic symbols, arrows, accents (`\vec` `\hat` `\bar`),
functions (`\sin` `\det` `\ker` …), and `\text`/`\mathrm`.

**Where the glyphs come from.** Letters and digits use your captured handwriting
where the profile has them; only the structural symbols a profile cannot contain
— radicals, big operators, stretched brackets, Greek — come from a maths font.
Display equations get a line of their own, inline ones stay in the sentence.

On the fallback path, each equation becomes one private-use codepoint that the glyph bank
knows how to draw, so wrapping, line breaking and pagination needed no changes at
all — an equation is just an unusually wide letter.

### The Math tab

A dedicated place to paste an answer out of a chat bot. **Check the maths**
parses every equation and draws it, so you see exactly how each one will appear
before a page exists. *What is supported?* lists every command the renderer
knows, grouped, and clicking one inserts it. **Send to Generate** hands the text
over once it checks out.

### Pre-flight check

A missing letter in prose is obvious; a dropped minus sign in an eigenvalue
problem is not. So **every equation is checked before a page is drawn**, and the
Generate tab shows the result with a rendered preview of each one:

- unbalanced braces, and `\left`/`\right` that do not pair
- `\begin{...}` without a matching `\end{...}`
- commands this renderer does not know — reported by name, since they would
  otherwise be drawn as `?`
- stray `$`, which usually means a formula was only half-copied

`POST /api/math/scan` returns the same report with previews.

## Generating text

The Generate tab renders to A4 / Letter / A5 / fit-to-text, and downloads as PNG or PDF. Long text wraps
and paginates automatically.

Controls worth knowing:

- **Letter size** — target x-height in pixels; everything else scales from it.
- **Baseline wobble / letter tilt / size variation** — the human imperfection.
  Set all three to zero and it looks like a font; that contrast is the quickest
  way to see what they do.
- **Shuffle variation** — same text, new random sample choices and jitter.
- **Paper** — `notebook` and `blackboard` are dark pages; ink flips to white on
  them automatically unless you pick a colour yourself.
- **Stop** halts a running render and interrupts the line in progress. The
  lines that completed are still composed and shown, not thrown away.
  Measured when a line could not be interrupted: cancelled 9s into an 8-line
  render, returned 3.0s later with 2 lines kept, 12s total instead of ~48s.
  `POST /api/eruku/cancel/{job}`.
- While Eruku generates, the Generate tab shows what it is doing — style image
  and text feeding the T5 decoder, latent slices emitted one at a time until
  EOG, then the VAE decoding them to an image. It is driven by real progress
  polled from the server, not a decorative loop.
- Characters missing from the profile fall back to the other case where
  possible, and anything still unavailable is reported under the preview.

## Handwriting size and short lines

Each handwriting style has its own natural width. The app used to assume 15.5 px per character, but one real style measured about 27. Lines were generated too wide and then shrunk to about 60% to fit, so the writing came out much smaller than the size you chose.

The app learns the width of each style image from lines that finished well: the median of the last 12, stored in `data/eruku_cache/calibration.json`. It uses that figure to size the generation limit for a line, and the letter height recorded beside it to size equations.

**Units and word flow.** The text is cut into generation units of roughly 30 to 45 characters, ending at sentence ends where it can, from the text alone: the page size and text size are not involved. Each unit is generated once, tidied and cut into word images. The words are then placed by their real widths into rows no wider than the page, so rows come out full, and changing the page or the text size re-flows the same words with no new generation. What an edit costs: units before the edited sentence keep their text and stay cached, except that a paragraph's last fragment under 18 characters is joined to the unit before it (so editing that fragment regenerates that unit too). Short sentences are gathered into one unit, so an edit in one regenerates the units of those short sentences and of the sentence they are gathered with; a long sentence is cut greedily, so changing one of its words can change the units from there to its end. Units after the edited sentence are not affected. A unit that comes out much wider per character than the style's usual is written once more and the closer of the two is kept. Text that could not be cut into words and has an equation inside is written again as separate runs so the equation can sit between them. Each unit is scaled to the median letter height of the render and a fainter unit is darkened (a darker one is never lightened), so a unit boundary in the middle of a row does not show. The render also returns a word map: for every word its text, unit, page, row and pixel box.

**Tidying.** The model leaves words two to three letter heights apart and lets them drift up and down. When a unit is generated it is cut into words at the measured gaps, each word is moved onto the unit's common baseline, and the words are re-joined about one letter height apart (a gap that was already tighter is left alone). The cached strip stays the model's raw output. Every row is placed by its baseline, so all lines sit on the same rule, and every word has its paper tone removed so no line shows as a tinted box.

Because sizes are now honest, the default text size went from 34 to 22 (x-height in pixels at 150 dpi). Existing profiles that still had the old default were moved to 22 once.

A line shorter than about 18 characters is written with a few extra words after it, then cropped at the word gap. Short lines on their own often smear or never end.

Every line has a length limit proportional to its text and a time limit. Stop interrupts a line in progress. A line the model could not finish is left blank and reported, and it is never cached.

## Project layout

```
app/config.py     Sheet geometry + charset. ONE source of truth -- the sheet
                  generator and the scanner both derive from it.
app/glyphs.py     Ink mask -> measurements (slant, stroke width, bearings).
app/profiles.py   Storage. Character folders are hex-coded codepoints because
                  '?', ':', '"' and '/' are illegal in Windows filenames.
app/sheet.py      Capture sheet drawing + photo/PDF scanning.
app/render.py     Text -> handwriting composition, wrapping, pagination.
app/eruku.py      Second render engine: hosted Eruku model, with output
                  validation, caching, and friendly failure messages.
app/main.py       FastAPI routes.
web/              index.html + style.css + app.js. No build step.
data/profiles/    Your saved handwriting.
```

## Limits and safety

The server listens on the local network so a tablet can use it. That means anyone on the same wifi can reach it. Every profile, sample, style and scan id is checked against the exact form the app generates; anything else is "not found".

Limits:

- 25 MB per upload
- about 60 megapixels per image
- 20,000 characters per render
- 400 equations per render
- 100,000 characters per maths scan

Render options are range-checked before any generation starts. Only one handwriting generation runs at a time; a second request waits.

`debug_save` on the maths routes only works when the server is started with the environment variable `HW_DEBUG=1`.

Tests: `tests/test_safety.py`, `tests/test_mathrender.py` and `tests/test_mixed.py` join the earlier suites. Each is run as a plain script, with `.venv/Scripts/python.exe -u tests/<name>.py`, and ends with `ALL PASSED  (0 failed)`. `tests/test_api.py` needs the server running.

## Tests

```bash
python tests/test_pipeline.py     # sheet -> fake phone photo -> scan -> measure
python tests/test_api.py          # full HTTP flow (needs the server running)
python tests/test_eruku.py        # Eruku engine, entirely offline
```

`test_eruku.py` makes no network calls on purpose — quota is scarce. It checks
the degenerate-output detector against two real fixtures captured from the live
Space: one good render and one that failed.

`test_pipeline.py` is the important one: it renders a sheet, fills it with a
font, distorts it with perspective skew, uneven lighting and JPEG noise, then
asserts every character is recovered from the correct cell with correct baseline
alignment. Run it first — it also produces the photo `test_api.py` uploads.

## Backing up a profile

A profile is a self-contained folder under `data/profiles/`. Copy it to move
your handwriting to another machine.

## Possible next steps

- **Cursive joining.** Entry/exit points and baseline anchors are already
  recorded on every sample, so joining can be added without recapturing.
- **Ligatures / context.** Pick samples based on neighbouring letters.
- **Stroke-level capture.** The canvas already has pen paths; storing them as
  vectors instead of images would allow smooth rescaling and true stroke models.
