---
name: hw-check
description: Check a change to Handwriting Studio before calling it done — run the five test suites, restart the server so Python edits take effect, look at real output, then commit and push. Use after any edit under app/, web/ or tests/, or when asked "does it still work".
---

# hw-check

Run these in order. Stop at the first failure and fix it before going on.

## 1. Run the suites that need no server

```bash
for t in tests/test_eruku.py tests/test_features.py tests/test_math.py tests/test_pipeline.py; do printf "%-26s " "$t"; ./.venv/Scripts/python.exe -u "$t" 2>&1 | tail -1; done
```

Pass means every line ends `ALL PASSED  (0 failed)`. The suites are plain
scripts, not pytest; pytest is not installed.

## 2. Restart the server, then run the API suite

The server runs without `--reload`, so an edit to any `app/*.py` file does
nothing until it restarts. Skipping this step looks exactly like a fix that
did not work.

- Stop and start the `handwriting-studio` entry from `.claude/launch.json`
  (port 8000) with the preview tools. Do not start it from a shell.
- Then: `./.venv/Scripts/python.exe -u tests/test_api.py` and expect
  `ALL PASSED`.

Edits to `web/*` need only a page reload: the index route stamps `app.js`,
`katexglyphs.js` and `style.css` with their modification time. Do not
re-inject `katexglyphs.js` with a script tag to "hot reload" it. It declares
`const KATEX_PX` at file scope, so the second copy throws and the old
functions stay in place while `onload` still fires.

## 3. Look at real output

A passing suite does not show that a page looks right. For any change that
affects what is drawn, produce an image and open it:

- Maths: post a layout to `/api/math/sheet` or `/api/math/composite` with
  `debug_save` set; the PNG lands in `data/_test_out/`. This only works when
  the server was started with `HW_DEBUG=1` in its environment. Without it the
  field is ignored, so that nobody on the wifi can write files.
- Handwriting: generate one short page and read the saved PNG.

## 4. Commit and push

```bash
git status --short
```

Check nothing large or secret is staged (`.gitignore` already excludes
`data/profiles/`, caches, `.venv/`, `.env`), then commit with a message that
says what changed and push to `origin main`. The owner wants every finished
change pushed without being asked.

## Traps this project has already paid for

- **Backslashes and shell heredocs.** A heredoc turns `\b`, `\t`, `\v` and
  `\r` into control characters, which silently corrupted LaTeX in tests and in
  the README. Write any file containing backslashes with the file tools.
- **One GPU user at a time.** A second process holding the 6 GB card makes
  every Eruku timing meaningless and can run out of memory. Stop the server
  before running a GPU script, and never run two.
- **Buffered output.** Run long Python scripts with `-u`, or nothing prints
  until the end.
- **cp1252 console.** Printing `λ` or `√` crashes a script on this machine.
  Print code points or use `.encode("ascii", "replace")`.
- **PIL and missing glyphs.** PIL draws `.notdef` instead of failing, so a
  font appears to contain every character. Compare against a code point no
  font defines, as `FontProvider.has` does.
- **Eruku is a line model.** It needs roughly 18 or more characters to write
  cleanly. Never ask it for a single glyph.
