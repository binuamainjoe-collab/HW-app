# Decision: the pixel-grid idea

Date: 2026-11-11. Method: a three-candidate arena with an independent judge.

## The idea
Divide the page into a sequential pixel grid. Give Eruku one cell (or a minimum
set of cells) and one word (or a minimum set of words) at a time, never the
whole sentence. Keep the relation between words and pixel boxes so the page can
be arranged neatly at the end.

## Decision
Adopt the second half of the idea and reject the first half.

| Part | Decision | Why |
|---|---|---|
| Word-to-pixel-box map | Adopt | Correct when checked against the page, and free: words are cut from each generated line after `tidy_line`. |
| Arrange words at the end (re-flow) | Adopt | Rows fill properly and the same word images can be laid out again for any page or text size with no new generation. |
| Snap words to fixed cells | Reject | Spacing variation rose from 0.04 to 0.61 (candidate 2). The grid is an index for the map, not a placement rule. |
| One word per generation | Reject | About 82 extra tokens per word for the carrier phrase, 7 to 10 times the time of a line, and the crop fails about 1 time in 5. |
| A minimum set of words per generation, as the default | Reject | Same token cost as a line, but two separately generated pieces do not match: the second came out smaller and fainter. |

The generation unit stays line-sized (30 to 45 characters, never under 18).

## What the synthesized prototype showed (`grid.py`, numbers in `metrics.json`)
All numbers were re-measured from the rendered pixels.

| Page | Rows | Row fill, mean (min) | New generations |
|---|---|---|---|
| Today: one generated line per row | 6 | 0.91 (0.87) | - |
| Re-flowed, A4, text size 22 | 6 | 0.94 (0.91) | 0 |
| Same words, A4, text size 28 | 7 | 0.91 (0.84) | 0 |
| Same words, A5 page | 8 | 0.95 (0.89) | 0 |
| With two equation boxes in the flow | 6 | 0.91 (0.80) | 0 |
| One word removed | 6 | 0.92 (0.84) | 1 unit of 6 (today: 4 of 6 lines) |

Between units, ink-darkness spread fell from 0.086 to 0.051 and letter-height
spread from 1.11 to 0.94 px, by scaling each unit to the median letter height
and darkening faint units (never lightening dark ones).

## Why the idea's real value is in the layout, not in smaller units
Today the app chooses line breaks before generating, from an estimated width.
So an edit can move every later line break in a paragraph, and each moved line
is a cache miss; changing the page size or text size regenerates everything.
Once units are cut into word boxes and flowed afterwards, generation no longer
depends on the page.

## What this evidence does not show
- Single-word quality: only 6 single-word strips existed. The rejection rests
  on cost, which holds regardless.
- Failure rates: only output that passed the quality check is cached, so
  failed generations are absent from the evidence.
- Seams between whole-line units placed in the same row: every unit here was a
  whole line, and a unit boundary mid-row looked fine, but this was not a
  designed test.
- Real inline equations in the flow: the prototype uses placeholder boxes.
- No strip was generated for this study. The machine could not load the model
  (Windows commit limit exhausted), so everything was recovered from the line
  cache by recomputing cache keys for known text.
- The judge was a different Claude tier, not a different model family, because
  no other provider was installed.

## If this is built into the app
1. Cut each tidied line into word images and keep the map.
2. Replace per-line placement in `eruku.render` with the flow; treat inline
   equations as items in the same flow.
3. Choose generation units from the text alone (sentence-aligned, 30 to 45
   characters), so the cache survives page and size changes.
4. Scale units to a common letter height and darken faint ones.
