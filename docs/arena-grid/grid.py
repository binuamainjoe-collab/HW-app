"""Final synthesis: decouple generation units from page layout.

Nothing is generated. Units are the measured whole-line strips of the corpus.
Pipeline: cover() picks units -> tidy_line + cut into ink-tight word images ->
one-hand correction (letter height, ink gain) -> flow() re-flows the WORDS by
their real widths -> grid as an index (row, columns, cell ids, pixel box) ->
pages + maps -> metrics MEASURED FROM THE RENDERED PIXELS.

Run:  C:/HW app Claude/.venv/Scripts/python.exe -u grid.py
"""
import json
import math
import random
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("C:/HW app Claude")
sys.path.insert(0, str(ROOT))
from app import eruku  # noqa: E402  (read-only helpers)

HERE = Path(__file__).resolve().parent
CORPUS = ROOT / "data/_test_out/arena/corpus"
INK = (22, 42, 118)
PAPER = (255, 255, 255)
XH_STRIP = eruku.XHEIGHT_IN_STRIP            # 20: strip px per "x_height" unit
INK_BR = float(INK[2] - INK[0])              # blue-minus-red of full ink = 96
A4 = dict(w=1240, h=1754, margin=90)
A5 = dict(w=874, h=1240, margin=64)


# ------------------------------------------------------------------ units
class U:
    pass


def load_records(source):
    d = json.loads((CORPUS / "corpus.json").read_text(encoding="utf-8"))
    return d["sources"][source], [r for r in d["records"] if r["source"] == source]


def cover(recs, a, b):
    """Non-overlapping selection of records inside words [a, b] covering the most
    words, then the fewest units, then the fewest non-line / non-direct units."""
    us = sorted(recs, key=lambda r: (r["last_word"], r["first_word"]))
    pen = lambda r: (r["unit"] != "line") + (r["how"] != "direct")
    best = {}

    def f(i):                                # best selection using words < i
        if i <= a:
            return (0, 0, 0, [])
        if i in best:
            return best[i]
        r = f(i - 1)
        for u in us:
            if u["last_word"] == i - 1 and u["first_word"] >= a:
                c, n, p, ch = f(u["first_word"])
                cand = (c + u["last_word"] - u["first_word"] + 1, n - 1, p - pen(u), ch + [u])
                if cand[:3] > r[:3]:
                    r = cand
        best[i] = r
        return r
    return f(b + 1)[3]


def ink_alpha(strip):
    """Ink coverage 0..1 on a FIXED scale, so a faint strip stays faint."""
    lum = np.asarray(strip.convert("L")).astype(np.float32) / 255.0
    bg = float(np.percentile(lum, 70))
    return np.clip((bg - lum - 0.05) / 0.70, 0.0, 1.0)


def cut_words(strip, text):
    words = text.split()
    gaps = eruku.find_word_gaps(strip, text)
    if gaps is None or len(gaps) != len(words) - 1:
        raise RuntimeError("cannot cut %r" % text)
    w = eruku._ink_weights(strip)
    colink = (w > 0.4).sum(axis=0) >= 2
    bounds = [0] + [v for g in gaps for v in g] + [strip.width]
    out = []
    for i in range(len(words)):
        xa, xb = bounds[2 * i], bounds[2 * i + 1]
        cols = np.nonzero(colink[xa:xb])[0]
        out.append((xa + int(cols[0]), xa + int(cols[-1]) + 1))
    return out


def make_unit(rec, uid):
    u = U()
    u.id, u.rec, u.text = uid, rec, rec["text"]
    u.raw = Image.open(CORPUS / rec["file"]).convert("RGB")
    tidy, info = eruku.tidy_line(u.raw, u.text)
    u.tidy = tidy if info["tidied"] else u.raw
    u.base = float(info["baseline"] or eruku.strip_baseline(u.tidy) or 40.0)
    u.xh = float(eruku.strip_xheight(u.tidy) or eruku.TIDY_FALLBACK_XH)
    u.alpha = ink_alpha(u.tidy)
    ink = u.alpha[u.alpha > 0.25]
    u.dark = float(np.median(ink))           # unit ink darkness, fixed scale
    u.first = rec["first_word"]
    u.spans = cut_words(u.tidy, u.text)
    u.words = []
    for k, (x0, x1) in enumerate(u.spans):
        a = u.alpha[:, x0:x1]
        rows = np.nonzero((a > 0.25).any(axis=1))[0]
        top, bot = int(rows[0]), int(rows[-1]) + 1
        u.words.append({
            "i": u.first + k, "text": u.text.split()[k], "unit": uid,
            "alpha": a[top:bot].copy(), "base": u.base - top,   # baseline row in the crop
            "x0": x0, "xh": u.xh, "s_unit": 1.0, "gain": 1.0})
    return u


def one_hand(units):
    """Scale each unit to the median letter height, darken faint units only."""
    mxh = float(np.median([u.xh for u in units]))
    mdk = float(np.median([u.dark for u in units]))
    for u in units:
        u.s_unit = min(1.18, max(0.85, mxh / u.xh))
        u.gain = min(1.6, max(1.0, mdk / u.dark))
        for w in u.words:
            w["s_unit"], w["gain"] = u.s_unit, u.gain
    return mxh, mdk


# ------------------------------------------------------------------- flow
def geometry(scale):
    return dict(pitch=2.9 * XH_STRIP * scale, base_off=2.0 * XH_STRIP * scale,
                col_w=8.0 * scale)


def flow(words, content_w, scale, slots=()):
    """Greedy left-to-right, top-to-bottom placement by real measured width.

    words: dicts with alpha (h,w), base, s_unit, i, text, xh.
    slots: dicts {after: word id, w, h, label}; flow like words, after that word.
    One natural space ~ one letter height (+-10%, seeded from the preceding
    item's text and id, so it does not change when other words change).
    Returns items [{kind, row, x, w, h, ...}] (x from the content-box left edge).
    """
    xh_px = float(np.median([w["xh"] * w["s_unit"] for w in words])) * scale
    by_after = {}
    for sl in slots:
        by_after.setdefault(sl["after"], []).append(sl)
    seq = []
    for w in words:
        seq.append(("word", w))
        for sl in by_after.get(w["i"], []):
            seq.append(("slot", sl))
    items, row, cur = [], 0, 0.0
    prev_key = None
    for kind, o in seq:
        if kind == "word":
            s = scale * o["s_unit"]
            wd = o["alpha"].shape[1] * s
            key = "%s|%d" % (o["text"], o["i"])
        else:
            wd = float(o["w"])
            key = "slot|%d|%s" % (o["after"], o.get("label", ""))
        gap = 0.0
        if cur > 0:
            r = random.Random(zlib.crc32(prev_key.encode("utf-8")))
            gap = xh_px * (1.0 + r.uniform(-0.10, 0.10))
            if cur + gap + wd > content_w:
                row, cur, gap = row + 1, 0.0, 0.0
        x = cur + gap
        it = {"kind": kind, "obj": o, "row": row, "x": x, "w": wd}
        if kind == "word":
            it["s"] = scale * o["s_unit"]
        items.append(it)
        cur = x + wd
        prev_key = key
    return items


def today_layout(units, scale):
    """How the app lays out now: one generated unit per row, tidy positions kept."""
    items = []
    for r, u in enumerate(units):
        lead = u.words[0]["x0"]
        for w in u.words:
            items.append({"kind": "word", "obj": w, "row": r, "s": scale,
                          "x": (w["x0"] - lead) * scale,
                          "w": w["alpha"].shape[1] * scale})
    return items


# ----------------------------------------------------------------- render
def render(items, pg, scale, use_gain=True, use_hand=True, label_font=None):
    """Draw items on a page. Returns (image, placed) with ink-tight pixel boxes."""
    g = geometry(scale)
    img = Image.new("RGB", (pg["w"], pg["h"]), PAPER)
    d = ImageDraw.Draw(img)
    placed = []
    nrows = max(it["row"] for it in items) + 1
    if pg["margin"] + nrows * g["pitch"] > pg["h"] - pg["margin"] + g["pitch"] * 0.3:
        raise RuntimeError("page overflow: %d rows" % nrows)
    xh_px = float(np.median([it["obj"]["xh"] * it["s"] for it in items if it["kind"] == "word"]))
    for it in items:
        base_y = pg["margin"] + it["row"] * g["pitch"] + g["base_off"]
        if it["kind"] == "slot":
            o = it["obj"]
            x0 = round(pg["margin"] + it["x"])
            cy = base_y - 0.5 * xh_px
            y0, y1 = round(cy - o["h"] / 2), round(cy + o["h"] / 2)
            x1 = x0 + round(o["w"])
            d.rectangle([x0, y0, x1, y1], outline=(150, 150, 150), width=2)
            if label_font:
                d.text(((x0 + x1) / 2, (y0 + y1) / 2), o.get("label", "equation"),
                       fill=(150, 150, 150), font=label_font, anchor="mm")
            placed.append({"kind": "slot", "obj": o, "row": it["row"], "box": [x0, y0, x1, y1]})
            continue
        w = it["obj"]
        s = it["s"] if use_hand else scale
        a = w["alpha"] * (w["gain"] if use_gain else 1.0)
        tw, th = max(1, round(a.shape[1] * s)), max(1, round(a.shape[0] * s))
        m = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8), "L").resize((tw, th), Image.LANCZOS)
        x0 = round(pg["margin"] + it["x"])
        y0 = round(base_y - w["base"] * s)
        img.paste(Image.new("RGB", (tw, th), INK), (x0, y0), m)
        placed.append({"kind": "word", "obj": w, "row": it["row"], "box": [x0, y0, x0 + tw, y0 + th]})
    return img, placed


def write_map(name, pg, scale, placed, extra):
    g = geometry(scale)
    content_w = pg["w"] - 2 * pg["margin"]
    cols = int(math.ceil(content_w / g["col_w"]))
    words, slots = [], []
    for p in placed:
        x0, y0, x1, y1 = p["box"]
        c0 = max(0, int((x0 - pg["margin"]) // g["col_w"]))
        c1 = min(cols - 1, int((x1 - 1 - pg["margin"]) // g["col_w"]))
        ids = [p["row"] * cols + c for c in range(c0, c1 + 1)]
        if p["kind"] == "slot":
            slots.append({"after_word": p["obj"]["after"], "row": p["row"], "col0": c0, "col1": c1,
                          "cells": ids, "box": p["box"]})
        else:
            o = p["obj"]
            words.append({"i": o["i"], "text": o["text"], "unit": o["unit"], "row": p["row"],
                          "col0": c0, "col1": c1, "cells": ids, "box": p["box"],
                          "baseline_offset_strip_px": round(o["base"], 1)})
    doc = {"page": name, "page_px": [pg["w"], pg["h"]], "margin": pg["margin"],
           "grid": {"row_pitch": round(g["pitch"], 2), "col_w": round(g["col_w"], 2),
                    "cols": cols, "cell_id": "row * cols + col (row-major)",
                    "role": "index for the word map only; words are placed by real width"},
           "words": words, "slots": slots}
    doc.update(extra)
    (HERE / ("map_%s.json" % name)).write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return doc


# ----------------------------------------------------- pixel measurements
def ink_mask(img):
    a = np.asarray(img).astype(np.int16)
    br = (a[..., 2] - a[..., 0]).astype(np.float32) / INK_BR        # ~ ink alpha
    return br


def measure_page(img, pg, scale, placed, units_of_words):
    """Everything below is read back from the rendered pixels."""
    g = geometry(scale)
    br = ink_mask(img)
    ink = br >= 0.25
    m = pg["margin"]
    content_w = pg["w"] - 2 * m
    xh_px = float(np.median([p["obj"]["xh"] * (p["obj"]["s_unit"] if "s_unit" in p["obj"] else 1)
                             for p in placed if p["kind"] == "word"])) * scale
    # rows: dense x-height bands of the row profile
    prof = ink[:, m - 2:pg["w"] - m + 2].sum(axis=1).astype(np.float32)
    prof = np.convolve(prof, np.ones(5) / 5.0, mode="same")
    thr = 0.35 * float(prof.max())
    dense = prof >= thr
    segs, y = [], 0
    while y < len(dense):
        if dense[y]:
            y0 = y
            while y < len(dense) and dense[y]:
                y += 1
            if y - y0 >= 0.4 * xh_px:
                segs.append((y0, y))
        else:
            y += 1
    rows = []
    for y0, y1 in segs:
        base = y1                                    # bottom of the x-height band
        # own-row band: tall enough for ascenders, short of the next row's tails
        top, bot = int(base - 1.6 * xh_px), int(base + 0.9 * xh_px)
        band = ink[max(0, top):bot]
        cols = band.sum(axis=0) >= 2
        idx = np.nonzero(cols)[0]
        # split into words at ink-free runs of at least 0.85 letter height
        words, start, last = [], idx[0], idx[0]
        for c in idx[1:]:
            if c - last - 1 >= 0.85 * xh_px:
                words.append((int(start), int(last) + 1))
                start = c
            last = c
        words.append((int(start), int(last) + 1))
        rows.append({"base": base, "top": max(0, top), "bot": bot, "words": words,
                     "extent": (words[0][0], words[-1][1])})
    # slots on the page (their x spans, to leave out gaps beside an equation)
    slot_x = [(p["box"][0], p["box"][2], p["row"]) for p in placed if p["kind"] == "slot"]
    all_gaps, spreads, fills, per_row, mads = [], [], [], [], []
    for ri, r in enumerate(rows):
        gaps = []
        for (a0, a1), (b0, b1) in zip(r["words"], r["words"][1:]):
            beside = any(not (b0 <= sx0 - 1 or a1 >= sx1 + 1) or (sx0 - 3 <= a1 <= sx1 + 3)
                         or (sx0 - 3 <= b0 <= sx1 + 3) for sx0, sx1, _ in slot_x
                         if abs((r["base"] - g["base_off"]) - (m + _ * g["pitch"])) < g["pitch"] / 2)
            if not beside:
                gaps.append(b0 - a1)
        all_gaps += gaps
        bases = []
        for a0, a1 in r["words"]:
            if a1 - a0 < 1.2 * xh_px:
                continue
            crop = img.crop((a0, r["top"], a1, r["bot"]))
            b = eruku.strip_baseline(crop)
            if b is not None:
                bases.append(r["top"] + b)
        if len(bases) > 2:
            med = float(np.median(bases))
            bases = [v for v in bases if abs(v - med) <= 0.75 * xh_px]
        spreads.append(round(max(bases) - min(bases), 2) if len(bases) > 1 else None)
        mads.append(round(float(np.median(np.abs(np.array(bases) - np.median(bases)))), 2) if bases else None)
        fills.append((r["extent"][1] - r["extent"][0]) / content_w)
        per_row.append({"words_found": len(r["words"]), "fill": round(fills[-1], 3),
                        "baseline_spread_px": spreads[-1],
                        "gap_mean": round(float(np.mean(gaps)), 2) if gaps else None})
    # words per row from the map vs found on the page
    map_counts = {}
    for p in placed:
        if p["kind"] == "word":
            map_counts[p["row"]] = map_counts.get(p["row"], 0) + 1
    agree = sum(1 for ri, r in enumerate(rows)
                if map_counts.get(ri) == len(r["words"]) or (slot_x and True and
                                                             map_counts.get(ri) is not None
                                                             and abs(map_counts[ri] - len(r["words"])) <= 2))
    exact = sum(1 for ri, r in enumerate(rows) if map_counts.get(ri) == len(r["words"]))
    ys, xs = np.nonzero(ink)
    spread_vals = [v for v in spreads if v is not None]
    full_fills = fills[:-1]
    return {
        "rows": len(rows),
        "rows_in_map": len(map_counts),
        "row_fill_except_last": [round(v, 3) for v in full_fills],
        "row_fill_mean_except_last": round(float(np.mean(full_fills)), 3) if full_fills else None,
        "row_fill_min_except_last": round(float(min(full_fills)), 3) if full_fills else None,
        "row_fill_last": round(fills[-1], 3) if fills else None,
        "gap_n": len(all_gaps),
        "gap_mean_px": round(float(np.mean(all_gaps)), 2) if all_gaps else None,
        "gap_sd_px": round(float(np.std(all_gaps)), 2) if all_gaps else None,
        "gap_min_px": int(min(all_gaps)) if all_gaps else None,
        "gap_max_px": int(max(all_gaps)) if all_gaps else None,
        "baseline_spread_row_mean_px": round(float(np.mean(spread_vals)), 2) if spread_vals else None,
        "baseline_spread_row_max_px": round(float(max(spread_vals)), 2) if spread_vals else None,
        "baseline_mad_row_mean_px": round(float(np.mean([v for v in mads if v is not None])), 2),
        "rows_whose_word_count_matches_map": exact,
        "ink_bbox_x": [int(xs.min()), int(xs.max()) + 1],
        "ink_inside_margins": bool(xs.min() >= m - 1 and xs.max() + 1 <= pg["w"] - m + 1
                                   and ys.max() + 1 <= pg["h"] - m + g["pitch"]),
        "per_row": per_row,
    }


def unit_pixel_stats(img, placed):
    """Per unit, from the page pixels inside each word's box: median ink
    darkness (0-1 on the fixed scale) and median x-height of its words."""
    br = ink_mask(img)
    dk, xh = {}, {}
    for p in placed:
        if p["kind"] != "word":
            continue
        x0, y0, x1, y1 = p["box"]
        reg = br[max(0, y0):y1, x0:x1]
        v = reg[reg >= 0.25]
        if v.size:
            dk.setdefault(p["obj"]["unit"], []).append(v)
        if x1 - x0 >= 24:
            crop = img.crop((x0, y0, x1, y1))
            h = eruku.strip_xheight(crop)
            if h:
                xh.setdefault(p["obj"]["unit"], []).append(h)
    return ({k: round(float(np.median(np.concatenate(v))), 3) for k, v in dk.items()},
            {k: round(float(np.median(v)), 2) for k, v in xh.items()})


# ------------------------------------------------------------------ driver
def build_units(source):
    text, recs = load_records(source)
    n = len(text.split())
    chosen = cover(recs, 0, n - 1)
    units = [make_unit(r, "%s_u%d_w%d-%d" % (source, k, r["first_word"], r["last_word"]))
             for k, r in enumerate(chosen)]
    covered = [w["i"] for u in units for w in u.words]
    assert covered == list(range(n)), "units must cover the words once, in order"
    mxh, mdk = one_hand(units)
    return text, units, mxh, mdk


def page_of(name, items, pg, scale, font, units, metrics, extra=None, hand=True):
    img, placed = render(items, pg, scale, use_gain=hand, label_font=font)
    img.save(HERE / ("%s.png" % name), optimize=True)
    write_map(name, pg, scale, placed, extra or {})
    met = measure_page(img, pg, scale, placed, None)
    # darkness / letter height per unit, with and without the one-hand step
    dk_after, xh_after = unit_pixel_stats(img, placed)
    plain = [dict(it, s=scale) for it in items]
    img0, placed0 = render(plain, pg, scale, use_gain=False, use_hand=False, label_font=font)
    dk_before, xh_before = unit_pixel_stats(img0, placed0)
    met["unit_ink_darkness_median_before_gain"] = dk_before
    met["unit_ink_darkness_median_after_gain"] = dk_after
    met["unit_xheight_px_before_hand"] = xh_before
    met["unit_xheight_px_after_hand"] = xh_after
    met["unit_darkness_sd_before"] = round(float(np.std(list(dk_before.values()))), 4)
    met["unit_darkness_sd_after"] = round(float(np.std(list(dk_after.values()))), 4)
    met["unit_xheight_sd_before"] = round(float(np.std(list(xh_before.values()))), 3)
    met["unit_xheight_sd_after"] = round(float(np.std(list(xh_after.values()))), 3)
    met["generations_needed"] = 0
    metrics[name] = met
    return placed


def main():
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 18)
    text, units, mxh, mdk = build_units("river")
    words = [w for u in units for w in u.words]
    metrics = {"_units": {u.id: {"text": u.text, "strip_xheight": u.xh, "scale_unit": round(u.s_unit, 3),
                                 "ink_darkness": round(u.dark, 3), "gain": round(u.gain, 3)}
                          for u in units},
               "_median_strip_xheight": mxh, "_median_unit_darkness": round(mdk, 3),
               "_units_used": len(units)}

    def flow_page(name, ws, pg, xh_setting, slots=(), extra=None):
        scale = xh_setting / XH_STRIP
        items = flow(ws, pg["w"] - 2 * pg["margin"], scale, slots)
        return page_of(name, items, pg, scale, font, units, metrics, extra), items

    # today
    sc = 22 / XH_STRIP
    page_of("river_today", today_layout(units, sc), A4, sc, font, units, metrics, hand=False)
    metrics["river_today"]["layout"] = "one unit per row (as the app does now)"

    pl22, it22 = flow_page("river_flow_a4_22", words, A4, 22)
    flow_page("river_flow_a4_28", words, A4, 28)
    flow_page("river_flow_a5_22", words, A5, 22)
    slots = [{"after": 11, "w": 150, "h": 48, "label": "equation"},
             {"after": 29, "w": 150, "h": 48, "label": "equation"}]
    flow_page("river_flow_slot", words, A4, 22, slots)

    # edit: remove the 20th word and re-flow
    edited = [w for w in words if w["i"] != 19]
    removed = words[19]
    plE, itE = flow_page("river_edit", edited, A4, 22, extra={"removed_word": removed["text"],
                                                              "removed_id": removed["i"]})

    def sig(items):
        rows = {}
        for it in items:
            rows.setdefault(it["row"], []).append((it["obj"]["i"], round(it["x"], 1)))
        return rows
    before, after = sig(it22), sig(itE)
    changed_rows = [r for r in sorted(set(before) | set(after)) if before.get(r) != after.get(r)]
    moved_words = sum(1 for it in itE for it0 in it22 if it["obj"]["i"] == it0["obj"]["i"]
                      and (it["row"], round(it["x"], 1)) != (it0["row"], round(it0["x"], 1)))
    unit_of_removed = removed["unit"]
    n_units_total = len(units)
    # today's app: wrap the whole text into ~44-char lines; a line is cached by its exact text
    t0 = text.split()
    t1 = [w for i, w in enumerate(t0) if i != 19]
    l0 = eruku.wrap_text(" ".join(t0), 44)
    l1 = eruku.wrap_text(" ".join(t1), 44)
    regen_today = sum(1 for ln in l1 if ln not in l0)
    metrics["river_edit"]["edit"] = {
        "removed_word": removed["text"], "removed_word_id": removed["i"],
        "unit_containing_it": unit_of_removed,
        "units_to_regenerate_flow": 1, "units_total": n_units_total,
        "note_units": "1 only if that unit's text is regenerated; a pure deletion could simply drop the word image (0)",
        "rows_changed_position_flow": len(changed_rows), "rows_total_before": len(before),
        "rows_total_after": len(after), "first_changed_row": changed_rows[0] if changed_rows else None,
        "words_that_moved": moved_words, "words_total": len(edited),
        "app_today_lines_before": len(l0), "app_today_lines_after": len(l1),
        "app_today_lines_to_regenerate": regen_today,
    }
    metrics["river_edit"]["generations_needed"] = 1

    # second text
    ftext, funits, fmxh, fmdk = build_units("fox")
    fwords = [w for u in funits for w in u.words]
    scale = 22 / XH_STRIP
    items = flow(fwords, A4["w"] - 2 * A4["margin"], scale)
    page_of("fox_flow_a4_22", items, A4, scale, font, funits, metrics)
    metrics["_fox_units_used"] = len(funits)

    (HERE / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    for k, v in metrics.items():
        if k.startswith("_"):
            continue
        print("%-18s rows=%s fill_mean=%s gap_mean=%s sd=%s base_spread_mean=%s max=%s match=%s/%s gens=%s" % (
            k, v["rows"], v["row_fill_mean_except_last"], v["gap_mean_px"], v["gap_sd_px"],
            v["baseline_spread_row_mean_px"], v["baseline_spread_row_max_px"],
            v["rows_whose_word_count_matches_map"], v["rows_in_map"], v["generations_needed"]))
    print(json.dumps(metrics["river_edit"]["edit"], indent=1))
    print("darkness before", metrics["river_flow_a4_22"]["unit_ink_darkness_median_before_gain"])
    print("darkness after ", metrics["river_flow_a4_22"]["unit_ink_darkness_median_after_gain"])


if __name__ == "__main__":
    main()
