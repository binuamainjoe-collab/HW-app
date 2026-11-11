"""Offline tests for the Eruku engine.

    python tests/test_eruku.py

Deliberately makes NO network calls: ZeroGPU quota is scarce, so everything
except the single remote request is verified here. The degenerate-output
detector is checked against the two real fixtures captured from the live Space
-- one healthy render and one that echoed the style text and faded out.
"""
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from app import config, eruku, profiles

# Every section below may record calibration (width, letter height, tidy
# ratio) for its synthetic styles. Keep all of it out of the real store, so
# running the tests never changes how the user's pages wrap.
import tempfile as _tempfile
eruku.CALIB_PATH = Path(_tempfile.mkdtemp(prefix="hw_calib_")) / "calibration.json"

FAILS = []
OUT = config.DATA_DIR / "_test_out"


def check(label, cond, detail=""):
    print("  [%s] %s%s" % ("PASS" if cond else "FAIL", label, ("  -- " + detail) if detail else ""))
    if not cond:
        FAILS.append(label)


def fake_strip(width, height=64, ink_to=1.0, text_len=40):
    """A synthetic Eruku-style output strip with ink covering `ink_to` of it."""
    img = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(img)
    for x in range(0, int(width * ink_to), 14):
        d.line([(x, 18), (x + 7, 46)], fill=(30, 30, 40), width=3)
    return img


def main():
    print("\n1. Style preparation")
    tall = Image.new("RGB", (1200, 300), "white")
    d = ImageDraw.Draw(tall)
    d.text((40, 210), "a line of handwriting", fill=(20, 20, 60),
           font=ImageFont.truetype("C:/Windows/Fonts/ariali.ttf", 110), anchor="ls")
    prepared = eruku.prepare_style(tall)
    check("normalised to the model's 64px line height", prepared.height == eruku.STRIP_H,
          "%dx%d" % prepared.size)
    check("aspect kept, blank margins cropped", 200 < prepared.width < 2400,
          "width %d" % prepared.width)
    wide = Image.new("RGB", (20000, 300), "white")
    ImageDraw.Draw(wide).line([(0, 150), (20000, 150)], fill=(0, 0, 0), width=8)
    check("absurdly wide input is capped", eruku.prepare_style(wide).width <= 2400,
          "width %d" % eruku.prepare_style(wide).width)

    print("\n1b. Real-world uploads (dark theme, whole pages)")
    # White ink on dark paper, several lines, ruled -- a phone note screenshot.
    dark = Image.new("RGB", (1330, 1600), (34, 34, 36))
    dd = ImageDraw.Draw(dark)
    for y in range(150, 1600, 62):
        dd.line([(0, y), (1330, y)], fill=(60, 60, 62), width=1)
    sc = ImageFont.truetype("C:/Windows/Fonts/segoesc.ttf", 92)
    for i, ln in enumerate(["Hello i am", "an example", "make things quick", "please."]):
        dd.text((110, 300 + i * 180), ln, font=sc, fill=(255, 255, 255))
    out, info = eruku.prepare_style(dark, return_info=True)
    check("white-on-dark is inverted", info["inverted"], str(info))
    check("all four lines located", info["lines_found"] == 4, str(info))
    check("longest line chosen", info["line_used"] == 3, str(info))
    check("a real strip, not a 64x64 smudge", out.width > 300 and out.height == 64,
          "%dx%d" % out.size)
    arr = np.asarray(out.convert("L"))
    check("ink is dark on light after inversion", arr.mean() > 140, "mean %.0f" % arr.mean())
    check("ruled lines did not survive the crop",
          (np.asarray(out.convert("L")) < 100).mean() < 0.35,
          "ink %.3f" % (np.asarray(out.convert("L")) < 100).mean())

    # A real note carries stickers and doodles. Picking the band with the most
    # ink chose a sticker and handed Eruku a picture to imitate.
    stick = dark.copy()
    sd = ImageDraw.Draw(stick)
    sd.polygon([(20, 30), (300, 10), (520, 120), (60, 140)], fill=(150, 150, 150))
    sd.ellipse([(60, 60), (240, 130)], fill=(230, 120, 160))
    sd.rectangle([(1120, 10), (1300, 130)], fill=(200, 200, 205))
    out2, info2 = eruku.prepare_style(stick, return_info=True)
    check("stickers rejected, writing chosen", info2["skipped_graphics"] >= 1
          and not info2["fallback"], str(info2))
    check("chose a handwriting line, not the graphic", out2.width > 300, "%dx%d" % out2.size)

    # Two SMALL stickers in opposite corners. As one band they span the full
    # width, look sparse (all that gap), have thin strokes -- and so passed every
    # "is this writing?" test and beat every real line on width.
    corners = dark.copy()
    cd = ImageDraw.Draw(corners)
    cd.polygon([(30, 20), (300, 10), (430, 100), (70, 120)], fill=(120, 120, 124))
    cd.rectangle([(1150, 20), (1290, 115)], outline=(210, 210, 215), width=6)
    cd.ellipse([(1195, 45), (1255, 100)], outline=(150, 150, 155), width=6)
    out3, info3 = eruku.prepare_style(corners, return_info=True)
    boxes = {c["index"]: c for c in info3["candidates"]}
    corner_blocks = [c for c in info3["candidates"] if c["box"][1] < 200]
    check("far-apart corner stickers split into separate blocks",
          len(corner_blocks) >= 2, "%d blocks above y=200" % len(corner_blocks))
    check("neither corner sticker counts as writing",
          all(not c["looks_like_writing"] for c in corner_blocks),
          str([(c["index"] + 1, c["looks_like_writing"]) for c in corner_blocks]))
    check("a handwriting line is chosen instead",
          boxes[info3["line_used"] - 1]["box"][1] > 200 and out3.width > 300,
          "chose block %s, strip %dx%d" % (info3["line_used"], out3.width, out3.height))

    print("\n1c. Faint hairline styles")
    # A stylus note is a 1-2px hairline. Scaled to a 64px strip it nearly
    # vanishes, and Eruku faithfully rendered "nearly nothing" -- a blank page.
    hair = Image.new("RGB", (900, 200), "white")
    hd = ImageDraw.Draw(hair)
    hd.text((20, 150), "a thin stylus line of writing", fill=(150, 150, 150),
            font=ImageFont.truetype("C:/Windows/Fonts/segoesc.ttf", 90), anchor="ls")
    strip, hinfo = eruku.prepare_style(hair, return_info=True)
    hm = eruku._measure_strip(strip)
    check("faint hairline style is boosted",
          hinfo["boosted"] and hm["darkness"] <= eruku.MAX_STYLE_DARKNESS,
          "boosted=%s darkness=%.0f mass=%.3f" % (hinfo["boosted"], hm["darkness"], hm["ink_mass"]))
    if (OUT / "iam_style_1.png").exists():
        _, sinfo = eruku.prepare_style(Image.open(OUT / "iam_style_1.png"), return_info=True)
        check("an already-solid style is left alone", not sinfo["boosted"], str(sinfo["boosted"]))
    _, did = eruku._lift_faint(Image.new("RGB", (400, 64), "white"))
    check("a genuinely blank render is NOT faked into ink", not did)

    print("\n1d. Style analyser")
    ids = {c[0] for c in eruku.CHECKS}
    check("every check has help text", ids <= set(eruku.CHECK_HELP), str(ids))
    if (OUT / "iam_style_1.png").exists():
        a = eruku.analyse_style(Image.open(OUT / "iam_style_1.png"))
        check("known-good reference passes", a["verdict"] == "pass", a["summary"])
        check("all checks reported", len(a["checks"]) == len(eruku.CHECKS),
              "%d checks" % len(a["checks"]))
        check("source resolution is skipped for a ready-made strip",
              len(eruku.analyse_style(
                  eruku.prepare_style(Image.open(OUT / "iam_style_1.png"), boost=False)
              )["checks"]) == len(eruku.CHECKS) - 1)
        check("raw and corrected both reported",
              all("raw" in c and "value" in c for c in a["checks"]))
    ah = eruku.analyse_style(hair)
    dark_check = next(c for c in ah["checks"] if c["id"] == "darkness")
    check("hairline style flagged as corrected",
          dark_check["corrected"] and dark_check["raw"] > dark_check["value"],
          "raw=%.0f -> %.0f" % (dark_check["raw"], dark_check["value"]))
    check("the boost is surfaced as a finding",
          any(k == "warn" and "thin" in t for k, t in ah["findings"]),
          str(ah["findings"]))
    # A picture with no writing at all must come back as a failure.
    only_pic = Image.new("RGB", (1200, 400), "white")
    op = ImageDraw.Draw(only_pic)
    op.ellipse([(400, 60), (800, 340)], fill=(40, 40, 40))
    apic = eruku.analyse_style(only_pic)
    check("an image with no writing fails", apic["verdict"] == "fail", apic["summary"])

    print("\n1e. Thresholds agree with the calibration sweep")
    # Every expectation here is a row from sweep_calibrate.py, so if a threshold
    # is edited away from the measured boundary these fail.
    if (OUT / "iam_style_1.png").exists():
        base64px = eruku.prepare_style(Image.open(OUT / "iam_style_1.png"), boost=False)
        short = eruku.analyse_style(base64px.crop((0, 0, 66, 64)))
        check("the length that rendered blank now fails", short["verdict"] == "fail",
              short["summary"])
        okay = eruku.analyse_style(base64px.crop((0, 0, 528, 64)))
        check("a length that rendered cleanly still passes", okay["verdict"] == "pass",
              okay["summary"])
        # Contrast swept 200 -> 67 with no failure, so it must never fail alone.
        a = np.asarray(base64px.convert("L")).astype(np.float32)
        low_contrast = Image.fromarray(
            np.clip(20.0 + (a / 255.0) * (105.0 - 20.0), 0, 255).astype(np.uint8),
            "L").convert("RGB")
        lc = eruku.analyse_style(low_contrast)
        check("low contrast alone does not fail (swept clean to 67)",
              lc["verdict"] != "fail", lc["summary"])
        # Thin strokes swept to 1.0px without failing, so thinness alone must not.
        thin = base64px.convert("L").filter(ImageFilter.MaxFilter(3)).convert("RGB")
        tm = eruku._measure_strip(thin)
        check("thin strokes alone do not fail",
              eruku.analyse_style(thin)["verdict"] != "fail",
              "thickness=%.1f" % tm["thickness"])

    print("\n1f. Auto-fix (must not rewrite the handwriting)")
    faint_src = Image.new("RGB", (1400, 300), "white")
    fd2 = ImageDraw.Draw(faint_src)
    fd2.text((30, 220), "a faint line of handwriting to repair", fill=(178, 178, 178),
             font=ImageFont.truetype("C:/Windows/Fonts/segoesc.ttf", 88), anchor="ls")
    fx = eruku.autofix_style(faint_src)
    check("a faint sample is repaired", fx["meets_checklist"],
          "mass %.3f -> %.3f" % (fx["before"]["ink_mass"], fx["after"]["ink_mass"]))
    check("and the handwriting is NOT altered", not fx["handwriting_altered"],
          str([st["label"] for st in fx["steps"]]))
    check("every step declares whether it changes the writing",
          all("changes_handwriting" in st for st in fx["steps"]))
    check("stroke thickening never runs unless asked",
          not any(st["changes_handwriting"] for st in fx["steps"]))
    # Something genuinely beyond repair must be reported, not faked.
    if (OUT / "iam_style_1.png").exists():
        tiny = eruku.prepare_style(Image.open(OUT / "iam_style_1.png"),
                                   boost=False).crop((0, 0, 100, 64))
        ft = eruku.autofix_style(tiny)
        check("an unfixable sample is reported honestly",
              not ft["meets_checklist"] and ft["remaining"],
              str([r["id"] for r in ft["remaining"]]))
        check("the reason explains why it cannot be fixed",
              any("longer" in r["reason"] for r in ft["remaining"]),
              str([r["reason"][:50] for r in ft["remaining"]]))

    print("\n2. Degenerate-output detection (real fixtures from the live Space)")
    good_p, bad_p = OUT / "eruku_iam.png", OUT / "eruku_out.png"
    if good_p.exists():
        rep = eruku.inspect_output(Image.open(good_p), "The quick brown fox jumps over the lazy dog")
        check("healthy fixture accepted", rep["ok"], str(rep))
    else:
        print("     (no healthy fixture on disk, skipping)")
    if bad_p.exists():
        rep = eruku.inspect_output(Image.open(bad_p), "Handwriting Studio now speaks Eruku")
        check("degenerate fixture rejected", not rep["ok"], str(rep))
    else:
        print("     (no degenerate fixture on disk, skipping)")

    check("runaway width rejected", not eruku.inspect_output(fake_strip(6000), "short text")["ok"])
    check("blank output rejected",
          not eruku.inspect_output(Image.new("RGB", (600, 64), "white"), "some text")["ok"])
    check("faded/truncated output rejected",
          not eruku.inspect_output(fake_strip(600, ink_to=0.4), "a" * 40)["ok"])
    check("normal output accepted", eruku.inspect_output(fake_strip(620), "a" * 40)["ok"])

    print("\n2b. Smear detection (a real blob from a local render)")
    blob = OUT / "smear_fixture.png"
    if blob.exists():
        rep = eruku.inspect_output(Image.open(blob), "Eruku")
        check("unreadable smear rejected", rep["smeared"] and not rep["ok"], str(rep))
    else:
        print("     (no smear fixture on disk, skipping)")
    short_ok = OUT / "probe_IAM_style_+_short_text.png"
    if short_ok.exists():
        rep = eruku.inspect_output(Image.open(short_ok), "Hello there")
        check("short but legible line NOT rejected", rep["ok"], str(rep))

    print("\n3. Text wrapping")
    lines = eruku.wrap_text("one two three four five six seven eight nine ten", 20)
    check("wraps to the character budget", all(len(l) <= 20 for l in lines),
          "%d lines: %r" % (len(lines), lines))
    check("blank lines preserved", eruku.wrap_text("a\n\nb", 40) == ["a", "", "b"],
          repr(eruku.wrap_text("a\n\nb", 40)))
    check("a single over-long word is not dropped",
          "supercalifragilistic" in " ".join(eruku.wrap_text("supercalifragilistic", 5)))
    # Short lines smear, so a slight overflow beats orphaning a tiny one.
    check("tiny orphan line is merged away",
          eruku.wrap_text("Handwriting Studio runs Eruku", 28) == ["Handwriting Studio runs Eruku"],
          repr(eruku.wrap_text("Handwriting Studio runs Eruku", 28)))
    check("when it cannot merge, it maximises the shorter line",
          min(len(l) for l in eruku.wrap_text("Handwriting Studio runs Eruku", 23)) >= 11,
          repr(eruku.wrap_text("Handwriting Studio runs Eruku", 23)))
    check("no orphan shorter than the smear floor",
          all(len(l) >= eruku.MIN_CHARS for l in eruku.wrap_text("Hello this is my own handwriting", 28)),
          repr(eruku.wrap_text("Hello this is my own handwriting", 28)))
    check("no orphan under a third of the width",
          all(len(l) >= 20 * 0.35 for l in eruku.wrap_text("alpha beta gamma delta eps", 20) if l),
          repr(eruku.wrap_text("alpha beta gamma delta eps", 20)))

    print("\n4. Page composition (cache-seeded, no network)")
    prof = profiles.create("Eruku Compose Test")
    pid = prof["id"]
    buf = OUT / "_style_for_compose.png"
    prepared.save(buf)

    text = "hello from the cache"
    key = eruku._cache_key(buf.read_bytes(), text, "")
    src = good_p if good_p.exists() else None
    if src:
        shutil.copyfile(src, eruku.CACHE_DIR / (key + ".png"))
        img, rep = eruku.generate_line(buf, text, "")
        check("cache hit avoids any network call", rep["cached"] is True, str(rep))

        result = eruku.render(profiles.load(pid), text, buf, style_text="",
                              page="a4", x_height=32, paper="ruled")
        page = result["pages"][0]
        check("composed an A4 page", page.size == (1240, 1754), str(page.size))
        arr = np.asarray(page.convert("L"))
        check("ink actually landed on the page", (arr < 128).sum() > 300,
              "%d dark px" % int((arr < 128).sum()))
        check("no failed lines", result["failed"] == 0, str(result["reports"]))
        (eruku.CACHE_DIR / (key + ".png")).unlink(missing_ok=True)
    else:
        print("     (no fixture to seed the cache with, skipping)")

    print("\n5. Error mapping")
    for raw, expect in [("You have exceeded your ZeroGPU quota (90s requested vs 83s left)", "quota"),
                        ("HTTP 429 Too Many Requests", "rate-limited"),
                        ("Read timed out", "timed out"),
                        ("Failed to connect to host", "internet")]:
        m = str(eruku._friendly(RuntimeError(raw)))
        check("%-22s -> friendly message" % raw.split()[0], expect in m.lower(), m[:90])

    print("\n6. Backend selection")
    check("fp32 on a 6 GB card (measured 11x faster than autocast fp16)",
          eruku._resolve_dtype(6.0) == "float32", eruku._resolve_dtype(6.0))
    check("fp16 only on a genuinely small card", eruku._resolve_dtype(3.0) == "float16",
          eruku._resolve_dtype(3.0))
    ti = eruku.torch_info()
    check("torch probed without crashing", "cuda" in ti and "vram_gb" in ti, str(ti))
    check("backend resolves to something usable",
          eruku.active_backend() in ("local", "space"), eruku.active_backend())
    check("local chosen only when CUDA is really present",
          eruku.BACKEND != "auto" or (eruku.active_backend() == "local") == bool(ti["cuda"]),
          "cuda=%s backend=%s" % (ti["cuda"], eruku.active_backend()))
    check("OOM gets an actionable message",
          "float16" in str(eruku._friendly(RuntimeError("CUDA out of memory"))),
          str(eruku._friendly(RuntimeError("CUDA out of memory")))[:80])

    print("\n6a. Whiteboard stitching and scoring")
    # Multi-line is natural to write on, but Eruku needs ONE line -- the lines
    # must be joined end to end rather than squashed into a 64px strip.
    boardimg = Image.new("RGB", (1000, 420), "white")
    bd = ImageDraw.Draw(boardimg)
    for line in range(3):
        y = 90 + line * 110
        for word in range(4):
            x = 50 + word * 220
            bd.line([(x + i * 3, y - int(18 * np.sin(i / 6.0))) for i in range(60)],
                    fill=(20, 32, 60), width=6)
    strip, joined = eruku.stitch_board(boardimg)
    check("all three lines are joined, none dropped", joined == 3, "joined=%d" % joined)
    check("the result is one wide line, not a stack",
          strip.width > strip.height * 6, "%dx%d" % strip.size)
    prepared = eruku.prepare_style(strip)
    check("the joined strip is far longer than one line alone",
          prepared.width > 600, "%dpx" % prepared.width)
    empty_strip, n = eruku.stitch_board(Image.new("RGB", (800, 300), "white"))
    check("an empty board reports nothing to join", n == 0)

    a_good = eruku.analyse_style(Image.open(OUT / "iam_style_1.png")) \
        if (OUT / "iam_style_1.png").exists() else None
    if a_good:
        check("a good reference scores high", eruku.score_style(a_good) >= 90,
              str(eruku.score_style(a_good)))
    blob = Image.new("RGB", (1200, 400), "white")
    ImageDraw.Draw(blob).ellipse([(400, 60), (800, 340)], fill=(40, 40, 40))
    check("a picture scores far lower than writing",
          eruku.score_style(eruku.analyse_style(blob)) < 60,
          str(eruku.score_style(eruku.analyse_style(blob))))

    print("\n6b. Cancellation")
    eruku.set_progress("t_cancel", stage="generate", done=1, total=5)
    check("an unknown job cannot be cancelled", not eruku.cancel_job("no-such-job"))
    check("a running job can be cancelled", eruku.cancel_job("t_cancel"))
    check("the flag is visible to the render loop", eruku.is_cancelled("t_cancel"))
    check("other jobs are unaffected", not eruku.is_cancelled("some-other-job"))
    check("cancelling without a job id is a no-op",
          not eruku.cancel_job(None) and not eruku.is_cancelled(None))

    print("\n6c. Generation bounds (no GPU)")
    caps = [eruku.max_tokens_for(t) for t in ("A", "Thanks.", "x" * 43, "x" * 120, "x" * 5000)]
    check("a tiny line gets the floor, not zero", caps[0] == eruku.TOKEN_FLOOR, str(caps))
    check("cap never exceeds the 512 ceiling", max(caps) == eruku.TOKEN_CEIL == 512, str(caps))
    check("cap grows with text length", caps[0] <= caps[1] < caps[2] < caps[3], str(caps))
    check("empty text still bounded", eruku.max_tokens_for("") == eruku.TOKEN_FLOOR)
    # measured on a wide hand: 43 chars ran 149 tokens, 29 chars ran 104
    check("cap leaves room for a wide hand (27 px/char)",
          eruku.max_tokens_for("x" * 43) >= 149 * 1.3 and eruku.max_tokens_for("x" * 29) >= 104 * 1.3,
          "%d / %d" % (eruku.max_tokens_for("x" * 43), eruku.max_tokens_for("x" * 29)))
    check("time limit scales with cap and allows first-call warm-up",
          eruku.time_limit_for(48) < eruku.time_limit_for(512)
          and eruku.time_limit_for(48, first_call=True) > eruku.time_limit_for(48) + 60)
    check("a runaway is bounded to a couple of minutes warm",
          eruku.time_limit_for(512) <= 150, "%.0fs" % eruku.time_limit_for(512))

    import inspect as _inspect
    import torch

    def fire(guard, special):
        out = torch.zeros(1, 1, 3)
        out[..., special] = 5.0
        return guard(None, (), out)

    g = eruku._StopGuard(3, 999)
    r = [fire(g, 2), fire(g, 2), fire(g, 2)]
    check("guard leaves a healthy step untouched", all(x is None for x in r))
    check("guard reports token_cap when the cap is hit without EOG", g.stopped == "token_cap")
    g = eruku._StopGuard(3, 999)
    fire(g, 2)
    fire(g, 2)
    fire(g, 1)
    check("EOG on the last step is a natural finish, not a cap", g.stopped is None)
    g = eruku._StopGuard(100, -1.0)
    forced = fire(g, 2)
    check("expired time limit forces EOG and reports time_limit",
          forced is not None and int(forced.argmax(-1).item()) == 1 and g.stopped == "time_limit")
    eruku.set_progress("t_guard", stage="generate")
    g = eruku._StopGuard(100, 999, job="t_guard")
    check("guard does not stop an uncancelled job", fire(g, 2) is None)
    eruku.cancel_job("t_guard")
    forced = fire(g, 2)
    check("Stop mid-line forces EOG and reports cancelled",
          forced is not None and int(forced.argmax(-1).item()) == 1 and g.stopped == "cancelled")
    check("job threads through generate_line and _local_generate, optionally",
          all(_inspect.signature(f).parameters["job"].default is None
              for f in (eruku.generate_line, eruku._local_generate)))

    print("\n6d. One generation at a time, safe cache, calibration (no GPU)")
    import tempfile
    import threading
    import time as _time
    check("a free slot is taken by a live job",
          eruku._acquire_slot("t_free") and (eruku._gen_lock.release() or True))
    eruku._gen_lock.acquire()
    eruku.set_progress("t_wait", stage="generate")
    threading.Timer(0.4, eruku.cancel_job, args=("t_wait",)).start()
    t0 = _time.time()
    got = eruku._acquire_slot("t_wait")
    eruku._gen_lock.release()
    check("a cancelled job stops waiting for the slot and never starts",
          got is False and _time.time() - t0 < 3, "%.1fs" % (_time.time() - t0))
    eruku.set_progress("t_pre", stage="generate")
    eruku.cancel_job("t_pre")
    check("a job cancelled before its turn does not take the slot",
          eruku._acquire_slot("t_pre") is False and eruku._gen_lock.acquire(blocking=False)
          and (eruku._gen_lock.release() or True))

    old_dir = eruku.CACHE_DIR
    old_calib = eruku.CALIB_PATH
    tmpd = Path(tempfile.mkdtemp(dir=str(OUT)))
    eruku.CACHE_DIR = tmpd
    eruku.CALIB_PATH = tmpd / "calibration.json"
    try:
        p = tmpd / "x.png"
        check("cache write leaves no temp file", eruku._cache_put(p, fake_strip(200))
              and not list(tmpd.glob("*.tmp")))
        check("cache read round-trips", eruku._cache_get(p) is not None
              and eruku._cache_get(p).size == (200, 64))
        p.write_bytes(b"\x89PNG half a file")
        check("a corrupt cached file is a miss and is deleted",
              eruku._cache_get(p) is None and not p.exists())
        check("a missing cached file is a miss", eruku._cache_get(tmpd / "nope.png") is None)
        for i in range(6):
            fp = tmpd / ("f%d.png" % i)
            fake_strip(300).save(fp)
            os.utime(fp, (1000 + i, 1000 + i))
        sizes = {q.name: q.stat().st_size for q in tmpd.glob("f*.png")}
        keep = sizes["f4.png"] + sizes["f5.png"]
        eruku.sweep_cache(max_bytes=keep)
        left = sorted(q.name for q in tmpd.glob("f*.png"))
        check("sweep deletes the oldest first until under the limit",
              left == ["f4.png", "f5.png"], str(left))
        stale = tmpd / "old.tmp"
        stale.write_bytes(b"x")
        os.utime(stale, (1000, 1000))
        eruku.sweep_cache(max_bytes=10 ** 9)
        check("sweep removes abandoned temp files", not stale.exists())

        check("no calibration before any observation", eruku._calib_get("sty") is None)
        for v in (20.0, 30.0, 26.0):
            eruku._calib_add("sty", v)
        check("calibration is the median of observations", eruku._calib_get("sty") == 26.0,
              str(eruku._calib_get("sty")))
        for v in [40.0] * 12:
            eruku._calib_add("sty", v)
        check("only the last CALIB_KEEP observations count", eruku._calib_get("sty") == 40.0)
        check("an implausible observation is ignored",
              eruku._calib_add("sty", 400.0) is False and eruku._calib_get("sty") == 40.0)
        check("calibration file is valid JSON and styles are independent",
              eruku._calib_get("other") is None and not list(tmpd.glob("calibration.*.tmp")))
        eruku.CALIB_PATH.write_text("{not json", encoding="utf-8")
        check("a corrupt calibration file reads as empty", eruku._calib_get("sty") is None)
    finally:
        eruku.CACHE_DIR = old_dir
        eruku.CALIB_PATH = old_calib
        shutil.rmtree(tmpd, ignore_errors=True)

    check("direct cache key is unchanged, carrier key differs",
          eruku._cache_key(b"s", "Hi", "") != eruku._cache_key(b"s", "Hi", "", "carrier1")
          and eruku._cache_key(b"s", "Hi", "") == eruku._cache_key(b"s", "Hi", "", ""))
    check("token cap follows a calibrated wide style",
          eruku.max_tokens_for("x" * 43, 40.0) > eruku.max_tokens_for("x" * 43)
          and eruku.max_tokens_for("x" * 43, 27.0) >= 149 * 1.3
          and eruku.max_tokens_for("x" * 43, 5.0) == eruku.max_tokens_for("x" * 43))
    wide = eruku._wrap_for("one two three four five six seven eight nine ten eleven twelve",
                           1060, 1.7, 27.0)
    narrow = eruku._wrap_for("one two three four five six seven eight nine ten eleven twelve",
                             1060, 1.7, None)
    check("a wide calibrated style wraps to shorter lines",
          max(map(len, wide)) < max(map(len, narrow)), "%r vs %r" % (wide, narrow))
    check("calibrated lines fit the page without shrinking below 0.85",
          all(len(l) * 27.0 * 1.7 <= 1060 / 0.85 for l in wide), repr(wide))
    check("probe is a few words, at least MIN_CHARS",
          len(eruku._probe_text(["The morning train was late again so I"])) >= eruku.MIN_CHARS
          and eruku._probe_text(["short"]) is None)

    print("\n6e. Word gaps in a strip (synthetic, no GPU)")

    def word_strip(widths, gaps, w=1200, h=64, intra=None):
        """Black blocks for words separated by white gaps; `intra` = {word: split_x}."""
        img = Image.new("RGB", (w, h), "white")
        dr = ImageDraw.Draw(img)
        x, spans = 20, []
        for i, wd in enumerate(widths):
            if intra and i in intra:
                a, b = intra[i]               # (first piece, hole) -> piece, hole, piece
                dr.rectangle([x, 20, x + a, 44], fill=(20, 20, 20))
                dr.rectangle([x + a + b, 20, x + wd, 44], fill=(20, 20, 20))
            else:
                dr.rectangle([x, 20, x + wd, 44], fill=(20, 20, 20))
            spans.append((x, x + wd))
            x += wd + (gaps[i] if i < len(gaps) else 0)
        return img, spans

    img, spans = word_strip([100, 150, 80, 120], [40, 45, 38])
    g = eruku.find_word_gaps(img, "alpha bravo cat delta")
    check("exact match: one gap per space", g is not None and len(g) == 3, str(g))
    check("gaps fall between the blocks",
          g is not None and all(spans[i][1] < g[i][0] and g[i][1] <= spans[i + 1][0] + 1
                                for i in range(3)), str(g))
    img, spans = word_strip([220, 150, 120], [40, 45], intra={0: (90, 8)})
    g = eruku.find_word_gaps(img, "sixteen bravo cat")
    check("an intra-word hole is not taken for a space",
          g is not None and len(g) == 2 and g[0][0] >= spans[0][1], str(g))
    img, _ = word_strip([100, 150, 80], [40, 2])
    check("fewer gaps than spaces returns None",
          eruku.find_word_gaps(img, "alpha bravo cat") is None)
    check("a single word returns an empty list",
          eruku.find_word_gaps(img, "alpha") == [] and eruku.find_word_gaps(img, "  ") == [])
    check("a blank strip returns None",
          eruku.find_word_gaps(Image.new("RGB", (600, 64), "white"), "a b") is None)

    print("\n6f. Tidying a line (synthetic, no GPU)")
    BG = (235, 238, 246)                          # a model-style tinted paper

    def block_strip(bottoms, widths, gaps, h=64, bg=BG, height=24, w=1200):
        """One dark block per word, `height` tall, its foot on bottoms[i]."""
        img = Image.new("RGB", (w, h), bg)
        dr = ImageDraw.Draw(img)
        x = 30
        for i, wd in enumerate(widths):
            dr.rectangle([x, bottoms[i] - height, x + wd - 1, bottoms[i] - 1], fill=(20, 20, 40))
            x += wd + (gaps[i] if i < len(gaps) else 0)
        return img

    def feet(img):
        """(x0, x1, foot row) of every column run of ink."""
        a = np.asarray(img.convert("L")) < 100
        cols = np.nonzero(a.any(axis=0))[0]
        runs, start = [], cols[0]
        for p, q in zip(cols, cols[1:]):
            if q - p > 1:
                runs.append((start, p))
                start = q
        runs.append((start, cols[-1]))
        return [(x0, x1, int(np.nonzero(a[:, x0:x1 + 1].any(axis=1))[0][-1]) + 1)
                for x0, x1 in runs]

    text4 = "alpha bravo charlie delta"
    src = block_strip([44, 48, 41, 44], [100, 110, 120, 90], [70, 66, 74])
    out, info = eruku.tidy_line(src, text4)
    f = feet(out)
    check("tidy: words found and re-joined", info["tidied"] and info["words"] == 4
          and len(f) == 4, str(info))
    check("tidy: words at different heights end up on one baseline",
          len({r[2] for r in f}) == 1 and f[0][2] == 44, str([r[2] for r in f]))
    check("tidy: baseline spread reported before and after",
          info["spread_before"] == 7.0 and info["spread_after"] == 0.0, str(info))
    check("tidy: largest shift reported", info["max_shift"] == 4.0, str(info["max_shift"]))
    check("tidy: strip height kept", out.height == src.height)
    gp = [f[i + 1][0] - f[i][1] - 1 for i in range(3)]
    check("tidy: gaps tighten to about one letter height (24 +-10%)",
          all(21 <= g <= 27 for g in gp) and len(set(gp)) > 1, str(gp))
    check("tidy: narrower overall", info["width_after"] < info["width_before"],
          "%d -> %d" % (info["width_before"], info["width_after"]))
    out2, _ = eruku.tidy_line(src, text4)
    check("tidy: deterministic for the same text", np.array_equal(np.asarray(out), np.asarray(out2)))
    out3, _ = eruku.tidy_line(src, text4, xh=17)
    gp3 = [r2[0] - r1[1] - 1 for r1, r2 in zip(feet(out3), feet(out3)[1:])]
    check("tidy: xh sets the spacing", all(14 <= g <= 20 for g in gp3), str(gp3))
    snug = block_strip([44, 44, 44, 44], [100, 110, 120, 90], [70, 12, 70])
    f4 = feet(eruku.tidy_line(snug, text4)[0])
    check("tidy: a gap already tighter than the target is not widened",
          f4[2][0] - f4[1][1] - 1 == 12, str(f4))
    far = block_strip([44, 60, 44, 44], [100, 110, 120, 90], [70, 66, 74])
    farf = feet(eruku.tidy_line(far, text4)[0])
    check("tidy: a shift is clamped to half a letter height",
          farf[1][2] == 60 - 12, str([r[2] for r in farf]))
    tiny = block_strip([44, 44, 44], [100, 6, 120], [70, 70])
    ti = eruku.tidy_line(tiny, "alpha . charlie")
    check("tidy: a word too small to measure stays on the line",
          ti[1]["tidied"] and feet(ti[0])[1][2] == 44, str(feet(ti[0])))
    solo, sinfo = eruku.tidy_line(block_strip([44], [200], []), "alpha")
    check("tidy: a single word is only trimmed",
          sinfo["tidied"] and sinfo["words"] == 1 and solo.width == 200 + 2 * eruku.TIDY_EDGE,
          str(sinfo))

    real_gaps = eruku.find_word_gaps
    eruku.find_word_gaps = lambda strip, text: None
    try:
        same, ninfo = eruku.tidy_line(src, text4)
    finally:
        eruku.find_word_gaps = real_gaps
    check("tidy: no gaps found leaves the strip unchanged",
          same is src and not ninfo["tidied"] and ninfo["reason"], str(ninfo))
    check("tidy: paper colour kept", out.getpixel((2, 2)) == BG
          and out.getpixel((out.width - 2, 60)) == BG, str(out.getpixel((2, 2))))
    al = eruku._strip_alpha(out, out.width, out.height, clean=True)
    a_np = np.asarray(al)
    bgpx = (np.asarray(out) == np.array(BG)).all(axis=2)
    check("clean alpha is zero on the background", int(a_np[bgpx].max()) == 0,
          str(int(a_np[bgpx].max())))
    check("clean alpha keeps the ink", int(a_np.max()) == 255)

    print("\n6g. Pages: one clean row per line, on the same baseline")
    tmpd = Path(tempfile.mkdtemp(dir=str(OUT)))
    old_calib, old_gen = eruku.CALIB_PATH, eruku.generate_line
    eruku.CALIB_PATH = tmpd / "calibration.json"
    sty = tmpd / "style.png"
    Image.new("RGB", (400, 90), (250, 250, 250)).save(sty)
    tall = {"n": 0}

    def fake_line(style_path, gen_text, style_text="", use_cache=True, job=None, carrier=True):
        tall["n"] += 1
        words = gen_text.split()
        k = tall["n"]
        bots = [44 + (k * 3) % 7 + (i * 5 + k) % 3 for i in range(len(words))]   # each row sits differently
        wds = [len(x) * 20 for x in words]
        img = block_strip(bots, wds, [66] * len(words), w=60 + sum(wds) + 66 * len(words))
        return img, {"ok": True, "stopped": None, "seconds": 0.0, "cached": False,
                     "width": img.width, "carrier": False}

    eruku.generate_line = fake_line
    try:
        prof = {"settings": {"ink": "#000000", "paper": "plain", "page": "a4", "x_height": 22}}
        r = eruku.render(prof, "alpha bravo charlie delta echo foxtrot golf hotel india "
                               "juliet kilo lima mike november oscar papa quebec romeo "
                               "sierra tango uniform victor whiskey xray yankee", sty, math=None)
        pg = np.asarray(r["pages"][0].convert("RGB"))
        paper = pg[0, 0]
        off = (pg != paper).any(axis=2)
        check("page: every row was tidied", all(rep["tidy"]["tidied"] for rep in r["reports"]),
              str([rep["tidy"]["reason"] for rep in r["reports"]]))
        ink = (np.asarray(r["pages"][0].convert("L")) < 128)
        ys = np.nonzero(ink.any(axis=1))[0]
        bands, s0 = [], ys[0]
        for p, q in zip(ys, ys[1:]):
            if q - p > 4:
                bands.append((s0, p))
                s0 = q
        bands.append((s0, ys[-1]))
        feet_y = [b[1] for b in bands]
        gaps_y = [b - a for a, b in zip(feet_y, feet_y[1:])]
        check("page: several rows, evenly pitched on their baselines",
              len(bands) >= 2 and max(gaps_y) - min(gaps_y) <= 2,
              "feet %s pitch %s" % (feet_y, gaps_y))
        near = np.asarray(Image.fromarray(off.astype(np.uint8) * 255).filter(
            ImageFilter.MaxFilter(9))) > 0            # ink and 4 px round it
        far = pg[~near]
        check("page: away from the ink every pixel is the paper colour (no tinted boxes)",
              far.size > 0 and bool((far == paper).all()),
              "%d pixels differ" % int((far != paper).any(axis=1).sum()))
    finally:
        eruku.CALIB_PATH, eruku.generate_line = old_calib, old_gen
        shutil.rmtree(tmpd, ignore_errors=True)

    print("\n7. Status reporting")
    st = eruku.status()
    check("status reports backend + hardware",
          set(["installed", "has_token", "space", "ready", "backend", "gpu", "weights_present"]) <= set(st),
          str(st))

    profiles.delete(pid)
    print("\n%s  (%d failed)" % ("ALL PASSED" if not FAILS else "FAILURES: " + ", ".join(FAILS), len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
