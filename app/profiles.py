"""Handwriting profile storage: JSON metadata + one PNG per glyph sample.

Layout:
    data/profiles/<pid>/profile.json
    data/profiles/<pid>/glyphs/u0061/<sample-id>.png     <- 'a'

Character folders are hex-encoded codepoints on purpose: '?', ':', '"', '/' and
'*' are all illegal in Windows filenames, so naming folders after the raw
character would blow up as soon as punctuation was captured.
"""
import json
import os
import re
import statistics
import threading
import time
import uuid

import numpy as np
from PIL import Image

from . import config, glyphs


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def char_dir_name(ch):
    return "u%04x" % ord(ch)


# ------------------------------------------------------------ id validation
# Every id this app generates is lowercase hex cut from a uuid, so that is the
# only shape accepted back. Anything else (".." or a backslash, which Windows
# treats as a separator) is refused before it can reach a path.
_ID_PATTERNS = {
    "profile": re.compile(r"[0-9a-f]{12}"),     # uuid4().hex[:12]
    "scan": re.compile(r"[0-9a-f]{12}"),        # uuid4().hex[:12]
    "sample": re.compile(r"[0-9a-f]{10}"),      # uuid4().hex[:10]
    "style": re.compile(r"[0-9a-f]{10}"),       # uuid4().hex[:10]
    "scan_key": re.compile(r"[0-9]{3}"),        # "%03d" % index
}


class InvalidId(KeyError):
    """An id that this app could never have generated. Reads as 'not found'."""


def check_id(value, kind="profile"):
    """Return `value` if it has the exact shape of a generated id, else raise."""
    if not isinstance(value, str) or not _ID_PATTERNS[kind].fullmatch(value):
        raise InvalidId("invalid %s id" % kind)
    return value


def is_valid_id(value, kind="profile"):
    try:
        check_id(value, kind)
        return True
    except InvalidId:
        return False


# One re-entrant lock per profile: every load -> modify -> save runs inside it,
# so concurrent requests cannot overwrite each other's changes.
_locks = {}
_locks_guard = threading.Lock()


def profile_lock(pid):
    check_id(pid, "profile")
    with _locks_guard:
        lock = _locks.get(pid)
        if lock is None:
            lock = _locks[pid] = threading.RLock()
        return lock


def profile_dir(pid):
    return config.PROFILES_DIR / check_id(pid, "profile")


def glyph_path(pid, ch, sample_id):
    check_id(sample_id, "sample")
    return profile_dir(pid) / "glyphs" / char_dir_name(ch) / f"{sample_id}.png"


def font_path(pid):
    """The uploaded handwriting font for this profile, if any."""
    d = profile_dir(pid)
    for ext in (".ttf", ".otf"):
        p = d / ("handwriting" + ext)
        if p.exists():
            return p
    return None


def save_font(pid, data, filename=""):
    ext = ".otf" if (filename or "").lower().endswith(".otf") else ".ttf"
    d = profile_dir(pid)
    d.mkdir(parents=True, exist_ok=True)
    for old in (d / "handwriting.ttf", d / "handwriting.otf"):
        old.unlink(missing_ok=True)          # only one font per profile
    path = d / ("handwriting" + ext)
    path.write_bytes(data)
    return path


def delete_font(pid):
    gone = False
    for p in (profile_dir(pid) / "handwriting.ttf", profile_dir(pid) / "handwriting.otf"):
        if p.exists():
            p.unlink()
            gone = True
    return gone


def style_dir(pid):
    return profile_dir(pid) / "style"


def style_ref_path(pid, ref_id):
    return style_dir(pid) / ("%s.png" % check_id(ref_id, "style"))


def style_src_path(pid, ref_id):
    """The image as uploaded, kept so it can be viewed and re-cropped."""
    return style_dir(pid) / ("%s_src.png" % check_id(ref_id, "style"))


def _json_path(pid):
    return profile_dir(pid) / "profile.json"


def _write_json(pid, data):
    p = _json_path(pid)
    p.parent.mkdir(parents=True, exist_ok=True)
    # A unique temp name per write, so two writers never share a temp file.
    tmp = p.with_name("profile.%s.tmp" % uuid.uuid4().hex)
    try:
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, p)      # atomic: never leave a half-written profile
    finally:
        tmp.unlink(missing_ok=True)


DEFAULT_SETTINGS = {
    "x_height": 22,          # render size: x-height in output pixels
    "tracking": 0.10,        # gap between letters, in x-height units
    "word_space": 0.55,      # gap between words
    "line_height": 2.9,      # baseline-to-baseline
    "jitter_baseline": 0.05,
    "jitter_rotation": 1.8,  # degrees
    "jitter_scale": 0.05,
    "ink": "#1a2b6d",
    "paper": "plain",
}


SETTINGS_VERSION = 2


def _migrate_settings(data):
    """One-time: the default letter size dropped from 34 to 22 (version 2).

    34 was only ever comfortable because lines used to be shrunk by accident;
    with width calibration it is far too big. A profile that has no
    settings_version and still stores exactly 34 almost certainly never chose
    it, so it gets the new default. Any other value is the user's choice and is
    kept. Every profile is then stamped so this never runs again. Returns True
    if the data changed.
    """
    if data.get("settings_version") == SETTINGS_VERSION:
        return False
    st = data.get("settings")
    if (data.get("settings_version") is None and isinstance(st, dict)
            and st.get("x_height") == 34):
        st["x_height"] = DEFAULT_SETTINGS["x_height"]
    data["settings_version"] = SETTINGS_VERSION
    return True


def create(name):
    pid = uuid.uuid4().hex[:12]
    data = {
        "id": pid,
        "name": (name or "Untitled").strip()[:60] or "Untitled",
        "created": _now(),
        "updated": _now(),
        "settings": dict(DEFAULT_SETTINGS),
        "settings_version": SETTINGS_VERSION,
        "stats": {},
        "chars": {},
        "style_refs": [],
    }
    (profile_dir(pid) / "glyphs").mkdir(parents=True, exist_ok=True)
    _write_json(pid, data)
    return data


def load(pid):
    p = _json_path(pid)
    if not p.exists():
        raise KeyError(pid)
    data = json.loads(p.read_text(encoding="utf-8"))
    data.setdefault("chars", {})
    data.setdefault("style_refs", [])
    migrated = _migrate_settings(data)
    merged = dict(DEFAULT_SETTINGS)
    merged.update(data.get("settings") or {})
    data["settings"] = merged
    if migrated:
        # Re-read under the lock: another writer may have saved since we read,
        # and writing our copy back would undo its change.
        with profile_lock(pid):
            fresh = json.loads(p.read_text(encoding="utf-8"))
            if _migrate_settings(fresh):
                _write_json(pid, fresh)
    return data


def save(data):
    with profile_lock(data["id"]):
        data["updated"] = _now()
        _write_json(data["id"], data)
    return data


def delete(pid):
    import shutil
    with profile_lock(pid):
        d = profile_dir(pid)
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)


def list_all():
    out = []
    for d in sorted(config.PROFILES_DIR.iterdir()) if config.PROFILES_DIR.exists() else []:
        if not (d / "profile.json").exists():
            continue
        try:
            p = load(d.name)
        except Exception:
            continue
        refs = p.get("style_refs") or []
        out.append({
            "id": p["id"],
            "name": p["name"],
            "updated": p.get("updated"),
            "samples": sum(len(v) for v in p["chars"].values()),
            # The list shows style images, so send enough to render a row and
            # to know which reference scores best, without the whole profile.
            "style_refs": [{"id": r["id"], "label": r["label"],
                            "score": (r.get("info") or {}).get("score", 0),
                            "verdict": (r.get("info") or {}).get("verdict")}
                           for r in refs],
            **coverage(p),
        })
    out.sort(key=lambda r: r.get("updated") or "", reverse=True)
    return out


def coverage(profile):
    have = {c for c, v in profile["chars"].items() if v}
    missing = sorted(config.REQUIRED - have)
    return {
        "chars_done": len(have),
        "chars_total": len(config.CHARSET),
        "missing_required": missing,
        "ready": not missing,
    }


def add_sample(pid, ch, mask, baseline_y, unit, source="canvas"):
    """Analyse an ink mask and persist it as a new sample for `ch`."""
    load(pid)                                        # 404 for a missing profile
    m = glyphs.analyse(mask, baseline_y, unit)       # slow, and touches no profile
    if m is None:
        return None
    png = glyphs.mask_to_png_bytes(m.pop("mask"))
    with profile_lock(pid):
        profile = load(pid)
        sample_id = uuid.uuid4().hex[:10]
        path = glyph_path(pid, ch, sample_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(png)
        m.update({"id": sample_id, "source": source, "added": _now()})
        profile["chars"].setdefault(ch, []).append(m)
        recompute_stats(profile)
        save(profile)
    return m


def delete_sample(pid, ch, sample_id):
    check_id(sample_id, "sample")
    with profile_lock(pid):
        profile = load(pid)
        samples = profile["chars"].get(ch, [])
        kept = [s for s in samples if s["id"] != sample_id]
        if len(kept) == len(samples):
            return False
        profile["chars"][ch] = kept
        if not kept:
            profile["chars"].pop(ch, None)
        glyph_path(pid, ch, sample_id).unlink(missing_ok=True)
        recompute_stats(profile)
        save(profile)
        return True


# ------------------------------------------------------- Eruku style refs
def add_style_ref(pid, png_bytes, label="", transcription="", src_bytes=None, info=None):
    """Store a prepared 64px style strip for the Eruku engine.

    The image arrives already normalised (see eruku.prepare_style) so this
    module never has to import the engine -- that would be a circular import.
    """
    with profile_lock(pid):
        profile = load(pid)
        ref_id = uuid.uuid4().hex[:10]
        path = style_ref_path(pid, ref_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(png_bytes)
        if src_bytes:
            style_src_path(pid, ref_id).write_bytes(src_bytes)
        ref = {
            "id": ref_id,
            "label": (label or "Style reference").strip()[:60],
            "transcription": (transcription or "").strip(),
            "added": _now(),
            "has_source": bool(src_bytes),
            "info": info or {},
        }
        profile.setdefault("style_refs", []).append(ref)
        save(profile)
    return ref


def delete_style_ref(pid, ref_id):
    check_id(ref_id, "style")
    with profile_lock(pid):
        profile = load(pid)
        refs = profile.get("style_refs", [])
        kept = [r for r in refs if r["id"] != ref_id]
        if len(kept) == len(refs):
            return False
        profile["style_refs"] = kept
        style_ref_path(pid, ref_id).unlink(missing_ok=True)
        style_src_path(pid, ref_id).unlink(missing_ok=True)
        save(profile)
        return True


def update_style_ref(pid, ref_id, png_bytes=None, info=None, label=None):
    """Swap in a different crop of the same upload, keeping the source file."""
    check_id(ref_id, "style")
    with profile_lock(pid):
        profile = load(pid)
        for r in profile.get("style_refs", []):
            if r["id"] == ref_id:
                if png_bytes:
                    style_ref_path(pid, ref_id).write_bytes(png_bytes)
                if info is not None:
                    # Merge, so a score from the upload survives a re-crop.
                    r["info"] = {**(r.get("info") or {}), **info}
                if label:
                    r["label"] = label.strip()[:60]
                # The thumbnail URL is keyed on this. Without it the browser keeps
                # showing the previous crop and a successful re-pick looks ignored.
                r["updated"] = _now()
                save(profile)
                return r
        return None


def recompute_stats(profile):
    """Profile-level style summary -- this is the 'analysis' the user sees."""
    slants, strokes, widths, ascs, descs = [], [], [], [], []
    for ch, samples in profile["chars"].items():
        for s in samples:
            slants.append(s["slant"])
            strokes.append(s["stroke"])
            if ch.islower() and ch.isalpha():
                widths.append(s["w"])
            ascs.append(s["ascent"])
            descs.append(s["descent"])

    def med(xs):
        return round(float(statistics.median(xs)), 4) if xs else 0.0

    def spread(xs):
        return round(float(statistics.pstdev(xs)), 4) if len(xs) > 1 else 0.0

    profile["stats"] = {
        "slant_deg": med(slants),
        "slant_var": spread(slants),
        "stroke_u": med(strokes),
        "mean_width_u": med(widths),
        "max_ascent_u": round(max(ascs), 3) if ascs else 0.0,
        "max_descent_u": round(max(descs), 3) if descs else 0.0,
        "samples": sum(len(v) for v in profile["chars"].values()),
    }
    return profile["stats"]


def load_glyph_mask(pid, ch, sample_id):
    """Read a stored glyph back as a float mask (alpha channel)."""
    path = glyph_path(pid, ch, sample_id)
    img = Image.open(path).convert("RGBA")
    return np.asarray(img).astype(np.float32)[..., 3] / 255.0
