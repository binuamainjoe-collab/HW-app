/* Handwriting Studio front-end. Vanilla JS -- no build step, no npm. */
"use strict";

/* Must match app/config.py: the canvas and the printed sheet share one
   geometry so glyphs from either source are interchangeable. */
const ASC_F = 0.08, MEAN_F = 0.40, BASE_F = 0.78, DESC_F = 0.97;
const UNIT_F = BASE_F - MEAN_F;

const S = {
  meta: null,
  profiles: [],
  profile: null,     // full active profile
  charIndex: 0,
  strokes: [],       // [[{x,y,p}...], ...] normalised 0..1
  scan: null,
  refChoice: {},    // profile id -> style image the user picked by hand
  lastRender: null,  // what the Generate preview currently shows
};

const $ = (id) => document.getElementById(id);
const el = (tag, cls, txt) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (txt != null) n.textContent = txt;
  return n;
};

function msg(node, text, kind) {
  node.textContent = text || "";
  node.className = "msg" + (kind ? " " + kind : "");
}

const NO_PROFILE = "Create or choose a profile on the Profiles tab first.";
const ERUKU_NEEDS_PHOTO = "Eruku needs one photo of your handwriting first — add it on the Eruku tab.";

/* Run a button's action once at a time and show any failure next to it. */
async function guarded(btn, node, fn) {
  if (btn.disabled) return;
  btn.disabled = true;
  msg(node, "");
  try { await fn(); }
  catch (err) { msg(node, err.message || "Something went wrong. Please try again.", "err"); }
  finally { btn.disabled = false; }
}

/* The style image with the highest score: the one Eruku uses by default. */
function bestRef(refs) {
  let best = null;
  refs.forEach((r) => {
    const s = (r.info || {}).score || 0;
    if (!best || s > ((best.info || {}).score || 0)) best = r;
  });
  return best;
}

/* The style image chosen for generating (the Style box on the Generate tab). */
function currentStyleRef() {
  const refs = (S.profile && S.profile.style_refs) || [];
  const id = $("cStyleRef").value;
  return refs.find((r) => r.id === id) || bestRef(refs);
}

/* Run fn on the picked file, then clear the input so the same file can be
   picked again. */
function onPick(id, fn) {
  $(id).onchange = async (e) => {
    const input = e.target;
    const file = input.files[0];
    try { if (file) await fn(file); }
    finally { input.value = ""; }
  };
}

function apiError(res, body) {
  if (body && typeof body.error === "string" && body.error) return body.error;
  const d = body && body.detail;
  if (typeof d === "string" && d) return d;
  if (Array.isArray(d) || (d && typeof d === "object")) {
    return "Some of the information sent was not valid. Please check it and try again.";
  }
  if (res.status === 404) return "That could not be found. It may have been deleted.";
  if (res.status >= 500) return "Something went wrong inside the app. Please try again, and restart it if this keeps happening.";
  return res.statusText || "That did not work. Please try again.";
}

async function api(path, opts = {}) {
  const o = Object.assign({ headers: {} }, opts);
  if (o.body && !(o.body instanceof FormData)) {
    o.headers["Content-Type"] = "application/json";
    o.body = JSON.stringify(o.body);
  }
  let res;
  try {
    res = await fetch(path, o);
  } catch (e) {
    throw new Error("Cannot reach Handwriting Studio. Check that it is still running and that this device is on the same wifi.");
  }
  const type = res.headers.get("content-type") || "";
  if (!res.ok) {
    let body = null;
    if (type.includes("json")) {
      try { body = await res.json(); } catch (e) { /* use the status text */ }
    }
    throw new Error(apiError(res, body));
  }
  if (type.includes("json")) return res.json();
  return res.blob();
}

/* ----------------------------------------------------------------- tabs */
$("tabs").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  document.querySelectorAll("#tabs button").forEach((x) => x.classList.toggle("active", x === b));
  document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
  $("view-" + b.dataset.view).classList.add("active");
  window.scrollTo(0, 0);
});

/* ------------------------------------------------------------- profiles */
async function loadProfiles(selectId) {
  S.profiles = await api("/api/profiles");
  const sel = $("profileSelect");
  sel.innerHTML = "";
  if (!S.profiles.length) {
    sel.appendChild(el("option", null, "No profiles yet"));
  }
  S.profiles.forEach((p) => {
    const o = el("option", null, p.name);
    o.value = p.id;
    sel.appendChild(o);
  });
  const want = selectId || localStorage.getItem("hwProfile");
  const pick = S.profiles.find((p) => p.id === want) || S.profiles[0];
  if (pick) { sel.value = pick.id; await setProfile(pick.id); }
  else { clearActiveProfile(); }
  renderProfileList();
}

function resetGenerate() {
  msg($("genMsg"), "");
  const box = $("genPreview");
  box.innerHTML = "";
  box.appendChild(el("p", "muted", "Press Generate."));
  S.lastRender = null;
}

/* No active profile: drop it and redraw everything that showed it. */
function clearActiveProfile() {
  const had = !!S.profile;
  S.profile = null;
  if (had) resetGenerate();
  renderStyleRefs();
  syncEngine();
  renderProfileList();
}

async function setProfile(pid) {
  if (!pid) { clearActiveProfile(); return; }
  const prevId = S.profile ? S.profile.id : null;
  const got = await api("/api/profiles/" + encodeURIComponent(pid));
  // Guard the shape: an empty id would redirect to the LIST endpoint and
  // quietly install an array as the active profile, after which every later
  // request goes to /api/profiles/undefined/... with a confusing error.
  if (!got || typeof got !== "object" || !got.id) {
    clearActiveProfile();
    throw new Error("That profile could not be loaded — it may have been deleted.");
  }
  // A different profile means the old message and preview no longer apply.
  if (prevId !== got.id) resetGenerate();
  S.profile = got;
  localStorage.setItem("hwProfile", pid);
  applySettings(S.profile.settings);
  renderStyleRefs();
  syncEngine();
  renderProfileList();
}

/* Reload the active profile from the server and redraw what depends on it. */
async function refreshProfile() {
  if (!S.profile || !S.profile.id) return;
  await setProfile(S.profile.id);
}

$("profileSelect").addEventListener("change", (e) => {
  setProfile(e.target.value).catch((err) => {
    if (S.profile) $("profileSelect").value = S.profile.id;
    alert(err.message);
  });
});

function renderProfileList() {
  const box = $("profileList");
  box.innerHTML = "";
  if (!S.profiles.length) {
    box.appendChild(el("p", "muted", "None yet — create one above."));
    return;
  }
  S.profiles.forEach((p) => {
    const row = el("div", "profile-row" + (S.profile && p.id === S.profile.id ? " current" : ""));
    const left = el("div");
    left.appendChild(el("div", "name", p.name));
    const nRefs = (p.style_refs || []).length;
    left.appendChild(el("div", "muted small",
      nRefs ? `${nRefs} style image${nRefs > 1 ? "s" : ""} — tap to open`
            : "no style images yet — tap to add one"));
    row.appendChild(left);

    const acts = el("div", "row");
    const msgBox = $("profileMsg");
    const use = el("button", null, "Use");
    use.onclick = () => guarded(use, msgBox, async () => {
      $("profileSelect").value = p.id;
      try { await setProfile(p.id); }
      catch (err) {
        if (S.profile) $("profileSelect").value = S.profile.id;
        throw err;
      }
    });
    const ren = el("button", null, "Rename");
    ren.onclick = () => guarded(ren, msgBox, async () => {
      const name = prompt("New name", p.name);
      if (!name || !name.trim()) return;
      await api("/api/profiles/" + p.id, { method: "PATCH", body: { name: name.trim() } });
      await loadProfiles(S.profile ? S.profile.id : p.id);
    });
    const del = el("button", "danger", "Delete");
    del.onclick = () => guarded(del, msgBox, async () => {
      if (!confirm(`Delete "${p.name}" and all its glyphs? This cannot be undone.`)) return;
      await api("/api/profiles/" + p.id, { method: "DELETE" });
      localStorage.removeItem("hwProfile");
      await loadProfiles();
    });
    acts.append(use, ren, del);
    row.appendChild(acts);
    left.style.cursor = "pointer";
    left.onclick = async () => {
      try {
        ppOpen(await api("/api/profiles/" + p.id));
      } catch (err) { msg($("profileMsg"), err.message, "err"); }
    };
    box.appendChild(row);
  });
}

$("createProfile").onclick = () => guarded($("createProfile"), $("createMsg"), async () => {
  const name = $("newProfileName").value.trim() || "Untitled";
  const p = await api("/api/profiles", { method: "POST", body: { name } });
  $("newProfileName").value = "";
  await loadProfiles(p.id);
});


/* -------------------------------------------------- profile detail panel */
let PP_PROFILE = null;

function ppOpen(p) {
  PP_PROFILE = p;
  // Writing started for one profile must never be submitted to another.
  BOARD_STROKES = [];
  boardDrawing = null;
  msg($("boardMsg"), "");
  msg($("ppMsg"), "");
  $("ppName").textContent = p.name;
  $("profilePanel").classList.remove("hidden");
  ppShow("images");
  ppRenderImages();
  sizeBoard();
}

function ppClose() {
  $("profilePanel").classList.add("hidden");
  PP_PROFILE = null;
}
$("ppClose").onclick = ppClose;
$("profilePanel").addEventListener("click", (e) => {
  if (e.target.id === "profilePanel") ppClose();
});

function ppShow(which) {
  document.querySelectorAll("#ppTabs button").forEach((b) =>
    b.classList.toggle("active", b.dataset.pp === which));
  document.querySelectorAll(".pp-view").forEach((v) =>
    v.classList.toggle("active", v.id === "pp-" + which));
  if (which === "board") setTimeout(sizeBoard, 30);
}
$("ppTabs").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (b) ppShow(b.dataset.pp);
});

function ppRenderImages() {
  const box = $("ppImageList");
  box.innerHTML = "";
  const refs = (PP_PROFILE && PP_PROFILE.style_refs) || [];
  if (!refs.length) {
    box.appendChild(el("p", "muted",
      "No style images yet. Upload one on the Eruku tab, or use the Whiteboard."));
    return;
  }
  // Generation starts from the best-scoring image, so mark which one that is.
  const best = bestRef(refs);
  const prof = PP_PROFILE;
  refs.forEach((r) => {
    const info = r.info || {};
    const row = el("div", "style-row" + (r === best ? " best" : ""));
    const img = new Image();
    img.src = `/api/profiles/${prof.id}/style/${r.id}.png?t=${encodeURIComponent(r.updated || r.added || "")}`;
    img.alt = r.label;
    img.style.cursor = r.has_source ? "zoom-in" : "default";
    img.onclick = () => openStyleViewer(r, prof);
    row.appendChild(img);

    const meta = el("div", "meta");
    meta.appendChild(el("b", null, r.label));
    const line = el("div", "muted small");
    line.textContent = (info.from_whiteboard
      ? `whiteboard, ${info.lines_joined || 1} line(s) joined · `
      : "") + `score ${info.score != null ? info.score : "—"}`;
    meta.appendChild(line);
    if (r === best) meta.appendChild(el("div", "best-tag", "used for generating"));
    row.appendChild(meta);

    if (info.verdict) {
      row.appendChild(el("span", "badge " + info.verdict, info.verdict));
    }
    const del = el("button", "danger", "Delete");
    del.onclick = () => guarded(del, $("ppMsg"), async () => {
      await api(`/api/profiles/${prof.id}/style/${r.id}`, { method: "DELETE" });
      PP_PROFILE = await api("/api/profiles/" + prof.id);
      ppRenderImages();
      if (S.profile && S.profile.id === prof.id) await refreshProfile();
    });
    row.appendChild(del);
    box.appendChild(row);
  });
}

/* ------------------------------------------------------------ whiteboard */
/* The board is preset for Eruku: ruled lines set the writing size and the pen
   width is derived from them, so a stroke is never the hairline that renders
   blank. Lines are joined end-to-end on submit, so writing several is better
   than cramming one. */
const board = $("board");
const bctx = board.getContext("2d");
const BOARD_LINES = 4;
let BOARD_STROKES = [];
let boardDrawing = null;

function boardMetrics() {
  const lh = board.height / (BOARD_LINES + 1);
  return { lineHeight: lh, pen: Math.max(3, lh * 0.075) };
}

function sizeBoard() {
  const wrap = board.parentElement;
  const w = wrap.clientWidth || 900;
  if (!w) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  board.width = Math.round(w * dpr);
  board.height = Math.round(w * 0.42 * dpr);
  board.style.height = Math.round(w * 0.42) + "px";
  drawBoard();
}
window.addEventListener("resize", () => { if (PP_PROFILE) sizeBoard(); });

/* Strokes are stored as fractions (0..1) of the board, so a resize or a
   tablet rotation scales the writing instead of shifting or cropping it. */
function paintStrokes(ctx, w, h, pen) {
  ctx.strokeStyle = "#14203c";
  ctx.fillStyle = "#14203c";
  ctx.lineWidth = pen;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  BOARD_STROKES.forEach((st) => {
    if (!st.length) return;
    if (st.length === 1) {
      ctx.beginPath();
      ctx.arc(st[0].x * w, st[0].y * h, pen / 2, 0, 6.29);
      ctx.fill();
      return;
    }
    ctx.beginPath();
    ctx.moveTo(st[0].x * w, st[0].y * h);
    for (let i = 1; i < st.length; i++) ctx.lineTo(st[i].x * w, st[i].y * h);
    ctx.stroke();
  });
}

function drawBoard() {
  const { lineHeight, pen } = boardMetrics();
  bctx.fillStyle = "#ffffff";
  bctx.fillRect(0, 0, board.width, board.height);
  bctx.strokeStyle = "#dbe6f2";
  bctx.lineWidth = 1;
  for (let i = 1; i <= BOARD_LINES; i++) {
    const y = lineHeight * i;
    bctx.beginPath();
    bctx.moveTo(board.width * 0.02, y);
    bctx.lineTo(board.width * 0.98, y);
    bctx.stroke();
  }
  paintStrokes(bctx, board.width, board.height, pen);
}

function boardPoint(e) {
  const r = board.getBoundingClientRect();
  const clamp = (v) => Math.min(1, Math.max(0, v));
  return {
    x: clamp((e.clientX - r.left) / (r.width || 1)),
    y: clamp((e.clientY - r.top) / (r.height || 1)),
  };
}

board.addEventListener("pointerdown", (e) => {
  board.setPointerCapture(e.pointerId);
  boardDrawing = [boardPoint(e)];
  BOARD_STROKES.push(boardDrawing);
  drawBoard();
});
board.addEventListener("pointermove", (e) => {
  if (!boardDrawing) return;
  boardDrawing.push(boardPoint(e));
  drawBoard();
});
["pointerup", "pointercancel", "pointerleave"].forEach((ev) =>
  board.addEventListener(ev, () => { boardDrawing = null; }));

$("boardUndo").onclick = () => { BOARD_STROKES.pop(); drawBoard(); };
$("boardClear").onclick = () => { BOARD_STROKES = []; drawBoard(); msg($("boardMsg"), ""); };

$("boardSubmit").onclick = async () => {
  if (!PP_PROFILE) return;
  const btn = $("boardSubmit");
  if (btn.disabled) return;
  if (!BOARD_STROKES.length) {
    msg($("boardMsg"), "Write something on the board first.", "err");
    return;
  }
  const pid = PP_PROFILE.id;
  // Render the ink WITHOUT the ruled guides, so the rules never become "ink".
  const out = document.createElement("canvas");
  out.width = board.width;
  out.height = board.height;
  const octx = out.getContext("2d");
  octx.fillStyle = "#ffffff";
  octx.fillRect(0, 0, out.width, out.height);
  paintStrokes(octx, out.width, out.height, boardMetrics().pen);

  btn.disabled = true;
  msg($("boardMsg"), "Joining the lines and saving…", "busy");
  try {
    const r = await api(`/api/profiles/${pid}/style/whiteboard`, {
      method: "POST",
      body: { png: out.toDataURL("image/png"), label: "Whiteboard " + new Date().toLocaleDateString() },
    });
    msg($("boardMsg"),
        `Saved — ${r.lines_joined} line(s) joined into one ${r.size[0]}x${r.size[1]} sample, score ${r.score}.`,
        "ok");
    if (PP_PROFILE && PP_PROFILE.id === pid) {
      BOARD_STROKES = [];
      drawBoard();
      PP_PROFILE = await api("/api/profiles/" + pid);
      ppRenderImages();
      ppShow("images");
    }
    if (S.profile && S.profile.id === pid) await refreshProfile();
  } catch (err) {
    msg($("boardMsg"), err.message, "err");
  } finally {
    btn.disabled = false;
  }
};

/* ---------------------------------------------------------------- eruku */
function renderErukuStatus() {
  const box = $("erukuStatus");
  if (!box || !S.meta || !S.meta.eruku) return;
  const e = S.meta.eruku;
  box.innerHTML = "";
  const local = e.backend === "local";
  const tiles = local
    ? [["Backend", "local GPU", "no token, no quota"],
       ["GPU", e.gpu || "none detected", e.vram_gb ? e.vram_gb + " GB VRAM" : "torch " + (e.torch || "?")],
       ["Weights", e.weights_present ? "ready" : "not downloaded", e.weights_present ? "cached locally" : "~3 GB on first use"],
       ["Max pieces of writing", e.max_lines, "per render"]]
    : [["Backend", "hosted Space", e.space],
       ["Client", e.installed ? "installed" : "missing", "gradio_client"],
       ["HF token", e.has_token ? "set" : "not set", e.has_token ? "full quota" : "limited quota"],
       ["Max pieces of writing", e.max_lines, "per render"]];
  tiles.forEach(([k, v, note]) => {
    const st = el("div", "stat");
    st.appendChild(el("b", null, String(v)));
    st.appendChild(el("span", null, k + (note ? " — " + note : "")));
    box.appendChild(st);
  });
  const hint = $("erukuHint");
  if (hint) {
    hint.textContent = local
      ? "Running on your own GPU. No token, no quota, no internet needed once the weights are cached."
      : "Using the hosted model on Hugging Face's GPU, which is metered.";
  }
  if (e.note) msg($("styleMsg"), e.note, e.ready ? "" : "err");
}

function renderStyleRefs() {
  const box = $("styleList");
  if (!box) return;
  box.innerHTML = "";
  const refs = (S.profile && S.profile.style_refs) || [];
  const sel = $("cStyleRef");
  if (sel) sel.innerHTML = "";
  if (!S.profile || !refs.length) {
    box.appendChild(el("p", "muted", S.profile
      ? "None yet. Upload a photo of one handwritten line, or build one from letters you have already captured."
      : NO_PROFILE));
    if (sel) {
      const none = el("option", null, "none");
      none.value = "";
      sel.appendChild(none);
    }
    return;
  }
  // Start from the best-scoring image unless the user picked another by hand.
  const chosen = refs.find((r) => r.id === S.refChoice[S.profile.id]) || bestRef(refs);
  const prof = S.profile;
  refs.forEach((r) => {
    const row = el("div", "style-row");
    const img = new Image();
    img.src = `/api/profiles/${prof.id}/style/${r.id}.png?t=${encodeURIComponent(r.updated || r.added || "")}`;
    img.alt = r.label;
    img.title = "Open the image you uploaded";
    img.style.cursor = r.has_source ? "zoom-in" : "default";
    img.onclick = () => openStyleViewer(r, prof);
    row.appendChild(img);
    const meta = el("div", "meta");
    meta.appendChild(el("b", null, r.label));
    meta.appendChild(el("div", "muted small", r.transcription ? ('"' + r.transcription.slice(0, 60) + '"') : "no transcription"));
    row.appendChild(meta);
    const view = el("button", null, "View / change line");
    view.onclick = () => openStyleViewer(r, prof);
    row.appendChild(view);
    const del = el("button", "danger", "Delete");
    del.onclick = () => guarded(del, $("styleMsg"), async () => {
      await api(`/api/profiles/${prof.id}/style/${r.id}`, { method: "DELETE" });
      await refreshProfile();
    });
    row.appendChild(del);
    box.appendChild(row);
    if (sel) {
      const o = el("option", null, r.label);
      o.value = r.id;
      sel.appendChild(o);
    }
  });
  if (sel) sel.value = chosen.id;
}

$("cStyleRef").addEventListener("change", () => {
  if (S.profile && $("cStyleRef").value) S.refChoice[S.profile.id] = $("cStyleRef").value;
});

async function uploadStyle(file) {
  if (!S.profile || !S.profile.id) { msg($("styleMsg"), NO_PROFILE, "err"); return; }
  msg($("styleMsg"), "Preparing style reference…", "busy");
  try {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("label", file.name.replace(/\.[^.]+$/, "").slice(0, 60));
    const r = await api(`/api/profiles/${S.profile.id}/style`, { method: "POST", body: fd });
    const i = r.info || {};
    const bits = [];
    if (i.inverted) bits.push("inverted light-on-dark writing");
    if (i.lines_found > 1) bits.push(`found ${i.lines_found} lines, used the longest writing (line ${i.line_used})`);
    if (i.skipped_graphics) bits.push(`skipped ${i.skipped_graphics} non-handwriting block(s)`);
    msg($("styleMsg"),
        (r.warning ? r.warning + " " : "") +
        `Added "${r.ref.label}" — ${r.size[0]}x${r.size[1]}px` + (bits.length ? ". " + bits.join("; ") + "." : "."),
        r.warning ? "err" : "ok");
    await refreshProfile();
    try {
      renderAnalysis(await api(`/api/profiles/${S.profile.id}/style/${r.ref.id}/analysis`));
    } catch (_) { /* analysis is advisory; never block the upload */ }
    if (r.warning) openStyleViewer(r.ref, S.profile);
  } catch (err) {
    msg($("styleMsg"), err.message, "err");
  }
}
onPick("styleFile", uploadStyle);
onPick("styleCamera", uploadStyle);






/* ----------------------------------------------------------------- maths */
let MATH_TIMER = null;

const MAX_MATH_EQUATIONS = 400;     // one render; the server refuses more
const PLACEHOLDER_BASE = 0xE000;    // equation i is written as this + i

/* Everything the Generate tab needs to know about the maths in `raw`.
   The server finds the equations, KaTeX checks and measures each one, and
   every good equation is swapped for one private-use character. Returns
     text     what to send as the text
     math     [{display, latex, layout}], entry i belongs to chr(0xE000 + i)
     items    every equation found, with ok/detail, for the panel
     problems anything else worth telling the user (stray $, text too long)
   An equation KaTeX rejects stays in `text` exactly as typed. */
async function prepareGenerateMaths(raw) {
  // The private-use area is ours; anything already there would be mistaken
  // for an equation.
  const clean = String(raw || "").replace(/[\uE000-\uF8FF]/g, "");
  const out = { text: clean, math: [], items: [], problems: [] };
  // \$ in plain text means a dollar sign; the backslash is not written.
  const unescapeDollars = (s) => s.replace(/\\\$/g, "$");
  if (clean.indexOf("$") < 0 && clean.indexOf("\\") < 0) return out;
  if (typeof katex === "undefined" || typeof extractKatexGlyphs === "undefined") {
    throw new Error("The equation checker has not loaded. Reload the page and try again.");
  }
  const r = await api("/api/math/scan", {
    method: "POST",
    body: { text: clean, previews: false, engine: "katex" },
  });
  (r.problems || []).forEach((p) => {
    if (p.kind === "too_long") throw new Error(p.detail);
    if (p.kind !== "empty") out.problems.push(p);
  });
  const segs = (r.segments || []).filter((sg) => sg.latex);
  if (segs.length > MAX_MATH_EQUATIONS) {
    throw new Error(`This text has ${segs.length} equations; one render can hold at most `
      + `${MAX_MATH_EQUATIONS}. Please split the text into parts.`);
  }
  // Scan offsets count code points; JavaScript strings count UTF-16 units.
  const cps = Array.from(clean);
  const parts = [];
  let last = 0;
  for (const sg of segs) {
    parts.push(unescapeDollars(cps.slice(last, sg.start).join("")));
    const item = { latex: sg.latex, display: !!sg.display, ok: false, detail: "" };
    const v = katexCheck(sg.latex, sg.display);
    if (!v.ok) {
      item.detail = v.detail;
    } else {
      try {
        const layout = extractKatexGlyphs(sg.latex, sg.display);
        item.ok = true;
        parts.push(String.fromCodePoint(PLACEHOLDER_BASE + out.math.length));
        out.math.push({ display: item.display, latex: sg.latex, layout });
      } catch (e) {
        item.detail = String((e && e.message) || e);
      }
    }
    if (!item.ok) parts.push(cps.slice(sg.start, sg.end).join(""));
    out.items.push(item);
    last = sg.end;
  }
  parts.push(unescapeDollars(cps.slice(last).join("")));
  out.text = parts.join("");
  return out;
}

function renderMathReport(r) {
  const panel = $("mathPanel");
  const items = (r && r.items) || [];
  const extra = (r && r.problems) || [];
  if (!items.length && !extra.length) { panel.classList.add("hidden"); return; }
  panel.classList.remove("hidden");
  const broken = items.filter((it) => !it.ok);
  const bad = broken.length > 0 || extra.length > 0;
  const nDisplay = items.filter((it) => it.display).length;
  const badge = $("mathVerdict");
  badge.textContent = bad ? "check equations" : "equations ok";
  badge.className = "an-badge " + (bad ? "warn" : "pass");
  $("mathSummary").textContent = items.length
    ? `${items.length} equation${items.length > 1 ? "s" : ""} found `
      + `(${nDisplay} display, ${items.length - nDisplay} inline)`
      + (broken.length ? ` — ${broken.length} will be written as plain text.`
                       : ", all understood.")
    : "Something looks wrong with the equations.";

  const probs = $("mathProblems");
  probs.innerHTML = "";
  broken.forEach((it) => {
    const li = el("div", "fail");
    li.textContent = `This equation has a mistake and will be written out as plain text: `
      + `${it.latex} (${it.detail})`;
    probs.appendChild(li);
  });
  extra.forEach((p) => {
    const li = el("div", "warn");
    li.textContent = `${p.where ? p.where + ": " : ""}${p.detail}`;
    probs.appendChild(li);
  });

  const box = $("mathPreviews");
  box.innerHTML = "";
  items.forEach((it) => {
    const row = el("div", "math-row" + (it.ok ? "" : " bad"));
    row.appendChild(el("span", "pill", it.display ? "display" : "inline"));
    row.appendChild(el("code", null, it.latex));
    row.appendChild(el("span", "small", it.ok ? "understood" : "has a mistake"));
    box.appendChild(row);
  });
}

let MATH_SCAN_SEQ = 0;
async function scanMaths() {
  const text = $("genText").value || "";
  const seq = ++MATH_SCAN_SEQ;
  // Only bother the server when the text could contain LaTeX at all.
  if (text.indexOf("$") < 0 && text.indexOf("\\") < 0) {
    $("mathPanel").classList.add("hidden");
    return;
  }
  try {
    const r = await prepareGenerateMaths(text);
    if (seq === MATH_SCAN_SEQ) renderMathReport(r);   // a newer keystroke wins
  } catch (err) {
    // The pre-flight must never block typing, but a limit is worth saying.
    if (seq === MATH_SCAN_SEQ) {
      renderMathReport({ items: [], problems: [{ detail: err.message }] });
    }
  }
}

$("genText").addEventListener("input", () => {
  clearTimeout(MATH_TIMER);
  MATH_TIMER = setTimeout(scanMaths, 500);
});

/* --------------------------------------------------- document import */
async function importDocument(file) {
  $("importMsg").textContent = "Reading " + file.name + "…";
  try {
    const fd = new FormData();
    fd.append("file", file);
    const r = await api("/api/import", { method: "POST", body: fd });
    $("genText").value = r.text;
    scanMaths();
    $("importMsg").textContent =
      `${r.words.toLocaleString()} words, ${r.chars.toLocaleString()} characters from ${r.kind}`
      + (r.truncated ? ` — truncated at the ${r.limit.toLocaleString()} character limit` : "");
  } catch (err) {
    $("importMsg").textContent = err.message;
  }
}
onPick("importFile", importDocument);

/* ------------------------------------------------------------- analyser */
function fmt(id, v) {
  if (v == null) return "—";
  if (id === "ink" || id === "coverage") return v.toFixed(3);
  if (id === "contrast" || id === "source_h") return Math.round(v) + "px";
  if (id === "aspect") return v.toFixed(1) + ":1";
  return v.toFixed(1) + "px";
}

function renderAnalysis(a) {
  $("anOut").classList.remove("hidden");
  const badge = $("anVerdict");
  badge.textContent = a.verdict;
  badge.className = "an-badge " + a.verdict;
  $("anSummary").textContent = a.summary;
  $("anStrip").src = a.strip;

  const rows = $("anRows");
  rows.innerHTML = "";
  a.checks.forEach((c) => {
    const tr = el("tr", c.verdict === "pass" ? "" : c.verdict);
    const name = el("td");
    name.appendChild(el("span", "an-dot " + c.verdict));
    name.appendChild(document.createTextNode(c.label));
    if (c.basis) {
      const b = el("span", "an-basis " + c.basis, c.basis === "measured" ? "measured" : "estimate");
      b.title = c.basis === "measured"
        ? "Threshold calibrated against real renders that failed on one side and worked on the other."
        : "No failing sample was observed for this check — the threshold is an informed guess, not a proven boundary.";
      name.appendChild(b);
    }
    tr.appendChild(name);
    const was = el("td", "num was", fmt(c.id, c.raw));
    was.title = c.why;
    tr.appendChild(was);
    tr.appendChild(el("td", "num", c.corrected ? fmt(c.id, c.value) : "—"));
    tr.appendChild(el("td", "num", "≥ " + fmt(c.id, c.good)));
    tr.appendChild(el("td", "an-fix", c.verdict === "pass" ? "" : c.fix));
    rows.appendChild(tr);
  });

  const f = $("anFindings");
  f.innerHTML = "";
  (a.findings || []).forEach((x) => f.appendChild(el("li", x.kind, x.text)));
}

function renderFix(f) {
  $("anOut").classList.remove("hidden");
  const badge = $("anVerdict");
  const v = f.verified;
  const verdict = v ? v.outcome : (f.meets_checklist ? "pass" : "fail");
  badge.textContent = v ? ("render: " + v.outcome) : (f.meets_checklist ? "meets checklist" : "still failing");
  badge.className = "an-badge " + ({ clean: "pass", faint: "warn", blank: "fail",
                                     error: "fail", pass: "pass", fail: "fail" }[verdict] || "");
  $("anSummary").textContent = f.handwriting_altered
    ? "Fixed, but stroke weight was changed — the writing is not exactly as you wrote it."
    : (f.steps.length
       ? "Fixed using framing and tone only — every stroke is exactly as you wrote it."
       : "Nothing needed changing.");
  $("anStrip").src = f.strip;

  const rows = $("anRows");
  rows.innerHTML = "";
  [["Ink mass", "ink_mass"], ["Ink darkness", "darkness"], ["Line length", "aspect"],
   ["Ink spread", "coverage"], ["Stroke thickness", "thickness"]].forEach(([label, k]) => {
    const tr = el("tr");
    tr.appendChild(el("td", null, label));
    tr.appendChild(el("td", "num was", String(f.before[k])));
    tr.appendChild(el("td", "num", String(f.after[k])));
    tr.appendChild(el("td", "num", ""));
    tr.appendChild(el("td", "an-fix", ""));
    rows.appendChild(tr);
  });

  const list = $("anFindings");
  list.innerHTML = "";
  const ul = el("ul", "fix-steps");
  f.steps.forEach((st) => {
    const li = el("li", st.changes_handwriting ? "alters" : "");
    li.appendChild(el("b", null, st.label));
    if (st.changes_handwriting) li.appendChild(el("span", "tag", "alters writing"));
    li.appendChild(el("span", "d", st.detail));
    li.appendChild(el("span", "m",
      `ink mass ${st.mass[0]} → ${st.mass[1]} · darkness ${st.darkness[0]} → ${st.darkness[1]} · length ${st.aspect[0]} → ${st.aspect[1]}`));
    ul.appendChild(li);
  });
  list.appendChild(ul);
  f.remaining.forEach((r) => list.appendChild(el("li", "fail", r.label + " — " + r.reason)));
  if (v) {
    const p = el("div", "verdict-line");
    p.appendChild(document.createTextNode("Test render came back "));
    p.appendChild(el("b", v.outcome, v.outcome));
    if (v.outcome !== "error") {
      p.appendChild(document.createTextNode(
        ` (ink ${v.ink}, darkest pixel ${v.darkest}, ${v.seconds}s). `
        + (v.outcome === "clean" ? "This style works."
           : v.outcome === "faint" ? "Readable but light — a heavier or longer sample would be better."
           : "This style will not render usably as it is.")));
    } else {
      p.appendChild(document.createTextNode(" — " + v.error));
    }
    list.appendChild(p);
  }
}

$("anFix").onclick = async () => {
  const btn = $("anFix");
  if (btn.disabled) return;
  const ref = currentStyleRef();
  if (!S.profile || !ref) { msg($("anMsg"), "No style reference saved yet — upload one first.", "err"); return; }
  const pid = S.profile.id;
  const url = `/api/profiles/${pid}/style/${ref.id}/autofix`;
  const verify = $("anVerify").checked;
  const allow = $("anWeight").checked;
  btn.disabled = true;
  try {
    msg($("anMsg"), verify ? "Fixing, then spending one render to check it…" : "Fixing…", "busy");
    // First only show what would change; nothing is saved yet.
    const f = await api(url, { method: "POST", body: { allow_weight_change: allow, verify, apply: false } });
    renderFix(f);
    if (!f.steps.length) {
      msg($("anMsg"), `Nothing needed changing in "${ref.label}" — it was left as it is.`, "ok");
      return;
    }
    msg($("anMsg"), "Here is what would change. Nothing has been saved yet.", "busy");
    // Let the preview paint before the question appears over it.
    await new Promise((done) => setTimeout(done, 80));
    const warn = f.handwriting_altered
      ? " This also changes the stroke weight, so the writing will not be exactly as you wrote it." : "";
    if (!confirm(`Replace "${ref.label}" with the fixed version shown on the page?${warn} The old version cannot be brought back.`)) {
      msg($("anMsg"), "Nothing was saved. The reference was left as it is.", "ok");
      return;
    }
    msg($("anMsg"), "Saving the repaired reference…", "busy");
    const g = await api(url, { method: "POST", body: { allow_weight_change: allow, verify: false, apply: true } });
    await refreshProfile();
    msg($("anMsg"), g.applied ? `Saved the repaired version of "${ref.label}".` : "Nothing was saved.", g.applied ? "ok" : "err");
  } catch (err) {
    msg($("anMsg"), err.message, "err");
  } finally {
    btn.disabled = false;
  }
};

async function analyseUpload(file) {
  msg($("anMsg"), "Analysing…", "busy");
  try {
    const fd = new FormData();
    fd.append("file", file);
    const a = await api("/api/eruku/analyse", { method: "POST", body: fd });
    renderAnalysis(a);
    msg($("anMsg"), `Analysed "${file.name}" — nothing was saved.`, a.verdict === "fail" ? "err" : "ok");
  } catch (err) {
    msg($("anMsg"), err.message, "err");
  }
}
onPick("anFile", analyseUpload);

$("anStored").onclick = async () => {
  const ref = currentStyleRef();
  if (!S.profile || !ref) { msg($("anMsg"), "No style reference saved yet — upload one first.", "err"); return; }
  msg($("anMsg"), "Analysing the saved reference…", "busy");
  try {
    const a = await api(`/api/profiles/${S.profile.id}/style/${ref.id}/analysis`);
    renderAnalysis(a);
    msg($("anMsg"), `Analysed "${ref.label}".`, a.verdict === "fail" ? "err" : "ok");
  } catch (err) {
    msg($("anMsg"), err.message, "err");
  }
};

/* ------------------------------------------------ style reference viewer */
let SV_REF = null;
let SV_PROFILE = null;   // the profile the open image belongs to

function svClose() { $("styleViewer").classList.add("hidden"); SV_REF = null; SV_PROFILE = null; }
$("svClose").onclick = svClose;
$("styleViewer").addEventListener("click", (e) => { if (e.target.id === "styleViewer") svClose(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") svClose(); });

function svDrawBoxes(info) {
  const wrap = $("svBoxes"), img = $("svImg");
  wrap.innerHTML = "";
  const cands = (info && info.candidates) || [];
  const nat = (info && info.source_size) || [img.naturalWidth, img.naturalHeight];
  if (!img.clientWidth || !nat[0]) return;
  const sx = img.clientWidth / nat[0], sy = img.clientHeight / nat[1];
  cands.forEach((c) => {
    const [x0, y0, x1, y1] = c.box;
    const b = el("div", "sv-box" + (c.looks_like_writing ? "" : " notext")
                 + ((info.line_used === c.index + 1) ? " chosen" : ""));
    b.style.left = (x0 * sx) + "px";
    b.style.top = (y0 * sy) + "px";
    b.style.width = Math.max(6, (x1 - x0) * sx) + "px";
    b.style.height = Math.max(6, (y1 - y0) * sy) + "px";
    b.title = c.looks_like_writing ? "Use this line" : "Not handwriting — probably a picture";
    b.appendChild(el("span", null, String(c.index + 1)));
    b.onclick = () => svPick(c.index);
    wrap.appendChild(b);
  });
}

function svRender(ref) {
  const info = ref.info || {};
  const pid = SV_PROFILE.id;
  const img = $("svImg");
  msg($("svMsg"), "");
  $("svTitle").textContent = ref.label;
  $("svStrip").src = `/api/profiles/${pid}/style/${ref.id}.png?t=${Date.now()}`;
  $("svLines").innerHTML = "";
  $("svBoxes").innerHTML = "";

  if (!ref.has_source) {
    img.onload = null;
    img.removeAttribute("src");
    img.classList.add("hidden");
    $("svHint").textContent = "";
    msg($("svMsg"),
        "The original photo was not kept for this image, so it cannot be shown or re-cropped. "
        + "Upload the photo again to see it and choose a different line.", "err");
    return;
  }
  img.classList.remove("hidden");

  const bits = [];
  if (info.inverted) bits.push("light writing on dark paper, inverted");
  if (info.lines_found) bits.push(`${info.lines_found} block(s) detected`);
  if (info.skipped_graphics) bits.push(`${info.skipped_graphics} looked like pictures, not writing`);
  $("svHint").textContent = bits.join(" · ") +
    (info.candidates && info.candidates.length > 1
      ? " — click a box or a button below to use a different line." : "");

  const rowBox = $("svLines");
  ((info.candidates) || []).forEach((c) => {
    const b = el("button", info.line_used === c.index + 1 ? "primary" : null,
                 `Line ${c.index + 1}${c.looks_like_writing ? "" : " (picture?)"}`);
    b.onclick = () => svPick(c.index);
    rowBox.appendChild(b);
  });

  img.onload = () => svDrawBoxes(info);
  img.src = `/api/profiles/${pid}/style/${ref.id}/source.png?t=${Date.now()}`;
  if (img.complete) svDrawBoxes(info);
}

async function svPick(index) {
  if (!SV_REF || !SV_PROFILE) return;
  const prof = SV_PROFILE;
  try {
    const r = await api(`/api/profiles/${prof.id}/style/${SV_REF.id}/line`,
                        { method: "POST", body: { index } });
    if (SV_PROFILE === prof) { SV_REF = r.ref; svRender(r.ref); }
    // Keep both the profile panel and the active profile in step.
    if (PP_PROFILE && PP_PROFILE.id === prof.id) {
      PP_PROFILE = await api("/api/profiles/" + prof.id);
      ppRenderImages();
    }
    if (S.profile && S.profile.id === prof.id) await refreshProfile();
  } catch (err) {
    msg($("svMsg"), err.message, "err");
  }
}

function openStyleViewer(ref, profile) {
  const prof = profile || S.profile;
  if (!prof) return;
  SV_REF = ref;
  SV_PROFILE = prof;
  $("styleViewer").classList.remove("hidden");
  svRender(ref);
}
window.addEventListener("resize", () => { if (SV_REF) svDrawBoxes(SV_REF.info || {}); });

/* --------------------------------------------- eruku live progress animation */
const EA_STAGES = {
  load:     { on: ["ea-style", "ea-text"],
              text: "Loading the model onto your GPU — only happens once per run." },
  generate: { on: ["ea-style", "ea-text", "ea-enc", "ea-t5"], flowing: true,
              text: "Reading your handwriting into style latents, then writing one latent slice at a time." },
  compose:  { on: ["ea-dec", "ea-eog"],
              text: "EOG reached — decoding the latents into an image and laying out the page." },
  done:      { on: ["ea-dec"], text: "Finished." },
  cancelled: { on: [], text: "Stopped. Keeping the pieces of writing that finished." },
};
let EA_TIMER = null;
let EA_JOB = null;

function eaSet(stage, p) {
  const box = $("erukuAnim");
  const spec = EA_STAGES[stage] || EA_STAGES.generate;
  ["ea-style","ea-text","ea-enc","ea-t5","ea-dec","ea-eog"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.classList.toggle("on", spec.on.includes(id));
  });
  box.classList.toggle("flowing", !!spec.flowing);

  const total = p.total || 0, done = p.done || 0;
  $("eaCount").textContent = total
    ? `line ${Math.min(done + (stage === "generate" ? 1 : 0), total)} of ${total} · ${p.elapsed || 0}s`
    : `${p.elapsed || 0}s`;
  $("eaFill").style.width = total ? `${Math.round(100 * done / total)}%` : "8%";
  // Once Stop is pressed, the poller must not talk over the stopping message.
  if (box.classList.contains("ea-stopping") && stage !== "cancelled") return;
  let cap = spec.text;
  if (stage === "generate" && p.line) cap += ` — “${p.line.slice(0, 46)}”`;
  if (p.cached) cap = "Reusing a cached line — no GPU work needed.";
  $("eaCaption").textContent = cap;
}

function eaStart(job) {
  const box = $("erukuAnim");
  EA_JOB = job;
  box.classList.remove("hidden");
  box.classList.remove("ea-stopping");
  $("eaStop").disabled = false;
  $("eaStop").textContent = "Stop";
  eaSet("load", {});
  clearInterval(EA_TIMER);
  EA_TIMER = setInterval(async () => {
    try {
      const p = await api(`/api/eruku/progress/${job}`);
      if (p && p.stage) eaSet(p.stage, p);
    } catch (_) { /* polling must never break the render */ }
  }, 600);
}

function eaStop() {
  clearInterval(EA_TIMER);
  EA_TIMER = null;
  EA_JOB = null;
  $("erukuAnim").classList.add("hidden");
  $("erukuAnim").classList.remove("flowing", "ea-stopping");
}

/* Stop asks the server to stop after the line currently in flight. That line
   is one uninterruptible call inside the model, so the button reports the
   real behaviour instead of pretending it halts instantly. */
$("eaStop").onclick = async () => {
  if (!EA_JOB) return;
  const btn = $("eaStop");
  btn.disabled = true;
  btn.textContent = "Stopping…";
  $("erukuAnim").classList.add("ea-stopping");
  $("eaCaption").textContent = "Stopping after the line being written finishes — "
    + "lines already generated will still be shown.";
  try {
    await api(`/api/eruku/cancel/${EA_JOB}`, { method: "POST" });
  } catch (err) {
    btn.disabled = false;
    btn.textContent = "Stop";
    $("eaCaption").textContent = "Could not stop: " + err.message;
  }
};

/* ------------------------------------------------------------- generate */
const CTRLS = {
  x_height: ["cSize", "oSize", (v) => v + " px"],
  tracking: ["cTrack", "oTrack", (v) => (+v).toFixed(2)],
  word_space: ["cWord", "oWord", (v) => (+v).toFixed(2)],
  line_height: ["cLine", "oLine", (v) => (+v).toFixed(1)],
  jitter_baseline: ["cJb", "oJb", (v) => (+v).toFixed(2)],
  jitter_rotation: ["cJr", "oJr", (v) => (+v).toFixed(1) + "°"],
  jitter_scale: ["cJs", "oJs", (v) => (+v).toFixed(2)],
};

function syncOutputs() {
  Object.values(CTRLS).forEach(([inId, outId, fmt]) => {
    if (outId) $(outId).textContent = fmt($(inId).value);
  });
}
Object.values(CTRLS).forEach(([inId]) => $(inId).addEventListener("input", syncOutputs));

function applySettings(st) {
  if (!st) return;
  Object.entries(CTRLS).forEach(([key, [inId]]) => {
    if (st[key] != null) $(inId).value = st[key];
  });
  if (st.ink) $("cInk").value = st.ink;
  if (st.paper) $("cPaper").value = st.paper;
  if (st.page) $("cPage").value = st.page;
  syncOutputs();
}

function genOpts(format) {
  const o = { text: $("genText").value, format, save_settings: $("cSave").checked };
  o.engine = $("cEngine").value;
  if (o.engine === "eruku") o.job = "j" + Math.random().toString(36).slice(2, 12);
  if (o.engine === "eruku") {
    o.style_ref = $("cStyleRef").value || null;
    o.use_transcription = $("cTranscript").checked;
  }
  Object.entries(CTRLS).forEach(([key, [inId]]) => { o[key] = +$(inId).value; });
  o.ink = $("cInk").value;
  o.paper = $("cPaper").value;
  o.page = $("cPage").value;
  o.width = 1100;
  o.seed = S.seed == null ? 1 : S.seed;
  o.math_font = $("mathFont").value || "";
  o.math_use_profile = $("mathHand").checked;
  return o;
}

/* The request body: the options with the equations swapped for placeholders.
   `opts` keeps the typed text, so "is the preview still current" checks do
   not depend on how the maths was cut up. */
function withMaths(opts, prep) {
  return Object.assign({}, opts, { text: prep.text, math: prep.math });
}

function mathNote(prep) {
  const n = prep.items.filter((it) => !it.ok).length;
  return n ? ` · ${n} equation${n > 1 ? "s" : ""} had a mistake and ${n > 1 ? "were" : "was"} written as plain text` : "";
}

/* Only one render at a time: a second GPU job would make Stop cancel the
   wrong one and hide the other's progress panel. */
let RENDERING = false;
function setRenderBusy(busy) {
  RENDERING = busy;
  ["btnGenerate", "btnShuffle", "btnPng", "btnPdf"].forEach((id) => { $(id).disabled = busy; });
}

/* Everything that changes what a render looks like, for "is the preview
   still current" checks. */
function renderSig(opts) {
  return JSON.stringify(Object.assign({}, opts, { job: undefined, format: undefined, save_settings: undefined }));
}

async function generate() {
  if (RENDERING) return;
  if (!S.profile) { msg($("genMsg"), NO_PROFILE, "err"); return; }
  const pid = S.profile.id;
  setRenderBusy(true);
  try {
    const opts = genOpts("json");
    const prep = await prepareGenerateMaths(opts.text);
    if (opts.engine === "eruku") {
      msg($("genMsg"), "Generating with Eruku…", "busy");
      eaStart(opts.job);
    } else {
      msg($("genMsg"), "Rendering…", "busy");
    }
    const r = await api(`/api/profiles/${pid}/render`, { method: "POST", body: withMaths(opts, prep) });
    // The profile was switched while this was rendering: drop the result.
    if (!S.profile || S.profile.id !== pid) return;
    const box = $("genPreview");
    box.innerHTML = "";
    r.previews.forEach((src) => { const i = new Image(); i.src = src; box.appendChild(i); });
    S.lastRender = { pid, sig: renderSig(opts), previews: r.previews.slice(), pageCount: r.page_count };
    const rowWord = r.engine === "eruku" ? "row" : "line";
    let note = `${r.lines} ${rowWord}${r.lines === 1 ? "" : "s"} on ${r.page_count} page${r.page_count > 1 ? "s" : ""}`;
    if (r.page_count > r.previews.length) note += ` (showing first ${r.previews.length})`;
    let bad = false;
    if (r.engine === "eruku") {
      note += ` · ${r.seconds}s`;
      if (r.cached_lines) note += ` (${r.cached_lines} of ${r.units_done} pieces of writing were reused from memory)`;
      const notWritten = () => ` ${r.words_dropped} more word${r.words_dropped === 1 ? "" : "s"}`
        + ` and ${r.equations_dropped} equation${r.equations_dropped === 1 ? "" : "s"} were not written.`;
      if (r.cancelled) {
        note += ` · you pressed Stop, so the page stops after ${r.words_placed} words;` + notWritten();
        bad = true;
      }
      if (r.truncated) {
        note += ` · the page stops after ${r.words_placed} words because one render has a limit;`
             + notWritten() + ` Split the text into smaller parts.`;
        bad = true;
      }
      if (r.whole_units) {
        note += ` · ${r.whole_units} piece(s) of writing could not be split into words, so an equation inside`
             + ` ${r.whole_units === 1 ? "it was" : "them was"} placed after the piece instead of inside it. Check the page.`;
        bad = true;
      }
      if (r.failed_lines) {
        const reps = (r.reports || []).filter((x) => !x.ok && !x.run);
        const uncut = reps.filter((x) => x.reason === "uncut");
        const isStopped = (x) => x.stopped === "token_cap" || x.stopped === "time_limit";
        const stopped = reps.filter(isStopped);
        const other = reps.filter((x) => !isStopped(x) && x.reason !== "uncut");
        if (uncut.length) {
          note += ` · ${uncut.length} piece(s) of writing came out fine but could not be placed on the page,`
               + ` so they were left blank. Try rewording them.`;
        }
        if (stopped.length) {
          note += ` · ${stopped.length} piece(s) of writing were left blank because the model could not finish`
               + ` writing them${stopped.some((x) => x.stopped === "time_limit") ? " in time" : ""}.`
               + ` Try rewording that text, or make it a bit longer.`;
        }
        if (other.length) {
          const why = other.map((x) =>
            x.smeared ? "came out as an unreadable smear"
            : x.px_per_char > 40 ? "ran far past the text"
            : x.ink < 0.01 ? "came out blank" : "was cut short");
          note += ` · ${other.length} piece(s) of writing rejected: ${[...new Set(why)].join(", ")}.`
               + ` Usually the style reference — check the strip on the Eruku tab is one clear line of your handwriting.`;
        }
        bad = true;
      }
    } else {
      if (r.substituted.length) note += ` · substituted from other case: ${r.substituted.join(" ")}`;
      if (r.missing.length) { note += ` · not in profile, skipped: ${r.missing.join(" ")}`; bad = true; }
    }
    const mn = mathNote(prep);
    if (mn) { note += mn; bad = true; }
    msg($("genMsg"), note, bad ? "err" : "ok");
  } catch (err) {
    msg($("genMsg"), err.message, "err");
  } finally {
    eaStop();
    setRenderBusy(false);
  }
}

function syncEngine() {
  $("erukuRow").classList.toggle("hidden", $("cEngine").value !== "eruku");
  const refs = (S.profile && S.profile.style_refs) || [];
  const warn = !S.profile ? NO_PROFILE
    : ($("cEngine").value === "eruku" && !refs.length ? ERUKU_NEEDS_PHOTO : "");
  const box = $("genMsg");
  if (warn) msg(box, warn, "err");
  // Clear our own warning once it no longer applies, but nothing else.
  else if (box.textContent === NO_PROFILE || box.textContent === ERUKU_NEEDS_PHOTO) msg(box, "");
}
$("cEngine").addEventListener("change", syncEngine);

$("btnGenerate").onclick = generate;
$("btnShuffle").onclick = () => {
  if (RENDERING) return;
  S.seed = Math.floor(Math.random() * 1e6);
  generate();
};

function saveUrl(url, filename) {
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
}

/* PNG: save the pages already shown in the preview, with no new render. */
function downloadPng() {
  if (RENDERING) return;
  if (!S.profile) { msg($("genMsg"), NO_PROFILE, "err"); return; }
  const last = S.lastRender;
  if (!last || last.pid !== S.profile.id || !last.previews.length) {
    msg($("genMsg"), "Nothing to save yet. Press Generate first, then download.", "err");
    return;
  }
  if (last.sig !== renderSig(genOpts("png"))) {
    msg($("genMsg"), "The text or settings have changed since the preview was made. Press Generate again, then download.", "err");
    return;
  }
  const n = last.previews.length;
  if (last.pageCount > n) {
    msg($("genMsg"), `The preview only shows the first ${n} of ${last.pageCount} pages. Use Download PDF to get every page.`, "err");
    return;
  }
  const names = last.previews.map((_, i) =>
    n === 1 ? "handwriting.png" : `handwriting-page-${i + 1}-of-${n}.png`);
  // Spaced out a little so the browser does not drop the later files.
  last.previews.forEach((src, i) => setTimeout(() => saveUrl(src, names[i]), i * 300));
  msg($("genMsg"), n === 1
    ? "Saved 1 file: handwriting.png."
    : `Saved ${n} files, one per page: ${names[0]} to ${names[n - 1]}. If your browser asks, allow multiple downloads.`, "ok");
}

/* PDF: built by the server, with the same progress panel and Stop button. */
async function downloadPdf() {
  if (RENDERING) return;
  if (!S.profile) { msg($("genMsg"), NO_PROFILE, "err"); return; }
  const pid = S.profile.id;
  setRenderBusy(true);
  try {
    const opts = genOpts("pdf");
    const prep = await prepareGenerateMaths(opts.text);
    if (opts.engine === "eruku") {
      msg($("genMsg"), "Preparing the PDF with Eruku…", "busy");
      eaStart(opts.job);
    } else {
      msg($("genMsg"), "Preparing the PDF…", "busy");
    }
    const blob = await api(`/api/profiles/${pid}/render`, { method: "POST", body: withMaths(opts, prep) });
    const url = URL.createObjectURL(blob);
    saveUrl(url, "handwriting.pdf");
    setTimeout(() => URL.revokeObjectURL(url), 30000);
    const mn = mathNote(prep);
    msg($("genMsg"), "Saved 1 file: handwriting.pdf." + mn, mn ? "err" : "ok");
  } catch (err) {
    msg($("genMsg"), err.message, "err");
  } finally {
    eaStop();
    setRenderBusy(false);
  }
}
$("btnPng").onclick = downloadPng;
$("btnPdf").onclick = downloadPdf;


/* ------------------------------------------------------------- math tab */
/* A dedicated place to paste a chat-bot answer and see exactly how every
   equation will be drawn, before a page is generated. */
function renderMathInto(r, ids) {
  const out = $(ids.out);
  if (!r || !r.count) {
    out.classList.add("hidden");
    msg($(ids.msg), "No equations found — nothing to check.", "");
    return;
  }
  out.classList.remove("hidden");
  const bad = r.problems.length > 0;
  const badge = $(ids.verdict);
  badge.textContent = bad ? "check these" : "all understood";
  badge.className = "an-badge " + (bad ? "warn" : "pass");
  $(ids.summary).textContent =
    `${r.count} equation${r.count > 1 ? "s" : ""} (${r.display_count} display, `
    + `${r.inline_count} inline)`
    + (bad ? " — problems listed below." : ", every symbol recognised.");

  const probs = $(ids.problems);
  probs.innerHTML = "";
  r.problems.forEach((p) => {
    const li = el("div", p.kind === "unsupported" ? "warn" : "fail");
    li.textContent = `${p.where}: ${p.detail}`;
    probs.appendChild(li);
  });

  const box = $(ids.previews);
  box.innerHTML = "";
  (r.segments || []).forEach((sg) => {
    const row = el("div", "math-row" + (sg.error ? " bad" : ""));
    row.appendChild(el("span", "pill", sg.display ? "display" : "inline"));
    if (sg.preview) {
      const img = new Image();
      img.src = sg.preview;
      img.alt = sg.latex;
      row.appendChild(img);
    }
    row.appendChild(el("code", null, sg.latex));
    if (sg.error) row.appendChild(el("span", "fail small", sg.error));
    if (sg.missing) {
      row.appendChild(el("span", "warn small", `no glyph for: ${sg.missing}`));
    }
    if (sg.from_profile) {
      const t = el("span", "muted small",
        `${sg.from_profile.length} glyph(s) from your handwriting`);
      row.appendChild(t);
    }
    box.appendChild(row);
  });
}

/* KaTeX is the judge of whether the LaTeX is valid, because KaTeX is what
   lays it out. A separate validator would eventually disagree with the
   renderer, and the disagreement is exactly the silent-wrong-equation case
   this tab exists to prevent. */
function katexCheck(latex, display) {
  try {
    katex.renderToString(latex, {
      displayMode: !!display, throwOnError: true, strict: false,
    });
    return { ok: true };
  } catch (e) {
    // ParseError messages carry "at position N: ..." and a ▶ marker.
    const m = /at position (\d+)/.exec(e.message || "");
    return {
      ok: false,
      detail: String(e.message || e).replace(/^KaTeX parse error:\s*/, ""),
      position: m ? Number(m[1]) : null,
    };
  }
}

/* The equations currently in the box, measured by KaTeX. */
let MATH_SEGMENTS = [];

async function checkMathTab() {
  const text = $("mathIn").value || "";
  if (!text.trim()) {
    msg($("mathInMsg"), "Paste something first.", "err");
    return;
  }
  msg($("mathInMsg"), "Finding the equations and checking them with KaTeX…", "busy");
  try {
    // The server finds maths inside prose; KaTeX judges each piece.
    const r = await api("/api/math/scan", {
      method: "POST",
      body: { text, previews: false, engine: "katex",
              profile: S.profile ? S.profile.id : null },
    });

    MATH_SEGMENTS = r.segments || [];
    MATH_SEGMENTS._text = text;         // so the sheet knows if the box moved on
    const useHand = $("mathHand").checked;
    for (const sg of MATH_SEGMENTS) {
      const v = katexCheck(sg.latex, sg.display);
      if (!v.ok) {
        sg.error = v.detail;
        r.problems.push({
          kind: "parse_error",
          where: `${sg.display ? "display" : "inline"} maths at character ${sg.start}`,
          detail: v.detail,
        });
        continue;
      }
      sg.layout = extractKatexGlyphs(sg.latex, sg.display);
      try {
        const out = await api("/api/math/composite", {
          method: "POST",
          body: Object.assign({}, sg.layout, {
            scale: 0.62,
            source: useHand && S.profile ? "profile" : "font",
            hand_font: $("mathFont").value || null,
            profile: S.profile ? S.profile.id : null,
          }),
        });
        sg.preview = out.image;
        if (out.missing) sg.missing = out.missing;
      } catch (e) {
        sg.error = e.message;
      }
    }
    r.ok = r.problems.length === 0;

    renderMathInto(r, {
      out: "mathOut", verdict: "mathInVerdict", summary: "mathInSummary",
      problems: "mathInProblems", previews: "mathInPreviews", msg: "mathInMsg",
    });
    if (r.count) {
      msg($("mathInMsg"),
          r.problems.length
            ? "KaTeX rejected the equations listed below — they cannot be drawn until they parse."
            : "Every equation parses. Preview the sheet to see the page.",
          r.problems.length ? "err" : "ok");
    }
  } catch (err) {
    msg($("mathInMsg"), err.message, "err");
  }
}

/* ------------------------------------------------------------- math sheet */
async function previewSheet() {
  const text = $("mathIn").value || "";
  if (!text.trim()) { msg($("mathSheetMsg"), "Paste something first.", "err"); return; }
  msg($("mathSheetMsg"), "Laying the page out…", "busy");
  const box = $("mathSheetOut");
  try {
    // Re-check if the text moved on since the last press, so the sheet always
    // matches what is in the box rather than a stale run.
    if (!MATH_SEGMENTS.length || MATH_SEGMENTS._text !== text) await checkMathTab();
    const layouts = MATH_SEGMENTS.filter((s) => s.layout && !s.error)
                                 .map((s) => s.layout);
    if (!layouts.length) {
      box.innerHTML = "";
      msg($("mathSheetMsg"),
          "Nothing to draw — no equation parsed cleanly.", "err");
      return;
    }
    const useHand = $("mathHand").checked;
    const r = await api("/api/math/sheet", {
      method: "POST",
      body: {
        layouts,
        paper: $("mathPaper").value,
        em_px: Number($("mathSize").value),
        source: useHand && S.profile ? "profile" : "font",
        hand_font: $("mathFont").value || null,
        profile: S.profile ? S.profile.id : null,
      },
    });
    box.innerHTML = "";
    r.images.forEach((src, i) => {
      const fig = el("figure", "sheet-page");
      const img = new Image();
      img.src = src;
      img.alt = `page ${i + 1}`;
      fig.appendChild(img);
      if (r.images.length > 1) {
        fig.appendChild(el("figcaption", "muted small", `page ${i + 1} of ${r.images.length}`));
      }
      box.appendChild(fig);
    });
    const bits = [`${r.equations} equation${r.equations === 1 ? "" : "s"}`,
                  `${r.pages} sheet${r.pages === 1 ? "" : "s"}`];
    if (r.snapped) bits.push("sitting on the rules");
    if (r.shrunk) bits.push("shrunk to fit one sheet");
    // The provider falls back to a font without saying so, so spell out how
    // much of this is actually the writer's own hand.
    // Say plainly where every character came from: the chain falls through
    // silently, so otherwise there is no way to tell a captured glyph from a
    // font one.
    if (r.sources) {
      const label = {profile: "your glyphs", math: "maths font"};
      const parts = Object.entries(r.sources).map(([k, chars]) => {
        const name = label[k] || (k.startsWith("hand:") ? "handwriting font" : k);
        return `${[...chars].length} from ${name}`;
      });
      if (parts.length) bits.push(parts.join(", "));
    }
    if (r.missing) bits.push(`no glyph for: ${r.missing}`);
    msg($("mathSheetMsg"), bits.join(" · "), r.missing ? "err" : "ok");
  } catch (err) {
    msg($("mathSheetMsg"), err.message, "err");
  }
}

$("mathSheet").onclick = previewSheet;
$("mathSize").oninput = () => { $("mathSizeOut").textContent = $("mathSize").value; };
const reSheet = () => { if ($("mathSheetOut").children.length) previewSheet(); };
$("mathPaper").onchange = reSheet;
$("mathFont").onchange = reSheet;
$("mathHand").onchange = reSheet;

$("mathCheck").onclick = checkMathTab;

$("mathToGen").onclick = () => {
  const text = $("mathIn").value || "";
  if (!text.trim()) { msg($("mathInMsg"), "Nothing to send.", "err"); return; }
  $("genText").value = text;
  document.querySelector('#tabs button[data-view="generate"]').click();
  scanMaths();
};

$("mathSymbols").onclick = async () => {
  const box = $("symbolSheet");
  if (!box.classList.contains("hidden")) { box.classList.add("hidden"); return; }
  box.classList.remove("hidden");
  if (box.dataset.filled) return;
  try {
    const r = await api("/api/math/symbols");
    box.innerHTML = "";
    r.groups.forEach((g) => {
      const card = el("div", "sym-group");
      card.appendChild(el("h3", null, g.name));
      const wrap = el("div", "sym-wrap");
      g.items.forEach((it) => {
        const chip = el("code", "sym-chip", it);
        chip.title = "Click to insert";
        chip.onclick = () => {
          const t = $("mathIn");
          t.value += (t.value.endsWith(" ") || !t.value ? "" : " ") + it;
          t.focus();
        };
        wrap.appendChild(chip);
      });
      card.appendChild(wrap);
      box.appendChild(card);
    });
    box.dataset.filled = "1";
  } catch (err) {
    box.textContent = err.message;
  }
};

/* --------------------------------------- uploading from the profile panel */
async function ppUploadFile(file) {
  if (!PP_PROFILE) return;
  const pid = PP_PROFILE.id;
  msg($("ppMsg"), "Checking the image against the Eruku requirements…", "busy");
  try {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("label", file.name.replace(/\.[^.]+$/, "").slice(0, 60));
    const r = await api(`/api/profiles/${pid}/style`, { method: "POST", body: fd });
    msg($("ppMsg"),
        `Saved "${r.ref.label}" — ${r.verdict}, score ${r.score}.`
        + (r.warning ? " " + r.warning : ""),
        r.verdict === "warn" ? "err" : "ok");
    if (PP_PROFILE && PP_PROFILE.id === pid) {
      PP_PROFILE = await api("/api/profiles/" + pid);
      ppRenderImages();
    }
    if (S.profile && S.profile.id === pid) await refreshProfile();
  } catch (err) {
    // A failing image is refused by the server, so say why rather than
    // silently storing something that could only ever render badly.
    msg($("ppMsg"), err.message, "err");
  }
}
onPick("ppUpload", ppUploadFile);
onPick("ppCamera", ppUploadFile);

/* ------------------------------------------------------------------ boot */
(async function boot() {
  S.meta = await api("/api/meta");
  syncOutputs();
  renderErukuStatus();
  await loadProfiles();
})().catch((e) => alert("Handwriting Studio could not start. " + e.message));
