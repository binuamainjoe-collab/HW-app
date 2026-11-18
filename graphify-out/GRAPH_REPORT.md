# Graph Report - HW app Claude  (2026-11-18)

## Corpus Check
- 38 files · ~74,773 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 3 file(s) not represented in the graph (top: .jsonc 1, (none) 1, .css 1)

## Summary
- 863 nodes · 2060 edges · 48 communities (37 shown, 11 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 55 edges (avg confidence: 0.84)
- Token cost: 132,583 input · 0 output

## Community Hubs (Navigation)
- Browser UI (app.js)
- Old Hand-written Math Layout
- Render and Math API Routes
- Document Import and Glyph Render
- Profile Storage
- Grid Arena Prototype
- Generation Jobs and Cancel
- Style Analyser and Auto-fix
- Page Flow and Equalising
- Model Backend and Speed
- Word Cutting and Units
- Unit Stream and Calibration
- Line Cache and Carrier
- Likeness Probe Experiment
- Glyph Measurement
- Status and Progress Routes
- Glyph Provider Chain
- KaTeX Page Compositor
- Mixed Page Tests
- Capture Sheet Generator
- Profile Delete and Style Routes
- Upload Routes
- Profile Read Routes
- Request Safety Middleware
- Math to Glyph Bank
- LaTeX Parser
- Safety Tests
- Startup and Offline Mode
- Math Render Tests
- Audit Findings
- Launcher and E2E Script
- Grid Idea Decision
- UI Views and Gaps
- Sheet Scan Registration
- Font Provider
- KaTeX Glyph Extraction
- Sheet Geometry Constants
- Glyph Bank
- Eruku Design Decisions
- Inline Equation Pieces
- Pipeline Tests
- HTTP API Tests
- Glyph Memo Cache
- Project Check Skill
- Dependencies
- Profile Style Stats
- Unit Cover Selection
- KaTeX Docs

## God Nodes (most connected - your core abstractions)
1. `main()` - 47 edges
2. `render()` - 35 edges
3. `main()` - 32 edges
4. `load()` - 23 edges
5. `render()` - 19 edges
6. `get_profile()` - 18 edges
7. `main()` - 18 edges
8. `msg()` - 18 edges
9. `api()` - 18 edges
10. `load_local()` - 16 edges

## Surprising Connections (you probably didn't know these)
- `Tidying of generated lines` --references--> `tidy_line()`  [INFERRED]
  README.md → app/eruku.py
- `Pre-flight math check` --references--> `find_segments()`  [INFERRED]
  README.md → app/mathscan.py
- `Hand-written math fallback engine` --references--> `parse()`  [INFERRED]
  README.md → app/mathtex.py
- `D3 trust_remote_code unpinned` --references--> `load_local()`  [INFERRED]
  docs/AUDIT-2026-11-16.md → app/eruku.py
- `transformers>=4.44,<5 pin` --rationale_for--> `load_local()`  [INFERRED]
  requirements.txt → app/eruku.py

## Import Cycles
- 2-file cycle: `app/mathdoc.py -> app/render.py -> app/mathdoc.py`
- 3-file cycle: `app/mathcomposite.py -> app/render.py -> app/mathdoc.py -> app/mathcomposite.py`

## Hyperedges (group relationships)
- **Eruku failure modes guarded by the engine** — readme_hairline_blank, readme_short_line_smear, readme_fp32_vs_fp16, readme_hf_offline [INFERRED 0.75]
- **Unit generation, tidy, word map and re-flow pipeline** — readme_word_flow, readme_tidying, docs_arena_grid_decision_word_pixel_map, docs_arena_grid_decision_reflow, docs_arena_grid_decision_unit_normalisation [INFERRED 0.85]
- **Four tab views of the web UI** — web_index_html_profiles_view, web_index_html_eruku_view, web_index_html_math_view, web_index_html_generate_view [EXTRACTED 1.00]

## Communities (48 total, 11 thin omitted)

### Community 0 - "Browser UI (app.js)"
Cohesion: 0.08
Nodes (63): analyseUpload(), api(), apiError(), applySettings(), bctx, bestRef(), board, BOARD_STROKES (+55 more)

### Community 1 - "Old Hand-written Math Layout"
Cohesion: 0.06
Nodes (31): _accent(), _bigop(), Box, _class_of(), _fence(), hcat(), layout(), MathGlyphs (+23 more)

### Community 2 - "Render and Math API Routes"
Cohesion: 0.08
Nodes (27): api_add_glyph(), api_create(), api_math_composite(), api_math_scan(), api_math_sheet(), api_render(), api_style_autofix(), AutoFix (+19 more)

### Community 3 - "Document Import and Glyph Render"
Cohesion: 0.08
Nodes (17): _clean(), extract(), from_docx(), from_pdf(), font_info(), FontBank, preview(), _hex_to_rgb() (+9 more)

### Community 4 - "Profile Storage"
Cohesion: 0.14
Nodes (27): api_patch(), add_sample(), add_style_ref(), char_dir_name(), check_id(), create(), delete_font(), delete_sample() (+19 more)

### Community 5 - "Grid Arena Prototype"
Cohesion: 0.12
Nodes (18): build_units(), cut_words(), flow(), geometry(), ink_alpha(), ink_mask(), load_records(), main() (+10 more)

### Community 6 - "Generation Jobs and Cancel"
Cohesion: 0.09
Nodes (13): _acquire_slot(), cancel_job(), is_cancelled(), _local_generate(), max_tokens_for(), _resolve_dtype(), _StopGuard, sweep_cache() (+5 more)

### Community 7 - "Style Analyser and Auto-fix"
Cohesion: 0.09
Nodes (14): analyse_style(), autofix_style(), _boost_thin(), _failing_ids(), _find_lines(), _measure_strip(), _normalise_tone(), prepare_style() (+6 more)

### Community 8 - "Page Flow and Equalising"
Cohesion: 0.09
Nodes (16): _calib_get(), _check_placeholders(), _equalise(), _flow(), math_size_factor(), _parse_blocks(), _piece_image(), render() (+8 more)

### Community 9 - "Model Backend and Speed"
Cohesion: 0.10
Nodes (16): active_backend(), ErukuError, _friendly(), _full_speed(), _gen_fields(), _generate_raw(), get_client(), load_local() (+8 more)

### Community 10 - "Word Cutting and Units"
Cohesion: 0.10
Nodes (12): _cut_words(), find_word_gaps(), ink_extent(), _ink_weights(), _make_runs(), _make_unit(), _paper_colour(), strip_baseline() (+4 more)

### Community 11 - "Unit Stream and Calibration"
Cohesion: 0.13
Nodes (11): _build_stream(), _calib_add(), _calib_read(), _chars(), _compose_row(), _ends_sentence(), _halve(), _hcat() (+3 more)

### Community 12 - "Line Cache and Carrier"
Cohesion: 0.13
Nodes (15): _cache_get(), _cache_key(), _cache_put(), _carrier_line(), _carrier_max_ppc(), _direct_line(), generate_line(), _generate_unit() (+7 more)

### Community 13 - "Likeness Probe Experiment"
Cohesion: 0.15
Nodes (15): baseline_row(), body_height(), build_styles(), clean_source(), ink_mask(), line_crop(), main(), measure() (+7 more)

### Community 14 - "Glyph Measurement"
Cohesion: 0.17
Nodes (10): analyse(), _as_u8(), bbox_of(), despeckle(), entry_exit(), estimate_slant(), mask_to_png_bytes(), rgba_png_to_mask() (+2 more)

### Community 15 - "Status and Progress Routes"
Cohesion: 0.10
Nodes (13): get_progress(), _analysis_payload(), api_eruku_progress(), api_eruku_status(), api_glyph_png(), api_math_symbols(), api_sheet_pdf(), api_style_analysis() (+5 more)

### Community 16 - "Glyph Provider Chain"
Cohesion: 0.12
Nodes (5): _math_provider(), ChainProvider, hand_font_paths(), ProfileProvider, make_provider()

### Community 17 - "KaTeX Page Compositor"
Cohesion: 0.15
Nodes (9): _blank_page(), compose_page(), flush(), composite(), _dominant_baseline(), _draw_mask(), _paint(), _rule_ys() (+1 more)

### Community 18 - "Mixed Page Tests"
Cohesion: 0.20
Nodes (12): bands(), bottom_of(), eq(), fake_generate_line(), flow_tests(), go(), stopping(), layout() (+4 more)

### Community 19 - "Capture Sheet Generator"
Cohesion: 0.21
Nodes (9): api_sheet_png(), cell_ink(), _dashed(), _font(), load_pages(), page_count(), render_page(), scan() (+1 more)

### Community 20 - "Profile Delete and Style Routes"
Cohesion: 0.17
Nodes (11): api_del_glyph(), api_del_style(), api_delete(), api_style_from_glyphs(), api_style_pick_line(), get_profile(), PickLine, delete() (+3 more)

### Community 21 - "Upload Routes"
Cohesion: 0.21
Nodes (6): api_add_style(), api_eruku_analyse(), api_eruku_cancel(), api_import(), api_scan(), read_upload()

### Community 22 - "Profile Read Routes"
Cohesion: 0.14
Nodes (11): api_get(), api_list(), api_scan_commit(), char_to_hex(), CommitBody, lifespan(), profile_public(), remove_scan_dir() (+3 more)

### Community 23 - "Request Safety Middleware"
Cohesion: 0.16
Nodes (5): cap_multipart(), http_err(), invalid_id_handler(), no_store_static(), InvalidId

### Community 24 - "Math to Glyph Bank"
Cohesion: 0.20
Nodes (4): layout_to_mask(), MathBank, prepare(), prepare_katex()

### Community 26 - "Safety Tests"
Cohesion: 0.20
Nodes (5): blob_mask(), check(), main(), work(), raises()

### Community 27 - "Startup and Offline Mode"
Cohesion: 0.19
Nodes (3): _hf_cache_has(), check(), fake_strip()

### Community 28 - "Math Render Tests"
Cohesion: 0.29
Nodes (5): blob_mask(), check(), entry(), ink(), main()

### Community 29 - "Audit Findings"
Cohesion: 0.18
Nodes (10): A1 follow-up: what the model is given, A1 output not in the saved hand, Audit 2026-11-16, D1 no auth on LAN, E1 tests cannot see the goal, Glyph engine, Handwriting Studio, Document import (+2 more)

### Community 31 - "Grid Idea Decision"
Cohesion: 0.22
Nodes (8): Three-candidate arena with independent judge, Decision: the pixel-grid idea, Re-flow words at the end, Scale units to median letter height, darken faint, Word-to-pixel-box map, Per-style width calibration, Tidying of generated lines, Units and word flow

### Community 32 - "UI Views and Gaps"
Cohesion: 0.20
Nodes (10): A5 no capture UI, C1 render has no way back, Math sheet (compose_page), Pre-flight math check, Eruku generation animation, Generate view (text, controls, preview), web/index.html single-page UI, Math view (checker and sheet) (+2 more)

### Community 33 - "Sheet Scan Registration"
Cohesion: 0.28
Nodes (4): gray_to_mask(), find_fiducials(), ink_channel(), to_canonical()

### Community 35 - "KaTeX Glyph Extraction"
Cohesion: 0.39
Nodes (8): baselineOf(), BRACE_PIECES, charRects(), extractKatexGlyphs(), isGlyphNode(), katexStage(), multBox(), multDelimiter()

### Community 36 - "Sheet Geometry Constants"
Cohesion: 0.29
Nodes (3): cell_rect(), fiducials(), writing_area()

### Community 38 - "Eruku Design Decisions"
Cohesion: 0.25
Nodes (5): Auto-fix style reference, Eruku handwriting model, Eruku style analyser, sweep_calibrate.py, Eruku view (status, style refs, analyser)

### Community 40 - "Pipeline Tests"
Cohesion: 0.29
Nodes (3): check(), fake_photo(), fill_sheet()

### Community 47 - "KaTeX Docs"
Cohesion: 0.67
Nodes (3): Hand-written math fallback engine, KaTeX pipeline (browser layout to composite), Vendored KaTeX 0.18.4

## Knowledge Gaps
- **21 isolated node(s):** `Glyph engine`, `sweep_calibrate.py`, `Auto-fix style reference`, `Vendored KaTeX 0.18.4`, `Per-style width calibration` (+16 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 322 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **11 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `render()` connect `Page Flow and Equalising` to `Render and Math API Routes`, `Document Import and Glyph Render`, `Generation Jobs and Cancel`, `Inline Equation Pieces`, `Eruku Design Decisions`, `Model Backend and Speed`, `Word Cutting and Units`, `Unit Stream and Calibration`, `Project Check Skill`, `Mixed Page Tests`, `Launcher and E2E Script`, `Grid Idea Decision`?**
  _High betweenness centrality (0.087) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `main()` (e.g. with `_local_generate()` and `fake_line()`) actually correct?**
  _`main()` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Glyph engine`, `sweep_calibrate.py`, `Auto-fix style reference` to the rest of the system?**
  _21 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Browser UI (app.js)` be split into smaller, more focused modules?**
  _Cohesion score 0.08296751536435469 - nodes in this community are weakly interconnected._
- **Why does `main()` connect `Generation Jobs and Cancel` to `Profile Storage`, `Style Analyser and Auto-fix`, `Page Flow and Equalising`, `Model Backend and Speed`, `Word Cutting and Units`, `Unit Stream and Calibration`, `Line Cache and Carrier`, `Glyph Measurement`, `Profile Delete and Style Routes`, `Startup and Offline Mode`?**
  _High betweenness centrality (0.047) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `render()` (e.g. with `hw-check skill` and `B7 engine error loses whole page`) actually correct?**
  _`render()` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Should `Old Hand-written Math Layout` be split into smaller, more focused modules?**
  _Cohesion score 0.059907834101382486 - nodes in this community are weakly interconnected._