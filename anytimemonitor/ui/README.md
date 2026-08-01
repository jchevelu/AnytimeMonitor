# AnytimeMonitor — Streamlit demo UI

Interactive demo of the [`anytimemonitor`](..) controller. Upload a
ratings CSV (or pick a preloaded example), watch the controller replay
the stream batch-by-batch, and drag a **time-machine slider** to see
what verdict + two-lever advice the tool would have issued at any past
timestep.

## Run

Install the UI dependencies and launch Streamlit from the repository root:

```bash
pip install "anytimemonitor[ui]"    # or: pip install -r anytimemonitor/requirements.txt
streamlit run anytimemonitor/ui/app.py
```

The app opens at <http://localhost:8501>. Initial replay takes a few
seconds for ~1000 ratings (the V2 AVCI + cluster bootstrap is the
expensive part) ; subsequent slider interactions are instant (Streamlit
caches the history).

## Sidebar datasets (default = Upload CSV)

1. **Upload CSV** (default — no auto-launch). Your own data, with
   columns `listener_id` (or `session_id` / `user_id`), `item` (or
   `paragraph` / `audio`), `system`, `rating` (or `score`). The
   schema is auto-normalised.

2. **Synthetic** sandbox. Tunable via the sidebar: n_systems,
   n_items, L_pool, K, σ²_int, σ²_eval, σ²_lisSys, seed, plus a
   **Latin-square partial design** checkbox (default ON). Same
   budget as random K when off, but k_ℓ per pair ≈ N/n_blocs → MoM
   σ²_lisSys converges ~3× faster. No signal-driven bias because
   the listener → block assignment is purely positional.

3. **EH1-like simulated, fully crossed**. σ²_int(i), σ²_eval(i),
   system_means **calibrated on Blizzard 2013 EH1** measured data
   (heteroscedastic per system, σ²_eval ∈ [38, 110], σ²_int ∈
   [0, 4.3] on the 1–60 slider, system labels 07_A … 07_P).
   σ²_lisSys = 1.5 · mean σ²_int (BTTF-measured ratio on the
   `2013_reduced_repeat × Naturalness` block, era-matched to
   Blizzard 2013 ; the global BTTF median 2.7 is inflated by
   modern DNN palettes). EH1 design cannot identify σ²_lisSys
   directly (1 listener / 1 paragraph rule). 11 systems × 11
   items × 30 listeners.

4. **EH1-like simulated, K=2 Latin-square partial**. Same EH1
   calibration but with N=200 items, K=2, Latin-square partial
   design. Same total budget as the random K=2 sparse version
   (would-be reachable via Synthetic + Latin off) but converges
   3× faster.

5. **BTTF 2013_reduced_repeat × Naturalness**. Le Maguer et al.
   replication corpus — *actual data*, not simulated. Fully crossed
   at (listener × system × item), §4.5 decomposition identifiable.
   76 listeners × 4 systems × 16 audios on the 1–5 MOS scale.

## Page layout

The main panel, top to bottom:

1. **Verdict counts** (6 metrics, inline): STOP / STOP_EQUIV /
   CONTINUE / WAIT / CORPUS_LIMIT / LISTENER_LIMIT at the cursor
   t\*. STOP (✓) = classical anytime-valid rejection (0 ∉ CI).
   STOP_EQUIV (≈) = strict TOST equivalence (CI ⊂ ±δ_equiv,
   Ψ ≤ δ_equiv/2). CORPUS_LIMIT / LISTENER_LIMIT = budget-driven
   terminals (the n_max_corpus / l_max_listeners caps reached
   without strict separation).
2. **First all-terminal indicator** (caption): when every pair
   has reached *some* terminal state (STOP / STOP_EQUIV /
   CORPUS_LIMIT / LISTENER_LIMIT), with ✅/🔜 depending on
   whether t\* is past it. Or "not reached on this stream" if
   never.
3. **Design hint** (when >50% pairs in `wait_low_listeners` AND
   the dataset is not already Latin-square partial): blue banner
   suggesting the Latin-square switch. Hidden on the EH1 K=2
   Latin / Synthetic-with-Latin presets.
4. **Time-machine slider** in ratings, dual-unit caption (ratings,
   items equivalent).
5. **Pair table** — coloured by verdict (blue STOP_EQUIV at the
   top, then red CORPUS/LISTENER_LIMIT, amber CONTINUE, grey
   WAIT, green STOP at the bottom; same blue used by the
   verdict-counts stackplot for visual continuity). Sort order:
   needs-attention first, resolved last. Click the leftmost ◯
   to focus a row. The `+items` and `+listeners` columns share a
   symmetric sentinel set : positive integer (move count),
   `pool-bound` (the listener floor alone
   exceeds the target, so items cannot close the pair) /
   `items-bound` (the item term alone exceeds it, so listeners
   cannot), `WAIT` (estimator not ready), or `—` (n/a).
6. **4-panel figure** (Ψ_eff / |δ̂| / +items needed / verdict
   counts vs t). Purple dotted lines show δ_equiv/2 (on Ψ_eff)
   and δ_equiv (on |δ̂|). The +items panel shows three series :
   thick "headline" + dashed "+items → STOP_SEP" + dashed
   "+items → STOP_EQUIV" — the dashed pair lets you eyeball
   knife-edge regimes. Red dashed vertical at t\*, future greyed
   out ; green dashed at the focused pair's actual STOP time.
7. **Focus pair detail**: verdict + δ̂ + Ψ + plancher + optional
   "+listeners" line. Below that, an expandable "📊 All predictors"
   panel exposing +items → STOP_SEP / +items → STOP_EQUIV /
   +listeners (the headline is picked = smaller-n option). For
   CONTINUE pairs that STOPped later in the replay, the
   prediction-vs-actual panel compares predicted vs observed
   terminal — the comparison runs only when verdict types match,
   otherwise an explanatory caption replaces the accuracy line.
   The "🔎 What moved between t\* and actual STOP?" expander
   shows δ̂ / σ̂²_lisSys / σ̂²_proxy / plancher / Ψ_eff at both
   timesteps with Δ, for post-mortem diagnosis.
8. **Two-lever advice card** (expandable): items_only,
   listeners_only, blend Lagrangien with costs. ΔN / ΔL shown
   signed (+693 / +45). Per-lever status caption distinguishes
   items_bound (need items first), pool_bound (listener floor
   blocks), ill_posed (config broken), ok. The blend now
   proposes a feasible joint (ΔN, ΔL) > 0 even when both single
   levers are infeasible at the current snapshot — the only
   genuine blend infeasibility is `ill_posed`.

## Settings (sidebar)

- **Data source**: radio with 5 options (Upload CSV first).
- **Rating scale**: auto-detected per source (1-5 for synthetic/
  BTTF, 1-60 for EH1, observed min/max for Upload CSV — with an
  override checkbox surfaced only on CSV upload).
- **Controller settings**: δ_equiv (% of scale range, the single
  tolerance knob — drives both equivalence band and target
  resolution).
- **Two-lever costs**: cost_per_item, cost_per_listener (drive
  the blend Lagrangian).
- **Budget caps** (terminal verdicts on full exhaustion): toggle
  `n_max_corpus` (items budget) and `l_max_listeners` (listeners
  budget) caps. When the per-pair count hits the cap without
  STOP firing AND the *other* lever can no longer close the pair,
  the verdict flips to CORPUS_LIMIT / LISTENER_LIMIT. If the
  other lever can still close, the pair stays CONTINUE. A
  warning surfaces above the pairs table when a cap is smaller
  than the dataset's distinct-listener / distinct-item count
  (the toggling becomes legible only with that hint).
- **Advanced settings** (collapsed expander): α (AVCI nominal
  coverage), σ²_lisSys bootstrap aggregator (median default /
  mean / q95 / None), cold_start_ga_ratio, WAIT-gate thresholds
  (avci_wait_min_listeners_kge2 = 3, avci_wait_max_ci_ratio = 5.0),
  avci_eta (0.13), batch_size (replay granularity, default 50),
  bootstrap_B (default 50), n_workers (parallel replay across
  pairs, default min(8, cpu_count) — ProcessPoolExecutor, no
  external dependency).

## File layout

```text
anytimemonitor/ui/
├── __init__.py
├── README.md          ← this file
├── app.py             ← Streamlit entry point
├── plotting.py        ← 4-panel figure with time-machine highlight
└── state.py           ← data loaders + replay_history
```

The replay uses `anytimemonitor.controller.AnytimeMonitor`
identically to `demo.py` / `replay.py` — the UI is just a visual
shell. No statistical logic lives here.
