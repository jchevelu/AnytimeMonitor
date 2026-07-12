# AnytimeMonitor UI — internal architecture

How the Streamlit demo works **inside**. [`README`](README.md) covers *usage*
(datasets, sidebar, how to drive it); this file covers *design and control
flow*. For the controller internals see [`../Architecture.md`](../Architecture.md).

The UI is a **visual shell**: it loads or generates a ratings stream, replays it
batch-by-batch through the controller, snapshots every per-pair `Decision` at
each step, and lets an admin scrub a time-machine slider to inspect what the
tool would have decided at any past point. It holds **no statistics of its own**
— every number on screen is read from a controller `Decision`.

## The replay model

The whole time machine is `list[HistoryFrame]`:

```
ratings stream ── batches ──▶ controller.decision(a,b) for every pair
                                     │
                                     ▼
                            HistoryFrame per batch
                                     │
                          list[HistoryFrame]  ◀── the slider indexes this
```

`state.replay_history(df, controller_kwargs, batch_size, shuffle_seed,
pair_subset, n_workers)` is the core driver: it optionally shuffles the stream,
enumerates all system pairs, walks the stream in batches, and at each batch
boundary queries `controller.decision(a, b)` for every pair, packing the results
into one `HistoryFrame`.

## Files

| File | Responsibility |
|------|----------------|
| `app.py` | Streamlit entry point (`streamlit run anytimemonitor/ui/app.py`) — a top-to-bottom script, not an importable module. Builds the sidebar, drives the cached replay, renders the panels. |
| `state.py` | Data loaders + schema normalisation + the synthetic generator; `HistoryFrame`; `replay_history` (sequential or `ProcessPool`-parallel); `dominating_pair_at`. |
| `plotting.py` | The focus-pair figure (`Ψ_eff` / `|δ̂|` envelope / `+items` / optional `+listeners`) and the verdict-counts stackplot with the `t*` cursor. |

## Data flow through `app.py`

1. **Sidebar** collects a data source, the rating scale, and the controller
   knobs (`δ_equiv`, `α`, budget caps, two-lever costs, `η`, the listener-floor
   guard, bootstrap `B`, `batch_size`, `n_workers`).
2. The chosen dataset is materialised into a long-format DataFrame (each preset
   loader wrapped in `@st.cache_data`) and **schema-normalised** to the canonical
   `(listener_id, item, system, rating)` columns.
3. `controller_kwargs` is assembled from the sidebar (passing exactly one of
   `avci_n_planned` / `avci_eta`, and exactly one listener-floor guard variant).
4. `_cached_replay` serialises the DataFrame to parquet **bytes** and calls
   `replay_history`; `@st.cache_data` keys on `(df bytes, controller_kwargs,
   batch_size, shuffle_seed, n_workers)`, so the expensive replay runs **once**
   and every later slider tick is instant.
5. The main panel picks `frame_at` = the latest frame with `t ≤ t_star` (the
   slider position) and renders the aggregate verdict metrics + the
   verdict-counts stackplot.
6. A clickable, colour-coded pairs table (one row per pair at `t*`, sorted
   needs-attention-first) sets `focus_pair`; without a click it falls back to
   `dominating_pair_at` (the worst-`Ψ` pair still in `CONTINUE`).
7. `build_focus_figure` renders the focus pair's trajectories; the app confronts
   the `+items` prediction at `t*` against the pair's actual downstream `STOP`
   frame (precomputed once).
8. The two-lever advice card **rebuilds a fresh controller** on the same stream
   prefix at `t*` and calls `two_lever_advice`, rendering the cheapest lever and
   the per-lever breakdown.

## Key data structures

- **`HistoryFrame`** — one replay-timestep snapshot: `t` (ratings so far),
  `n_items_so_far`, `items_equivalent`, `decisions` (`{(sys_a, sys_b) →
  Decision}`), and the per-verdict counts (`n_stop`, `n_stop_equiv`,
  `n_continue`, `n_wait`, `n_corpus_limit`, `n_listener_limit`).
- **`items_equivalent`** — a design-agnostic progress unit: total ratings so far
  ÷ the empirical average ratings-per-item of the full stream. "One item
  equivalent" = the ratings expected to fully cover a single item; it is the
  unit the `+N` recommendation and the item-budget captions speak in.
- **`t_star`** — the time-machine cursor, in ratings (the native batch unit).
  Everything on screen is a read against `frame_at` (the frame at or before
  `t_star`).
- **`focus_pair`** — the pair the detail panels zoom into; set by the pairs
  table, else the dominating pair.
- **`VERDICT_COLORS`** — one palette reused across the banner, the pairs-table
  row shading, and the stackplot, so colour means the same thing everywhere.

## Design decisions (rationale)

- **AVCI-only sidebar.** There is no method switch (the former method-of-moments
  rule was removed upstream); every knob is an AVCI parameter.
- **Replay cached, slider ticks not.** The DataFrame is passed to the cache as
  parquet bytes because Streamlit needs a hashable key; `shuffle_seed = -1` is
  the cache-stable sentinel for "no shuffle".
- **Source-dependent shuffle policy.** A fixed seed (42) for simulated streams
  (no meaningful natural order); **natural row order preserved** for BTTF (its
  step index encodes session position) and uploaded CSVs (the user owns the
  order).
- **Two-lever re-feed.** The advice card cannot read cached history (frames carry
  no live controller state), so it rebuilds a controller and re-feeds the stream
  prefix up to `t*`, **replicating `replay_history`'s exact shuffle**, so the
  advice is computed on the same data as the verdict shown beside it.
- **Prediction names the terminal.** The controller maps `STOP_SEP → "STOP"`
  upstream, so the UI stores/counts `"STOP"`; in the prediction-vs-actual block
  it re-expands `"STOP"` to `STOP_SEP` (vs `STOP_EQUIV`) so the forecast names
  the exact terminal it was targeting, and only scores accuracy when the
  predicted terminal matches the actual one.
- **Parallel replay, stdlib only.** `ProcessPoolExecutor` chunks pairs across
  `n_workers`; the pool is spawned once and reused, each worker rebuilds its own
  controller on the ratings snapshot up to the batch boundary. The worker
  function is module-level so it is picklable.
- **`η` fixed a priori**, with an explicit warning that changing it mid-test
  voids the anytime guarantee (validity vs efficiency).
- **Responsive figures.** matplotlib figures can't reflow, so the focus figure is
  rendered twice (1×3 and 3×1) and a CSS media query shows one by viewport
  width.
- **Design-diagnostic hint.** When > 50 % of pairs are stuck in
  `wait_low_listeners` (each listener saw < 2 paired items), the app suggests a
  Latin-square partial design (suppressed when the dataset is already
  Latin-square).

## Maintainer notes / gotchas

- **`items_equivalent`** is `cursor / (n_total / n_distinct_items)` (empirical
  ratings-per-item), design-agnostic — not the `L_pool·n_systems` form an older
  docstring suggested.
- **The two-lever re-feed must replicate `replay_history`'s shuffle exactly**
  (`df.sample(frac=1, random_state=shuffle_seed).reset_index(drop=True)` then
  `iloc[:t_star]`); if the two policies drift, the advice is silently computed on
  a different prefix than the verdict beside it.
- **Pairs with no common coverage yet** raise inside `controller.decision` and
  are swallowed (both the sequential loop and the parallel worker catch the
  exception); such pairs are simply **absent** from that frame's `decisions`
  dict, so `n_pairs_total` can exceed `len(decisions)`.
- **Mixed-type table columns.** `+items` / `+listeners` cells hold ints *and*
  sentinel strings, so they are cast to `str` before display (Arrow rejects a
  mixed object column); sorting happens on the raw values first, so the visible
  order is by numeric proximity-to-resolution even though the cells render as
  strings.
- **Stale table selection.** `st.dataframe` keeps its row selection across
  dataset changes, so a stale index can point past the new pair list — the code
  bound-checks `0 ≤ idx < len(pairs_rows)` before resolving `focus_pair`.
- **`app.py` inserts the project root into `sys.path`** at import time so
  `streamlit run .../app.py` (loaded as `__main__`) can resolve the
  `anytimemonitor` package for its relative imports.
