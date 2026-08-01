# AnytimeMonitor — internal architecture

This document describes **how the package works inside**, for maintainers and
contributors. The [`README`](README.md) covers *usage* (install, API, knobs);
this file covers *design and control flow*. The statistical rationale for the
confidence sequence is in `AVCI_PLAN.md` (development repository only, not shipped in the public snapshot); the derivation of the
variance model lives in the companion paper.

> **Notation.** This document and the companion paper write the listener×system
> variance as **`σ²_lisSys`**. The code and its docstrings still use the legacy
> internal name **`σ²_(γα)`** (and, in identifiers, `sigma2_ga` / `gamma_alpha`
> / `cold_start_ga_ratio`) for the *same* quantity — inherited from the
> variance-model derivation. Read `ga` ≡ `lisSys` throughout. The identifiers
> will be renamed to `lissys` in a future release; because they reach the public
> API (constructor arguments, `Decision` fields) and the frozen example
> artifacts, that rename is deferred and done deliberately.

## Overview: three layers and a UI

A single query — "given the ratings so far, is pair (A, B) resolved, and if not,
what closes it?" — flows down through three layers:

```
  ratings (long format: listener_id, item, system, rating)
        │
        ▼
  ┌───────────────┐   variance.py
  │  variance      │   method-of-moments σ²_int / σ²_eval (global + per system)
  │  components    │   + Half-Cauchy Bayesian σ²_int (truncation-safe)
  └───────────────┘   → VarianceEstimate  (the σ²_int anchor for the cold start)
        │
        ▼
  ┌───────────────┐   controller.py
  │  AnytimeMonitor│   per-pair pipeline: build the paired-diff stream,
  │  (the core)    │   estimate the listener-pool floor, run the confidence
  │                │   sequence, map to a public verdict, project the levers
  └───────────────┘   → Decision  (verdict + CI + two-lever projection)
        │
        ▼
  ┌───────────────┐   avci.py
  │  AnytimeCI     │   Howard-2021 anytime-valid CI on the per-item diff mean,
  │  (the statistic)│  plus a listener-pool floor at its own quantile
  └───────────────┘   → verdict on the current interval
```

`ui/` is a Streamlit shell that replays a stream through the controller and
visualises the `Decision` history; it holds **no statistics of its own** (see
[`ui/Architecture.md`](ui/Architecture.md)).

## Module map

| Module | Responsibility |
|--------|----------------|
| `controller.py` | `AnytimeMonitor` — the stateful front door: accumulates ratings, runs the per-pair decision pipeline, wraps `AnytimeCI`, and turns the raw statistic into an admin-facing `Decision` with "how much more data" guidance. AVCI-only. |
| `avci.py` | `AnytimeCI` — the streaming, anytime-valid confidence sequence on the mean per-item paired difference. The statistical core; knows nothing about listeners beyond a scalar floor handed to it. |
| `variance.py` | `estimate_components` — method-of-moments `σ²_int` / `σ²_eval` (global + per system) plus the Half-Cauchy Bayesian `σ²_int`. Supplies the anchor for the controller's cold-start prior. Does **not** estimate the listener×system term. |
| `__init__.py` | Public re-exports: `AnytimeMonitor`, `Decision`, `VarianceEstimate`, `estimate_components`. |

## The decision pipeline (end to end)

`decision(a, b)` delegates to `_decision_avci`, which runs, **per query, per
pair** (nothing is precomputed across pairs):

1. **Build the paired-difference matrix.** One pivot over `(item, listener_id)`
   for the two systems gives `d_ℓj` (`n_items × n_listeners`, `NaN` where a cell
   is unobserved). This pivot is the dominant cost, so it is computed **once**
   and threaded into every downstream helper.
2. **Collapse to the item stream.** `d_j` = the NaN-aware mean of `d_ℓj` over
   listeners (empty items dropped). `d_j` is the observation stream fed to the
   confidence sequence; its length is the AVCI's streaming time axis `t`.
3. **WAIT gate.** Count listeners with ≥ 2 paired items. Below
   `avci_wait_min_listeners_kge2` (default 3) the listener-pool variance is
   structurally unidentifiable → return a **`WAIT`** decision immediately,
   short-circuiting the expensive bootstraps. `WAIT` is a genuine third outcome,
   not an error: the controller refuses to trust *any* verdict (even a `STOP`)
   while the floor cannot be pinned down.
4. **Estimate the listener-pool floor (`plancher`).** Three arms, combined by
   `max` so no single small-sample arm can collapse the floor:
   - the **empirical** by-listeners bootstrap SE (`SE_pool`);
   - a **prior** `√(2·σ̂²_lisSys / L)`, with `σ̂²_lisSys` from a listener-cluster
     bootstrap CI (median / q95 aggregator) or, at cold start, from
     `cold_start_ga_ratio · σ̂²_int` (using the Bayesian `σ²_int` so a
     MoM-truncated-to-zero value does not silently switch the floor off);
   - an **a-priori guard** `√(2·margin·r₀·σ²_eval_global / L)` — a *declared*
     floor, fixed a priori like `η`, that protects coverage when a small pool
     under-estimates the true `σ²_lisSys` (see below).
5. **Run the confidence sequence.** Instantiate a fresh `AnytimeCI` with the
   bootstrap iid SE (`se_iid_override`) and the blended floor
   (`plancher_override`), stream `d_j` in, and read `Ψ_eff`, the interval, and
   the raw verdict.
6. **Map the verdict.** `STOP_SEP → "STOP"`, `STOP_EQUIV → "STOP_EQUIV"`,
   `CONTINUE → "CONTINUE"` (see [Verdict vocabulary](#verdict-vocabulary)).
7. **Overlay budget caps.** If `CONTINUE` and the item cap `n_max_corpus` is hit
   → `CORPUS_LIMIT`; if the listener cap `l_max_listeners` is hit →
   `LISTENER_LIMIT`. These are *provisional* (step 9).
8. **Project the levers.** For both closing targets (`target_sep = |δ̂|`,
   `target_equiv = min(δ_equiv/2, δ_equiv − |δ̂|)`), binary-search the number of
   extra **items** that would drop `Ψ_eff` below target; the headline
   `n_more_items` is the **closer reachable terminal**, recorded in
   `predicted_terminal`. `n_more_listeners` is `−1` (items-bound) when the iid
   part alone already *exceeds* the target — no pool size can then close the
   pair — else the listener count that lowers the floor enough.
9. **Revise the caps.** A cap only *sticks* when **both** levers are exhausted:
   a `LISTENER_LIMIT` reverts to `CONTINUE` if more items could still close the
   pair, and symmetrically for `CORPUS_LIMIT`. A cap signals "no more data
   possible" — explicitly **not** statistical equivalence.
10. **Assemble the `Decision`** and return it.

## Key data structures

- **`d_ℓj` matrix** — `n_items × n_listeners` of paired differences; the single
  structure every pair-level statistic derives from. `NaN` = unobserved cell.
- **`d_j` stream** — per-item paired differences, i.i.d. across items
  *conditional on the fixed listener pool*; the confidence sequence's input.
- **`Ψ_eff`** (`psi_half_width`) — the effective anytime-valid half-width,
  `√(Ψ_iid(α₁)² + (z_{1−α₂/2}·plancher)²)` with `α₁ + α₂ = α`: an item-side term
  that shrinks with `t` and carries the peeking penalty, plus a listener-pool
  floor that does not shrink and is covered by its own critical value. The two
  shares are split evenly by default (`floor_alpha_frac = 0.5`).
- **`plancher`** — the `N`-invariant precision ceiling from a finite listener
  pool; adding items cannot break it, only adding listeners can.
- **`Decision`** — the per-pair result: `verdict`, `diff_mean` (`δ̂`), CI
  bounds, `psi_half_width`, `plancher_avci`, the two levers
  (`n_more_items` / `n_more_listeners`), the `σ²_lisSys` estimate with its
  provenance and bootstrap CI, and the per-target (`SEP` vs `EQUIV`) breakdown
  used for prediction-vs-actual diagnostics.
- **`VarianceEstimate`** — the cached global decomposition supplying `σ²_eval`
  (floor guard) and `σ²_int` (cold-start prior).

## Verdict vocabulary

The public verdict vocabulary is
`{STOP, STOP_EQUIV, CONTINUE, CORPUS_LIMIT, LISTENER_LIMIT, WAIT}`.

Internally the confidence sequence labels a separation as **`STOP_SEP`**; the
controller renames it to the public **`STOP`** at the verdict map in
`_decision_avci`, while `STOP_EQUIV` and `CONTINUE` pass through unchanged. The
string `"STOP_SEP"` never leaves the controller — downstream code must match on
`"STOP"`. (The companion paper uses `STOP_SEP` for the same verdict; unifying
the two names on `STOP_SEP` is a planned change that will re-run the frozen
example outputs.)

| Verdict | Meaning |
|---------|---------|
| `STOP` | The CI excludes 0 (`0 ∉ CI_t`) — the classical anytime-valid rejection. Not sticky: on a borderline pair, fresh data can revert it to `CONTINUE` (the guarantee is on coverage, not monotonicity). |
| `STOP_EQUIV` | Strict TOST equivalence: the whole CI sits inside `(−δ_equiv, +δ_equiv)` **and** `Ψ_eff ≤ δ_equiv/2`. |
| `CONTINUE` | Neither terminal yet; the `Decision` carries the two-lever projection and the terminal it is heading for. |
| `WAIT` | The listener-pool floor is unidentifiable (< 3 listeners with ≥ 2 paired items). Abstain, keep collecting. |
| `CORPUS_LIMIT` / `LISTENER_LIMIT` | The item / listener budget is exhausted **and** the other lever can no longer close the pair. Terminal; not an equivalence claim. |

## The standard error: two components in quadrature

`Ψ_eff` deliberately splits the standard error of `δ̂` into two independently
sourced pieces, combined **in quadrature** (not additively), mirroring a
bivariate cluster bootstrap:

- **`SE_iid`** — from resampling **items** with the pool fixed. This is the
  `1/N` part; it carries the anytime peeking-penalty multiplier because it
  shrinks as data accrues.
- **`SE_pool` (the plancher)** — from resampling **listeners** with the items
  fixed. This is constant in `N`, so it escapes the *peeking* penalty: no
  amount of looking inflates a deviation that is drawn once. It does not
  escape a *quantile*. The pool contributes one realised deviation, and it
  enters `Ψ_eff` at `z_{1−α₂/2}` — the union bound over "the sequence covers
  at every look" and "the pool deviation is covered" returns the level `α`.
  Setting `floor_alpha_frac = 0` reproduces the un-quantiled boundary shipped
  up to V2.7, whose asymptotic coverage of the persistent component is one
  standard deviation, not `1 − α`.

This matters for reasoning about coverage: the interval plateaus at the floor,
not at 0, so a pair whose floor already exceeds its target is **pool-bound**
(no number of items can help; only recruiting lowers the floor) — the
two-lever diagnostic the tool exists to surface. The mirror case, a floor
already below the target, is **items-bound**.

## The listener-pool floor and its a-priori guard

The two data-driven floor arms (bootstrap `SE_pool`, MoM/cold-start
`σ̂²_lisSys`) are both estimated from the pair's few listeners and can
**co-collapse** at small `L`, which would break coverage late in the stream. The
guard is a *declared* prior floor `√(2·σ²₀/L)`, fixed a priori like `η` and
never tuned to data, taken as a `max` with the data-driven arms:

- `σ²₀ = r₀ · σ²_eval_global` (the **global** `σ²_eval`, pooling every rating, so
  it cannot itself collapse on an unlucky pool); `r₀` defaults to `0.36`, the
  frontier of the measured listener-variance band.
- A validity **margin** (`×1.5` on the variance, `≈ ×1.22` on the floor)
  absorbs the pair's few listeners under-estimating `σ²_lisSys`. It is not
  what turns the floor into a quantile of the pool draw — that is
  `z_{1−α₂/2}` in `Ψ_eff` above, and the two are independent guards.
- An explicit absolute `σ²₀` override skips the margin (expert path). Exactly one
  of `avci_lissys_floor_r0` / `avci_lissys_floor_sigma2` may be set.

Because it is a `max`, a too-low prior degrades toward the data-driven behaviour
and never below it (monotone conservatism); validity holds when the prior
dominates the true `σ²_lisSys`. The guard is implemented **in the controller**,
not in `AnytimeCI`, so the confidence sequence stays a pure statistic and
receives the finished floor as `plancher_override`.

## Variance estimation and the cold-start prior

`variance.py` decomposes the ratings into `σ²_int` (system×item interaction, the
term extra items shrink) and `σ²_eval` (per-judgment residual), globally and per
system, by an **imbalance-robust two-way method of moments** (pooled
size-weighted `σ²_eval`; OLS additive fit to the filled cell means for the
interaction mean square; a Jensen-exact `σ²_eval · mean(1/n_ij)` correction).
It deliberately does **not** estimate `σ²_lisSys` — that axis is a per-pair
bootstrap in the controller; this module only supplies the `σ²_int` anchor.

Raw MoM truncates `σ²_int` to exactly 0 in small samples, which would zero out
any cold-start prior. A **Half-Cauchy** Bayesian layer (weakly informative,
bounded at 0, default scale `0.5·σ²_eval`) nudges `σ²_int` off the truncation
point. The controller's cold-start fallback cascade is therefore:

```
σ²_int_bayes_per_sys[system] → σ²_int_bayes (global)
                             → σ²_int_per_sys[system] → σ²_int (global)
```

— Bayes first, raw MoM (which can be 0) only as a last resort.

> The two-way MoM core is an **independent re-implementation** of the paper's
> panorama variance extractor, kept as a deliberately un-shared second copy with
> an equivalence test pinning the two together on an imbalanced table. Edits
> here must keep that test green.

## Design decisions (rationale)

- **AVCI-only.** The former method-of-moments + analytic-MDE stop rule was
  removed. Every verdict now comes from a confidence sequence valid under
  arbitrary peeking, so an admin may query after every batch without inflating
  Type-I error.
- **`η` fixed a priori.** The tightness constant is set from the *planned* item
  budget (`η = 1/√N_planned`) or by hand, never tuned to observed data — it
  controls efficiency (where the boundary is tightest), not validity, so tuning
  it cannot break coverage. Pass exactly one of `avci_n_planned` / `avci_eta`.
- **`L_pool` auto-deduced per pair** as the current distinct-listener count,
  because a fixed planning target understated the SE early in the stream. A
  consequence: `Ψ_eff` changes as new listeners join a pair even at a fixed item
  count.
- **Closer-terminal projection.** `n_more_items` is computed for both the `SEP`
  and `EQUIV` targets and the *closer* one reported, so the `+N` forecast is
  honest for small-`|δ̂|` pairs that will actually finish in equivalence.
- **Global decision uses `max`, not `sum`.** In an item-paired factorial design
  fresh items serve every comparison at once, so the global budget is the
  widest single pair, not the total.
- **Caps defer to the other lever.** `*_LIMIT` verdicts fire only when both
  levers are exhausted (step 9), so they never masquerade as equivalence.

## Maintainer notes / invariants

- **Match public verdicts only.** `"STOP_SEP"` is internal; downstream code sees
  `"STOP"`. See [Verdict vocabulary](#verdict-vocabulary).
- **`mde_threshold` does not gate `STOP`.** A `STOP` fires on the classical
  `0 ∉ CI_t`: the anytime-valid width already pays the separation prudence, so a
  CI that excludes 0 is a valid separation with **no extra margin** required.
  `mde_threshold` (`δ_sep`) is retained by symmetry with `δ_equiv` and survives
  as the default for `delta_equiv` and as a reported target; the effect-size
  guard that *would* require `|δ̂| − Ψ ≥ δ_sep` before a `STOP` is an opt-in
  (`effect_size_guard=True`) the default never uses. Only `delta_equiv` drives
  `STOP_EQUIV`.
- **Sentinels in `Decision`.** `n_more_items`: `0` already reached, `−1`
  pool-bound / unreachable, `−2` `WAIT`. `n_more_listeners`: `0` sufficient,
  `> 0` listener-bottleneck, `−1` items-bound, `−2` `WAIT`.
  `predicted_terminal` is `None` exactly when `n_more_items == −1`.
- **Global vs per-pair counts.** `Decision.n_items` / `k_cell` are *global*
  dataset diagnostics; the pair-common counts are `n_items_avci` /
  `n_listeners`.
- **Projections are conservative.** They hold `σ²_proxy` and the plancher
  constant as items are added, and cap the search at 5000 items (beyond which a
  target is treated as unreachable, `−1`).
- **Cache invalidation.** `_ve_cache` (the global `VarianceEstimate`) and the
  per-pair pivot are memoised; `add_ratings` and `reset` null the cache. A
  direct mutation of `self._data` would leave a stale decomposition.
- **`two_lever_advice` reproduces the floor blend independently** (its own
  bootstrap + prior), so advice stays consistent with the verdict; it does not
  re-thread the shared pivot, so it is slightly less optimised.
