# Changelog

## 0.10.0

**The listener floor now enters the boundary at its own critical value.**
Results differ from 0.9.x: verdicts, interval widths and both `n_more`
predictions all move. If you have published numbers produced with 0.9.x,
see the migration note below.

`Ψ_t` combines an item-side term and a listener-pool floor. Up to 0.9.1
the floor entered at weight 1 — one standard deviation of the pool
deviation, with no quantile. Being constant in `t` exempts that deviation
from the *peeking* penalty; it does not exempt it from a *quantile*. As
`t` grew, the item term vanished and the interval converged to ±1 SD of a
component that is drawn once, so its asymptotic coverage was that of one
standard deviation rather than `1 − α`. The false-stop rate therefore
*rose* with the stream.

The boundary now splits the error budget, `α = α₁ + α₂`:

    Ψ_t² = anytime_multiplier(α₁, t) · se_items²  +  z²_{1−α₂/2} · Σ_lisSys/L

A union bound over "the sequence covers at every look" and "the pool
deviation is covered" returns the level `α`. The split is even by
default.

### Added
- `AnytimeCI.floor_alpha_frac` and `AnytimeMonitor.avci_floor_alpha_frac`
  (default `0.5`). Setting either to `0.0` reproduces the 0.9.x boundary
  exactly, for replaying results published against it.

### Fixed
- `n_more_listeners` decomposed the half-width as `Ψ² − plancher²` instead
  of `Ψ² − (z·plancher)²`. It over-stated the item side and so reported
  pairs as *items-bound* — "no pool size can close this" — when a finite
  recruitment would in fact close them.
- The two `n_more_items` predictors and the two-lever advice used the full
  `α` for the sequence and an un-quantiled floor, under-stating the items
  required and missing pool-bound cases.
- `eta` defaulted to `0.07` with a rationale (`N_planned ≈ 200`) that no
  longer matched the controller's own default of `240`. It is now
  `1/√240`, consistent with `DEFAULT_N_PLANNED`.

### Documentation
- `η = 1/√N_planned` is our a-priori scale rule, not Howard's tightness
  point: they place the boundary's optimum at `t ≈ 8.21·η⁻²`
  (Proposition 3). The previous wording attributed the rule to them.
- The half-width is documented with its quantile in `Architecture.md`,
  `README.md` and the docstrings; *items-bound* and *pool-bound* now carry
  their actual conditions, which were stated interchangeably before.

## 0.9.1

PyPI trusted publishing and packaging metadata.
