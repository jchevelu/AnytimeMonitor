"""AnytimeMonitor — adaptive controller for TTS-MOS listening tests.

See README.md for the use case and the architecture. The controller
answers "where do we stand?" whenever the admin queries it, through an
anytime-valid confidence sequence (Howard et al. 2021) on per-item
paired differences — arbitrary peeking never inflates the Type-I error
rate.

History: the V1 stop rule (method-of-moments + analytic MDE, CV-based
calibration gate) was removed 2026-06-12; the last state with V1 intact
is git tag ``am-v2.6-pre-cleanup``. Release-level changes are in
CHANGELOG.md; the fine-grained V2.2–V2.6 development log stays in the
development repository.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Literal, Optional

import numpy as np
import pandas as pd

from .avci import AnytimeCI, eta_from_n_planned
from .variance import VarianceEstimate, estimate_components


AvciProxy = Literal["hoeffding", "ebernstein"]


def _avci_n_more_items_for_target(t_current: int, sigma2_proxy: float,
                                  alpha: float, eta: float,
                                  plancher: float, target: float,
                                  max_search: int = 5000,
                                  floor_z: float = 1.0) -> int:
    """Smallest n_more such that Ψ_eff(t_current + n_more) ≤ target.

    Assumes σ²_proxy and the plancher stay constant as items are added
    (conservative projection: σ̂² typically drifts down or stable as more
    d_j arrive ; plancher tracks σ̂² so also moves slowly). Caller is
    responsible for checking ``plancher <= target`` *before* invoking
    this function — otherwise no n_more can satisfy the target and the
    listener pool is the bottleneck.

    Returns 0 if target already reached, -1 if not reachable within
    ``max_search`` additional items.
    """
    if target <= 0 or sigma2_proxy <= 0 or eta <= 0 or alpha <= 0:
        return -1
    # The floor carries its own critical value (alpha-split, cf.
    # AnytimeCI.half_width); ``alpha`` here is the sequence share alpha_1.
    plancher = floor_z * plancher
    target_h_sq = target * target - plancher * plancher
    if target_h_sq <= 0:
        # plancher-bound: pool is the bottleneck, not items.
        return -1

    def psi_howard_at(t: int) -> float:
        eta2_t = eta * eta * t
        log_term = np.log(np.sqrt(eta2_t + 1.0) / alpha)
        if log_term <= 0:
            return float("inf")
        rad = 2.0 * (eta2_t + 1.0) / (t * eta2_t) * log_term
        return float(np.sqrt(sigma2_proxy) * np.sqrt(rad))

    target_h = float(np.sqrt(target_h_sq))
    if psi_howard_at(t_current) <= target_h:
        return 0
    lo, hi = 1, max_search
    if psi_howard_at(t_current + hi) > target_h:
        return -1
    while lo < hi:
        mid = (lo + hi) // 2
        if psi_howard_at(t_current + mid) <= target_h:
            hi = mid
        else:
            lo = mid + 1
    return lo


def _avci_n_more_items_for_target_boot(N_current: int,
                                       se_iid_boot: float,
                                       se_pool_boot: float,
                                       alpha: float, eta: float,
                                       target: float,
                                       max_search: int = 5000,
                                       floor_z: float = 1.0) -> int:
    """Bootstrap-decomposed projection of n_more_items.

    Uses the same §4.5 structure as ``_avci_n_more_items_for_target``
    but with components estimated by the bivariate cluster bootstrap
    (cf. controller._bootstrap_se_components_for_pair). Projects:

        Ψ_eff(N_new)² = (SE_iid_boot · √(N_current/N_new)
                         · multiplier(N_new))²
                        + SE_pool_boot²

    where SE_iid_boot scales as √(1/N) at L=L_pool fixed (consistent
    with the §4.5 ``(2σ²_int + 2σ²_eval/K) / N`` decomposition when
    K is constant) and SE_pool_boot is N-invariant (the listener
    floor).

    Returns 0 if already separable, -1 if pool-bound or unreachable
    within ``max_search`` extra items.
    """
    if target <= 0 or se_iid_boot <= 0 or eta <= 0 or alpha <= 0:
        return -1
    # Same alpha-split as the boundary: the pool component is scaled by
    # its critical value, ``alpha`` is the sequence share alpha_1.
    se_pool_boot = floor_z * se_pool_boot
    if se_pool_boot >= target:
        # Pool-bound : even N=∞ keeps Ψ_eff ≥ SE_pool > target.
        return -1
    target_iid_sq = target * target - se_pool_boot * se_pool_boot
    target_iid = float(np.sqrt(target_iid_sq))

    def psi_iid_at(n_more: int) -> float:
        N_new = N_current + n_more
        if N_new < 1:
            return float("inf")
        eta2_t = eta * eta * N_new
        log_term = np.log(np.sqrt(eta2_t + 1.0) / alpha)
        if log_term <= 0:
            return float("inf")
        mult = float(np.sqrt(2.0 * (eta2_t + 1.0) / eta2_t * log_term))
        return float(se_iid_boot * np.sqrt(N_current / N_new) * mult)

    if psi_iid_at(0) <= target_iid:
        return 0
    if psi_iid_at(max_search) > target_iid:
        return -1
    lo, hi = 1, max_search
    while lo < hi:
        mid = (lo + hi) // 2
        if psi_iid_at(mid) <= target_iid:
            hi = mid
        else:
            lo = mid + 1
    return lo


@dataclass
class Decision:
    """Per-pair verdict at a given query time.

    `n_items_avci` is the AVCI's
    streaming `t` axis (number of items providing a d_j for the
    pair). `n_listeners` is informational only (distinct listeners
    contributing to the d_j stream). The pool's influence on
    coverage is carried by ``plancher_avci`` and surfaced through
    ``n_more_listeners`` when the listener pool becomes the
    bottleneck.
    """

    system_a: str
    system_b: str
    n_items: int
    k_cell: float
    diff_mean: float
    se_diff: float
    mde_current: float
    mde_threshold: float
    verdict: str          # 'STOP' | 'STOP_EQUIV' | 'CONTINUE' | 'CORPUS_LIMIT' | 'LISTENER_LIMIT' | 'WAIT'
    n_more_items: int     # items to the closing target if pool sufficient (-1 pool-bound/unreachable, -2 WAIT)
    n_max_corpus: Optional[int] = None
    # AVCI band fields
    n_items_avci: Optional[int] = None       # streaming t of the AVCI = number of d_j observed
    n_listeners: Optional[int] = None        # distinct listeners contributing (diagnostic only)
    ci_lo: Optional[float] = None
    ci_hi: Optional[float] = None
    psi_half_width: Optional[float] = None
    # AVCI internal proxy variance (Welford + floor, or Hoeffding fallback).
    sigma2_proxy_avci: Optional[float] = None
    # Raw Welford sample variance (no floor, no fallback) — diagnostic.
    sigma2_welford_avci: Optional[float] = None
    # Listener-pool floor √(2·c·σ̂²_proxy/L_pool). 0.0 when L_pool=None
    # (infinite pool). Marks the marginal precision ceiling.
    plancher_avci: Optional[float] = None
    # Additional listeners needed to lower plancher below target_v2.
    # 0 when current pool already sufficient ; positive when listener
    # bottleneck dominates ; -1 when no n_listeners is computable
    # (target_v2 <= 0 or σ̂²_proxy <= 0).
    n_more_listeners: Optional[int] = None
    # Data-driven estimate of σ²_(γα) from the d_ℓj decomposition
    # (MS_across − MS_within/k_ℓ_mean), or cold-start prior
    # `cold_start_ga_ratio · σ̂²_int_pair` when MoM is insufficient.
    # None when neither path is usable — AnytimeCI then falls back to
    # the conservative upper bound c·σ̂²_proxy for the plancher.
    sigma2_ga_estimate_avci: Optional[float] = None
    # Provenance of the σ̂²_(γα) above: 'mom_dlj' (MoM on the d_ℓj
    # matrix), 'mom_dlj_bootstrap_<agg>' (V2.4 listener-cluster
    # bootstrap aggregated via median/mean/q95), 'cold_start_prior'
    # (conservative BTTF-anchored prior from σ̂²_int), or None (no
    # estimate available — AnytimeCI conservative fallback).
    sigma2_ga_source_avci: Optional[str] = None
    # V2.4 listener-cluster bootstrap CI on σ̂²_(γα): 5th/95th
    # percentile of the resample distribution + median. None when the
    # bootstrap is not available (fewer than 3 listeners with k_ℓ ≥
    # 2, or sigma2_ga_aggregator disabled).
    sigma2_ga_q05_avci: Optional[float] = None
    sigma2_ga_q95_avci: Optional[float] = None
    sigma2_ga_median_avci: Optional[float] = None
    # V2.6 — which terminal verdict the n_more_items prediction
    # targets. 'STOP' = predicting strict separation (target = |δ̂|).
    # 'STOP_EQUIV' = predicting strict equivalence (target = min(
    # δ_equiv/2, δ_equiv − |δ̂|)). None = no closing target reachable
    # (n_more_items will be -1). Set on every AVCI decision so the
    # UI can compare predictions to actual terminals fairly.
    predicted_terminal_avci: Optional[str] = None
    # V2.6 — per-target n_more breakdown : the user-facing
    # ``n_more_items`` is min(n_more_items_sep, n_more_items_equiv),
    # but exposing both helps the user understand when the
    # prediction is on a knife-edge (|δ̂| near δ_equiv/2 makes the
    # terminal type unstable across batches even when n_more is
    # similar). -1 on either field = that target is infeasible
    # (pool-bound or beyond max_search).
    n_more_items_sep_avci: Optional[int] = None
    n_more_items_equiv_avci: Optional[int] = None
    # V2.7 — True when a DATA-driven floor arm (bootstrap or MoM)
    # exceeds the declared a-priori guard: the declared margin is
    # exhausted and the verdict runs in the data-driven regime.
    # Informational only (the max already self-corrects); the admin
    # should consider raising r₀ for future looks. None = guard off
    # or not yet resolvable.
    lissys_prior_exceeded: Optional[bool] = None


# Default planned item budget when neither avci_eta nor avci_n_planned is
# given: η = 1/√(DEFAULT_N_PLANNED). 240 = §7 survey median budget
# (480 ratings/system, validated census) at K=2.
DEFAULT_N_PLANNED = 240

# Default r₀ for the a-priori listener-floor guard when neither
# avci_lissys_floor_r0 nor avci_lissys_floor_sigma2 is given:
# σ²₀ = MARGIN · r₀ · σ̂²_eval. 0.36 = the frontier of the r_lisSys band
# measured on Blizzard ∪ BTTF (max over the ten dense BTTF blocks; the
# same band the paper's §6 map uses).
DEFAULT_LISSYS_FLOOR_R0 = 0.36
# Validity margin applied to the r₀-declared prior (σ² scale; = ×1.22 on
# the floor). The declared r₀ is a belief about where the measured world
# ends; the margin is the finite-sample allowance the floor needs to act
# as a QUANTILE of the pool draw rather than 1 SD. Calibrated by the
# 2026-07-06 MC ladder (floor/truth ×0.91→9.4%, ×1.05→7.1%, ×1.11→6.4%,
# ×1.21→4.6-5.2% ≈ α at both the frontier and stress cells). Applied to
# the r₀ path only — an explicit avci_lissys_floor_sigma2 is taken as
# given (expert path, no extra margin).
DEFAULT_LISSYS_FLOOR_MARGIN = 1.5


@dataclass
class AnytimeMonitor:
    """Stateful adaptive controller. Ratings accumulate across calls."""

    mde_threshold: float                # in MOS units. Despite the name it
                                        # does NOT gate STOP_SEP: the
                                        # controller calls AnytimeCI.verdict
                                        # with effect_size_guard off, so SEP
                                        # is the classical 0 ∉ CI_t and the
                                        # +items target is |δ̂| (~:1098).
                                        # Its only live role is as the
                                        # fallback δ_equiv below.
    # δ_equiv: equivalence margin (maximum tolerated effect). Defaults
    # to mde_threshold for backwards-compat (= the single-MDE TOST
    # setup), but can be set independently to create an indifference
    # zone (mde_threshold, delta_equiv) the test does not try to
    # resolve. STOP_EQUIV requires CI ⊂ (−δ_equiv, +δ_equiv) AND
    # Ψ ≤ δ_equiv/2.
    delta_equiv: Optional[float] = None
    alpha: float = 0.05
    power: float = 0.80
    # AVCI cold-start prior on σ²_(γα). Activated when the
    # MoM-from-d_ℓj estimator in `_build_d_items` returns None (fewer
    # than 3 listeners have k_ℓ ≥ 2 paired items). Default 2.7 errs in
    # the SAFE direction: it anchors on the BTTF measurement
    # (σ²_lisSys/σ²_int median ≈ 2.7, range 1.4–8.6) so the listener
    # floor is LARGE during warmup and the controller stays cautious (no
    # premature STOP) until live data refine σ²_(γα) downward.
    # Over-estimating wastes a little budget early; under-estimating
    # risks false STOPs before the floor is known, so we err large.
    # Rarely reached on dense crossed designs (the d_ℓj MoM takes over
    # from ~3 listeners — verified on BTTF: identical verdicts at 0.5 vs
    # 2.7), so this mainly matters for designs that do NOT front-load
    # shared K=2 evaluations. Set to 0 to disable and let AnytimeCI fall
    # back to its own `c·σ̂²_proxy` upper bound.
    cold_start_ga_ratio: float = 2.7
    n_max_corpus: Optional[int] = None
    # V2.6 — listener-budget cap. When the per-pair distinct
    # listener count reaches ``l_max_listeners`` without STOP_SEP
    # firing, verdict switches to ``'LISTENER_LIMIT'`` (the
    # listener-side analogue of CORPUS_LIMIT). ``None`` disables
    # the cap (unbounded recruitment).
    l_max_listeners: Optional[int] = None
    # AVCI configuration
    # Share of alpha budgeted to the persistent pool component; the
    # sequence gets alpha_1 = alpha*(1-frac) and the floor is scaled by
    # z_{1-alpha_2/2}. See AnytimeCI.half_width. 0.0 = pre-2026-07-31
    # boundary (floor at weight 1, under-covers).
    avci_floor_alpha_frac: float = 0.5
    avci_proxy: AvciProxy = "ebernstein"
    avci_d_bounds: tuple[float, float] = (-4.0, 4.0)
    # η fixes where the AVCI boundary is tightest. Set it ONE of two ways,
    # never both (a ValueError is raised otherwise — see __post_init__):
    #   * avci_n_planned: the PLANNED item budget, η = 1/√(N_planned) derived
    #     (preferred; Howard 2021), or
    #   * avci_eta: η by hand.
    # If neither is given, the default planned budget DEFAULT_N_PLANNED is
    # used. avci_eta is None = "not set by hand"; __post_init__ resolves it to
    # a concrete float. η is a constant fixed a priori — never tuned to data.
    avci_eta: Optional[float] = None
    avci_n_planned: Optional[int] = None
    avci_t_min_ebernstein: int = 10
    avci_ebernstein_floor_frac: float = 0.01
    # Multiplier ``c`` on σ̂²_int (proxied by σ̂²_proxy) inside the floor:
    # plancher² = 2·c·σ̂²_proxy/L_pool. Default 1.0 = conservative
    # baseline (σ²_(γα) ≤ σ²_int). See Architecture.md.
    # V2.7: applied to the FINAL blended plancher (it was silently
    # bypassed by plancher_override whenever the bootstrap SE was
    # available, i.e. on the default path since 2026-05-17).
    avci_gamma_alpha_factor: float = 1.0
    # V2.7 — a-priori floor guard (the "preshot"). The data-driven floor
    # arms (bootstrap plancher, MoM/cold-start σ̂²_(γα)) are estimated
    # from the pair's few listeners and can co-collapse at small L,
    # which breaks the anytime guarantee late in the stream (measured:
    # per-pair FPR 9.3% at the frontier of the observed r_lisSys band,
    # L=20, T=480 — the companion paper's coverage campaign). This
    # guard bounds the floor below by a DECLARED prior, fixed a priori
    # like η — never tuned to the data:
    #     plancher² ≥ 2·σ²₀/L_pool,  σ²₀ = r₀·σ̂²_eval  (or absolute).
    # Exactly one of the two knobs may be set; both None resolves to
    # r₀ = DEFAULT_LISSYS_FLOOR_R0. Set avci_lissys_floor_r0=0 to
    # disable the guard. A too-low prior degrades toward the
    # data-driven behaviour, never below it (max ⇒ monotone
    # conservatism); validity is guaranteed when the prior dominates
    # the true σ²_lisSys.
    avci_lissys_floor_r0: Optional[float] = None
    avci_lissys_floor_sigma2: Optional[float] = None
    # SE for the AVCI band: bivariate cluster bootstrap of δ̂ —
    # decomposed into SE_iid (item resample, gets the peeking-penalty
    # multiplier) and SE_pool (listener resample, entering in quadrature
    # as the plancher, at its own quantile z_{1−α₂/2} rather than at
    # weight 1). Captures the listener correlation and the
    # post-clip empirical distribution; falls back to the AnytimeCI
    # internal Welford proxy + σ̂²_lisSys plancher when the resample
    # is too sparse. Cf. the companion paper §3 (SE decomposition).
    # Bootstrap resamples and PRNG seed for that bivariate cluster
    # bootstrap.
    avci_bootstrap_B: int = 200
    avci_bootstrap_seed: int = 0
    # σ²_(γα) bootstrap-CI aggregator (V2.4). When the listener-
    # cluster bootstrap CI on σ̂²_(γα) is available, this selects the
    # point used for the plancher: ``median`` (default, matches the
    # V2.3 point estimate behaviour), ``mean`` (slightly more
    # optimistic), or ``q95`` (conservative upper bound that
    # propagates the σ̂²_(γα) uncertainty into Ψ_eff). Set to ``None``
    # to disable the bootstrap CI and fall back to the V2.3 point
    # estimate from ``_build_d_items``.
    sigma2_ga_aggregator: Optional[
        Literal["median", "mean", "q95"]] = "median"
    # V2.5 — WAIT gate parameters. When the σ²_(γα) estimator is too
    # unreliable to trust ANY verdict (including STOP_SEP, which uses
    # the σ²_(γα)-derived plancher inside Ψ_eff), `_decision_avci`
    # short-circuits to verdict='WAIT'. The gate trips on either:
    # - ``n_listeners_kge2 < avci_wait_min_listeners_kge2`` (no
    #   structural support for the MoM σ²_(γα) decomposition), OR
    # - ``bootstrap CI q95/median > avci_wait_max_ci_ratio`` (CI too
    #   wide to anchor the plancher reliably).
    # Set min_listeners_kge2=0 and max_ci_ratio=float("inf") to
    # disable the gate (= V2.4 behaviour).
    avci_wait_min_listeners_kge2: int = 3
    avci_wait_max_ci_ratio: float = 5.0
    _data: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(
            columns=["listener_id", "item", "system", "rating"]
        )
    )
    # Memoised VarianceEstimate, invalidated by add_ratings/reset.
    # See _get_ve(). Excluded from comparison and not part of the
    # public API.
    _ve_cache: Optional["VarianceEstimate"] = field(
        default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        # Resolve η. avci_eta and avci_n_planned are two ways to set the same
        # constant — accept exactly one. Passing both is rejected rather than
        # silently overridden, so a library user (no UI) is not misled.
        if self.avci_eta is not None and self.avci_n_planned is not None:
            raise ValueError(
                "set avci_eta OR avci_n_planned, not both: they both fix η "
                "(= 1/√N_planned). Pass one or the other.")
        if self.avci_eta is None and self.avci_n_planned is None:
            self.avci_n_planned = DEFAULT_N_PLANNED
        if self.avci_n_planned is not None:
            self.avci_eta = eta_from_n_planned(self.avci_n_planned)
        # Resolve the a-priori floor guard — same accept-exactly-one
        # pattern as η (ratio r₀ OR absolute σ²₀, never both).
        if (self.avci_lissys_floor_r0 is not None
                and self.avci_lissys_floor_sigma2 is not None):
            raise ValueError(
                "set avci_lissys_floor_r0 OR avci_lissys_floor_sigma2, "
                "not both: they both fix the a-priori floor prior σ²₀ "
                "(= r₀·σ̂²_eval). Pass one or the other.")
        if (self.avci_lissys_floor_r0 is None
                and self.avci_lissys_floor_sigma2 is None):
            self.avci_lissys_floor_r0 = DEFAULT_LISSYS_FLOOR_R0

    @property
    def factor(self) -> float:
        """z_α/2 + z_β = 2.80 at α=.05, power=.80."""
        from scipy.stats import norm
        return float(norm.ppf(1 - self.alpha / 2) + norm.ppf(self.power))

    @property
    def effective_delta_equiv(self) -> float:
        """δ_equiv resolved: explicit value or fallback to mde_threshold."""
        return (self.delta_equiv if self.delta_equiv is not None
                else self.mde_threshold)

    # ---- ingestion ----
    def add_ratings(self, ratings: pd.DataFrame) -> None:
        """Append one or more ratings.

        Required columns: listener_id, item, system, rating. Other columns
        in the DataFrame are silently dropped.
        """
        cols = ["listener_id", "item", "system", "rating"]
        missing = [c for c in cols if c not in ratings.columns]
        if missing:
            raise ValueError(f"missing columns: {missing}")
        self._data = pd.concat([self._data, ratings[cols]], ignore_index=True)
        # Invalidate the per-batch VarianceEstimate cache
        self._ve_cache = None

    def reset(self) -> None:
        self._data = self._data.iloc[0:0]
        self._ve_cache = None

    def _get_ve(self) -> "VarianceEstimate":
        """Memoised VarianceEstimate for the current self._data.

        Invalidated by ``add_ratings`` and ``reset``. Saves the 2-3
        redundant ``estimate_components`` calls per pair (cold-start +
        diagnostic + WAIT branch) — multiplied by S(S-1)/2 pairs per
        batch, this is the second dominant cost after the pair pivot.
        """
        if self._ve_cache is None:
            self._ve_cache = estimate_components(self._data)
        return self._ve_cache

    def _resolve_lissys_floor_sigma2(self) -> Optional[float]:
        """σ²₀ for the a-priori floor guard (V2.7 "preshot").

        Explicit absolute value if given; else r₀ · global σ̂²_eval.
        The GLOBAL σ̂²_eval anchors the guard: it pools every rating,
        so unlike the per-pair listener-resampled arms it cannot
        collapse with an unlucky small pool. Returns None when the
        guard is disabled (r₀ = 0) or σ̂²_eval is not yet estimable —
        the blend then behaves exactly as before V2.7.
        """
        if self.avci_lissys_floor_sigma2 is not None:
            return float(self.avci_lissys_floor_sigma2)
        r0 = self.avci_lissys_floor_r0
        if r0 is None or r0 <= 0:
            return None
        try:
            s2e = float(self._get_ve().sigma2_eval)
        except Exception:
            return None
        if not np.isfinite(s2e) or s2e <= 0:
            return None
        return DEFAULT_LISSYS_FLOOR_MARGIN * r0 * s2e

    @property
    def n_ratings(self) -> int:
        return len(self._data)

    # ---- per-pair decision ----
    def decision(self, system_a: str, system_b: str) -> Decision:
        """Verdict for a specific pair at the current data state.

        Anytime-valid CI on per-item paired diffs — see
        `_decision_avci` for the logic.
        """
        return self._decision_avci(system_a, system_b)

    # ---- AVCI helpers ----
    def _build_d_items(
        self, sa: str, sb: str,
        pair_matrix: Optional[tuple] = None,
    ) -> tuple[np.ndarray, int, Optional[float]]:
        """Per-item paired diffs ``d_j`` for the (sa, sb) pair, plus a
        data-driven estimate of σ²_lisSys (single-cell) when feasible.

        Returns ``(d_j, n_distinct_listeners, sigma2_ga_est)`` where
        ``sigma2_ga_est`` estimates the single-cell σ²_lisSys :=
        Var((γα)_ℓ,i), or ``None`` when fewer than 3 listeners have
        k_ℓ ≥ 2 items (the within-listener variance is then too noisy
        to subtract).

        Derivation. Let d_ℓj = (μ_A − μ_B) + (αβ_A,j − αβ_B,j) +
        (γα_ℓA − γα_ℓB) + (ε_A,j,ℓ − ε_B,j,ℓ). Then
        ``MS_within`` (mean of within-listener Var_j) estimates
        ``2σ²_int + 2σ²_eval``, and (in a fully-crossed design)
        ``MS_across`` (Var over ℓ of mean_j d_ℓj) estimates
        ``2σ²_lisSys + 2σ²_eval/k_ℓ_mean``. The subtraction therefore
        isolates ``2σ²_lisSys − 2σ²_int/k`` ≈ ``2σ²_lisSys`` (large k).
        We divide by 2 to return the *single-cell* variance σ²_lisSys
        — the convention used in ``AnytimeCI.plancher`` (``√(2·σ²_lisSys
        /L_pool)``) and in ``src/estimate_bttf_params.py``.
        """
        if pair_matrix is None:
            pair_matrix = self._pair_diff_matrix(sa, sb)
        matrix, items, listeners = pair_matrix
        if matrix is None:
            return np.array([], dtype=float), 0, None

        # d_j: mean over listeners (NaN-aware) for each item
        # Shape (n_items, n_listeners). NaN where (item, listener) is
        # not observed.
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            d_j = np.nanmean(matrix, axis=1)
        # Drop items with no observations
        d_j = d_j[~np.isnan(d_j)]
        n_distinct_listeners = int(matrix.shape[1])

        # σ̂²_lisSys MoM estimate from the d_ℓj matrix (paired-diff
        # decomposition, then divided by 2 to return single-cell). Cf.
        # docstring for the derivation.
        sigma2_ga_est: Optional[float] = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            k_per_listener = (~np.isnan(matrix)).sum(axis=0)  # per-col
            # Per-listener mean over items (NaN-skipping)
            listener_means_arr = np.nanmean(matrix, axis=0)
            # Per-listener within-variance: only for listeners with k≥2
            mask_kge2 = k_per_listener >= 2
            within_vars = []
            for ell in np.where(mask_kge2)[0]:
                col = matrix[:, ell]
                col = col[~np.isnan(col)]
                if col.size >= 2:
                    within_vars.append(float(col.var(ddof=1)))
            # Listeners with k_ℓ ≥ 1 only
            mask_kge1 = k_per_listener >= 1
            listener_means_valid = listener_means_arr[mask_kge1]
            k_per_listener_valid = k_per_listener[mask_kge1]
        if len(within_vars) >= 3 and listener_means_valid.size >= 3:
            ms_within = float(np.mean(within_vars))
            ms_across = float(np.var(listener_means_valid, ddof=1))
            k_ell_mean = float(np.mean(k_per_listener_valid))
            sigma2_ga_est = max(
                0.0, (ms_across - ms_within / k_ell_mean) / 2.0)

        return d_j, n_distinct_listeners, sigma2_ga_est

    def _pair_diff_matrix(
        self, sa: str, sb: str,
    ) -> tuple[Optional[np.ndarray], Optional[list], Optional[list]]:
        """Compute the paired-difference matrix d_ℓj for the (sa, sb) pair.

        Returns ``(matrix, item_labels, listener_labels)`` where
        ``matrix`` is a ``(n_items, n_listeners)`` numpy array with
        ``d_ℓj = rating(sa, item, listener) - rating(sb, item, listener)``
        and ``NaN`` where the (item, listener) cell is not observed.
        Returns ``(None, None, None)`` when the pair has no common
        coverage.

        Cached per-call inside ``_decision_avci`` and shared with
        ``_build_d_items``, ``_count_listeners_kge2_for_pair``,
        ``_sigma2_ga_bootstrap_ci`` and ``_bootstrap_se_components_for_pair``
        so the expensive ``pivot_table`` runs only once per (pair,
        batch) — the dominant cost in the V2.5 replay.
        """
        df = self._data[self._data["system"].isin([sa, sb])]
        if df.empty:
            return None, None, None
        piv = df.pivot_table(
            index=["item", "listener_id"], columns="system",
            values="rating", aggfunc="mean"
        )
        if sa not in piv.columns or sb not in piv.columns:
            return None, None, None
        piv = piv.dropna(subset=[sa, sb])
        if piv.empty:
            return None, None, None
        diff = piv[sa] - piv[sb]
        diff_matrix_df = diff.unstack(level="listener_id")
        items = list(diff_matrix_df.index)
        listeners = list(diff_matrix_df.columns)
        matrix = diff_matrix_df.to_numpy(dtype=float)
        return matrix, items, listeners

    def _count_listeners_kge2_for_pair(
        self, sa: str, sb: str,
        pair_matrix: Optional[tuple] = None,
    ) -> int:
        """Number of listeners with ≥ 2 paired items for the (sa, sb) pair.

        Structural prerequisite for the MoM σ̂²_(γα) decomposition
        (and the V2.5 WAIT gate). Returns 0 if the pair has no
        common (item, listener) coverage.

        If ``pair_matrix`` (from ``_pair_diff_matrix``) is supplied,
        skips the expensive pivot_table call.
        """
        if pair_matrix is None:
            pair_matrix = self._pair_diff_matrix(sa, sb)
        matrix, items, listeners = pair_matrix
        if matrix is None:
            return 0
        # Count per-listener non-NaN values (= number of paired items)
        valid_per_listener = (~np.isnan(matrix)).sum(axis=0)
        return int((valid_per_listener >= 2).sum())

    def _sigma2_ga_bootstrap_ci(
        self, sa: str, sb: str,
        B: int = 200, seed: int = 0,
        pair_matrix: Optional[tuple] = None,
    ) -> Optional[dict[str, float]]:
        """Listener-cluster bootstrap CI on σ̂²_lisSys (single-cell, V2.4).

        Resamples listeners with replacement, recomputes the per-pair
        MoM decomposition ``σ̂²_lisSys = max(0, (MS_across − MS_within /
        k_ℓ_mean) / 2)`` on each resample, and returns ``median``,
        ``mean``, ``q05``, ``q95`` of the bootstrap distribution.
        Returns ``None`` when fewer than 3 listeners have k_ℓ ≥ 2
        paired items (the per-resample MoM cannot be defined reliably).

        The ``/2`` converts from the paired-difference variance (which
        the MoM yields directly) to the single-cell σ²_lisSys
        := Var((γα)_ℓ,i) — the convention used by the plancher (cf.
        ``_build_d_items`` docstring).

        Used to propagate uncertainty on σ²_lisSys into the plancher:
        ``_decision_avci`` and ``two_lever_advice`` can switch the
        aggregator to ``'q95'`` for a conservative upper bound or stay
        on ``'median'`` (default, matches the V2.3 point estimate).
        """
        if pair_matrix is None:
            pair_matrix = self._pair_diff_matrix(sa, sb)
        matrix, items, listeners = pair_matrix
        if matrix is None or matrix.shape[1] < 3:
            return None
        diff_values = matrix
        n_listeners = diff_values.shape[1]

        rng = np.random.default_rng(seed)
        ga_boots: list[float] = []
        import warnings
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for _b in range(B):
                idx = rng.integers(0, n_listeners, size=n_listeners)
                sub = diff_values[:, idx]
                within_vars: list[float] = []
                listener_means: list[float] = []
                k_per_l: list[int] = []
                for col in range(sub.shape[1]):
                    vals = sub[:, col]
                    vals = vals[~np.isnan(vals)]
                    if vals.size >= 1:
                        listener_means.append(float(vals.mean()))
                        k_per_l.append(int(vals.size))
                        if vals.size >= 2:
                            within_vars.append(float(vals.var(ddof=1)))
                if len(within_vars) >= 3 and len(listener_means) >= 3:
                    ms_within = float(np.mean(within_vars))
                    ms_across = float(np.var(listener_means, ddof=1))
                    k_ell_mean = float(np.mean(k_per_l))
                    ga_boots.append(max(
                        0.0,
                        (ms_across - ms_within / k_ell_mean) / 2.0,
                    ))
        if len(ga_boots) < 5:
            return None
        boots = np.array(ga_boots, dtype=float)
        return {
            "median": float(np.median(boots)),
            "mean": float(boots.mean()),
            "q05": float(np.quantile(boots, 0.05)),
            "q95": float(np.quantile(boots, 0.95)),
            "n_resamples": int(boots.size),
        }

    def _bootstrap_se_components_for_pair(
        self, sa: str, sb: str,
        B: int = 200, seed: int = 0,
        pair_matrix: Optional[tuple] = None,
    ) -> tuple[Optional[float], Optional[float]]:
        """Two-way cluster bootstrap, returning the *decomposed* SE.

        Implements two separate one-way bootstraps recommended in
        the companion paper §3, then
        returns the components separately so the AVCI band can
        recompose them with the right peeking-penalty treatment:

        - **SE_iid_boot** = std(δ̂) when *only* items are resampled and
          the listener pool is held fixed. Estimates ``Var(δ̂ | pool)``
          which scales as ``1/N`` and is the component to which the
          AVCI multiplier applies (this is the "iid" component that
          peeking penalises).
        - **SE_pool_boot** = std(δ̂) when *only* listeners are resampled
          and the items are held fixed. Estimates ``Var(C(pool))`` where
          C is the pool-induced offset, which is constant in N. This
          is the plancher in the §4.5 decomposition.

        Marginal AVCI band:

            Ψ_eff = √( (SE_iid_boot · multiplier(t, α₁, η))²
                       +  (z_{1−α₂/2} · SE_pool_boot)² )

        Mirrors the analytical ``√(Ψ_Howard(α₁)² + (z·plancher)²)`` but with
        empirical bootstrap components (capturing clipping and any
        non-Gaussian residual). Returns ``(None, None)`` if too sparse.

        See the companion paper §3-§4 for why this matters in
        our TTS setup (K=2, clipping-induced listener correlation).
        """
        if pair_matrix is None:
            pair_matrix = self._pair_diff_matrix(sa, sb)
        matrix, items, listeners = pair_matrix
        if matrix is None or matrix.shape[0] < 2 or matrix.shape[1] < 2:
            return None, None
        diff_values = matrix
        n_items, n_listeners = diff_values.shape

        def _delta_with_resample(item_idx: np.ndarray,
                                 listener_idx: np.ndarray) -> float:
            sub = diff_values[np.ix_(item_idx, listener_idx)]
            row_means = np.nanmean(sub, axis=1)
            row_means = row_means[~np.isnan(row_means)]
            if row_means.size == 0:
                return float("nan")
            return float(row_means.mean())

        rng = np.random.default_rng(seed)
        deltas_iid = np.empty(B, dtype=float)
        deltas_pool = np.empty(B, dtype=float)
        # "Mean of empty slice" warnings on all-NaN rows are expected
        # at sparse resamples and silently produce NaN that we drop.
        all_listeners = np.arange(n_listeners)
        all_items = np.arange(n_items)
        import warnings
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for b in range(B):
                # Item-only bootstrap → SE_iid (pool fixed)
                item_idx = rng.integers(0, n_items, size=n_items)
                deltas_iid[b] = _delta_with_resample(item_idx, all_listeners)
                # Listener-only bootstrap → SE_pool (items fixed)
                listener_idx = rng.integers(0, n_listeners,
                                            size=n_listeners)
                deltas_pool[b] = _delta_with_resample(all_items,
                                                     listener_idx)
        deltas_iid = deltas_iid[~np.isnan(deltas_iid)]
        deltas_pool = deltas_pool[~np.isnan(deltas_pool)]
        se_iid = (float(deltas_iid.std(ddof=1))
                  if deltas_iid.size >= 2 else None)
        se_pool = (float(deltas_pool.std(ddof=1))
                   if deltas_pool.size >= 2 else None)
        return se_iid, se_pool

    def _decision_avci(self, system_a: str, system_b: str) -> Decision:
        """V2 STOP rule (per-item): always-valid CI on per-item diffs.

        Builds the d_j series for the pair, instantiates a fresh
        AnytimeCI (with the listener-pool floor configured) and reads
        the verdict. Verdict mapping:

            AnytimeCI verdict  →  Decision.verdict
            STOP_SEP           →  'STOP'
            STOP_EQUIV         →  'STOP_EQUIV'
            CONTINUE           →  'CONTINUE'

        Additionally exposes ``n_more_items`` (assuming current pool
        sufficient) and ``n_more_listeners`` (if the pool floor is the
        bottleneck). The earlier per-listener AVCI is preserved at git
        tag ``avci-per-listener-v1.1`` ; see ``Architecture.md`` for the
        rationale.
        """
        # V2.6 — compute the pair-level pivot ONCE and share with all
        # four downstream helpers (was 4 pivots per pair × 55 pairs ×
        # n_batches = 73% of replay cost in cProfile).
        pair_matrix = self._pair_diff_matrix(system_a, system_b)
        d_j, n_distinct_listeners, sigma2_ga_est = self._build_d_items(
            system_a, system_b, pair_matrix=pair_matrix)
        if d_j.size == 0:
            raise ValueError(
                f"no common (item, listener) coverage for "
                f"({system_a}, {system_b})"
            )

        # V2.5/V2.6 — WAIT gate (early check). Two distinct sources of
        # σ̂²_lisSys unreliability are handled differently :
        #
        # 1) **Structural** (``gate_low_listeners``) : fewer than
        #    ``avci_wait_min_listeners_kge2`` listeners with k_ℓ ≥ 2 →
        #    the MoM decomposition is not identifiable at all. We
        #    return ``verdict='WAIT'`` and skip the bootstrap entirely
        #    (saves ~70 % runtime in early-phase replays).
        #
        # 2) **Statistical** (wide bootstrap CI, V2.6 graceful
        #    degradation) : the bootstrap CI q95/median exceeds
        #    ``avci_wait_max_ci_ratio`` (or median is truncated to 0
        #    on the central resample). We *do not* WAIT — instead,
        #    when the user picked median/mean as the aggregator, we
        #    swap the plancher input to ``q95`` so the decision is
        #    rendered with a conservative listener-pool floor. Keeps
        #    the controller anytime-honest while avoiding the
        #    flip-flop pathology of a ratio criterion near zero
        #    (cf. session 2026-05-27 diagnosis).
        n_listeners_kge2 = self._count_listeners_kge2_for_pair(
            system_a, system_b, pair_matrix=pair_matrix)
        gate_low_listeners = (
            n_listeners_kge2 < self.avci_wait_min_listeners_kge2)
        sigma2_ga_ci: Optional[dict[str, float]] = None
        widened_to_q95 = False

        if not gate_low_listeners:
            # V2.4 — listener-cluster bootstrap CI on σ̂²_lisSys. When
            # available and the aggregator is enabled, replaces the
            # point estimate from _build_d_items by the bootstrap
            # aggregator (median by default, q95 for conservative
            # mode). Stays None otherwise → V2.3 point path.
            if self.sigma2_ga_aggregator is not None and d_j.size > 0:
                sigma2_ga_ci = self._sigma2_ga_bootstrap_ci(
                    system_a, system_b,
                    B=self.avci_bootstrap_B,
                    seed=self.avci_bootstrap_seed,
                    pair_matrix=pair_matrix,
                )
            if sigma2_ga_ci is not None:
                sigma2_ga_est = float(
                    sigma2_ga_ci[self.sigma2_ga_aggregator])
            # V2.6 — graceful degradation. Switch to q95 plancher
            # input when (a) the user is on median/mean (not already
            # q95), and (b) the CI is too wide to trust the central
            # estimate: median ≤ 0 (truncation on the central
            # resample), or q95/median > avci_wait_max_ci_ratio.
            if (sigma2_ga_ci is not None
                    and self.sigma2_ga_aggregator in ("median", "mean")):
                med = sigma2_ga_ci["median"]
                q95 = sigma2_ga_ci["q95"]
                if med <= 0:
                    widen = q95 > 0
                else:
                    widen = (q95 / med) > self.avci_wait_max_ci_ratio
                if widen:
                    sigma2_ga_est = float(q95)
                    widened_to_q95 = True

        if gate_low_listeners:
            # Diagnostic n_items / k_cell still useful for the report.
            try:
                ve_wait: VarianceEstimate = self._get_ve()
                n_items_global_wait = ve_wait.n_items
                k_cell_wait = ve_wait.k_cell_mean
            except Exception:
                n_items_global_wait, k_cell_wait = 0, float("nan")
            return Decision(
                system_a=system_a, system_b=system_b,
                n_items=n_items_global_wait, k_cell=k_cell_wait,
                diff_mean=float(np.nanmean(d_j)) if d_j.size else 0.0,
                se_diff=float("nan"),
                mde_current=float("nan"),
                mde_threshold=self.mde_threshold,
                verdict="WAIT",
                n_more_items=-2,
                n_max_corpus=self.n_max_corpus,
                n_items_avci=int(d_j.size),
                n_listeners=n_distinct_listeners,
                ci_lo=None, ci_hi=None, psi_half_width=None,
                sigma2_proxy_avci=None, sigma2_welford_avci=None,
                plancher_avci=None,
                n_more_listeners=-2,
                sigma2_ga_estimate_avci=(float(sigma2_ga_est)
                                         if sigma2_ga_est is not None
                                         else None),
                sigma2_ga_source_avci="wait_low_listeners",
                sigma2_ga_q05_avci=(float(sigma2_ga_ci["q05"])
                                    if sigma2_ga_ci is not None else None),
                sigma2_ga_q95_avci=(float(sigma2_ga_ci["q95"])
                                    if sigma2_ga_ci is not None else None),
                sigma2_ga_median_avci=(float(sigma2_ga_ci["median"])
                                       if sigma2_ga_ci is not None
                                       else None),
            )

        # Cold-start prior on σ²_(γα) when neither the bootstrap CI
        # nor the V2.3 MoM-from-d_ℓj estimator yielded a value (too
        # few listeners with k_ℓ ≥ 2). Plug in σ̂²_(γα) =
        # cold_start_ga_ratio · σ̂²_int (per-pair). Default ratio = 2.7
        # is the conservative (large) BTTF anchor (cf. §5 measurement);
        # see the `cold_start_ga_ratio` field comment. σ̂²_int
        # is taken from the Bayesian Half-Cauchy posterior median
        # (V2.3) rather than the MoM point estimate, so the prior
        # remains load-bearing in the small-sample regime where MoM
        # truncates σ̂²_int to 0 (cf. README limitation #4). Falls
        # back to MoM (or skips the prior entirely) if Bayesian
        # quantities are NaN.
        if sigma2_ga_ci is not None:
            if widened_to_q95:
                sigma2_ga_source = (
                    f"mom_dlj_bootstrap_{self.sigma2_ga_aggregator}"
                    f"_widened_to_q95")
            else:
                sigma2_ga_source = (
                    f"mom_dlj_bootstrap_{self.sigma2_ga_aggregator}")
        elif sigma2_ga_est is not None:
            sigma2_ga_source = "mom_dlj"
        else:
            sigma2_ga_source = None
        if sigma2_ga_est is None and self.cold_start_ga_ratio > 0:
            try:
                ve_prior = self._get_ve()
                # Prefer Bayesian Half-Cauchy median (truncation-safe).
                s_int_a = ve_prior.sigma2_int_bayes_per_sys.get(
                    system_a, float("nan"))
                s_int_b = ve_prior.sigma2_int_bayes_per_sys.get(
                    system_b, float("nan"))
                if np.isnan(s_int_a):
                    s_int_a = ve_prior.sigma2_int_bayes
                if np.isnan(s_int_b):
                    s_int_b = ve_prior.sigma2_int_bayes
                # Last-resort fallback: MoM (may be 0 by truncation).
                if np.isnan(s_int_a):
                    s_int_a = ve_prior.sigma2_int_per_sys.get(
                        system_a, ve_prior.sigma2_int)
                if np.isnan(s_int_b):
                    s_int_b = ve_prior.sigma2_int_per_sys.get(
                        system_b, ve_prior.sigma2_int)
                if np.isnan(s_int_a):
                    s_int_a = ve_prior.sigma2_int
                if np.isnan(s_int_b):
                    s_int_b = ve_prior.sigma2_int
                sigma2_int_pair = 0.5 * (s_int_a + s_int_b)
                if (not np.isnan(sigma2_int_pair)) and sigma2_int_pair > 0:
                    sigma2_ga_est = (
                        self.cold_start_ga_ratio * sigma2_int_pair)
                    sigma2_ga_source = "cold_start_prior"
            except (ValueError, ZeroDivisionError):
                pass

        # Bootstrap SE decomposition — replaces the Welford σ̂²_proxy
        # and the σ̂²_(γα) plancher by empirical resample estimates.
        # Falls back silently to the AnytimeCI internal proxy when the
        # resample is too sparse (returns None, None).
        se_iid_boot, plancher_boot = (
            self._bootstrap_se_components_for_pair(
                system_a, system_b,
                B=self.avci_bootstrap_B,
                seed=self.avci_bootstrap_seed,
                pair_matrix=pair_matrix,
            )
        )

        # Conservative blend of the bootstrap plancher with the
        # σ̂²_(γα)-derived one (V2.2). Rationale: the bootstrap
        # plancher (SE_pool from resampling listeners) can drop to ~0
        # by chance when the pool is small and listener-bias dispersion
        # is mild in the realised sample. The MoM-or-prior σ̂²_(γα)
        # informs an alternative `√(2·σ̂²_(γα)/L_pool)` plancher; we
        # take the max to stay conservative whenever the prior would
        # demand more caution than the empirical resample suggests.
        # When σ̂²_(γα) is None (no MoM, no cold-start), the empirical
        # plancher carries through unchanged.
        #
        # Caveat (2026-05-26): the cold-start prior reduces to
        # `ratio · σ̂²_int_pair`, so if MoM truncates σ̂²_int to 0
        # (the small-sample anti-conservative bias, README #4), the
        # prior collapses to 0 and the blend silently turns off. The
        # Bayesian σ²_int regularisation (Half-Cauchy posterior, V2
        # follow-up) is required to make the prior load-bearing in
        # the early-batch regime.
        # V2.6 — L_pool used for the plancher is now auto-deduced from
        # the data : it is the number of distinct listeners who
        # contributed any rating to this pair. The previous behaviour
        # (a fixed planning-target pool size) systematically
        # under-stated the SE early in the stream when n_current <
        # planned. The honest value is the per-pair listener count.
        L_pool_pair = max(1, n_distinct_listeners)
        plancher_prior_sq: Optional[float] = None
        if sigma2_ga_est is not None:
            plancher_prior_sq = 2.0 * float(sigma2_ga_est) / L_pool_pair
        plancher_blended = plancher_boot
        if plancher_prior_sq is not None:
            prior_plancher = float(np.sqrt(plancher_prior_sq))
            if plancher_blended is None:
                plancher_blended = prior_plancher
            else:
                plancher_blended = max(plancher_blended, prior_plancher)
        # V2.7 — a-priori floor guard, the third arm of the max (the
        # "preshot", JC 2026-07-06). The two arms above are both
        # estimated from this pair's few listeners and can co-collapse
        # at small L (exactly the 2026-05-26 caveat above), which is
        # the measured coverage-violation mechanism: per-pair FPR 9.3%
        # at the observed-band frontier (r_lisSys=0.36, L=20, T=480).
        # This arm anchors the floor on a DECLARED prior times the
        # global σ̂²_eval, which cannot collapse with the pair sample.
        # Monotone conservatism: max ⇒ never below the data-driven
        # floor; validity restored wherever the prior dominates truth.
        sigma2_floor = self._resolve_lissys_floor_sigma2()
        lissys_prior_exceeded: Optional[bool] = None
        if sigma2_floor is not None:
            preshot = float(np.sqrt(2.0 * sigma2_floor / L_pool_pair))
            # Prior-exceeded flag: a data-driven arm above the guard
            # means the declared margin is exhausted (informational).
            lissys_prior_exceeded = (plancher_blended is not None
                                     and plancher_blended > preshot)
            plancher_blended = (preshot if plancher_blended is None
                                else max(plancher_blended, preshot))
        # V2.7 — the ``c`` multiplier now scales the FINAL blended
        # floor (σ² semantics ⇒ √c on the plancher). It was previously
        # consumed only inside AnytimeCI's fallback plancher and hence
        # silently bypassed by plancher_override on the default
        # bootstrap path since 2026-05-17 (found dead by the 2026-07-06
        # c-sweep: c=1.5 and c=2.0 gave byte-identical verdicts).
        if (plancher_blended is not None
                and self.avci_gamma_alpha_factor != 1.0):
            plancher_blended *= float(
                np.sqrt(self.avci_gamma_alpha_factor))
        ci = AnytimeCI(
            alpha=self.alpha, proxy=self.avci_proxy,
            d_bounds=self.avci_d_bounds, eta=self.avci_eta,
            t_min_ebernstein=self.avci_t_min_ebernstein,
            ebernstein_floor_frac=self.avci_ebernstein_floor_frac,
            L_pool=L_pool_pair,
            gamma_alpha_factor=self.avci_gamma_alpha_factor,
            floor_alpha_frac=self.avci_floor_alpha_frac,
            sigma2_ga_estimate=sigma2_ga_est,
            se_iid_override=se_iid_boot,
            plancher_override=plancher_blended,
        )
        ci.update(d_j)
        psi = ci.half_width()
        lo, hi = ci.interval()
        plancher = (plancher_blended if plancher_blended is not None
                    else ci.plancher())
        sigma2_proxy = ci._sigma2_proxy()
        avci_verdict = ci.verdict(self.mde_threshold,
                                  self.effective_delta_equiv)
        verdict_map = {
            "STOP_SEP": "STOP",
            "STOP_EQUIV": "STOP_EQUIV",
            "CONTINUE": "CONTINUE",
        }
        verdict = verdict_map[avci_verdict]

        # V2.6 — budget-driven terminal verdicts. When CONTINUE would
        # be returned but a budget cap has been reached, switch to a
        # budget-exhausted terminal verdict :
        # - ``CORPUS_LIMIT``      : items budget (``n_max_corpus``)
        #                           reached without separation.
        # - ``LISTENER_LIMIT``    : listeners budget
        #                           (``l_max_listeners``) reached
        #                           without separation.
        # These do not imply statistical equivalence (CI ⊂ ±δ_equiv)
        # — they signal "no more data possible under the configured
        # budget ; the test stops here". STOP_EQUIV remains reserved
        # for the strict TOST predicate.
        if verdict == "CONTINUE":
            n_items_current = int(ci.n)
            if (self.n_max_corpus is not None
                    and n_items_current >= self.n_max_corpus):
                verdict = "CORPUS_LIMIT"
            elif (self.l_max_listeners is not None
                  and n_distinct_listeners >= self.l_max_listeners):
                verdict = "LISTENER_LIMIT"

        # Diagnostic n_items / k_cell for downstream printers (matches
        # the MoM Decision shape ; here n_items refers to the global
        # item count in the dataset, not just the (sa, sb)-common ones).
        try:
            ve: VarianceEstimate = self._get_ve()
            n_items_global = ve.n_items
            k_cell = ve.k_cell_mean
        except Exception:
            n_items_global, k_cell = 0, float("nan")

        # Standard error on δ̂ from the Welford variance (point estimate
        # of σ²_d_j / n) — purely informational here, not used by AVCI.
        se_diff = float(np.sqrt(ci.variance / max(1, ci.n)))

        # V2.6 — compute BOTH SEP and EQUIV closing targets, pick the
        # one that fires first (smaller n_more_items). This corrects
        # the previous behaviour of always targeting SEP, which made
        # the +N prediction useless for small-|δ̂| pairs that will
        # actually reach STOP_EQUIV first (and made the UI prediction-
        # vs-actual comparison look like a huge over-estimate when
        # the pair finished in STOP_EQUIV).
        #
        # Target derivations under §1.1 :
        #   - STOP_SEP fires when 0 ∉ CI ⇔ Ψ_eff ≤ |δ̂|.
        #     target_SEP = |δ̂|  (≤ 0 → no valid SEP target).
        #   - STOP_EQUIV fires when CI ⊂ (−δ_equiv, +δ_equiv) AND
        #     Ψ ≤ δ_equiv/2  ⇒  Ψ ≤ min(δ_equiv/2, δ_equiv − |δ̂|).
        #     target_EQUIV = min(δ_equiv/2, δ_equiv − |δ̂|)  (≤ 0
        #     when |δ̂| ≥ δ_equiv → strict equivalence impossible).
        # We compute n_more for each target separately, then pick the
        # closer terminal. The closer terminal has SMALLER n_more_items
        # (since we are dichotomy-searching the smallest n that
        # achieves Ψ_eff ≤ target).
        delta_abs = abs(float(ci.mean))
        d_equiv = self.effective_delta_equiv
        target_sep = delta_abs if delta_abs > 0.0 else 0.0
        target_equiv = (min(d_equiv / 2.0, d_equiv - delta_abs)
                        if delta_abs < d_equiv else 0.0)

        def _n_more_for(target: float) -> int:
            if target <= 0:
                return -1
            if se_iid_boot is not None:
                pool_se = (plancher_blended
                           if plancher_blended is not None else 0.0)
                return _avci_n_more_items_for_target_boot(
                    ci.n, se_iid_boot, pool_se,
                    ci._alpha_seq(), self.avci_eta, target,
                    floor_z=ci._floor_z())
            if ci._floor_z() * plancher > target:
                return -1
            return _avci_n_more_items_for_target(
                ci.n, sigma2_proxy, ci._alpha_seq(), self.avci_eta,
                plancher, target, floor_z=ci._floor_z())

        n_more_sep = _n_more_for(target_sep)
        n_more_equiv = _n_more_for(target_equiv)

        # Pick the closer (smaller positive) terminal as the headline
        # prediction. A -1 means that lever's target is unreachable
        # (pool-bound or beyond max_search).
        if n_more_sep < 0 and n_more_equiv < 0:
            n_more_items = -1
            target_v2 = max(target_sep, target_equiv)
            predicted_terminal = None
        elif n_more_sep < 0:
            n_more_items = n_more_equiv
            target_v2 = target_equiv
            predicted_terminal = "STOP_EQUIV"
        elif n_more_equiv < 0:
            n_more_items = n_more_sep
            target_v2 = target_sep
            predicted_terminal = "STOP"
        elif n_more_sep <= n_more_equiv:
            n_more_items = n_more_sep
            target_v2 = target_sep
            predicted_terminal = "STOP"
        else:
            n_more_items = n_more_equiv
            target_v2 = target_equiv
            predicted_terminal = "STOP_EQUIV"

        # n_more_listeners: how many listeners to recruit so the floor
        # drops below target_v2. Two paths:
        # - Bootstrap : use SE_pool_boot directly. SE_pool scales as
        #   √(L_actuel/L_new), so L_new ≥ SE_pool² · L_actuel / target².
        # - MoM (legacy) : plancher² = 2·c·σ̂²_proxy / L_pool.
        # V2.6 — n_more_listeners now honours the items_bound case
        # (matching two_lever_advice's listeners_only logic). At fixed
        # N, Ψ_eff² = Ψ_iid² + plancher² ; adding listeners only
        # shrinks the plancher, so the achievable floor is Ψ_iid. If
        # Ψ_iid > target, no number of listeners can close the pair —
        # we must add items first. Previously the decision ignored
        # the iid contribution and returned a misleadingly small
        # n_more_listeners (e.g. +39 in a clearly items_bound regime).
        # The floor enters Ψ_eff at its critical value z_{1−α₂/2}, not at
        # weight 1, so it is (fz·plancher)² that must be subtracted off and
        # (fz·plancher)² that a recruitment has to bring under the residual.
        # Using the raw plancher here over-states Ψ_iid and mislabels pairs
        # as items_bound.
        fz = ci._floor_z()
        psi_iid_sq = max(0.0, float(psi) ** 2 - (fz * float(plancher)) ** 2)
        n_more_listeners: int
        if target_v2 <= 0:
            n_more_listeners = -1
        elif psi_iid_sq >= target_v2 ** 2:
            # items_bound : even ∞ listeners give Ψ_eff ≥ Ψ_iid > target
            n_more_listeners = -1
        elif plancher_blended is not None:
            # Use the blended plancher (max of empirical boot + prior)
            # so n_more_listeners reflects the same conservative floor
            # the AVCI band itself uses for Ψ_eff. L_pool_pair =
            # current per-pair distinct listener count (auto-deduced).
            residual = target_v2 ** 2 - psi_iid_sq
            floor_sq = (fz * plancher_blended) ** 2
            if floor_sq <= residual:
                n_more_listeners = 0
            else:
                L_needed = int(np.ceil(floor_sq * L_pool_pair / residual))
                n_more_listeners = max(0, L_needed - L_pool_pair)
        elif sigma2_proxy <= 0:
            n_more_listeners = -1
        elif (fz * plancher) ** 2 <= target_v2 ** 2 - psi_iid_sq:
            n_more_listeners = 0
        else:
            residual = target_v2 ** 2 - psi_iid_sq
            L_needed = int(np.ceil(
                fz ** 2 * 2.0 * self.avci_gamma_alpha_factor * sigma2_proxy
                / residual
            ))
            n_more_listeners = max(0, L_needed - L_pool_pair)

        # Revise LIMIT verdicts: a cap only matters if the *other*
        # lever is also exhausted. If items can still close the pair
        # at L=l_max_listeners (n_more_items ≥ 0), LISTENER_LIMIT is
        # premature → keep CONTINUE. Symmetric for CORPUS_LIMIT.
        if verdict == "LISTENER_LIMIT" and n_more_items >= 0:
            verdict = "CONTINUE"
        elif verdict == "CORPUS_LIMIT" and (n_more_listeners is not None
                                            and n_more_listeners >= 0):
            verdict = "CONTINUE"

        return Decision(
            system_a=system_a, system_b=system_b,
            n_items=n_items_global, k_cell=k_cell,
            diff_mean=float(ci.mean), se_diff=se_diff,
            mde_current=psi, mde_threshold=self.mde_threshold,
            verdict=verdict, n_more_items=n_more_items,
            n_max_corpus=self.n_max_corpus,
            n_items_avci=ci.n,
            n_listeners=n_distinct_listeners,
            ci_lo=float(lo), ci_hi=float(hi),
            psi_half_width=float(psi),
            sigma2_proxy_avci=float(sigma2_proxy),
            sigma2_welford_avci=float(ci.variance),
            plancher_avci=float(plancher),
            lissys_prior_exceeded=lissys_prior_exceeded,
            n_more_listeners=n_more_listeners,
            sigma2_ga_estimate_avci=(float(sigma2_ga_est)
                                     if sigma2_ga_est is not None
                                     else None),
            sigma2_ga_source_avci=sigma2_ga_source,
            sigma2_ga_q05_avci=(float(sigma2_ga_ci["q05"])
                                if sigma2_ga_ci is not None else None),
            sigma2_ga_q95_avci=(float(sigma2_ga_ci["q95"])
                                if sigma2_ga_ci is not None else None),
            sigma2_ga_median_avci=(float(sigma2_ga_ci["median"])
                                   if sigma2_ga_ci is not None else None),
            predicted_terminal_avci=predicted_terminal,
            n_more_items_sep_avci=n_more_sep,
            n_more_items_equiv_avci=n_more_equiv,
        )

    # ---- two-lever budget recommendation (AVCI bootstrap mode) ----
    def two_lever_advice(self, system_a: str, system_b: str,
                         cost_per_item: float = 1.0,
                         cost_per_listener: float = 1.0) -> dict:
        """Cost-optimal next-batch recommendation across +items / +listeners.

        Decomposes Var(δ̂) into the AVCI's iid component (items, shrinks
        as 1/N) and pool component (listeners, shrinks as 1/L) using
        the bivariate cluster bootstrap of
        ``_bootstrap_se_components_for_pair``. Returns three candidate
        moves that bring Ψ_eff at or below the SEP/EQUIV target_v2:

        - ``items_only``      : add ΔN items at fixed pool size
        - ``listeners_only``  : add ΔL listeners at fixed item count
        - ``blend``           : Lagrangian-optimal (ΔN*, ΔL*) minimising
          ``cost_per_item · ΔN + cost_per_listener · ΔL``

        Lagrangian closed form (with the AVCI multiplier held constant
        at its current operating-point value — see ``§8.4`` of the
        paper for the derivation) :

            N*/L* = √((A · cost_L) / (B · cost_N))
            with A = SE_iid² · N · multiplier² (items budget)
                 B = SE_pool² · L              (listener budget)

        The ``cheapest`` key labels the option of minimal cost, or
        ``'pool_bound'`` / ``'unreachable'`` if no finite-cost path
        closes the pair.

        Returns ``{'available': False, 'reason': ...}`` when the pair
        is in WAIT state or the bootstrap decomposition is too sparse.
        """
        # 0) WAIT gate (V2.5) — if σ̂²_(γα) is unreliable, there is no
        # plancher we can trust to anchor the advice. Match the
        # _decision_avci gate so the advice mirrors the verdict.
        n_listeners_kge2 = self._count_listeners_kge2_for_pair(
            system_a, system_b)
        if n_listeners_kge2 < self.avci_wait_min_listeners_kge2:
            return {"available": False,
                    "reason": (f"pair in WAIT state "
                               f"(n_listeners_kge2={n_listeners_kge2} "
                               f"< {self.avci_wait_min_listeners_kge2})")}

        # 1) Get current bootstrap decomposition + σ̂²_(γα) prior blend.
        se_iid, se_pool = self._bootstrap_se_components_for_pair(
            system_a, system_b,
            B=self.avci_bootstrap_B, seed=self.avci_bootstrap_seed,
        )
        if se_iid is None or se_pool is None or se_iid <= 0:
            return {"available": False,
                    "reason": "bootstrap decomposition too sparse"}

        # 2) Resolve the target_v2 (same logic as _decision_avci).
        d_j, _, sigma2_ga_pair = self._build_d_items(system_a, system_b)
        # V2.4 — replace the point estimate with the bootstrap CI
        # aggregator if enabled. Matches the _decision_avci flow so
        # the advice is consistent with the verdict the admin sees.
        if self.sigma2_ga_aggregator is not None and d_j.size > 0:
            sigma2_ga_ci = self._sigma2_ga_bootstrap_ci(
                system_a, system_b,
                B=self.avci_bootstrap_B,
                seed=self.avci_bootstrap_seed,
            )
            if sigma2_ga_ci is not None:
                sigma2_ga_pair = float(
                    sigma2_ga_ci[self.sigma2_ga_aggregator])

        # Cold-start prior fallback when neither bootstrap CI nor
        # MoM gave anything. Uses Bayesian Half-Cauchy posterior
        # median for σ²_int (truncation-safe).
        if sigma2_ga_pair is None and self.cold_start_ga_ratio > 0:
            try:
                ve_prior = self._get_ve()
                s_int_a = ve_prior.sigma2_int_bayes_per_sys.get(
                    system_a, float("nan"))
                s_int_b = ve_prior.sigma2_int_bayes_per_sys.get(
                    system_b, float("nan"))
                if np.isnan(s_int_a):
                    s_int_a = ve_prior.sigma2_int_bayes
                if np.isnan(s_int_b):
                    s_int_b = ve_prior.sigma2_int_bayes
                if np.isnan(s_int_a):
                    s_int_a = ve_prior.sigma2_int_per_sys.get(
                        system_a, ve_prior.sigma2_int)
                if np.isnan(s_int_b):
                    s_int_b = ve_prior.sigma2_int_per_sys.get(
                        system_b, ve_prior.sigma2_int)
                if np.isnan(s_int_a):
                    s_int_a = ve_prior.sigma2_int
                if np.isnan(s_int_b):
                    s_int_b = ve_prior.sigma2_int
                sigma2_int_pair = 0.5 * (s_int_a + s_int_b)
                if not np.isnan(sigma2_int_pair) and sigma2_int_pair > 0:
                    sigma2_ga_pair = (self.cold_start_ga_ratio
                                      * sigma2_int_pair)
            except (ValueError, ZeroDivisionError):
                pass
        # V2.6 — per-pair L is auto-deduced from data (number of
        # distinct listeners contributing). Replaces the previous
        # earlier fixed planning-target pool size.
        pair_matrix_tla = self._pair_diff_matrix(system_a, system_b)
        matrix_tla, _items_tla, _lis_tla = pair_matrix_tla
        L_now_pair = int(matrix_tla.shape[1]) if matrix_tla is not None else 0
        L_now_pair = max(1, L_now_pair)
        # Blend: max of empirical SE_pool and prior-derived plancher.
        if sigma2_ga_pair is not None:
            se_pool_prior = float(np.sqrt(
                2.0 * float(sigma2_ga_pair) / L_now_pair))
            se_pool = max(se_pool, se_pool_prior)
        if d_j.size == 0:
            return {"available": False,
                    "reason": "no common (item, listener) coverage"}
        N_now = int(d_j.size)
        L_now = L_now_pair
        delta_hat = float(np.nanmean(d_j))
        delta_abs = abs(delta_hat)
        d_equiv = self.effective_delta_equiv
        # V2.6 — match _decision_avci : pick the closer terminal
        # (SEP target = |δ̂| ; EQUIV target = min(δ_equiv/2,
        # δ_equiv − |δ̂|)). The previous logic targeted SEP whenever
        # |δ̂|>0, which makes the budget advice pool-bound on
        # small-|δ̂| pairs whose actual closing terminal is EQUIV.
        target_sep_tla = delta_abs if delta_abs > 0.0 else 0.0
        target_equiv_tla = (min(d_equiv / 2.0, d_equiv - delta_abs)
                            if delta_abs < d_equiv else 0.0)
        # Use the larger target (easier-to-reach) as the closing goal
        # for the advice — that's the one that fires first under
        # incremental data accumulation. Both can be infeasible
        # (target ≤ 0), in which case there is no closing goal to
        # define and we surface that explicitly.
        target_v2 = max(target_sep_tla, target_equiv_tla)
        if target_v2 <= 0:
            return {"available": False,
                    "reason": "target_v2 <= 0 (cannot define a closing goal)"}

        # 3) AVCI multiplier as a function of N_new (used both for the
        # items-only dichotomy and the iterative blend).
        eta = self.avci_eta
        # alpha-split, same geometry as the boundary: the sequence keeps
        # alpha_1, the pool component is scaled by z_{1-alpha_2/2}.
        _frac = self.avci_floor_alpha_frac
        alpha = self.alpha * (1.0 - _frac)
        if _frac > 0.0:
            from scipy.stats import norm
            floor_z = float(norm.ppf(1.0 - self.alpha * _frac / 2.0))
        else:
            floor_z = 1.0

        def _mult_sq(N: int) -> float:
            """Square of the AVCI peeking-penalty multiplier at item count N."""
            eta2_t = eta * eta * max(1, N)
            log_term = np.log(np.sqrt(eta2_t + 1.0) / alpha)
            if log_term <= 0:
                return float("inf")
            return 2.0 * (eta2_t + 1.0) / eta2_t * float(log_term)

        B = ((floor_z * se_pool) ** 2) * L_now  # 1/L-budget — N-invariant
        V = target_v2 ** 2

        # 4) Items-only frontier (L = L_now). Reuse the existing
        # dichotomy: it correctly adapts mult(N_new) at each candidate.
        items_only: dict
        delta_N_io = _avci_n_more_items_for_target_boot(
            N_now, se_iid, se_pool, alpha, eta, target_v2,
            floor_z=floor_z)
        if delta_N_io == -1:
            items_only = {"delta_N": -1, "delta_L": 0,
                          "cost": float("inf"), "status": "pool_bound"}
        else:
            items_only = {"delta_N": delta_N_io, "delta_L": 0,
                          "cost": cost_per_item * delta_N_io, "status": "ok"}

        # 5) Listeners-only frontier (N = N_now). Multiplier evaluated at
        # N_now is the right one — N is not changing on this lever.
        mult_sq_at_now = _mult_sq(N_now)
        A_at_now = (se_iid ** 2) * N_now * mult_sq_at_now
        listeners_only: dict
        residual_listeners = V - A_at_now / N_now
        if residual_listeners <= 0:
            listeners_only = {"delta_N": 0, "delta_L": -1,
                              "cost": float("inf"),
                              "status": "items_bound"}
        else:
            L_star_lo = B / residual_listeners
            delta_L_lo = max(0, int(np.ceil(L_star_lo - L_now)))
            listeners_only = {"delta_N": 0, "delta_L": delta_L_lo,
                              "cost": cost_per_listener * delta_L_lo,
                              "status": "ok"}

        # 6) Lagrangian blend with iterated point on mult²(N_new). The
        # multiplier decreases as N_new grows (~log N / N), so fixing it
        # at N_now over-estimates ΔN by ~5× on realistic regimes (cf.
        # the items_only gap if you skip this step). Five Picard
        # iterations suffice for the regimes we run (convergence
        # tolerance: |ΔN| < 1 item).
        blend: dict
        if (cost_per_item <= 0 or cost_per_listener <= 0 or B <= 0
                or se_iid <= 0):
            blend = {"delta_N": -1, "delta_L": -1,
                     "cost": float("inf"), "status": "ill_posed"}
        else:
            N_iter = float(N_now)
            r_star = float("nan")
            for _it in range(20):
                A_iter = (se_iid ** 2) * N_now * _mult_sq(int(round(N_iter)))
                if A_iter <= 0:
                    break
                r_star_try = float(np.sqrt(
                    (A_iter * cost_per_listener) / (B * cost_per_item)))
                N_new = (A_iter + B * r_star_try) / V
                converged = abs(N_new - N_iter) < 1.0
                N_iter = N_new
                r_star = r_star_try
                if converged:
                    break
            L_star = N_iter / r_star if r_star > 0 else float("nan")
            if not (np.isfinite(r_star) and r_star > 0
                    and np.isfinite(N_iter) and np.isfinite(L_star)):
                blend = {"delta_N": -1, "delta_L": -1,
                         "cost": float("inf"), "status": "ill_posed"}
            else:
                delta_N_blend = max(0, int(np.ceil(N_iter - N_now)))
                delta_L_blend = max(0, int(np.ceil(L_star - L_now)))
                if delta_N_blend == 0 and delta_L_blend == 0:
                    status = "already_target"
                elif delta_N_blend == 0:
                    status = "blend_collapses_to_listeners"
                elif delta_L_blend == 0:
                    status = "blend_collapses_to_items"
                else:
                    status = "ok"
                blend = {"delta_N": delta_N_blend, "delta_L": delta_L_blend,
                         "cost": (cost_per_item * delta_N_blend
                                  + cost_per_listener * delta_L_blend),
                         "status": status,
                         "N_star_ratio": r_star}

        # 8) Cheapest reachable option.
        candidates = {"items_only": items_only,
                      "listeners_only": listeners_only,
                      "blend": blend}
        finite = {k: v for k, v in candidates.items()
                  if v["cost"] != float("inf")}
        if not finite:
            cheapest = "unreachable"
        else:
            cheapest = min(finite, key=lambda k: finite[k]["cost"])

        return {
            "available": True,
            "system_a": system_a, "system_b": system_b,
            "N_now": N_now, "L_now": L_now,
            "delta_hat": delta_hat, "target_v2": target_v2,
            "se_iid": se_iid, "se_pool": se_pool,
            "A_iid_budget_at_N_now": A_at_now, "B_pool_budget": B,
            "cost_per_item": cost_per_item,
            "cost_per_listener": cost_per_listener,
            "items_only": items_only,
            "listeners_only": listeners_only,
            "blend": blend,
            "cheapest": cheapest,
        }

    # ---- global decision (max across all pairs) ----
    def global_decision(self) -> dict:
        """Aggregate the per-pair decisions into a single global budget
        recommendation. In an item-paired factorial design, fresh items
        serve *all* comparisons simultaneously, so the budget needed to
        close the whole test is the **max** of n_more_items across pairs
        still in CONTINUE — not the sum.

        Returns a dict with:
            n_more_global    : n_more_items of the dominating pair.
            dominating_pair  : the CONTINUE pair with the widest
                               current Ψ_t (or None).
            n_stop           : pairs already STOPped (incl. STOP_EQUIV)
            n_continue       : pairs still CONTINUE
            n_corpus_limit   : pairs in CORPUS_LIMIT
            n_wait           : pairs in WAIT (σ²_(γα) unreliable)
            n_total_pairs    : S(S−1)/2
        """
        from itertools import combinations
        systems = sorted(self._data["system"].unique())
        pairs = list(combinations(systems, 2))
        max_metric = -float("inf")
        dominating = None
        n_stop = n_continue = n_corpus = n_wait = 0
        for sA, sB in pairs:
            try:
                dec = self.decision(sA, sB)
            except ValueError:
                continue
            if dec.verdict in ("STOP", "STOP_EQUIV"):
                n_stop += 1
            elif dec.verdict == "WAIT":
                n_wait += 1
            elif dec.verdict == "CONTINUE":
                n_continue += 1
                # Metric = widest current Ψ (n_more_items can be -1
                # = pool-bound, so it cannot serve as the max metric).
                metric = dec.psi_half_width
                if metric > max_metric:
                    max_metric = metric
                    dominating = (sA, sB)
            else:
                n_corpus += 1
        # Report the dominating pair's n_more_items. max_metric was
        # Ψ ; refetch the Decision for the item count.
        if dominating is None:
            n_more_global = 0
        else:
            dec_dom = self.decision(*dominating)
            n_more_global = dec_dom.n_more_items
        return {
            "n_more_global": n_more_global,
            "dominating_pair": dominating,
            "n_stop": n_stop,
            "n_continue": n_continue,
            "n_corpus_limit": n_corpus,
            "n_wait": n_wait,
            "n_total_pairs": len(pairs),
        }

    # ---- textual report (no UI) ----
    def report(self, pair: Optional[tuple[str, str]] = None) -> str:
        """Human-readable summary intended for an admin console (text panel)
        or CLI. If pair=None, reports for all observed pairs."""
        lines: list[str] = []
        lines.append("=" * 60)
        lines.append("Incremental design — status report")
        lines.append("=" * 60)
        lines.append(f"Ratings accumulated     : {self.n_ratings}")
        lines.append(f"Target MDE              : {self.mde_threshold}")
        if self.avci_lissys_floor_sigma2 is not None:
            lines.append("Floor guard             : "
                         f"sigma2_0={self.avci_lissys_floor_sigma2} (explicit)")
        else:
            lines.append("Floor guard             : "
                         f"r0={self.avci_lissys_floor_r0} "
                         f"(x{DEFAULT_LISSYS_FLOOR_MARGIN} validity margin; "
                         "0 = off)")
        lines.append(f"α / power               : {self.alpha} / {self.power}")

        lines.append("")
        lines.append("Pair-by-pair planning:")

        systems = sorted(self._data["system"].unique())
        if pair is not None:
            pairs = [pair]
        else:
            pairs = list(combinations(systems, 2))

        tag_map = {"STOP": "✓ STOP",
                   "STOP_EQUIV": "≈ STOP_EQUIV",
                   "CONTINUE": "▶ CONTINUE",
                   "CORPUS_LIMIT": "⚠ CORPUS_LIMIT",
                   "LISTENER_LIMIT": "⚠ LISTENER_LIMIT",
                   "WAIT": "⏸ WAIT"}

        for sA, sB in pairs:
            try:
                dec = self.decision(sA, sB)
            except ValueError as e:
                lines.append(f"  {sA} vs {sB}: error — {e}")
                continue
            tag = tag_map.get(dec.verdict, dec.verdict)
            if dec.verdict == "WAIT":
                # σ²_(γα) unreliable — Ψ_eff cannot be trusted.
                reason = (
                    dec.sigma2_ga_source_avci
                    or "wait_low_listeners")
                reason_human = {
                    "wait_low_listeners":
                        "too few listeners with ≥2 paired items",
                    "wait_wide_ci":
                        "σ̂²_(γα) bootstrap CI too wide",
                }.get(reason, reason)
                extra = (f", t={dec.n_items_avci} items "
                         f"(L={dec.n_listeners} listeners) — "
                         f"reason: {reason_human}")
            else:
                extra = (f", t={dec.n_items_avci} items "
                         f"(via L={dec.n_listeners} listeners), "
                         f"CI=[{dec.ci_lo:+.3f}, {dec.ci_hi:+.3f}], "
                         f"Ψ={dec.psi_half_width:.3f}, "
                         f"plancher={dec.plancher_avci:.3f}")
                if dec.verdict == "CONTINUE":
                    if (dec.n_more_items == -1
                            and (dec.n_more_listeners or 0) > 0):
                        extra += (f" — pool-bound: "
                                  f"+{dec.n_more_listeners} "
                                  "listeners needed")
                    elif dec.n_more_items >= 0:
                        extra += f", +{dec.n_more_items} items needed"
            lines.append(f"  {sA} vs {sB}: δ̂={dec.diff_mean:+.3f} "
                         f"→ {tag}{extra}")
        return "\n".join(lines)
