"""State management for the AnytimeMonitor demo UI.

Loads ratings from a CSV (preloaded or uploaded), normalises the schema
to (listener_id, item, system, rating), then replays the stream through
the controller and snapshots per-pair Decision at each batch. The
streamlit app reads these snapshots to power the time-machine slider.

The replay is the expensive part — wrap in ``@st.cache_data`` at the
caller side to avoid recomputing on every slider tick.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ..controller import Decision, AnytimeMonitor


# ---------------------------------------------------------------------------
# Module-level worker for ProcessPoolExecutor (must be picklable, so
# defined at module scope rather than nested in replay_history).
# ---------------------------------------------------------------------------


def _decide_pairs_in_state(
    ratings_so_far: pd.DataFrame,
    controller_kwargs: dict,
    pairs: list[tuple[str, str]],
) -> list[tuple[tuple[str, str], Optional[Decision]]]:
    """Build a controller with ``ratings_so_far`` and emit Decisions for
    each pair in ``pairs``. Designed to be called inside a worker
    process — receives a self-contained payload (no shared state).

    Returns ``[(pair, Decision or None)]`` with None when the pair
    raises ValueError (no common coverage yet).
    """
    ctrl = AnytimeMonitor(**controller_kwargs)
    ctrl.add_ratings(ratings_so_far)
    out: list[tuple[tuple[str, str], Optional[Decision]]] = []
    for sa, sb in pairs:
        try:
            dec = ctrl.decision(sa, sb)
            out.append(((sa, sb), dec))
        except (ValueError, Exception):
            out.append(((sa, sb), None))
    return out


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLEAN_DIR = DEFAULT_PROJECT_ROOT / "data" / "clean"


# ---------------------------------------------------------------------------
# Schema normalisation
# ---------------------------------------------------------------------------


REQUIRED_COLS = ["listener_id", "item", "system", "rating"]


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename common alternative column names to the canonical schema.

    Recognises Blizzard EH1 (``session_id``/``paragraph``) and BTTF
    (``user_id``/``audio``/``score``) flavours. Any extra columns are
    preserved (the controller silently drops them).
    """
    rename = {}
    if "session_id" in df.columns and "listener_id" not in df.columns:
        rename["session_id"] = "listener_id"
    if "user_id" in df.columns and "listener_id" not in df.columns:
        rename["user_id"] = "listener_id"
    if "paragraph" in df.columns and "item" not in df.columns:
        rename["paragraph"] = "item"
    if "audio" in df.columns and "item" not in df.columns:
        rename["audio"] = "item"
    if "score" in df.columns and "rating" not in df.columns:
        rename["score"] = "rating"
    out = df.rename(columns=rename) if rename else df.copy()
    missing = [c for c in REQUIRED_COLS if c not in out.columns]
    if missing:
        raise ValueError(
            f"after normalisation, missing required columns {missing}. "
            f"Got {list(out.columns)}"
        )
    return out


# ---------------------------------------------------------------------------
# Preloaded dataset loaders
# ---------------------------------------------------------------------------


def load_blizzard_eh1(
    criterion: str = "overall",
    clean_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Load Blizzard 2013 EH1 paragraphs, filter by criterion.

    Returns a long-format DataFrame (listener_id, item, system, rating).
    Note: rating is on the 1–60 Blizzard slider scale, not 1–5 MOS.
    """
    clean_dir = clean_dir or DEFAULT_CLEAN_DIR
    path = clean_dir / "bliz2013_eh1_paragraphs_long.csv"
    df = pd.read_csv(path)
    df = df[df["criterion"] == criterion].copy()
    return normalise_columns(df)


def load_bttf(
    experiment: str = "2013_reduced_repeat",
    score_type: str = "Naturalness",
    clean_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Load BTTF subset, filter by experiment + score_type.

    Returns a long-format DataFrame. Default = ``2013_reduced_repeat`` ×
    ``Naturalness`` (dense block, fully crossed without replication).
    """
    clean_dir = clean_dir or DEFAULT_CLEAN_DIR
    path = clean_dir / "bttf_long.csv"
    df = pd.read_csv(path)
    df = df[(df["experiment"] == experiment)
            & (df["score_type"] == score_type)].copy()
    return normalise_columns(df)


def generate_synthetic_ga(
    n_systems: int = 5,
    n_items: int = 40,
    L_pool: int = 20,
    K: int = 2,
    sigma2_int: float = 0.16,
    sigma2_eval: float = 0.66,
    sigma2_ga: float = 0.08,
    seed: int = 42,
    system_means: Optional[list[float]] = None,
    rating_range: tuple[float, float] = (1.0, 5.0),
    design: str = "fully_crossed_no_rep",
    sigma2_int_per_sys: Optional[dict] = None,
    sigma2_eval_per_sys: Optional[dict] = None,
    system_labels: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Generate synthetic ratings under the §1.1 model with σ²_lisSys.

    Model::

        Y_ijℓ = sys_mean[i] + (αβ)_ij + (γα)_ℓi + ε_ijℓ
              with (αβ)_ij ~ N(0, σ²_int(i))
                   (γα)_ℓi ~ N(0, σ²_lisSys)
                   ε_ijℓ  ~ N(0, σ²_eval(i))

    σ²_int(i) and σ²_eval(i) are per-system if the corresponding
    ``*_per_sys`` dict is provided (keys = system labels), else
    homoscedastic at the scalar value. σ²_lisSys is global (the
    heteroscedastic version is rarely measured in practice).

    Three designs:

    - ``fully_crossed_no_rep`` (default): every listener rates every
      (system, item) cell exactly once. k_ℓ = n_items for every pair
      → σ²_lisSys is identifiable from the d_ℓj decomposition. K_cell
      = L_pool. BTTF-style.

    - ``random_K``: each (system, item) cell receives ratings from K
      distinct listeners drawn from L_pool. K_cell = K but k_ℓ varies
      and is small at K = 2 + small L_pool → risks structural WAIT.

    - ``latin_square_partial``: listeners grouped in blocks of K
      sharing one items block. Same budget as random_K but k_ℓ ≈
      items-per-block → σ²_lisSys identifiable ~3× sooner.

    Default σ²_int / σ²_eval are Blizzard-EH1-like on 1-60 scale via
    ``rating_range``; ``sigma2_ga = 0.08`` is a deliberately low
    synthetic default (1-5 scale).
    """
    if system_labels is None:
        system_labels = [f"S{i:02d}" for i in range(n_systems)]
    else:
        n_systems = len(system_labels)
    if system_means is None:
        lo, hi = rating_range
        span = hi - lo
        # Spread from 0.9·span down to 0.2·span around midpoint
        system_means = [
            lo + 0.9 * span - i * (0.7 * span) / max(1, n_systems - 1)
            for i in range(n_systems)
        ]
    rng = np.random.default_rng(seed)
    systems = list(system_labels)
    items = [f"I{j:02d}" for j in range(n_items)]
    listeners = [f"L{ell:03d}" for ell in range(L_pool)]

    # Per-system σ² resolvers (fall back to scalar when no per-sys dict).
    def _s2_int(s: str) -> float:
        if sigma2_int_per_sys and s in sigma2_int_per_sys:
            return float(sigma2_int_per_sys[s])
        return float(sigma2_int)

    def _s2_eval(s: str) -> float:
        if sigma2_eval_per_sys and s in sigma2_eval_per_sys:
            return float(sigma2_eval_per_sys[s])
        return float(sigma2_eval)

    # Random effects ----------------------------------------------------
    # (αβ)_ij : interaction system × item, drawn once per (s, j) so it
    # is shared across all listeners who rate that cell. Variance is
    # per-system σ²_int(s). This is the proper §1.1 interaction —
    # *not* an item main effect.
    interaction_eff = {
        (s, j): rng.normal(0, np.sqrt(_s2_int(s)))
        for s in systems for j in range(n_items)
    }
    # (γα)_ℓi : listener × system interaction, drawn once per (ℓ, s),
    # shared across all items the listener rates on that system.
    listener_sys = {
        (ell, s): rng.normal(0, np.sqrt(sigma2_ga))
        for ell in listeners for s in systems
    }

    rows = []
    lo_rating, hi_rating = rating_range

    def _rating(ell, item_idx, system, s_idx):
        eps = rng.normal(0, np.sqrt(_s2_eval(system)))
        val = (system_means[s_idx]
               + interaction_eff[(system, item_idx)]
               + listener_sys[(ell, system)] + eps)
        return int(round(np.clip(val, lo_rating, hi_rating)))

    if design == "fully_crossed_no_rep":
        for j, item in enumerate(items):
            for ell in listeners:
                for s_idx, system in enumerate(systems):
                    rows.append(dict(listener_id=ell, item=item,
                                     system=system,
                                     rating=_rating(ell, j, system, s_idx)))
    elif design == "random_K":
        for j, item in enumerate(items):
            for s_idx, system in enumerate(systems):
                sampled = rng.choice(listeners, size=min(K, L_pool),
                                     replace=False)
                for ell in sampled:
                    rows.append(dict(listener_id=ell, item=item,
                                     system=system,
                                     rating=_rating(ell, j, system, s_idx)))
    elif design == "latin_square_partial":
        # Block design: listeners are bundled into groups of size K,
        # each group is assigned one block of items_per_block items,
        # and every (item × system) cell inside a group receives K
        # ratings (= one per listener in the group). This guarantees
        # k_ℓ ≥ items_per_block paired items for every pair → MoM
        # σ²_lisSys is identifiable as soon as 3 listeners have
        # finished their block, ~K_target × 3 ≈ 6 listeners total.
        # Same total budget as random_K (every (item × system) cell
        # gets K ratings, all n_items × n_systems cells filled).
        # Items are visited globally just like random_K so σ²_int is
        # estimated on the full n_items pool (no loss of items-side
        # generalisability).
        n_blocs = max(1, L_pool // K)
        items_per_block = max(1, n_items // n_blocs)
        for b in range(n_blocs):
            block_items = items[b * items_per_block:
                                (b + 1) * items_per_block]
            # Tail items go to the last block to keep the design tidy
            if b == n_blocs - 1:
                block_items = items[b * items_per_block:]
            block_listeners = listeners[b * K: (b + 1) * K]
            for item in block_items:
                j = items.index(item)
                for s_idx, system in enumerate(systems):
                    for ell in block_listeners:
                        rows.append(dict(listener_id=ell, item=item,
                                         system=system,
                                         rating=_rating(ell, j, system,
                                                        s_idx)))
    else:
        raise ValueError(
            f"unknown design '{design}'; expected "
            f"'fully_crossed_no_rep', 'random_K', or "
            f"'latin_square_partial'")

    df = pd.DataFrame(rows)
    return normalise_columns(df)


def eh1_calibration() -> dict:
    """Load EH1 ratings, return measured σ² per system + means.

    Used by the EH1-* presets so the simulator reproduces EH1's
    heteroscedasticity (σ²_int(i), σ²_eval(i)) and the realised
    system means rather than synthetic placeholders. σ²_lisSys is
    not identifiable on EH1 (1 listener / 1 paragraph design); we
    import the BTTF-measured ratio σ²_lisSys/σ²_int ≈ **1.5** from
    the `2013_reduced_repeat × Naturalness` block (era-matched to
    Blizzard 2013 — HMM, unit-selection, hybrid systems). The
    global BTTF median (2.7) is inflated by the modern DNN palette
    (only_dnn) and would over-state the listener-pool floor by
    ~50 %. See PLAN.md §5.3 + memory project_bttf_lissys_ratio.
    """
    from .state import load_blizzard_eh1  # local to avoid circular
    from ..variance import estimate_components
    df = load_blizzard_eh1("overall")
    ve = estimate_components(df)
    systems = sorted(df["system"].unique())
    sys_means = df.groupby("system")["rating"].mean().to_dict()
    return {
        "system_labels": systems,
        "system_means": [float(sys_means[s]) for s in systems],
        "sigma2_int_per_sys": {s: float(ve.sigma2_int_per_sys[s])
                               for s in systems},
        "sigma2_eval_per_sys": {s: float(ve.sigma2_eval_per_sys[s])
                                for s in systems},
        "sigma2_int_mean": float(ve.sigma2_int),
        "sigma2_eval_mean": float(ve.sigma2_eval),
        # σ²_lisSys ratio borrowed from BTTF — EH1 design cannot
        # identify σ²_lisSys directly (1 listener / 1 paragraph rule
        # → k_ℓ = 1). The 1.5 multiplier is the σ²_lisSys/σ²_int
        # ratio measured on BTTF's `2013_reduced_repeat × Naturalness`
        # block (4 systems, HMM/unit-selection/hybrid, era-matched to
        # Blizzard 2013). Using the BTTF global median 2.7 would
        # over-state the listener-pool floor by ~50 % because that
        # figure is inflated by the `only_dnn` palette (FastPitch,
        # Tacotron × WaveGAN/WaveNet — modern DNN, post-2013).
        # Cf. PLAN.md §5.3 + memory project_bttf_lissys_ratio.
        "sigma2_ga": float(1.5 * ve.sigma2_int),
        "n_items": int(df["item"].nunique()),
    }


def make_eh1_simparams(
    design: str = "fully_crossed_no_rep",
    L_pool: int = 30,
    n_items: Optional[int] = None,
    K: int = 2,
) -> dict:
    """Build simparams dict for a calibrated EH1-like simulation.

    Loads measured σ²_int(i), σ²_eval(i), system_means via
    ``eh1_calibration()`` and packages them for
    ``generate_synthetic_ga``. The σ²_lisSys is global at the
    BTTF-borrowed value (1.5·mean σ²_int, era-matched to Blizzard
    2013 ; see ``eh1_calibration`` docstring for why not 2.7).
    """
    cal = eh1_calibration()
    if n_items is None:
        n_items = cal["n_items"]
    return dict(
        n_systems=len(cal["system_labels"]),
        n_items=n_items,
        L_pool=L_pool,
        K=K,
        sigma2_int=cal["sigma2_int_mean"],  # scalar fallback
        sigma2_eval=cal["sigma2_eval_mean"],
        sigma2_ga=cal["sigma2_ga"],
        rating_range=(1.0, 60.0),
        design=design,
        system_labels=cal["system_labels"],
        system_means=cal["system_means"],
        sigma2_int_per_sys=cal["sigma2_int_per_sys"],
        sigma2_eval_per_sys=cal["sigma2_eval_per_sys"],
    )


# ---------------------------------------------------------------------------
# Replay history
# ---------------------------------------------------------------------------


@dataclass
class HistoryFrame:
    """Snapshot of all per-pair Decisions at a given replay timestep."""

    t: int                       # number of ratings fed so far
    n_items_so_far: int          # number of *distinct* items seen up to t
    items_equivalent: float      # cursor / mean-ratings-per-item — items completed
                                 # in a fully-crossed design (i.e. the unit
                                 # the +N recommendation speaks in)
    decisions: dict              # (sys_a, sys_b) → Decision
    n_pairs_total: int
    n_stop: int            # STOP_SEP only (0 ∉ CI)
    n_continue: int
    n_wait: int
    n_corpus_limit: int
    n_listener_limit: int = 0
    n_stop_equiv: int = 0  # strict TOST equivalence (CI ⊂ ±δ_equiv)


def replay_history(
    df: pd.DataFrame,
    controller_kwargs: dict,
    batch_size: int = 5,
    shuffle_seed: Optional[int] = None,
    pair_subset: Optional[list[tuple[str, str]]] = None,
    n_workers: Optional[int] = None,
) -> list[HistoryFrame]:
    """Replay the ratings stream through the controller batch-by-batch.

    At each batch end, snapshot the per-pair Decision for every pair in
    ``pair_subset`` (or all pairs if None). Returns the list of
    HistoryFrame, one per batch.

    ``shuffle_seed`` randomises the ratings order (useful for Blizzard
    EH1 where session_id ordering is arbitrary). If None, the natural
    DataFrame order is preserved (useful for BTTF where step_idx
    already encodes session position).

    ``n_workers``: when ≥ 2, dispatch the per-pair Decisions inside
    each batch to a ``ProcessPoolExecutor`` of that size. Each worker
    rebuilds a controller on its own slice of pairs from the snapshot
    of ratings up to the batch boundary. Sequential when None or 1.
    """
    df = normalise_columns(df)
    if shuffle_seed is not None:
        df = df.sample(frac=1.0, random_state=shuffle_seed).reset_index(
            drop=True)

    systems = sorted(df["system"].unique())
    if pair_subset is None:
        pair_subset = list(combinations(systems, 2))

    n_total = len(df)
    # Items-equivalent divisor: empirical average ratings-per-item
    # observed on the full df. Design-agnostic (works for fully
    # crossed, random_K, panel, …). One "item equivalent" = the
    # number of ratings expected to fully cover a single item under
    # the realised design.
    n_items_total = max(1, int(df["item"].nunique()))
    ratings_per_item_full = max(1, n_total / n_items_total)
    history: list[HistoryFrame] = []

    if n_workers is not None and n_workers >= 2:
        # Parallel path: spawn the pool ONCE, reuse across batches.
        # Each batch dispatches a chunked list of pairs; workers
        # rebuild the controller from the snapshot of ratings up to
        # the batch boundary.
        n_workers = min(n_workers, len(pair_subset))
        # Slice pairs into n_workers chunks
        chunk_size = max(1, (len(pair_subset) + n_workers - 1) // n_workers)
        pair_chunks = [pair_subset[i:i + chunk_size]
                       for i in range(0, len(pair_subset), chunk_size)]
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            cursor = 0
            while cursor < n_total:
                end = min(cursor + batch_size, n_total)
                cursor = end
                ratings_so_far = df.iloc[:cursor]
                futures = [
                    pool.submit(_decide_pairs_in_state,
                                ratings_so_far, controller_kwargs, chunk)
                    for chunk in pair_chunks
                ]
                decisions: dict[tuple[str, str], Decision] = {}
                n_stop = n_stop_eq = n_continue = 0
                n_wait = n_corpus = n_lis_lim = 0
                for fut in futures:
                    for pair, dec in fut.result():
                        if dec is None:
                            continue
                        decisions[pair] = dec
                        if dec.verdict == "STOP":
                            n_stop += 1
                        elif dec.verdict == "STOP_EQUIV":
                            n_stop_eq += 1
                        elif dec.verdict == "WAIT":
                            n_wait += 1
                        elif dec.verdict == "CONTINUE":
                            n_continue += 1
                        elif dec.verdict == "LISTENER_LIMIT":
                            n_lis_lim += 1
                        else:
                            n_corpus += 1
                n_items_so_far = int(
                    df.iloc[:cursor]["item"].nunique())
                items_equivalent = cursor / ratings_per_item_full
                history.append(HistoryFrame(
                    t=cursor, n_items_so_far=n_items_so_far,
                    items_equivalent=items_equivalent,
                    decisions=decisions,
                    n_pairs_total=len(pair_subset),
                    n_stop=n_stop, n_continue=n_continue,
                    n_wait=n_wait, n_corpus_limit=n_corpus,
                    n_listener_limit=n_lis_lim,
                    n_stop_equiv=n_stop_eq,
                ))
        return history

    # Sequential path (default)
    ctrl = AnytimeMonitor(**controller_kwargs)
    cursor = 0
    while cursor < n_total:
        end = min(cursor + batch_size, n_total)
        ctrl.add_ratings(df.iloc[cursor:end])
        cursor = end

        decisions = {}
        n_stop = n_stop_eq = n_continue = 0
        n_wait = n_corpus = n_lis_lim = 0
        for sa, sb in pair_subset:
            try:
                dec = ctrl.decision(sa, sb)
            except (ValueError, Exception):
                continue
            decisions[(sa, sb)] = dec
            if dec.verdict == "STOP":
                n_stop += 1
            elif dec.verdict == "STOP_EQUIV":
                n_stop_eq += 1
            elif dec.verdict == "WAIT":
                n_wait += 1
            elif dec.verdict == "CONTINUE":
                n_continue += 1
            elif dec.verdict == "LISTENER_LIMIT":
                n_lis_lim += 1
            else:
                n_corpus += 1

        n_items_so_far = int(df.iloc[:cursor]["item"].nunique())
        items_equivalent = cursor / ratings_per_item_full
        history.append(HistoryFrame(
            t=cursor, n_items_so_far=n_items_so_far,
            items_equivalent=items_equivalent,
            decisions=decisions,
            n_pairs_total=len(pair_subset),
            n_stop=n_stop, n_continue=n_continue,
            n_wait=n_wait, n_corpus_limit=n_corpus,
            n_listener_limit=n_lis_lim,
            n_stop_equiv=n_stop_eq,
        ))
    return history


def dominating_pair_at(frame: HistoryFrame) -> Optional[tuple[str, str]]:
    """Find the worst-Ψ pair still in CONTINUE at this frame.

    Falls back to None if all pairs have STOPped or all are in WAIT.
    Used by the UI to focus the per-pair diagnostic panel.
    """
    worst_psi = -1.0
    worst_pair = None
    for pair, dec in frame.decisions.items():
        if dec.verdict == "CONTINUE" and dec.psi_half_width is not None:
            if dec.psi_half_width > worst_psi:
                worst_psi = dec.psi_half_width
                worst_pair = pair
    return worst_pair
