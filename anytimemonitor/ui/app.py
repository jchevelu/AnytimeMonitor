"""AnytimeMonitor — Streamlit demo for the adaptive listening-test tool.

Run from the project root:

    streamlit run anytimemonitor/ui/app.py

Features:
- Three preloaded examples (synthetic σ²_lisSys>0, Blizzard 2013 EH1,
  BTTF 2013_reduced_repeat × Naturalness) + custom CSV upload.
- Sidebar with controller defaults (MDE, K, L_pool, costs, …).
- 4-panel diagnostic figure (Ψ_eff, |δ̂|, +items needed, verdict counts).
- Time-machine slider: drag to inspect any past timestep ; vertical
  red bar marks t*, the right side of the plot greys out.
- Verdict + two-lever advice for the dominating CONTINUE pair at t*.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Optional

# Ensure the project root is on sys.path so the `anytimemonitor`
# package resolves when Streamlit launches this file directly as
# `__main__` (relative imports `from .plotting` would fail otherwise).
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from anytimemonitor.avci import eta_from_n_planned  # noqa: E402
from anytimemonitor.ui.plotting import (  # noqa: E402
    build_focus_figure,
    build_verdict_counts_figure,
)
from anytimemonitor.ui.state import (  # noqa: E402
    HistoryFrame,
    dominating_pair_at,
    generate_synthetic_ga,
    load_bttf,
    make_eh1_simparams,
    normalise_columns,
    replay_history,
)

# Constrain native BLAS / OpenMP thread pools to a single thread. numpy/scipy
# size their thread pools to the *host* core count, which on a shared /
# constrained host (Streamlit Cloud) over-subscribes and intermittently
# segfaults during the bootstrap. threadpoolctl applies the limit at *runtime*
# (env vars are read too late — Streamlit imports numpy before running this
# file). Kept module-global so it persists for the whole script run.
try:
    from threadpoolctl import threadpool_limits  # noqa: E402
    _BLAS_LIMIT = threadpool_limits(limits=1)
except Exception:  # threadpoolctl is optional; full threading if absent
    _BLAS_LIMIT = None


st.set_page_config(
    page_title="AnytimeMonitor — adaptive listening-test demo",
    layout="wide",
)

# Responsive CSS for the several side-by-side rows below. Each row is a
# keyed st.container so the rules stay scoped. Shared idiom: flex-wrap on
# the columns row + a per-column min-width (`flex: 1 0 <basis>px`) so the
# pair sits side by side until the window can't hold both at that width,
# then stacks full-width. Bump a basis to stack sooner.
#
# The focus-pair figure is special: matplotlib can't reflow, so the app
# renders both a 1×3 and a 3×1 version and a media query shows one — 1×3
# above 1800px viewport (compact height on a big screen, doesn't push the
# detail/advice blocks down), 3×1 below. Tune the 1800px to taste.
st.markdown(
    """
    <style>
    /* Trim Streamlit's tall default top padding to reclaim a few lines
       above the main title. */
    .block-container,
    [data-testid="stMainBlockContainer"] {
        padding-top: 1.5rem !important;
    }
    .st-key-tablefig_row [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap;
    }
    .st-key-tablefig_row [data-testid="stHorizontalBlock"]
        > [data-testid="stColumn"] {
        flex: 1 0 440px !important;
    }
    /* Banner: verdict metrics (left) ↔ verdict-counts plot (right). */
    .st-key-banner_row [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap;
    }
    .st-key-banner_row [data-testid="stHorizontalBlock"]
        > [data-testid="stColumn"] {
        flex: 1 0 360px !important;
    }
    /* Keep the verdict-counts plot roughly the banner's height. */
    .st-key-vcounts_box img {
        max-height: 220px !important;
        width: auto !important;
        max-width: 100% !important;
        display: block;
    }
    /* Focus-pair figure orientation: 1×3 on a wide screen, 3×1 below
       the breakpoint (matplotlib can't reflow, so we render both and
       hide one). */
    @media (min-width: 1800px) { .st-key-focusfig_v { display: none; } }
    @media (max-width: 1799.98px) { .st-key-focusfig_h { display: none; } }
    /* Side by side: the horizontal figure only ever shows on a wide
       screen (= beside the table), so cap its height to ~the table's so
       it doesn't overrun the table on a very wide screen. */
    .st-key-focusfig_h img {
        max-height: 330px !important;
        width: auto !important;
        max-width: 100% !important;
        display: block;
        margin: 0 auto;
    }
    /* When the table↔figure row stacks (narrow), give the pairs table a
       couple more rows — there is vertical room now that the figure is
       below it. Best-effort: a dataframe's height is a fixed prop, so
       this only takes effect if the grid honours its container resize.
       Breakpoint ≈ where the row stacks; tune it. */
    @media (max-width: 1180px) {
        .st-key-tablefig_row [data-testid="stDataFrameResizable"],
        .st-key-tablefig_row [data-testid="stDataFrame"] {
            height: 377px !important;
        }
    }
    /* Same stack-when-squeezed behaviour for the "Focus pair detail ↔
       Two-lever advice" row lower down. Safe to use a descendant selector
       here: neither block contains a nested st.columns(), so this only
       matches the top-level split. */
    .st-key-detail_advice_row [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap;
    }
    .st-key-detail_advice_row [data-testid="stHorizontalBlock"]
        > [data-testid="stColumn"] {
        flex: 1 0 440px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


with st.sidebar:
    st.title("AnytimeMonitor")
    st.caption("Adaptive controller for TTS-MOS listening tests")

    st.subheader("Data source")
    source = st.radio(
        "Choose a dataset",
        options=[
            "Upload CSV",
            "Synthetic",
            "EH1-like simulated, fully crossed",
            "EH1-like simulated, K=2 Latin-square partial",
            "BTTF 2013_reduced_repeat (Naturalness)",
        ],
        index=0,
        label_visibility="collapsed",
    )

    uploaded: Optional[pd.DataFrame] = None
    synth_params: dict = {}
    if source == "Synthetic":
        synth_params = {
            "n_systems": st.slider("# systems", 2, 12, 5),
            "n_items": st.slider("# items", 10, 400, 40, step=10),
            "L_pool": st.slider("L_pool (recruited listeners)", 4, 200, 20),
            "K": st.slider("K (listeners per cell)", 1, 10, 2),
            "sigma2_int": st.number_input("σ²_int", 0.0, 5.0, 0.16,
                                          step=0.02),
            "sigma2_eval": st.number_input("σ²_eval", 0.0, 5.0, 0.66,
                                           step=0.02),
            "sigma2_ga": st.number_input("σ²_lisSys", 0.0, 5.0, 0.08,
                                         step=0.02),
            "seed": st.number_input("seed", 0, 9999, 42),
        }
        latin = st.checkbox(
            "Latin-square partial design", value=True,
            help="Block design: listeners are grouped in blocks of K "
                 "sharing one items block. Same budget as random K, "
                 "much faster σ²_lisSys convergence, no signal bias.",
        )
        synth_params["design"] = ("latin_square_partial" if latin
                                  else "random_K")
    elif source == "Upload CSV":
        upl = st.file_uploader(
            "CSV with listener_id, item, system, rating columns "
            "(synonyms session_id/user_id, paragraph/audio, score "
            "auto-renamed).",
            type=["csv"],
        )
        if upl is not None:
            uploaded = pd.read_csv(upl)

    st.markdown("---")
    st.subheader("Rating scale")
    # Default scale per data source. EH1 is 1-60 ; Synthetic and
    # BTTF Naturalness are 1-5 ; Upload CSV is auto-detected from
    # the data (or 1-5 fallback before a file is loaded).
    if source in ("EH1-like simulated, fully crossed",
                  "EH1-like simulated, K=2 Latin-square partial"):
        scale_min_default, scale_max_default = 1.0, 60.0
    elif source == "Upload CSV" and uploaded is not None:
        rating_col = None
        for cand in ("rating", "score", "value"):
            if cand in uploaded.columns:
                rating_col = cand
                break
        if rating_col is not None:
            scale_min_default = float(uploaded[rating_col].min())
            scale_max_default = float(uploaded[rating_col].max())
        else:
            scale_min_default, scale_max_default = 1.0, 5.0
    else:
        scale_min_default, scale_max_default = 1.0, 5.0
    # Override only makes sense for Upload CSV (a CSV may not span the
    # full intended scale — e.g. nobody scored 1 or 5 in this sample
    # but the scale design is 1-5). For the simulated / known presets,
    # the scale is fixed by construction, no override needed.
    if source == "Upload CSV":
        scale_override = st.checkbox(
            "Override scale bounds (use if CSV does not span full scale)",
            value=False)
        if scale_override:
            scale_min = st.number_input("Scale min",
                                        value=scale_min_default, step=1.0)
            scale_max = st.number_input("Scale max",
                                        value=scale_max_default, step=1.0)
        else:
            scale_min, scale_max = scale_min_default, scale_max_default
    else:
        scale_min, scale_max = scale_min_default, scale_max_default
    scale_range = float(scale_max - scale_min)
    st.caption(f"Scale: [{scale_min:g}, {scale_max:g}] "
               f"(range = {scale_range:g})")

    st.subheader("Controller settings")
    show_psi_panel = st.checkbox(
        "Show Ψ_eff panel in the focus figure", value=False,
        help="Adds a standalone Ψ_eff(t) panel to the focus figure. Off "
             "by default: the ±Ψ_eff envelope on the |δ̂| panel already "
             "shows the confidence interval the verdict is read from. "
             "Turn on to also see the precision trajectory on its own "
             "scale (with the δ_equiv/2 gate).")
    show_listeners_panel = st.checkbox(
        "Show +listeners panel in the focus figure", value=False,
        help="Adds a panel for the +listeners predictor (toward the "
             "headline target; the controller does not split it "
             "SEP/EQUIV like +items). Off by default — items is the "
             "primary lever. A flatline at the items-bound sentinel "
             "(-1) means no number of listeners reaches the target.")
    # δ_sep slider hidden in V2.6 : STOP_SEP fires on the classical
    # anytime-valid criterion (0 ∉ CI) regardless of δ_sep, and δ_equiv
    # is now always explicit, so the slider had no visible effect.
    # We keep mde_threshold = δ_equiv internally (single-MDE TOST
    # semantics) so the Decision dataclass and offline N_max
    # dimensioning remain coherent if ever re-exposed.
    deq_pct = st.slider(
        "δ_equiv (% of scale range, equivalence margin)",
        0.5, 50.0, 10.0, step=0.5,
        help="The smallest gap worth paying for: AnytimeMonitor will not "
             "spend extra budget trying to separate two systems whose "
             "difference is below ±δ_equiv. It does NOT claim the systems "
             "are equal — with enough data any non-zero gap eventually "
             "separates; δ_equiv just caps the cost of chasing a negligible "
             "one. Technically: STOP_EQUIV fires when the CI is fully "
             "inside ±δ_equiv AND Ψ_eff ≤ δ_equiv/2; STOP_SEP separately "
             "fires when 0 ∉ CI (classical anytime-valid rejection).")
    delta_equiv: Optional[float] = float(deq_pct / 100.0 * scale_range)
    mde_threshold: float = delta_equiv
    st.caption(f"δ_equiv absolute = {delta_equiv:.3f} "
               f"(= {deq_pct:g}% of scale range)")

    st.markdown("**Budget caps** (terminal verdicts on exhaustion)")
    n_max_corpus_enabled = st.checkbox(
        "Enable items budget cap (CORPUS_LIMIT verdict)",
        value=False)
    n_max_corpus_setting: Optional[int] = (
        int(st.number_input("n_max_corpus (per-pair items)",
                            min_value=1, max_value=100000, value=500,
                            step=10))
        if n_max_corpus_enabled else None)
    l_max_listeners_enabled = st.checkbox(
        "Enable listeners budget cap (LISTENER_LIMIT verdict)",
        value=False)
    l_max_listeners_setting: Optional[int] = (
        int(st.number_input("l_max_listeners (per-pair listeners)",
                            min_value=2, max_value=10000, value=30,
                            step=1))
        if l_max_listeners_enabled else None)

    st.markdown("**Two-lever costs**")
    cost_per_item = st.number_input("cost_per_item", 0.01, 1000.0, 1.0,
                                    step=0.5)
    cost_per_listener = st.number_input("cost_per_listener", 0.01, 1000.0,
                                        20.0, step=0.5)

    with st.expander("Advanced settings"):
        alpha = st.slider("α (AVCI nominal coverage)", 0.001, 0.20, 0.05,
                          step=0.005)
        sigma2_ga_aggregator = st.selectbox(
            "σ²_lisSys bootstrap aggregator",
            options=["median", "mean", "q95", "None (disabled)"],
            index=0,
        )
        sigma2_ga_aggregator = (None if sigma2_ga_aggregator
                                == "None (disabled)"
                                else sigma2_ga_aggregator)
        cold_start_ga_ratio = st.slider("cold_start_ga_ratio", 0.0, 3.0,
                                        2.7, step=0.1)
        avci_wait_min_listeners_kge2 = st.slider(
            "avci_wait_min_listeners_kge2", 0, 20, 3, step=1)
        avci_wait_max_ci_ratio = st.slider(
            "avci_wait_max_ci_ratio", 1.0, 50.0, 5.0, step=0.5)
        eta_mode = st.radio(
            "AVCI tightening η (fixed a priori — never tune to the data)",
            ["From planned budget N_planned", "Manual η"],
            index=0,
            help="η = 1/√(N_planned) sets the scale the boundary is tuned "
                 "to. It is our rule, not Howard's: they place the "
                 "boundary's optimum at t ≈ 8.21/η² (Proposition 3). The "
                 "anytime guarantee holds for ANY fixed η — η is "
                 "efficiency, not validity.")
        if eta_mode == "From planned budget N_planned":
            avci_n_planned = int(st.number_input(
                "N_planned (planned #items per system)", min_value=1,
                value=240, step=10,
                help="§7 survey median 480 ratings/system at K=2 ⇒ "
                     "N=240 (validated census)."))
            avci_eta = None  # computed controller-side from N_planned
            st.caption(f"η = 1/√{avci_n_planned} = "
                       f"{eta_from_n_planned(avci_n_planned):.4f}")
        else:
            avci_n_planned = None
            avci_eta = st.slider("avci_eta", 0.05, 0.5, 0.07, step=0.01)
        st.warning(
            "Report this η and reuse it at every subsequent look — whatever "
            "the data show. Changing it mid-test voids the guarantee.")
        guard_mode = st.radio(
            "Listener-floor guard (a-priori prior on σ²_lisSys)",
            ["From measured band (r₀)", "Manual σ²₀", "Off"],
            index=0,
            help="Bounds the listener floor below by a declared prior so a "
                 "small pool cannot under-estimate it (coverage guard). "
                 "r₀ path adds a ×1.5 validity margin internally; the "
                 "explicit σ²₀ is taken as given (expert path).")
        if guard_mode == "From measured band (r₀)":
            guard_kwargs = dict(avci_lissys_floor_r0=float(st.number_input(
                "r₀ (σ²_lisSys/σ²_eval world edge)", min_value=0.0,
                value=0.36, step=0.02,
                help="0.36 = frontier of the r_lisSys band measured on "
                     "Blizzard ∪ BTTF (paper §6).")))
        elif guard_mode == "Manual σ²₀":
            guard_kwargs = dict(avci_lissys_floor_sigma2=float(
                st.number_input("σ²₀ (absolute)", min_value=0.0,
                                value=0.24, step=0.01)))
        else:
            guard_kwargs = dict(avci_lissys_floor_r0=0.0)

        import os
        # Parallelism (ProcessPool) is unsafe on shared/threaded hosts:
        # forking from Streamlit's threaded server segfaults with native
        # libs (numpy/scipy). Force sequential + hide the control there.
        # Primary switch = a `force_serial` secret the app owner sets on
        # Streamlit Community Cloud (applies to all users); an env var and
        # the Cloud mount-path are auto-fallbacks so the shared demo stays
        # safe even if the secret is unset. On a dedicated machine the
        # multi-core slider is offered. On such shared hosts we also run a
        # cheaper replay (coarser time-machine + smaller bootstrap) so a
        # preset stays responsive on a single core — see MAX_FRAMES below.
        force_serial = (
            os.environ.get("ANYTIMEMONITOR_FORCE_SERIAL") == "1"
            or Path("/mount/src").is_dir()          # Streamlit Community Cloud
        )
        if not force_serial:
            try:
                force_serial = bool(st.secrets.get("force_serial", False))
            except Exception:
                force_serial = False                # no secrets file (local)

        batch_size = st.slider(
            "batch_size (replay granularity — smaller = finer "
            "time-machine but slower)", 5, 200, 50, step=5)
        # Smaller bootstrap on shared hosts (wider CIs, ~2.5x faster);
        # full precision on a dedicated machine.
        avci_bootstrap_B = st.slider(
            "bootstrap B (smaller = faster, less precise CI)",
            20, 500, 20 if force_serial else 50, step=10)

        if force_serial:
            n_workers = 1
        else:
            max_cores = max(2, (os.cpu_count() or 4))
            n_workers = st.slider(
                "n_workers (parallel pairs ; 1 = sequential, "
                f"max {max_cores}). Raise for a speed-up on a dedicated "
                "multi-core machine.", 1, max_cores,
                min(8, max_cores), step=1)


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def _load_synth(**kwargs):
    return generate_synthetic_ga(**kwargs)


@st.cache_data(show_spinner=False)
def _load_eh1_simulated(seed: int = 42):
    return generate_synthetic_ga(
        seed=seed,
        **make_eh1_simparams(design="fully_crossed_no_rep", L_pool=30),
    )


@st.cache_data(show_spinner=False)
def _load_eh1_simulated_latin(seed: int = 42):
    return generate_synthetic_ga(
        seed=seed,
        **make_eh1_simparams(design="latin_square_partial",
                             L_pool=30, n_items=200, K=2),
    )


@st.cache_data(show_spinner=False)
def _load_bttf():
    return load_bttf(experiment="2013_reduced_repeat",
                     score_type="Naturalness")


df: Optional[pd.DataFrame] = None
data_label = ""
if source == "Synthetic":
    df = _load_synth(**synth_params)
    design_label = (
        "Latin-square partial"
        if synth_params["design"] == "latin_square_partial"
        else "random K")
    data_label = (
        f"Synthetic ({synth_params['n_systems']}×"
        f"{synth_params['n_items']}×L={synth_params['L_pool']}, "
        f"K={synth_params['K']}, {design_label}, "
        f"σ²_int={synth_params['sigma2_int']:.2f}, "
        f"σ²_eval={synth_params['sigma2_eval']:.2f}, "
        f"σ²_lisSys={synth_params['sigma2_ga']:.2f})"
    )
elif source == "EH1-like simulated, fully crossed":
    df = _load_eh1_simulated(seed=42)
    data_label = (
        f"EH1-like simulated (fully crossed): 11 systems × 11 items × "
        f"30 listeners, σ² and system means **calibrated on EH1 data** "
        f"(heteroscedastic per system, σ²_eval ∈ [38, 110], "
        f"σ²_int ∈ [0, 4.3] on the 1–60 slider). σ²_lisSys = 1.5·mean "
        f"σ²_int (BTTF era-matched ratio, EH1 design cannot identify "
        f"it directly)."
    )
elif source == "EH1-like simulated, K=2 Latin-square partial":
    df = _load_eh1_simulated_latin(seed=42)
    data_label = (
        f"EH1-like K=2 Latin-square: 11 systems × 200 items × 30 "
        f"listeners in blocks of K=2. σ²_int(i), σ²_eval(i) and "
        f"system means **calibrated on EH1 PARAGRAPHS** "
        f"(heteroscedastic); σ²_lisSys **imported from BTTF** "
        f"(1.5 × mean σ²_int, era-matched to Blizzard 2013) since "
        f"EH1's 1-listener / 1-paragraph design does not identify "
        f"it. Same total budget as K=2 sparse (random_K) but "
        f"k_ℓ ≈ 13 per pair. Allocation positional → no "
        f"signal-driven bias."
    )
elif source == "BTTF 2013_reduced_repeat (Naturalness)":
    df = _load_bttf()
    data_label = "BTTF 2013_reduced_repeat × Naturalness"
elif source == "Upload CSV" and uploaded is not None:
    df = normalise_columns(uploaded)
    data_label = f"Uploaded ({len(uploaded)} rows)"


# ---------------------------------------------------------------------------
# Replay history
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner="Replaying ratings stream…")
def _cached_replay(df_payload: bytes, controller_kwargs: dict,
                   batch_size: int, shuffle_seed: int,
                   n_workers: int = 1) -> list[HistoryFrame]:
    # df_payload = df.to_parquet(... ) for cache key stability ; here we
    # pass the actual df via a serialised form so streamlit can hash it.
    # shuffle_seed = -1 is the cache-stable sentinel for "no shuffle".
    import io
    df = pd.read_parquet(io.BytesIO(df_payload))
    return replay_history(
        df, controller_kwargs, batch_size=batch_size,
        shuffle_seed=(shuffle_seed if shuffle_seed >= 0 else None),
        n_workers=n_workers if n_workers >= 2 else None,
    )


def _df_to_bytes(df: pd.DataFrame) -> bytes:
    import io
    buf = io.BytesIO()
    df.to_parquet(buf)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Main panel
# ---------------------------------------------------------------------------


st.title("AnytimeMonitor — adaptive listening-test controller")

if df is None:
    st.info("👈 Pick a dataset in the sidebar.")
    st.stop()

st.caption(
    f"**Dataset**: {data_label}  ·  {len(df)} ratings, "
    f"{df['system'].nunique()} systems, "
    f"{df['listener_id'].nunique()} distinct listeners, "
    f"{df['item'].nunique()} distinct items."
)

# Warn when a user-defined cap is smaller than the dataset's actual
# scope. With the V2.6 LIMIT-defer-to-CONTINUE rule, verdicts toggle
# as new ratings arrive once the cap is touched but the other lever
# can still close — intended behaviour, but confusing unless the
# user knows the cap is under-dimensioned.
_cap_warnings = []
if (l_max_listeners_setting is not None
        and l_max_listeners_setting < df['listener_id'].nunique()):
    _cap_warnings.append(
        f"`l_max_listeners = {l_max_listeners_setting}` < "
        f"dataset has {df['listener_id'].nunique()} distinct listeners")
if (n_max_corpus_setting is not None
        and n_max_corpus_setting < df['item'].nunique()):
    _cap_warnings.append(
        f"`n_max_corpus = {n_max_corpus_setting}` < "
        f"dataset has {df['item'].nunique()} distinct items")
if _cap_warnings:
    st.info(
        "ℹ️ Cap smaller than dataset: " + " ; ".join(_cap_warnings)
        + ". LISTENER_LIMIT / CORPUS_LIMIT verdicts may toggle to "
        "CONTINUE as new ratings arrive (intended behaviour, not a "
        "bug — review the cap in the sidebar if this is unexpected).")

# Build controller kwargs
controller_kwargs = dict(
    mde_threshold=mde_threshold,
    delta_equiv=delta_equiv,
    alpha=alpha,
    cold_start_ga_ratio=cold_start_ga_ratio,
    sigma2_ga_aggregator=sigma2_ga_aggregator,
    avci_wait_min_listeners_kge2=int(avci_wait_min_listeners_kge2),
    avci_wait_max_ci_ratio=float(avci_wait_max_ci_ratio),
    avci_bootstrap_B=int(avci_bootstrap_B),
    avci_bootstrap_seed=0,
    n_max_corpus=n_max_corpus_setting,
    l_max_listeners=l_max_listeners_setting,
)
# Pass EXACTLY ONE of avci_n_planned / avci_eta — the controller rejects
# both (the radio already enforces this); η is computed controller-side.
if avci_n_planned is not None:
    controller_kwargs["avci_n_planned"] = int(avci_n_planned)
else:
    controller_kwargs["avci_eta"] = float(avci_eta)
# Listener-floor guard (same exactly-one pattern, from the guard radio).
controller_kwargs.update(guard_kwargs)

# Use a deterministic shuffle for the simulated streams (no meaningful
# natural ordering); for BTTF and uploaded CSVs, preserve the row
# order (BTTF has step_idx-encoded session position, uploaded CSVs are
# the user's responsibility).
shuffle_seed = (42
                if source in (
                    "Synthetic",
                    "EH1-like simulated, fully crossed",
                    "EH1-like simulated, K=2 Latin-square partial")
                else None)

# On shared / single-core hosts, coarsen the time-machine to at most
# MAX_FRAMES steps (adaptive to dataset size) so a preset stays responsive;
# the batch_size slider still applies verbatim on a dedicated machine.
MAX_FRAMES = 20
eff_batch = int(batch_size)
if force_serial:
    eff_batch = max(eff_batch, -(-len(df) // MAX_FRAMES))   # ceil ⇒ ≤ MAX_FRAMES
    st.warning(
        "⏳ **Sequential mode (shared host).** A preset can take ~1 min and the "
        "time-machine is coarser (≤ 20 steps, smaller bootstrap). For full "
        "speed, precision and granularity, run it locally on a multi-core "
        "machine: clone [the GitLab repo]"
        "(https://gitlab.inria.fr/expression/tools/anytimemonitor) and "
        "`streamlit run anytimemonitor/ui/app.py` "
        "(or `pip install anytimemonitor[ui]` for the library).")

with st.spinner("Replaying ratings stream…"):
    history = _cached_replay(
        _df_to_bytes(df),
        controller_kwargs,
        eff_batch,
        -1 if shuffle_seed is None else int(shuffle_seed),
        n_workers=int(n_workers),
    )

if not history:
    st.error("Replay produced no history. Check the input data.")
    st.stop()

# ---------------------------------------------------------------------------
# Verdict counts (inline above slider) + time-machine slider
# ---------------------------------------------------------------------------


# We compute a preliminary frame for the verdict counts shown above
# the slider — it will be refreshed once t_star is selected.
t_max = history[-1].t
t_values = [f.t for f in history]

# Single slider gradated in ratings (native batch unit, no precision
# loss). Two-line caption underneath shows the equivalent in items
# (the unit the +N recommendation speaks in).
t_star = st.slider(
    "🕒 Time-machine cursor",
    min_value=t_values[0],
    max_value=t_max,
    value=t_max,
    step=t_values[1] - t_values[0] if len(t_values) > 1 else 1,
)
frame_at = max((f for f in history if f.t <= t_star),
               key=lambda f: f.t, default=history[0])
st.caption(
    f"**t\\* = {frame_at.t} ratings** &nbsp; · &nbsp; "
    f"**≈ {frame_at.items_equivalent:.1f} items** "
    f"({frame_at.n_items_so_far} distinct items seen so far)"
)


# Pre-compute the actual STOP frame for each pair (first batch where
# the pair's verdict became STOP / STOP_EQUIV, or None if it never
# did). Used to confront the tool's +N prediction at t* against the
# ground truth observed later in the same replay.
def _compute_actual_stop_per_pair(history_list):
    out: dict = {}
    seen: set = set()
    for f in history_list:
        for pair, dec in f.decisions.items():
            if pair in seen:
                continue
            if dec.verdict in ("STOP", "STOP_EQUIV"):
                out[pair] = f
                seen.add(pair)
    return out


actual_stop_per_pair = _compute_actual_stop_per_pair(history)

# Colour each count to match the verdict-counts plot beside it
# (plotting.py `colors=[...]`) so the banner and the plot share one
# colour legend. Dark-red LISTENER_LIMIT is the lowest-contrast on a
# dark theme — bump it here if it reads poorly.
VERDICT_COLORS = {
    "STOP":           "#4a9d4d",
    "STOP_EQUIV":     "#5bc0de",
    "CONTINUE":       "#f0a020",
    "WAIT":           "#888888",
    "CORPUS_LIMIT":   "#c44040",
    "LISTENER_LIMIT": "#7d2a2a",
}
_verdict_metrics = [
    ("✓ STOP", "STOP", frame_at.n_stop),
    ("≈ STOP_EQUIV", "STOP_EQUIV", getattr(frame_at, "n_stop_equiv", 0)),
    ("▶ CONTINUE", "CONTINUE", frame_at.n_continue),
    ("⏸ WAIT", "WAIT", frame_at.n_wait),
    ("⚠ CORPUS_LIMIT", "CORPUS_LIMIT", frame_at.n_corpus_limit),
    ("⚠ LISTENER_LIMIT", "LISTENER_LIMIT",
     getattr(frame_at, "n_listener_limit", 0)),
]


def _verdict_box(verdict_key, body_md):
    """Render a verdict headline tinted with VERDICT_COLORS[verdict_key]
    (coloured left border + faint fill) so it matches the banner metrics
    and the pairs-table rows — including grey WAIT, which has no native
    Streamlit alert box. ``body_md`` may contain markdown."""
    c = VERDICT_COLORS.get(verdict_key, "#888888")
    # Markdown is NOT parsed inside a raw-HTML block, so the **bold** /
    # *italic* in body_md would show literally — convert them to
    # <strong>/<em> by hand before embedding.
    body = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", body_md)
    body = re.sub(r"\*(.+?)\*", r"<em>\1</em>", body)
    # Padding + radius matched to Streamlit's native alert boxes
    # (st.success/info/warning) so this sits at the same height as the
    # native box next to it (e.g. the Two-lever cheapest-option banner).
    st.markdown(
        f"<div style='background:{c}1f;border-left:5px solid {c};"
        f"padding:1rem 1rem;border-radius:0.5rem'>{body}</div>",
        unsafe_allow_html=True,
    )


def _n_terminal(f):
    """Count pairs in any terminal state (decided or budget-exhausted)."""
    return (f.n_stop + getattr(f, "n_stop_equiv", 0)
            + f.n_corpus_limit + getattr(f, "n_listener_limit", 0))


# First all-terminal indicator (every pair decided or budget-exhausted).
first_all_stop = next(
    (f for f in history
     if _n_terminal(f) == f.n_pairs_total and f.n_pairs_total > 0),
    None,
)

# Banner row: title + verdict metrics + first-all-stop (left) |
# verdict-counts plot (right). The plot is aggregate (focus-pair-
# independent) and is the instrument for placing the time-machine slider,
# so it lives here next to the banner — not in the focus-pair figure.
# The "### Verdict at t*" title sits inside the left column (beside the
# plot) rather than full-width above it, to save a line. Stacks when narrow.
banner_row = st.container(key="banner_row")
with banner_row:
    col_metrics, col_vcounts = st.columns([3, 2])

with col_metrics:
    st.markdown("### Verdict at t*")
    # 6 verdict metrics as one HTML flex row — NOT st.columns(6), so the
    # banner_row flex CSS (which targets stHorizontalBlock) does not reach
    # in and reflow the metrics.
    _cells = "".join(
        f"<div style='flex:1 1 90px;min-width:78px'>"
        # nowrap on the label so a long one (⚠ LISTENER_LIMIT) never wraps
        # to 2 lines — flexbox then keeps the cell ≥ its label width, so the
        # value below stays aligned with the other metrics (no shifted-0).
        f"<span style='color:{VERDICT_COLORS[_k]};font-size:0.85rem;"
        f"font-weight:600;white-space:nowrap'>{_lab}</span><br>"
        f"<span style='color:{VERDICT_COLORS[_k]};font-size:1.9rem;"
        f"font-weight:700'>{_v}</span></div>"
        for _lab, _k, _v in _verdict_metrics
    )
    st.markdown(
        "<div style='display:flex;flex-wrap:wrap;gap:0.6rem;"
        f"line-height:1.15'>{_cells}</div>",
        unsafe_allow_html=True,
    )
    if first_all_stop is None:
        st.caption(
            "📍 **First all-STOP**: not reached on this stream "
            "(still pairs in CONTINUE or WAIT at the end)."
        )
    else:
        reached_emoji = "✅" if t_star >= first_all_stop.t else "🔜"
        st.caption(
            f"{reached_emoji} **First all-STOP @ "
            f"t = {first_all_stop.t} ratings · "
            f"≈ {first_all_stop.items_equivalent:.1f} items**  "
            f"(no more CONTINUE / WAIT verdicts after this point)."
        )

with col_vcounts:
    # Keyed container so the height-cap CSS targets only this plot.
    with st.container(key="vcounts_box"):
        st.pyplot(build_verdict_counts_figure(history, t_star),
                  width="stretch")

# Design diagnostic: detect a design where a large share of pairs is
# permanently blocked in `wait_low_listeners` and surface a hint that
# a Latin-square partial design would unblock them without bias. The
# hint is suppressed when the current dataset is already known to be
# Latin-square (EH1 K=2 Latin preset or Synthetic with the Latin
# checkbox ticked) — re-explaining Latin to a Latin run is noise.
is_known_latin = (
    source == "EH1-like simulated, K=2 Latin-square partial"
    or (source == "Synthetic"
        and synth_params.get("design") == "latin_square_partial")
)
last_low_listener_share = 0.0
if frame_at.n_pairs_total > 0:
    n_wait_low = sum(
        1 for dec in frame_at.decisions.values()
        if dec.verdict == "WAIT"
        and dec.sigma2_ga_source_avci == "wait_low_listeners")
    last_low_listener_share = n_wait_low / frame_at.n_pairs_total
if last_low_listener_share >= 0.5 and not is_known_latin:
    caveat = (" If your stream is already a Latin-square partial "
              "(listeners grouped in blocks of K sharing one items "
              "block), this message is not actionable — it is a "
              "design diagnostic computed on the observed k_ℓ matrix."
              if source == "Upload CSV" else "")
    st.info(
        "💡 **Design hint** — more than half of the pairs at t* are "
        "in `wait_low_listeners` (= each listener saw <2 items in "
        "common per pair). At the same K, switching to a "
        "**Latin-square partial design** (listeners grouped in "
        "blocks of K sharing one items block) would unblock these "
        "pairs without any signal-driven bias."
        + caveat +
        " Try the *Synthetic* preset with the Latin checkbox ticked, "
        "or the *EH1-like K=2 Latin-square partial* preset, to "
        "see the gap side-by-side."
    )


# ---------------------------------------------------------------------------
# Focus pair selection — clickable dataframe (one row per pair)
# ---------------------------------------------------------------------------


focus_pair_auto = dominating_pair_at(frame_at)

# Build a tabular view of all pairs at t* — verdict, |δ̂|, Ψ_eff, and
# the +items / +listeners recommendation when available. Ordering goes
# from "needs attention" to "resolved" :
#   1. WAIT             — estimator not ready (often actionable
#                         upstream: more data, design change)
#   2. CONTINUE         — still running, the live action zone
#   3. CORPUS_LIMIT /
#      LISTENER_LIMIT   — terminal, budget exhausted
#   4. STOP_EQUIV       — terminal, declared equivalent within
#                         tolerance (didn't separate strictly)
#   5. STOP             — terminal, clean strict separation (no
#                         further attention needed)
verdict_order = {"WAIT": 1, "CONTINUE": 2,
                 "CORPUS_LIMIT": 3, "LISTENER_LIMIT": 3,
                 "STOP_EQUIV": 4, "STOP": 5}
verdict_emoji = {"STOP": "✓", "STOP_EQUIV": "≈",
                 "CONTINUE": "▶", "WAIT": "⏸", "CORPUS_LIMIT": "⚠",
                 "LISTENER_LIMIT": "⚠"}


def _row_for(dec) -> dict:
    return {
        "pair": f"{dec.system_a} vs {dec.system_b}",
        "verdict": f"{verdict_emoji.get(dec.verdict, '?')} {dec.verdict}",
        "δ̂": round(dec.diff_mean, 3),
        "Ψ_eff": (round(dec.psi_half_width, 3)
                  if dec.psi_half_width is not None else None),
        "+items": (dec.n_more_items if dec.n_more_items >= 0
                   else ("pool-bound" if dec.n_more_items == -1
                         else "WAIT" if dec.n_more_items == -2
                         else "—")),
        "+listeners": (dec.n_more_listeners
                       if (dec.n_more_listeners is not None
                           and dec.n_more_listeners >= 0)
                       else ("items-bound"
                             if dec.n_more_listeners == -1
                             else "WAIT"
                             if dec.n_more_listeners == -2
                             else "—")),
    }


def _numeric_or_inf(v):
    """Coerce a +items / +listeners cell to a numeric sort key.

    Plain ints sort by value (ascending = closest-to-resolution
    first); sentinel strings (`pool-bound`, `items-bound`, `WAIT`,
    `—`) and None sort to +∞ so they sink to the bottom of each
    verdict group.
    """
    if isinstance(v, (int, float)):
        return float(v)
    return float("inf")


pairs_rows = sorted(
    (_row_for(dec) for dec in frame_at.decisions.values()),
    key=lambda r: (
        verdict_order.get(r["verdict"].split(" ", 1)[1], 9),
        _numeric_or_inf(r["+items"]),
        _numeric_or_inf(r["+listeners"]),
        -(r["Ψ_eff"] or -1.0),
    ),
)

def _color_row_by_verdict(row: pd.Series) -> list:
    """pandas Styler.apply callback — paints each row by its verdict.

    Background colour + explicit dark text colour so the table stays
    readable in Streamlit's dark theme (default text is white, which
    is invisible on the pale backgrounds we use).
    """
    v = (row["verdict"].split(" ", 1)[1]
         if " " in row["verdict"] else row["verdict"])
    bg = {
        "STOP":           "#d4edda",  # green   (clean rejection)
        "STOP_EQUIV":     "#d1ecf1",  # blue    (equiv within tolerance)
        "CONTINUE":       "#fff3cd",  # amber   (still running)
        "WAIT":           "#e9ecef",  # grey    (estimator not ready)
        "CORPUS_LIMIT":   "#f8d7da",  # red     (items budget exhausted)
        "LISTENER_LIMIT": "#f8d7da",  # red     (listeners budget exhausted)
    }.get(v, "")
    if not bg:
        return [""] * len(row)
    return [f"background-color: {bg}; color: #212529;"] * len(row)


# Pairs table (left) ↔ 4-panel figure (right) live in a SINGLE expander:
# they are two views of the same thing (clicking a table row focuses the
# figure), so collapsing one without the other would be confusing. The
# table is rendered first because the figure consumes the focus_pair set
# by the row selection. The two columns stack full-width when the window
# is too narrow to keep both above their ~440px floor (see the flex CSS
# near the top of the file).
with st.expander("📋 Pairs at t* + focus figure (click a row to focus)",
                 expanded=True):
    layout_row = st.container(key="tablefig_row")
    with layout_row:
        # Equal split when side by side; the real proportioning and the
        # stack-when-squeezed behaviour are governed by the flex CSS.
        col_table, col_fig = st.columns(2)

    with col_table:
        if pairs_rows:
            df_pairs = pd.DataFrame(pairs_rows)
            # `+items` / `+listeners` mix ints (n_more) with sentinel
            # strings ("pool-bound", "WAIT", "—"), so pandas types them
            # `object`. pyarrow infers the column type from the first
            # value and then chokes on the other kind ("Expected bytes,
            # got a 'int' object"). Sorting already happened on the raw
            # dicts above, so casting the display columns to homogeneous
            # str here is harmless and makes them Arrow-serialisable.
            for _col in ("+items", "+listeners"):
                df_pairs[_col] = df_pairs[_col].astype(str)
            df_styled = df_pairs.style.apply(_color_row_by_verdict, axis=1)
            event = st.dataframe(
                df_styled,
                hide_index=True,
                width="stretch",
                # Fixed height (~8.5 rows) so the table is a comfortable,
                # stable size next to the figure rather than growing with
                # the pair count. Tune to taste.
                height=311,
                on_select="rerun",
                selection_mode="single-row",
                key="pairs_table",
            )
            selected_rows = (event.selection.rows
                             if event and event.selection else [])
        else:
            selected_rows = []
            st.markdown("_no pairs available at this t*_")

    # Resolve focus_pair from the dataframe selection, falling back to
    # the dominating pair if no row is clicked yet. The index check
    # guards against stale selection state when the dataset changes:
    # Streamlit keeps the widget's selection.rows under "pairs_table"
    # even if the new dataset has fewer pairs than the previous index.
    if selected_rows and 0 <= selected_rows[0] < len(pairs_rows):
        row_label = pairs_rows[selected_rows[0]]["pair"]
        a, b = row_label.split(" vs ")
        focus_pair = (a, b)
    else:
        focus_pair = focus_pair_auto

    # Focus-pair 3-panel figure (right column), driven by focus_pair.
    # Matplotlib can't reflow, so we render BOTH orientations and let CSS
    # show one: 1×3 horizontal on a wide screen (compact height, doesn't
    # push the detail/advice blocks down), 3×1 vertical on a narrow one.
    # The .st-key-focusfig_{h,v} media-query toggle lives near the top.
    actual_stop_frame = (actual_stop_per_pair.get(focus_pair)
                         if focus_pair else None)
    _fig_kwargs = dict(
        history=history, t_star=t_star, focus_pair=focus_pair,
        mde_threshold=mde_threshold, delta_equiv=delta_equiv,
        actual_stop_t=actual_stop_frame.t if actual_stop_frame else None,
        show_psi=show_psi_panel,
        show_listeners=show_listeners_panel,
    )
    with col_fig:
        with st.container(key="focusfig_h"):
            st.pyplot(build_focus_figure(**_fig_kwargs, orientation="h"),
                      width="stretch")
        with st.container(key="focusfig_v"):
            st.pyplot(build_focus_figure(**_fig_kwargs, orientation="v"),
                      width="stretch")


# ---------------------------------------------------------------------------
# Focus pair detail + two-lever advice — two side-by-side blocks that stack
# when the window is too narrow (see the .st-key-detail_advice_row flex CSS
# near the top of the file). No common expander: each block keeps its own
# inner expanders, which Streamlit forbids only when nested inside an outer
# one. The blocks are independent — Two-lever re-runs the controller at t*.
# ---------------------------------------------------------------------------


# Current focus pair shown once, full-width above both columns, so the
# verdict line of each block (Focus detail / Two-lever) starts at the
# same height instead of Focus detail being pushed one line down.
if focus_pair is not None:
    st.markdown(f"**Focus pair: {focus_pair[0]} vs {focus_pair[1]}**")

detail_advice_row = st.container(key="detail_advice_row")
with detail_advice_row:
    col_detail, col_advice = st.columns(2)

with col_detail:
    st.markdown("### Focus pair detail at t*")

    with st.container():
        if focus_pair is not None and focus_pair in frame_at.decisions:
            dec = frame_at.decisions[focus_pair]
            if dec.verdict == "WAIT":
                reason = dec.sigma2_ga_source_avci or "unknown"
                reason_human = {
                    "wait_low_listeners":
                        "too few listeners with ≥2 paired items",
                    "wait_wide_ci":
                        "σ̂²_lisSys bootstrap CI too wide",
                }.get(reason, reason)
                _verdict_box("WAIT", f"⏸ **WAIT** — {reason_human}. "
                             "Keep collecting ratings.")
            elif dec.verdict == "STOP":
                _verdict_box("STOP", f"✓ **STOP** "
                             f"(δ̂={dec.diff_mean:+.3f}, "
                             f"Ψ={dec.psi_half_width:.3f}, "
                             f"plancher={dec.plancher_avci:.3f})")
            elif dec.verdict == "STOP_EQUIV":
                _verdict_box("STOP_EQUIV", f"≈ **STOP_EQUIV** "
                             f"(δ̂={dec.diff_mean:+.3f}, "
                             f"Ψ={dec.psi_half_width:.3f}, "
                             f"plancher={dec.plancher_avci:.3f})")
            elif dec.verdict == "CONTINUE":
                psi_str = (f"{dec.psi_half_width:.3f}"
                           if dec.psi_half_width is not None else "n/a")
                plancher_str = (f"{dec.plancher_avci:.3f}"
                                if dec.plancher_avci is not None else "n/a")
                _verdict_box("CONTINUE", f"▶ **CONTINUE** "
                             f"(δ̂={dec.diff_mean:+.3f}, "
                             f"Ψ={psi_str}, "
                             f"plancher={plancher_str})")

                # Prediction-vs-actual: if this pair did STOP later in the
                # replay, confront the +N prediction at t* with the ground
                # truth observed downstream.
                if (actual_stop_frame is not None
                        and dec.n_more_items is not None
                        and dec.n_more_items >= 0):
                    # Convert n_more_items (items) into ratings via the
                    # empirical ratings-per-item density of this stream,
                    # to match the granularity of items_equivalent.
                    if frame_at.items_equivalent > 0 and frame_at.t > 0:
                        ratings_per_item_eq = (frame_at.t
                                               / max(frame_at.items_equivalent,
                                                     1e-9))
                    else:
                        ratings_per_item_eq = 1.0
                    predicted_stop_t = (frame_at.t
                                        + dec.n_more_items
                                        * ratings_per_item_eq)
                    predicted_stop_items_eq = (frame_at.items_equivalent
                                               + dec.n_more_items)
                    actual_stop_items_eq = actual_stop_frame.items_equivalent
                    # V2.6 — the prediction is now tagged with the terminal
                    # the tool was actually targeting at t* (STOP_SEP vs
                    # STOP_EQUIV). The fair comparison is only meaningful
                    # when the actual downstream terminal matches the
                    # predicted one ; otherwise the +N number was for a
                    # different goal and the discrepancy is not a calibration
                    # error, just a verdict-type mismatch.
                    predicted_terminal = (
                        getattr(dec, "predicted_terminal_avci", None)
                        or "STOP")
                    dec_actual = actual_stop_frame.decisions.get(focus_pair)
                    actual_verdict = (
                        dec_actual.verdict if dec_actual is not None
                        else "STOP")
                    fair_compare = (
                        predicted_terminal == actual_verdict
                        or (predicted_terminal == "STOP"
                            and actual_verdict == "STOP"))
                    pred_label = (
                        "STOP_SEP" if predicted_terminal == "STOP"
                        else "STOP_EQUIV")
                    st.markdown(
                        f"   - 🎯 **Prediction at t\\***: "
                        f"+{dec.n_more_items} items → "
                        f"**{pred_label}** @ "
                        f"≈ {predicted_stop_items_eq:.1f} items "
                        f"(t ≈ {predicted_stop_t:.0f} ratings)"
                    )
                    if fair_compare:
                        delta_items = (predicted_stop_items_eq
                                       - actual_stop_items_eq)
                        if abs(delta_items) < 0.5:
                            accuracy = "✅ on target"
                        elif delta_items > 0:
                            accuracy = (
                                f"📈 overestimated by "
                                f"{delta_items:.1f} items "
                                f"({100*delta_items/max(actual_stop_items_eq, 1e-9):+.0f}%)")
                        else:
                            accuracy = (
                                f"📉 underestimated by "
                                f"{-delta_items:.1f} items "
                                f"({100*delta_items/max(actual_stop_items_eq, 1e-9):+.0f}%)")
                        st.markdown(
                            f"   - 🟢 **Actual {actual_verdict}** "
                            f"(observed downstream): "
                            f"≈ {actual_stop_items_eq:.1f} items "
                            f"(t = {actual_stop_frame.t} ratings) — "
                            f"{accuracy}"
                        )
                    else:
                        st.markdown(
                            f"   - 🟢 **Actual {actual_verdict}** "
                            f"(observed downstream): "
                            f"≈ {actual_stop_items_eq:.1f} items "
                            f"(t = {actual_stop_frame.t} ratings)."
                        )
                        st.caption(
                            f"Not directly comparable : the +N prediction "
                            f"was for **{pred_label}**, but the pair "
                            f"actually finished in **{actual_verdict}** "
                            f"— a different terminal verdict. "
                            f"The +N value was a forecast for the goal "
                            f"the tool was targeting at t*, not for the "
                            f"verdict that ultimately fired."
                        )
                elif (actual_stop_frame is None
                      and dec.n_more_items is not None
                      and dec.n_more_items >= 0):
                    pred_term = (getattr(dec, "predicted_terminal_avci", None)
                                 or "STOP")
                    pred_label_lo = ("STOP_SEP" if pred_term == "STOP"
                                     else "STOP_EQUIV")
                    st.markdown(
                        f"   - 🎯 **Prediction at t\\***: +{dec.n_more_items}"
                        f" items to reach **{pred_label_lo}**, but this "
                        f"pair never reached any terminal in the "
                        f"remainder of the stream."
                    )

                # V2.6 — the headline +items line lives in the "🎯
                # Prediction at t*" block above (it already names the
                # terminal). The three predictors (+items to SEP,
                # +items to EQUIV, +listeners to headline target) are
                # surfaced in an expander below the summary, to avoid
                # redundancy while still giving the user a knife-edge
                # diagnostic when both n_more values are close.
                n_sep_pred = getattr(dec, "n_more_items_sep_avci", None)
                n_eq_pred = getattr(dec, "n_more_items_equiv_avci", None)

                def _fmt_pred(n):
                    if n is None or n == -1:
                        return "infeasible"
                    return f"+{n}"
                with st.expander("📊 All predictors (SEP / EQUIV / listeners)",
                                 expanded=False):
                    st.markdown(
                        f"- **+items → STOP_SEP** : {_fmt_pred(n_sep_pred)}")
                    st.markdown(
                        f"- **+items → STOP_EQUIV** : {_fmt_pred(n_eq_pred)}")
                    nlis = dec.n_more_listeners
                    lis_str = (_fmt_pred(nlis) if nlis is not None
                               else "infeasible")
                    st.markdown(
                        f"- **+listeners** (toward headline target) : "
                        f"{lis_str}")
                    st.caption(
                        "Headline (the 🎯 Prediction line) picks the "
                        "smaller-n option between SEP and EQUIV. "
                        "When both are close in magnitude, the terminal "
                        "type can flip between successive batches as "
                        "δ̂ drifts past δ_equiv/2.")

                # Post-mortem, shown after the predictors so the order
                # mirrors the rest (headline -> predictors -> post-mortem):
                # what moved between t* and the actual STOP.
                if (actual_stop_frame is not None
                        and dec.n_more_items is not None
                        and dec.n_more_items >= 0):
                    dec_stop = actual_stop_frame.decisions.get(focus_pair)
                    if dec_stop is not None:
                        def _fmt(v, prec=3):
                            return ("n/a" if pd.isna(v)
                                    else f"{v:.{prec}f}")

                        def _delta(a, b, prec=3):
                            if pd.isna(a) or pd.isna(b):
                                return "—"
                            d = b - a
                            sign = "+" if d >= 0 else ""
                            return f"{sign}{d:.{prec}f}"
                        snap = pd.DataFrame([
                            {"At t*": _fmt(dec.diff_mean),
                             "At actual STOP": _fmt(dec_stop.diff_mean),
                             "Δ": _delta(dec.diff_mean, dec_stop.diff_mean),
                             "Quantity": "δ̂ (mean diff)"},
                            {"At t*": _fmt(dec.sigma2_ga_estimate_avci),
                             "At actual STOP":
                                 _fmt(dec_stop.sigma2_ga_estimate_avci),
                             "Δ": _delta(dec.sigma2_ga_estimate_avci,
                                         dec_stop.sigma2_ga_estimate_avci),
                             "Quantity": "σ̂²_lisSys"},
                            {"At t*": _fmt(dec.sigma2_proxy_avci),
                             "At actual STOP":
                                 _fmt(dec_stop.sigma2_proxy_avci),
                             "Δ": _delta(dec.sigma2_proxy_avci,
                                         dec_stop.sigma2_proxy_avci),
                             "Quantity":
                                 "σ̂²_proxy (= σ²_int+σ²_lisSys+σ²_eval, "
                                 "pair sum)"},
                            {"At t*": _fmt(dec.plancher_avci),
                             "At actual STOP": _fmt(dec_stop.plancher_avci),
                             "Δ": _delta(dec.plancher_avci,
                                         dec_stop.plancher_avci),
                             "Quantity": "plancher"},
                            {"At t*": _fmt(dec.psi_half_width),
                             "At actual STOP":
                                 _fmt(dec_stop.psi_half_width),
                             "Δ": _delta(dec.psi_half_width,
                                         dec_stop.psi_half_width),
                             "Quantity": "Ψ_eff (half-width)"},
                        ])[["Quantity", "At t*", "At actual STOP", "Δ"]]
                        with st.expander(
                                "🔎 What moved between t* and actual STOP?",
                                expanded=False):
                            st.dataframe(snap, hide_index=True,
                                         width="stretch")
                            st.caption(
                                "Read this as a post-mortem on the +N "
                                "prediction. The dominant Δ flags the "
                                "main source of error : a Δ on σ̂²_lisSys "
                                "or σ̂²_proxy says variance estimates "
                                "shifted ; a Δ on δ̂ says the signal itself "
                                "drifted as more listeners were added. "
                                "Formal sensitivity decomposition (∂N/∂x · "
                                "Δx) is left as future work."
                            )

            elif dec.verdict in ("CORPUS_LIMIT", "LISTENER_LIMIT"):
                psi_str = (f"{dec.psi_half_width:.3f}"
                           if dec.psi_half_width is not None else "n/a")
                if dec.verdict == "CORPUS_LIMIT":
                    axis = f"items budget reached ({dec.n_items} items)"
                else:
                    n_lis = (dec.n_listeners
                             if dec.n_listeners is not None else "?")
                    axis = f"listeners budget reached ({n_lis} listeners)"
                _verdict_box(
                    dec.verdict,
                    f"⚠ **{dec.verdict}** — {axis} before STOP_SEP could "
                    f"fire. The test halted on a budget cap ; this is "
                    f"*not* strict statistical equivalence (CI ⊂ ±δ_equiv) "
                    f"— the pair is undecidable within the configured "
                    f"budget. (δ̂={dec.diff_mean:+.3f}, Ψ_eff={psi_str})"
                )
            else:
                st.markdown(f"⚠ **{dec.verdict}**")

            # Even for STOP verdicts, show *when* the first STOP happened
            # — useful when the slider sits on a post-STOP frame and the
            # admin wants to see "how early could we have stopped?"
            if (dec.verdict in ("STOP", "STOP_EQUIV")
                    and actual_stop_frame is not None
                    and actual_stop_frame.t < frame_at.t):
                st.markdown(
                    f"   - 🟢 **First STOP fired @ "
                    f"{actual_stop_frame.items_equivalent:.1f} items "
                    f"(t = {actual_stop_frame.t} ratings)** — i.e. "
                    f"{frame_at.t - actual_stop_frame.t} ratings ago."
                )
        else:
            st.markdown("No focus pair to inspect at this t.")

with col_advice:
    st.markdown("### Two-lever advice @ t*")

    with st.container():
        if focus_pair is None or focus_pair not in frame_at.decisions:
            st.markdown("No focus pair to advise on.")
        else:
            # Build a fresh controller at t* by replaying up to that batch
            # (the cached history doesn't carry the live controller state).
            from anytimemonitor.controller import AnytimeMonitor as _ID
            ctrl_t = _ID(**controller_kwargs)
            # Match the shuffle policy of replay_history so the advice
            # operates on the exact same prefix the verdict was computed on.
            df_pos = df
            if shuffle_seed is not None:
                df_pos = df.sample(frac=1.0,
                                   random_state=int(shuffle_seed)).reset_index(
                    drop=True)
            ctrl_t.add_ratings(df_pos.iloc[:t_star])
            try:
                adv = ctrl_t.two_lever_advice(
                    focus_pair[0], focus_pair[1],
                    cost_per_item=cost_per_item,
                    cost_per_listener=cost_per_listener,
                )
            except Exception as e:
                adv = {"available": False, "reason": str(e)}

            if not adv.get("available", False):
                st.warning(f"Advice unavailable: {adv.get('reason', 'n/a')}")
            else:
                # Advice first: the headline recommendation, colour-coded by
                # the diagnostic — green when the target is reachable with
                # trade-off freedom (blend feasible), amber when only a single
                # lever reaches it (blend infeasible → constrained), red when
                # no lever reaches it at all ("unreachable").
                cheapest_key = adv["cheapest"]
                if cheapest_key == "unreachable":
                    st.error(
                        "🛑 **Unreachable** — no lever reaches target_v2 at "
                        "this budget / listener pool. Raise the budget or the "
                        "pool, or relax the target.")
                elif adv["blend"]["cost"] == float("inf"):
                    st.warning(
                        f"⚠ cheapest option: **{cheapest_key}** — reachable "
                        f"only on a single lever (blend infeasible), so the "
                        f"choice is constrained (see breakdown).")
                else:
                    st.success(f"💡 cheapest option: **{cheapest_key}**")
                st.markdown(f"**target_v2 = {adv['target_v2']:.3f}**, "
                            f"N_now = {adv['N_now']}, L_now = {adv['L_now']}")
                # Map technical statuses to a one-line user-friendly
                # explanation. The cost field hides as "infeasible" only
                # the truly unreachable case ; items_bound / pool_bound
                # are *actionable* diagnostics ("add items first" / "the
                # listener floor blocks").
                status_caption = {
                    "ok":          "feasible",
                    "items_bound": ("items_bound — at this N, even ∞ "
                                    "listeners cannot reach target ; "
                                    "the iid term (which only items can "
                                    "shrink) already exceeds target."),
                    "pool_bound":  ("pool_bound — the listener-pool floor "
                                    "already exceeds target ; only adding "
                                    "listeners can help (no number of "
                                    "items will)."),
                    "ill_posed":   ("ill_posed — costs or bootstrap "
                                    "decomposition unusable."),
                }
                # Detail: per-lever breakdown in an expander. Rendered as
                # stacked blocks (not st.columns) so it stays readable in a
                # narrow column and avoids nested-column layout quirks.
                with st.expander("📊 Per-lever breakdown", expanded=False):
                    st.markdown(f"**SE_iid = {adv['se_iid']:.4f}**, "
                                f"**SE_pool = {adv['se_pool']:.4f}**")
                    for key, label in [
                        ("items_only", "📦 items_only"),
                        ("listeners_only", "👥 listeners_only"),
                        ("blend", "⚖ blend (Lagr.)"),
                    ]:
                        opt = adv[key]
                        sgn_n = "+" if opt['delta_N'] > 0 else ""
                        sgn_l = "+" if opt['delta_L'] > 0 else ""
                        cost = (f"{opt['cost']:.1f}"
                                if opt['cost'] != float('inf')
                                else "infeasible on this lever")
                        st.markdown(
                            f"**{label}** — ΔN = {sgn_n}{opt['delta_N']}  ·  "
                            f"ΔL = {sgn_l}{opt['delta_L']}  ·  cost = {cost}")
                        st.caption(status_caption.get(
                            opt['status'], f"status: {opt['status']}"))


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------


st.markdown("---")
st.caption(
    "Built on the `anytimemonitor` package (v0.9.0): anytime-valid "
    "confidence sequences, per-pair verdicts, two-lever "
    "(items / listeners) budget advice. Code: "
    "[gitlab.inria.fr/expression/tools/anytimemonitor]"
    "(https://gitlab.inria.fr/expression/tools/anytimemonitor). "
    "Accompanies *Doing MOS — and its alternatives — well* "
    "(Chevelu & Barbot, Computer Speech &amp; Language SI)."
)
