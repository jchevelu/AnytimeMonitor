"""Diagnostic figures for the AnytimeMonitor demo UI.

Two figures, split by what they depend on:

- ``build_focus_figure`` — 3 focus-pair panels (Ψ_eff, |δ̂|, +items) over
  t, orientation-aware (1×3 row or 3×1 stack).
- ``build_verdict_counts_figure`` — aggregate verdict counts over t
  (focus-pair-independent), the instrument for placing the time-machine
  cursor ``t_star``.

Both draw a vertical red line at ``t_star`` and grey out the future.
Designed to be called from the Streamlit app at every slider tick.
"""
from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from .state import HistoryFrame


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _series_for_pair(history: list[HistoryFrame],
                     pair: tuple[str, str],
                     field: str) -> tuple[list[int], list[float]]:
    """Extract t-vs-field series for a single pair, skipping None."""
    ts: list[int] = []
    vals: list[float] = []
    for frame in history:
        dec = frame.decisions.get(pair)
        if dec is None:
            continue
        v = getattr(dec, field, None)
        if v is None:
            # Sentinel: render as NaN so matplotlib draws a gap
            ts.append(frame.t)
            vals.append(float("nan"))
        else:
            ts.append(frame.t)
            vals.append(float(v))
    return ts, vals


def _verdict_counts_series(
    history: list[HistoryFrame],
) -> tuple[list[int], dict[str, list[int]]]:
    ts = [f.t for f in history]
    return ts, {
        "STOP": [f.n_stop for f in history],
        "STOP_EQUIV": [getattr(f, "n_stop_equiv", 0) for f in history],
        "CONTINUE": [f.n_continue for f in history],
        "WAIT": [f.n_wait for f in history],
        "CORPUS_LIMIT": [f.n_corpus_limit for f in history],
        "LISTENER_LIMIT": [getattr(f, "n_listener_limit", 0)
                           for f in history],
    }


# ---------------------------------------------------------------------------
# Focus-pair figure (3 panels: Ψ_eff, |δ̂|, +items) — orientation-aware
# ---------------------------------------------------------------------------


def build_focus_figure(
    history: list[HistoryFrame],
    t_star: int,
    focus_pair: Optional[tuple[str, str]] = None,
    mde_threshold: float = 0.15,
    actual_stop_t: Optional[int] = None,
    delta_equiv: Optional[float] = None,
    orientation: str = "h",
    show_psi: bool = True,
    show_listeners: bool = False,
) -> plt.Figure:
    """Build the focus-pair diagnostic figure (2 or 3 panels).

    Always shown (vs t for the focus pair): |δ̂| with its ±Ψ_eff confidence
    envelope, and n_more_items. When ``show_psi`` is True, a standalone
    Ψ_eff panel is prepended (the envelope width on its own scale, with the
    δ_equiv/2 gate) — redundant with the envelope but useful to read the
    precision *trajectory* decoupled from δ̂. ``orientation='h'`` lays the
    panels in a row (wide/short); ``orientation='v'`` stacks them
    (narrow/tall). A red dashed line marks ``t_star`` and the area to its
    right is greyed out (the future the admin has not yet seen).

    The verdict-counts panel is not here: it is aggregate
    (focus-pair-independent), so it lives next to the "Verdict at t*"
    banner — see ``build_verdict_counts_figure``.
    """
    n = 2 + (1 if show_psi else 0) + (1 if show_listeners else 0)
    if orientation == "v":
        fig, axes = plt.subplots(n, 1, figsize=(5.2, 2.8 * n),
                                 constrained_layout=True)
    else:
        fig, axes = plt.subplots(1, n, figsize=(4.3 * n, 3.8),
                                 constrained_layout=True)
    # Panel order: [Ψ_eff?], |δ̂|, +items, [+listeners?].
    _it = iter(np.atleast_1d(axes))
    ax_psi = next(_it) if show_psi else None
    ax_delta = next(_it)
    ax_nmore = next(_it)
    ax_lis = next(_it) if show_listeners else None
    # Panels actually present, for the shared t_star / grid / marker loops.
    panels = [ax for ax in (ax_psi, ax_delta, ax_nmore, ax_lis)
              if ax is not None]

    t_min = history[0].t if history else 0
    t_max = history[-1].t if history else 1

    if focus_pair is not None:
        ts_psi, psi = _series_for_pair(history, focus_pair, "psi_half_width")
        ts_delta, delta = _series_for_pair(history, focus_pair, "diff_mean")
        delta_abs = [abs(d) if not np.isnan(d) else float("nan")
                     for d in delta]
        ts_nm, nm = _series_for_pair(history, focus_pair, "n_more_items")

        if ax_psi is not None:
            ax_psi.plot(ts_psi, psi, color="steelblue", lw=1.6, label="Ψ_eff")
        ax_delta.plot(ts_delta, delta_abs, color="darkorange", lw=1.6,
                      label="|δ̂|")
        # Uncertainty envelope: the AVCI half-width Ψ_eff around |δ̂|, i.e.
        # the confidence interval the verdict is read off. ts_psi == ts_delta
        # (same frames), so the arrays align index-for-index. The band's
        # lower edge clearing 0 ⟺ separation (CI excludes 0); its upper edge
        # below δ_equiv ⟺ equivalence — both readable straight off this panel.
        _da = np.asarray(delta_abs, dtype=float)
        _psi = np.asarray(psi, dtype=float)
        ax_delta.fill_between(ts_delta, np.clip(_da - _psi, 0.0, None),
                              _da + _psi, color="darkorange", alpha=0.18,
                              lw=0, label="±Ψ_t (AVCI)")
        # The "floor" at 0: when the band lifts off this line a white gap
        # opens beneath it ⟺ the CI has excluded 0 ⟺ STOP_SEP. A crisp
        # baseline makes that lift-off obvious.
        ax_delta.axhline(0.0, color="dimgray", lw=1.3, zorder=1.5)
        # V2.6 — the meaningful reference lines are δ_equiv/2 (the
        # STOP_EQUIV ceiling for Ψ_eff) and δ_equiv (the equivalence
        # band edge for |δ̂|). δ_sep was previously drawn here but is
        # inert in V2.6 default mode (effect_size_guard=False, no
        # STOP_SEP gating on |δ̂|−Ψ_eff ≥ δ_sep).
        if delta_equiv is not None:
            if ax_psi is not None:
                ax_psi.axhline(
                    delta_equiv / 2.0, color="purple", ls=":", lw=1,
                    label=f"δ_equiv/2 = {delta_equiv/2.0:.2f}")
            ax_delta.axhline(delta_equiv, color="purple", ls=":", lw=1,
                             label=f"δ_equiv = {delta_equiv:.2f}")

        # n_more: three series — headline (n_more_items), SEP target
        # (n_more_items_sep_avci), EQUIV target (n_more_items_equiv_avci).
        # Sentinel -1 / -2 rendered as red markers at the bottom.
        ts_nsep, nm_sep = _series_for_pair(
            history, focus_pair, "n_more_items_sep_avci")
        ts_neq, nm_eq = _series_for_pair(
            history, focus_pair, "n_more_items_equiv_avci")
        nm_main = [v if (not np.isnan(v) and v >= 0) else float("nan")
                   for v in nm]
        nm_sep_clean = [v if (not np.isnan(v) and v >= 0)
                        else float("nan") for v in nm_sep]
        nm_eq_clean = [v if (not np.isnan(v) and v >= 0)
                       else float("nan") for v in nm_eq]
        # Colour the two target predictions by their terminal — green =
        # STOP_SEP (matches the STOP verdict), blue = STOP_EQUIV (matches
        # the STOP_EQUIV verdict) — and the headline (the chosen min) in a
        # distinct purple, so the panel isn't three shades of green.
        ax_nmore.plot(ts_nsep, nm_sep_clean, color="#4a9d4d", lw=1.2,
                      ls="--", alpha=0.85, label="+items → STOP_SEP")
        ax_nmore.plot(ts_neq, nm_eq_clean, color="#5bc0de", lw=1.2,
                      ls="--", alpha=0.85,
                      label="+items → STOP_EQUIV")
        ax_nmore.plot(ts_nm, nm_main, color="#8e44ad", lw=2.2,
                      label="+items (headline)")
        # Plot sentinels as red markers below 0. Label the FIRST OCCURRENCE
        # of each code, not the first frame: a sentinel that only appears
        # mid-stream would otherwise sit on the axis with nothing naming it.
        _seen: set[int] = set()
        for tt, vv in zip(ts_nm, nm):
            if np.isnan(vv) or vv >= 0:
                continue
            code = int(vv)
            marker, name = {-1: ("rv", "pool-bound"),
                            -2: ("rs", "WAIT")}.get(code, ("rx", f"{code}"))
            ax_nmore.plot(tt, code, marker, ms=5,
                          label=None if code in _seen else name)
            _seen.add(code)

        # Optional +listeners panel: a single headline series (the
        # controller does not split it SEP/EQUIV like +items). Sentinel
        # -1 = items-bound (no number of listeners reaches the target —
        # the items floor dominates), -2 = WAIT.
        if ax_lis is not None:
            ts_nl, nl = _series_for_pair(history, focus_pair,
                                         "n_more_listeners")
            nl_main = [v if (not np.isnan(v) and v >= 0) else float("nan")
                       for v in nl]
            ax_lis.plot(ts_nl, nl_main, color="#1b8aa0", lw=2.0,
                        label="+listeners (headline)")
            _seen_l: set[int] = set()
            for tt, vv in zip(ts_nl, nl):
                if np.isnan(vv) or vv >= 0:
                    continue
                code = int(vv)
                marker, name = {-1: ("rv", "items-bound"),
                                -2: ("rs", "WAIT")}.get(code, ("rx", f"{code}"))
                ax_lis.plot(tt, code, marker, ms=5,
                            label=None if code in _seen_l else name)
                _seen_l.add(code)

        title_pair = f"{focus_pair[0]} vs {focus_pair[1]}"
    else:
        title_pair = "(no pair to focus)"

    # Common: t_star vertical line + future grey-out on every present panel.
    for ax in panels:
        ax.axvline(t_star, color="red", ls="--", lw=1.4, alpha=0.8)
        ax.axvspan(t_star, t_max + 1, alpha=0.12, color="grey", zorder=0)
        ax.set_xlim(t_min, t_max)
        ax.grid(True, ls=":", alpha=0.4)
        ax.set_xlabel("t (ratings)")

    # Actual STOP marker (green dashed) for the focus pair — shows the
    # ground truth against which the +N prediction at t* should be read.
    if actual_stop_t is not None:
        for ax in panels:
            ax.axvline(actual_stop_t, color="green", ls="--", lw=1.2,
                       alpha=0.75, label="realised STOP_SEP")

    # Only draw a legend if something labelled was actually plotted —
    # avoids matplotlib's "No artists with labels" warning when the
    # focus pair has no curve on a panel.
    if ax_psi is not None:
        ax_psi.set_title(f"Ψ_eff — {title_pair}")
        ax_psi.set_ylabel("Ψ_eff (AVCI half-width)")
        if ax_psi.get_legend_handles_labels()[0]:
            ax_psi.legend(loc="best", fontsize=9)

    ax_delta.set_title(f"|δ̂| — {title_pair}")
    ax_delta.set_ylabel("|δ̂| (paired difference)")
    if ax_delta.get_legend_handles_labels()[0]:
        ax_delta.legend(loc="best", fontsize=9)

    ax_nmore.set_title(f"+items needed — {title_pair}")
    ax_nmore.set_ylabel("n_more_items")
    if ax_nmore.get_legend_handles_labels()[0]:
        ax_nmore.legend(loc="best", fontsize=9)

    if ax_lis is not None:
        ax_lis.set_title(f"+listeners needed — {title_pair}")
        ax_lis.set_ylabel("n_more_listeners (-1 items-bound, -2 WAIT)")
        if ax_lis.get_legend_handles_labels()[0]:
            ax_lis.legend(loc="best", fontsize=9)

    return fig


# ---------------------------------------------------------------------------
# Verdict-counts figure (aggregate over all pairs) — time-machine guide
# ---------------------------------------------------------------------------


def build_verdict_counts_figure(
    history: list[HistoryFrame],
    t_star: int,
) -> plt.Figure:
    """Stacked verdict counts vs t over all pairs, with the t_star cursor.

    Focus-pair-independent: this is the instrument for placing the
    time-machine slider, so it sits beside the "Verdict at t*" banner
    rather than inside the focus-pair figure. Colours match the banner
    metrics (STOP green … LISTENER_LIMIT dark-red).
    """
    fig, ax = plt.subplots(figsize=(7.0, 2.2), constrained_layout=True)
    t_min = history[0].t if history else 0
    t_max = history[-1].t if history else 1

    ts_v, counts = _verdict_counts_series(history)
    if ts_v:
        ax.stackplot(
            ts_v,
            counts["STOP"], counts["STOP_EQUIV"], counts["CONTINUE"],
            counts["WAIT"], counts["CORPUS_LIMIT"],
            counts["LISTENER_LIMIT"],
            labels=["STOP", "STOP_EQUIV", "CONTINUE", "WAIT",
                    "CORPUS_LIMIT", "LISTENER_LIMIT"],
            colors=["#4a9d4d", "#5bc0de", "#f0a020", "#888888",
                    "#c44040", "#7d2a2a"],
            alpha=0.8,
        )

    ax.axvline(t_star, color="red", ls="--", lw=1.4, alpha=0.8)
    ax.axvspan(t_star, t_max + 1, alpha=0.12, color="grey", zorder=0)
    ax.set_xlim(t_min, t_max)
    ax.grid(True, ls=":", alpha=0.4)
    ax.set_title("Verdict counts across pairs")
    ax.set_xlabel("t (ratings)")
    ax.set_ylabel("# pairs")
    # No legend: the colour-matched verdict metrics in the banner beside
    # (or above, when stacked) this plot already are the colour legend.
    # The stackplot keeps its `labels=` so a legend is one line away if
    # the layout ever changes.

    return fig
