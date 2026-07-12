"""anytimemonitor — adaptive controller for TTS-MOS listening tests.

Public API:
    AnytimeMonitor — stateful controller built on an anytime-valid
                        confidence sequence (per-item paired diffs).
                        Add ratings, query for per-pair verdicts and
                        two-lever (+items / +listeners) advice at any
                        data-dependent time.
    Decision          — dataclass returned by AnytimeMonitor.decision().

See README.md for use case and architecture.
"""
from .controller import Decision, AnytimeMonitor
from .variance import VarianceEstimate, estimate_components

__all__ = [
    "AnytimeMonitor",
    "Decision",
    "VarianceEstimate",
    "estimate_components",
]
