"""Numerical comparison of aligned arrays and saved tolerance frontiers."""

from .cli import main
from .contracts import compare_balance, compare_subspace
from .dominance import diff
from .frontier import recheck
from .localization import locate
from .pointwise import compare
from .storage import fingerprint, open_array, snapshot_stamp
from .suite import audit_suite
from .version import VERSION

__all__ = [
    "VERSION",
    "audit_suite",
    "compare",
    "compare_balance",
    "compare_subspace",
    "diff",
    "fingerprint",
    "locate",
    "main",
    "open_array",
    "recheck",
    "snapshot_stamp",
]
