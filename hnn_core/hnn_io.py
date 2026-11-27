"""Deprecated module path; use ``cortical_sim.network_io``."""
import warnings

warnings.warn(
    "hnn_core.hnn_io is deprecated; use cortical_sim.network_io instead.",
    DeprecationWarning,
    stacklevel=2,
)

from cortical_sim.network_io import *  # noqa: F403
