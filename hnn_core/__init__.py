"""Deprecated package name; use ``cortical_sim`` instead."""
from __future__ import annotations

import warnings

warnings.warn(
    "The hnn_core package name is deprecated; import cortical_sim instead.",
    DeprecationWarning,
    stacklevel=2,
)

from cortical_sim import *  # noqa: F403
from cortical_sim import __version__  # noqa: F401
