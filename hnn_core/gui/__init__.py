"""Deprecated GUI entry; use ``cortical_sim.gui``."""
import warnings

warnings.warn(
    "hnn_core.gui is deprecated; use cortical_sim.gui instead.",
    DeprecationWarning,
    stacklevel=2,
)

from cortical_sim.gui import SimulationGUI, launch

HNNGUI = SimulationGUI