from .dipole import (
    simulate_dipole,
    read_dipole,
    average_dipoles,
    Dipole,
    _read_dipole_txt,
)
from .params import Params, read_params, convert_to_json
from .network import Network, pick_connection
from .network_models import (
    default_network_2020,
    legacy_network_2009,
    beta_network_2021,
    calcium_enhanced_network,
    human_et_network,
)
from .cell import Cell, Section
from .cell_response import CellResponse, read_spikes
from .cells_default import pyramidal, basket
from .parallel_backends import MPIBackend, JoblibBackend
from .network_io import (
    dict_to_network,
    network_to_dict,
    read_network_configuration,
    write_network_configuration,
)

__version__ = "1.0.0"

from .compat import build_legacy_model_callables as _build_legacy_model_callables

globals().update(_build_legacy_model_callables())

