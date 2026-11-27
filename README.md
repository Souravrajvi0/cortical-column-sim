# Cortical column simulation

Python code for biophysical simulation of a cortical column using NEURON.

## Install

```bash
pip install -e .
```

## Import

```python
import cortical_sim
from cortical_sim import default_network_2020, human_et_network, SimulationGUI
```

### Model entry points

| Old name | New name |
|----------|----------|
| `neymotin_2020_model` | `default_network_2020` |
| `jones_2009_model` | `legacy_network_2009` |
| `duecker_ET_model` | `human_et_network` |
| `law_2021_model` | `beta_network_2021` |
| `calcium_model` | `calcium_enhanced_network` |

**Compatibility:** `import hnn_core` still works (deprecation warning). Old model callables (`neymotin_2020_model`, etc.) and old `model_variant` values in JSON (e.g. `duecker_ET_model`) are accepted and mapped to the new names automatically when params or saved networks are loaded.