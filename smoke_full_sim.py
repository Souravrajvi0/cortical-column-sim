#!/usr/bin/env python3
"""End-to-end smoke test: network build + simulate_dipole (new + legacy API)."""
from __future__ import annotations

import sys
import warnings

warnings.simplefilter("ignore", DeprecationWarning)


def run_case(label: str, build_net):
    print(f"\n=== {label} ===", flush=True)
    net = build_net()
    print(f"  model_variant: {net._model_variant}", flush=True)
    print(f"  connectivity: {len(net.connectivity)}", flush=True)
    print(f"  drives: {list(net.external_drives.keys())}", flush=True)

    from cortical_sim import simulate_dipole

    dpls = simulate_dipole(
        net,
        tstop=50.0,
        n_trials=1,
        verbose=False,
        record_vsec=False,
        record_isec=False,
    )
    dpl = dpls[0]
    agg = dpl.data["agg"]
    print(f"  dipole samples: {len(agg)}", flush=True)
    print(f"  agg range: [{agg.min():.6g}, {agg.max():.6g}]", flush=True)
    import numpy as np

    if float(np.ptp(agg)) <= 0 and abs(float(agg.max())) <= 0:
        raise RuntimeError("Dipole signal looks flat; simulation may have failed.")
    return net, dpl


def main() -> int:
    from cortical_sim import default_network_2020
    from cortical_sim.compat import canonicalize_model_variant_in_dict
    from cortical_sim.params import read_params
    from pathlib import Path

    run_case(
        "default_network_2020 + ERP drives",
        lambda: default_network_2020(mesh_shape=(2, 2), add_erp_drives=True),
    )

    import hnn_core as hc

    run_case(
        "legacy neymotin_2020_model",
        lambda: hc.neymotin_2020_model(mesh_shape=(2, 2), add_erp_drives=True),
    )

    param_dir = Path(__file__).resolve().parent / "cortical_sim" / "param"
    legacy = {"model_variant": "duecker_ET_model", "tstop": 50.0, "N_trials": 1}
    canonicalize_model_variant_in_dict(legacy)
    print(f"\n=== legacy model_variant in dict ===\n  {legacy['model_variant']}", flush=True)

    default_json = param_dir / "default.json"
    if default_json.exists():
        p = read_params(default_json)
        p["tstop"] = 50.0
        p["N_trials"] = 1
        run_case(
            "default.json params (no extra ERP flag)",
            lambda: default_network_2020(params=p, mesh_shape=(2, 2)),
        )

    from cortical_sim import human_et_network

    run_case(
        "human_et_network (legacy duecker_ET alias via hc)",
        lambda: hc.duecker_ET_model(mesh_shape=(2, 2), add_erp_drives=True),
    )

    print("\nFULL_SIM_SMOKE: PASS", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"FULL_SIM_SMOKE: FAIL\n{exc!r}", file=sys.stderr, flush=True)
        raise