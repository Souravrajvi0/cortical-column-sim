"""Backward compatibility for renamed public API and saved configs."""
from __future__ import annotations

import functools
import warnings

LEGACY_MODEL_VARIANT_ALIASES = {
    "neymotin_2020_model": "default_network_2020",
    "jones_2009_model": "legacy_network_2009",
    "duecker_ET_model": "human_et_network",
    "law_2021_model": "beta_network_2021",
    "calcium_model": "calcium_enhanced_network",
}

LEGACY_PARAM_BASENAMES = {
    "neymotin2020_base.json": "default_network_2020_base.json",
    "default_duecker_ET.json": "default_human_et.json",
    "bsl_corr_duecker_ET.json": "bsl_corr_human_et.json",
}


def canonicalize_model_variant(value):
    """Map deprecated ``model_variant`` strings to current names."""
    if value is None:
        return None
    if value in LEGACY_MODEL_VARIANT_ALIASES:
        new = LEGACY_MODEL_VARIANT_ALIASES[value]
        warnings.warn(
            f"model_variant {value!r} is deprecated; use {new!r} instead.",
            DeprecationWarning,
            stacklevel=3,
        )
        return new
    return value


def canonicalize_model_variant_in_dict(mapping):
    """Update ``model_variant`` in a params or network dict, in place."""
    if not isinstance(mapping, dict):
        return
    if "model_variant" not in mapping:
        return
    current = mapping["model_variant"]
    updated = canonicalize_model_variant(current)
    if updated != current:
        mapping["model_variant"] = updated


def extend_model_variant_mapping(mapping):
    """Allow Dipole baseline correction for legacy ``model_variant`` keys."""
    for legacy, canonical in LEGACY_MODEL_VARIANT_ALIASES.items():
        if canonical in mapping and legacy not in mapping:
            mapping[legacy] = mapping[canonical]


def resolve_legacy_param_basename(name: str) -> str:
    return LEGACY_PARAM_BASENAMES.get(name, name)


def _deprecate_name(func, deprecated_name: str):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        warnings.warn(
            f"{deprecated_name} is deprecated; use {func.__name__} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return func(*args, **kwargs)

    wrapper.__name__ = deprecated_name
    return wrapper


def build_legacy_model_callables():
    from . import network_models as nm

    return {
        "neymotin_2020_model": _deprecate_name(
            nm.default_network_2020, "neymotin_2020_model"
        ),
        "jones_2009_model": _deprecate_name(
            nm.legacy_network_2009, "jones_2009_model"
        ),
        "duecker_ET_model": _deprecate_name(
            nm.human_et_network, "duecker_ET_model"
        ),
        "law_2021_model": _deprecate_name(nm.beta_network_2021, "law_2021_model"),
        "calcium_model": _deprecate_name(
            nm.calcium_enhanced_network, "calcium_model"
        ),
    }