"""Files under data/: one .npz per call, named by one function from its parameters."""
import os
from pathlib import Path

import numpy as np

DATA = Path("data")


def fmt(value):
    if value is None or (isinstance(value, list) and not value):
        return "none"
    if isinstance(value, dict):             # a parsed signal spec, keys in fixed order
        items = [f"{key}={fmt(value[key])}" for key in sorted(value) if key != "family"]
        return "_".join([value["family"]] + items)
    if isinstance(value, (tuple, list)):
        return "+".join(fmt(item) for item in value)
    if isinstance(value, (int, float)):
        return "%.6g" % value
    return str(value)


def key_from_params(stage, params):
    """Readable name, e.g. evoked__net=0__conn=p0.1__g=1__I0=1.55__input=sinusoid_A=0.25_f=4_phase=0"""
    return "__".join([stage] + [f"{key}={fmt(value)}" for key, value in params.items()])


def path(stage, params):
    """data/<stage>/<connectivity>/<name>.npz"""
    return DATA / stage / params["conn"] / (key_from_params(stage, params) + ".npz")


def save(stage, params, **arrays):
    target = path(stage, params)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(f".{os.getpid()}.tmp.npz")   # a killed job leaves no target
    np.savez_compressed(partial, **arrays)
    partial.replace(target)


def load(stage, params):
    source = path(stage, params)
    if not source.exists():
        raise FileNotFoundError(f"the {stage} file of these parameters is missing: {source}")
    with np.load(source) as data:
        return dict(data)
