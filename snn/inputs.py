"""Input and target signals, (T, k) arrays in nA sampled at dt (spec 2).

A signal is described on the command line by a spec, "family:key=value,...":
    sinusoid:f=12,A=0.25,phase=0.5              phase in units of pi, default 0
    multicomponent:f=20,24,28,A=0.25,id=34      phases drawn from the id
    multicomponent:f=20,24,28,phase=0.3,1.1,0.7,A=0.25      explicit phases
    multicomponent:f=20,28,phase=0.3,0.7,A=0.1,0.25         one amplitude per component
    multifeature:F=4:4:52,A=0.1,k=5,d=3,id=7    F: first:step:last or a list
    none                                        no signal
f, F in Hz; A in nA; k features of dimensionality d.
"""
import numpy as np

from .model import make_rng
from .params import dt, t_stim, rho_min, pr_eps


def sum_of_sines(freqs, A, phases, duration):
    """sum_j A_j sin(2 pi f_j t + phase_j) for `duration` ms; freqs in Hz; A is one
    amplitude or one per frequency."""
    t = np.arange(round(duration / dt)) * dt / 1000.0           # s
    return (A * np.sin(2 * np.pi * np.outer(t, freqs) + phases)).sum(axis=1)


def sinusoid(f, A, phase=0.0, duration=t_stim):
    return sum_of_sines([f], A, [phase], duration)[:, None]


def multicomponent(freqs, A, phases, duration=t_stim):
    """One feature: sinusoids with the given phases; A is one amplitude or one per sinusoid."""
    return sum_of_sines(freqs, A, phases, duration)[:, None]


def multifeature(freqs, A, k, d, rng, duration=t_stim):
    """k features: d independent sources and k - d phase-shifted copies of them."""
    phases = rng.uniform(0.0, 2 * np.pi, (d, len(freqs)))
    features = [sum_of_sines(freqs, A, ph, duration) for ph in phases]
    xi_max = np.arccos(rho_min)
    for _ in range(d, k):
        q = rng.integers(d)
        shift = rng.choice([0.0, np.pi]) + rng.uniform(-xi_max, xi_max)
        features.append(sum_of_sines(freqs, A, phases[q] + shift, duration))
    return np.column_stack(features)


def parse_spec(text):
    """Spec string -> {"family": name, key: list of numbers}; "none" -> None."""
    if text == "none":
        return None
    family, _, body = text.partition(":")
    if family not in ("sinusoid", "multicomponent", "multifeature"):
        raise ValueError(f"unknown signal family in spec {text!r}")
    spec = {"family": family}
    for token in body.split(","):
        if "=" in token:                    # a new key; later bare tokens extend its list
            key, token = token.split("=")
            spec[key] = []
        if ":" in token:
            first, step, last = map(float, token.split(":"))
            spec[key] += np.arange(first, last + step / 2, step).tolist()
        else:
            spec[key].append(float(token))
    if family == "sinusoid":
        spec.setdefault("phase", [0.0])
    return spec


def make_signal(spec, role, duration):
    """Signal of a parsed spec. role, "input" or "target", selects the random
    stream of an id, so input id n and output id n give different phases."""
    if spec is None:
        return np.zeros((round(duration / dt), 1))
    A = spec["A"][0] if len(spec["A"]) == 1 else np.array(spec["A"])
    if spec["family"] == "sinusoid":
        return sinusoid(spec["f"][0], A, np.pi * spec["phase"][0], duration)
    if spec["family"] == "multicomponent":
        if "phase" in spec:
            phases = np.pi * np.array(spec["phase"])
        else:
            phases = make_rng(role, int(spec["id"][0])).uniform(0.0, 2 * np.pi, len(spec["f"]))
        return multicomponent(spec["f"], A, phases, duration)
    return multifeature(spec["F"], A, int(spec["k"][0]), int(spec["d"][0]),
                        make_rng(role, int(spec["id"][0])), duration)


def participation_ratio(x):
    """(sum lambda)^2 / sum lambda^2 for the covariance spectrum of x, shape (T, n)."""
    lam = np.linalg.svd(x - x.mean(axis=0), compute_uv=False) ** 2
    lam = lam[lam >= pr_eps]
    return lam.sum() ** 2 / (lam ** 2).sum()
