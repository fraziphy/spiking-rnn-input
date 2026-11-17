"""Shared by the plotting scripts: reading data/, the double-exponential fit,
example traces and figure output. Scripts run from anywhere; data/ and figures/
are taken relative to the project root."""
import os
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
from snn import store                                   # noqa: E402
from snn.inputs import parse_spec, make_signal          # noqa: E402
from snn.params import t_stim                           # noqa: E402

FIGURES = ROOT / "figures"
SLOW, FAST = "#3b6fb6", "#c9453d"                       # colors of slow and fast signals
MISSING = []                                            # files that were not found

mpl.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9, "legend.fontsize": 8, "legend.frameon": False,
                     "savefig.bbox": "tight"})


def sweep_lib():
    """The G lists of sweeps/sweep_lib.sh and the frequency sets of
    sweeps/signals.sh: {"G18": [...], ...}, {set number: (frequencies, seed id)}."""
    text = (ROOT / "sweeps" / "sweep_lib.sh").read_text()
    g_lists = {name: [float(v) for v in values.split()]
               for name, values in re.findall(r"^(G\w+)=\(([^)]*)\)", text, flags=re.M)}
    lines = (ROOT / "sweeps" / "signals.sh").read_text().splitlines()
    text = "\n".join(line for line in lines if not line.startswith("#"))
    sets = {int(n): (f, int(i))
            for n, f, i in re.findall(r"SET_F\[(\d+)\]=([\d,]+);\s*SET_ID\[\d+\]=(\d+)", text)}
    return g_lists, sets


G_LISTS, SETS = sweep_lib()


def set_spec(number, A):
    """The multicomponent spec of a frequency set, as set_specs prints it."""
    freqs, seed = SETS[number]
    return f"multicomponent:f={freqs},A={A},id={seed}"


def network(net, conn, g, I0):
    return {"net": net, "conn": conn, "g": float(g), "I0": float(I0)}


def load(stage, params, key):
    """One array of a data file, or NaN if the file is missing."""
    path = store.path(stage, params)
    if not path.exists():
        MISSING.append(path.name)
        return np.nan
    with np.load(path) as data:
        return data[key]


def decoded(net, conn, g, I0, input_spec, target_spec=None):
    """Mean R^2 over folds of one readout; the target defaults to the input."""
    params = {**network(net, conn, g, I0), "input": parse_spec(input_spec),
              "target": parse_spec(target_spec or input_spec)}
    return float(load("decoded", params, "r2_mean"))


def curves(nets, gs, value):
    """Array (nets, gs) of value(net, g)."""
    return np.array([[value(net, g) for g in gs] for net in nets])


def report_missing():
    if MISSING:
        print(f"{len(MISSING)} files were missing, e.g. {MISSING[0]}")


# --- double-exponential fit of R^2 versus g

def double_exponential(g, A, tau_r, delta, C):
    tau_d = tau_r + delta
    return C + A * (np.exp(-g / tau_d) - np.exp(-g / tau_r))


def fit_peak(g, r2, n_starts=16):
    """Fit C + A (exp(-g/tau_d) - exp(-g/tau_r)) with tau_d = tau_r + delta from
    several starting points; returns (optimal g, R^2 at the optimum)."""
    g, r2 = np.asarray(g, float), np.asarray(r2, float)
    ok = np.isfinite(r2)
    g, r2 = g[ok], r2[ok]
    if r2.size < 4:
        return np.nan, np.nan
    lower, upper = [0, 0.01, 0.01, -0.5], [20, 20, 50, 1.0]
    rng = np.random.default_rng(0)
    starts = [np.clip([2 * (r2.max() - r2.min()), 0.3, 3.0, r2.min()], lower, upper)]
    starts += list(rng.uniform(lower, upper, (n_starts - 1, 4)))
    best = min((least_squares(lambda p: double_exponential(g, *p) - r2, x0=s,
                              bounds=(lower, upper), max_nfev=10000) for s in starts),
               key=lambda result: result.cost)
    A, tau_r, delta, C = best.x
    tau_d = tau_r + delta
    g_star = tau_r * tau_d / delta * np.log(tau_d / tau_r)
    g_star = float(np.clip(g_star, g.min(), g.max()))      # a peak outside the data is its edge
    return g_star, double_exponential(g_star, *best.x)


def peak_stats(g, per_net):
    """Fit of the across-network mean curve, and of each network's curve.
    per_net: (nets, gs). Returns {"g": g*, "r2": max, "g_nets": [...], "r2_nets": [...]}."""
    g_star, r2_max = fit_peak(g, per_net.mean(axis=0))
    nets = np.array([fit_peak(g, row) for row in per_net])
    return {"g": g_star, "r2": r2_max, "g_nets": nets[:, 0], "r2_nets": nets[:, 1]}


# --- drawing helpers

def band(ax, x, per_net, color, label=None, **kw):
    """Mean over networks with a band of one s.d."""
    mean, sd = np.nanmean(per_net, axis=0), np.nanstd(per_net, axis=0)
    ax.plot(x, mean, color=color, label=label, **kw)
    ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.2, lw=0)


def trace(ax, spec, color, x, y, w=0.3, h=0.1, label=None, role="input"):
    """A small example trace of a signal, in axes coordinates of ax (x > 1 is outside)."""
    signal = make_signal(parse_spec(spec), role, t_stim)[:, 0]
    inset = ax.inset_axes([x, y, w, h])
    inset.plot(signal, color=color, lw=0.8)
    inset.axis("off")
    if label:
        inset.set_title(label, fontsize=7, color=color, pad=1)


def strip(ax, groups, error=None, orientation="horizontal", headroom=0.0):
    """Dots of several groups on parallel strips (the first group on top), a mean
    marker per group, and optional error bars from the per-network values.
    groups: list of (label, color, values, per_net) with values (n,) and per_net
    (n, nets). error: None, "sd" or "sem". headroom: strips left free above."""
    for k, (label, color, values, per_net) in enumerate(groups):
        i = len(groups) - 1 - k
        values, per_net = np.asarray(values), np.asarray(per_net)
        pos = i + np.random.default_rng(i).uniform(-0.15, 0.15, values.size)
        err = None
        if error:
            err = np.nanstd(per_net, axis=1)
            if error == "sem":
                err = err / np.sqrt(np.isfinite(per_net).sum(axis=1))
        mean = np.nanmean(values)
        if orientation == "horizontal":
            ax.errorbar(values, pos, xerr=err, fmt="o", color=color, ms=4, alpha=0.8,
                        elinewidth=0.6, capsize=0, label=label)
            ax.plot([mean, mean], [i - 0.3, i + 0.3], color=color, lw=2.5)
        else:
            ax.errorbar(pos, values, yerr=err, fmt="o", color=color, ms=4, alpha=0.8,
                        elinewidth=0.6, capsize=0, label=label)
            ax.plot([i - 0.3, i + 0.3], [mean, mean], color=color, lw=2.5)
    labels = [g[0] for g in groups][::-1]
    if orientation == "horizontal":
        ax.set_yticks(range(len(groups)), labels)
        ax.set_ylim(-0.6, len(groups) - 0.4 + headroom)
    else:
        ax.set_xticks(range(len(groups)), labels)
        ax.set_xlim(-0.6, len(groups) - 0.4 + headroom)


def save(fig, name):
    """figures/<name>.pdf and .svg"""
    FIGURES.mkdir(exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(FIGURES / f"{name}.{ext}")
    print(f"saved figures/{name}.pdf and .svg")
