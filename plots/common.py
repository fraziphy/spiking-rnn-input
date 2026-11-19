"""Shared by the plotting scripts: the Nature Neuroscience figure style, reading
data/, the double-exponential fit, example traces and figure output. Scripts
run from anywhere; data/ and figures/ are taken relative to the project root.

Figure rules followed here (Nature research journals, guide to final artwork):
  width    88 mm (one column) or 180 mm (two columns), saved at final size
  height   at most ~185 / 210 / 225 mm at 180 mm width for a legend of
           < 300 / 150 / 50 words (~130 / 180 / 220 mm at 88 mm width)
  text     sans-serif (Arial or Helvetica), 5 to 7 pt, kept as editable text
  output   vector PDF (and SVG), RGB; rasterized artists at 600 dpi
"""
import os
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.transforms import ScaledTranslation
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

# --- figure style

MM = 1 / 25.4                                           # inches per mm
WIDTH = {"single": 88.0, "double": 180.0}               # mm
MAX_HEIGHT = {"single": 220.0, "double": 225.0}         # mm, for the shortest legends
FONT_MIN, FONT_MAX = 5.0, 7.0                           # pt
FONT, FONT_SMALL, FONT_TINY = 7.0, 6.0, 5.0             # pt: labels, ticks and legends, notes
PANEL_LABEL = 7.0                                       # pt, bold lower-case panel letters


def _sans_serif():
    """The first installed font of the journal's preference; Liberation Sans has
    the metrics of Arial, so a layout made with it survives the substitution."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"):
        if name in installed:
            if name not in ("Arial", "Helvetica"):
                warnings.warn(f"Arial and Helvetica are not installed; figures use {name}")
            return name


FONT_NAME = _sans_serif()

mpl.rcParams.update({
    # text: one sans-serif family, also inside math (variables italic); Greek from the same font
    "font.family": "sans-serif", "font.sans-serif": [FONT_NAME],
    "mathtext.fontset": "custom", "mathtext.rm": FONT_NAME, "mathtext.it": f"{FONT_NAME}:italic",
    "mathtext.bf": f"{FONT_NAME}:bold", "mathtext.sf": FONT_NAME,
    "mathtext.cal": "cmsy10",                           # \mathcal: the only text not in the sans-serif font
    "font.size": FONT, "axes.labelsize": FONT, "axes.titlesize": FONT,
    "xtick.labelsize": FONT_SMALL, "ytick.labelsize": FONT_SMALL,
    "legend.fontsize": FONT_SMALL, "legend.title_fontsize": FONT_SMALL,
    # text stays editable text in the saved files
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    # lines
    "axes.linewidth": 0.5, "lines.linewidth": 1.0, "lines.markersize": 3,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "axes.labelpad": 2, "xtick.major.pad": 2, "ytick.major.pad": 2,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.handlelength": 1.5, "legend.handletextpad": 0.4,
    # output: the file has exactly the size of the figure (no "tight" cropping)
    "figure.dpi": 150, "savefig.dpi": 600, "savefig.bbox": None,
    "savefig.transparent": False,
})


def figure(width="double", height=100.0, **kwargs):
    """An empty figure of the final printed size: width "single" (88 mm), "double"
    (180 mm) or a number of mm; height in mm. The panels are arranged automatically
    (constrained layout) unless layout="none", for panels placed with axes_mm."""
    limit = MAX_HEIGHT.get(width, MAX_HEIGHT["double"])
    width = WIDTH.get(width, width)
    if width > WIDTH["double"] or height > limit:
        raise ValueError(f"a figure of {width} x {height} mm exceeds the page ({limit} mm high)")
    return plt.figure(figsize=(width * MM, height * MM), **{"layout": "constrained", **kwargs})


def panel_label(ax, letter, dx=-22.0, dy=4.0):
    """Bold lower-case panel letter above the top left corner of ax, offset by
    (dx, dy) points, so it sits at the same distance whatever the size of ax."""
    offset = ScaledTranslation(dx / 72, dy / 72, ax.figure.dpi_scale_trans)
    ax.text(0, 1, letter, transform=ax.transAxes + offset, fontsize=PANEL_LABEL,
            fontweight="bold", ha="left", va="bottom")


def axes_mm(fig, left, top, width, height, **kwargs):
    """Axes placed by hand: left and top edges of the plotting area measured from
    the top left corner of the figure, all in mm. For figures made with
    figure(..., layout="none"), where every panel has a fixed place."""
    w, h = fig.get_size_inches() / MM
    return fig.add_axes([left / w, 1 - (top + height) / h, width / w, height / h], **kwargs)


def label_mm(fig, left, top, letter, **kwargs):
    """Bold lower-case panel letter with its top left corner at (left, top) mm
    from the top left corner of the figure."""
    return text_mm(fig, left, top, letter, **{"fontsize": PANEL_LABEL, "fontweight": "bold", **kwargs})


def text_mm(fig, left, top, text, **kwargs):
    """Text anchored at (left, top) mm from the top left corner of the figure."""
    w, h = fig.get_size_inches() / MM
    return fig.text(left / w, 1 - top / h, text, **{"ha": "left", "va": "top", **kwargs})


def check_text(fig):
    """Text of fig outside the 5-7 pt range, as [(size, text), ...]."""
    return sorted({(t.get_fontsize(), t.get_text()) for t in fig.findobj(mpl.text.Text)
                   if t.get_text().strip() and t.get_visible()
                   and not FONT_MIN <= round(t.get_fontsize(), 2) <= FONT_MAX})


def save(fig, name):
    """figures/<name>.pdf and .svg at the final size, after checking the text sizes."""
    FIGURES.mkdir(exist_ok=True)
    for size, text in check_text(fig):
        print(f"  text outside {FONT_MIN:g}-{FONT_MAX:g} pt: {size:g} pt {text!r}")
    for ext in ("pdf", "svg"):
        fig.savefig(FIGURES / f"{name}.{ext}")
    w, h = fig.get_size_inches() / MM
    print(f"saved figures/{name}.pdf and .svg ({w:.0f} x {h:.0f} mm)")


# --- reading the sweeps and data/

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
    """Prints every data file that was asked for and not found."""
    names = sorted(set(MISSING))
    if not names:
        print("no data file was missing")
        return
    print(f"{len(names)} data files were missing:")
    for name in names:
        print(f"  {name}")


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
    """Mean over networks with a band of one s.e.m."""
    mean = np.nanmean(per_net, axis=0)
    sd = np.nanstd(per_net, axis=0, ddof=1) / np.sqrt(np.isfinite(per_net).sum(axis=0))
    ax.plot(x, mean, color=color, label=label, **kw)
    ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.2, lw=0)


def trace(ax, spec, color, x, y, w=0.3, h=0.1, label=None, role="input"):
    """A small example trace of a signal, in axes coordinates of ax (x > 1 is outside)."""
    signal = make_signal(parse_spec(spec), role, t_stim)[:, 0]
    inset = ax.inset_axes([x, y, w, h])
    inset.plot(signal, color=color, lw=0.6)
    inset.axis("off")
    if label:
        inset.set_title(label, fontsize=FONT_TINY, color=color, pad=1)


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
            ax.errorbar(values, pos, xerr=err, fmt="o", color=color, ms=2.5, alpha=0.8,
                        mew=0, elinewidth=0.5, capsize=0, label=label)
            ax.plot([mean, mean], [i - 0.3, i + 0.3], color=color, lw=1.5)
        else:
            ax.errorbar(pos, values, yerr=err, fmt="o", color=color, ms=2.5, alpha=0.8,
                        mew=0, elinewidth=0.5, capsize=0, label=label)
            ax.plot([i - 0.3, i + 0.3], [mean, mean], color=color, lw=1.5)
    labels = [g[0] for g in groups][::-1]
    if orientation == "horizontal":
        ax.set_yticks(range(len(groups)), labels)
        ax.set_ylim(-0.6, len(groups) - 0.4 + headroom)
    else:
        ax.set_xticks(range(len(groups)), labels)
        ax.set_xlim(-0.6, len(groups) - 0.4 + headroom)
