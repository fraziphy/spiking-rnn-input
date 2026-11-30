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



# =============================================================================
# SCHEMATICS: the network, the evoked spikes across trials, neurons and arrows, drawn in code.
# Paste this block at the end of plots/common.py.
# All positions in mm from the top left corner of the figure, on the layer made by drawing_mm.
# =============================================================================
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle    # noqa: E402
from matplotlib.path import Path as CurvePath                                   # noqa: E402

NEURON_COLOR = "#ffff4d"
# the network of the schematic, in the pixel coordinates of the original drawing (y downwards)
_PX_CENTRE, _PX_RADIUS, _PX_NEURON = (238, 240), 218, 24
_PX_NEURONS = [(270, 62), (158, 140), (266, 203), (405, 182), (60, 230), (162, 270), (268, 318),
               (385, 318), (132, 370), (295, 413)]
_PX_CONNECTIONS = [                                      # each: points the line passes through
    [(251, 76), (186, 124)],
    [(242, 197), (200, 188), (160, 196), (150, 220), (153, 246)],
    [(142, 254), (110, 215), (88, 170), (100, 148), (131, 144)],
    [(164, 166), (170, 215), (205, 248), (260, 245), (320, 222), (381, 194)],
    [(384, 160), (330, 140), (255, 127), (221, 142), (216, 190), (231, 250), (253, 293)],
    [(156, 371), (235, 366), (296, 344), (311, 285), (306, 185), (288, 92)],
    [(245, 326), (215, 338), (192, 325), (178, 298)],
    [(84, 238), (108, 245), (118, 280), (126, 344)],
    [(271, 414), (195, 415), (130, 409), (92, 382), (68, 328), (60, 258)],
    [(308, 392), (393, 208)],
    [(425, 197), (445, 225), (445, 260), (408, 296)],
    [(393, 343), (396, 375), (370, 400), (322, 405)],
]


def drawing_mm(fig):
    """A transparent layer over the whole figure for drawings: x and y in mm from the top left
    corner, y downwards, circles stay round. Make it after the axes it should lie over."""
    w, h = fig.get_size_inches() / MM
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")
    ax.patch.set_alpha(0)
    return ax


def _smooth_path(points):
    """A smooth curve through the points (Catmull-Rom spline as cubic Bezier segments)."""
    p = np.asarray(points, float)
    if len(p) == 2:
        return CurvePath(p, [CurvePath.MOVETO, CurvePath.LINETO])
    extended = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    vertices, codes = [p[0]], [CurvePath.MOVETO]
    for k in range(1, len(extended) - 2):
        a, b, c, d = extended[k - 1:k + 3]
        vertices += [b + (c - a) / 6, c - (d - b) / 6, c]
        codes += [CurvePath.CURVE4] * 3
    return CurvePath(vertices, codes)


def draw_neuron(ax, xy, radius, lw=0.7, color=NEURON_COLOR):
    """One neuron: a filled circle, drawn over the arrows."""
    ax.add_patch(Circle(xy, radius, fc=color, ec="k", lw=lw, zorder=20))


def draw_arrow(ax, start, end, color="k", shrink=0.0, lw=0.6, head=5.0):
    """A straight solid arrow with an open head that stops `shrink` mm before its end point."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    direction = (end - start) / np.hypot(*(end - start))
    ax.add_patch(FancyArrowPatch(start, end - shrink * direction, arrowstyle="->", mutation_scale=head,
                                 lw=lw, color=color, shrinkA=0, shrinkB=0))


def draw_network(ax, centre, diameter, lw=None):
    """The recurrent network: a large circle of `diameter` mm around `centre`, ten neurons and
    their connections. Line widths and arrow heads follow the diameter (lw=None), so the same
    drawing can be made at any size. Returns the centres of the neurons (10, 2) and their radius,
    both in mm, for arrows that end on them."""
    scale = diameter / (2 * _PX_RADIUS)                 # mm per pixel of the original drawing
    lw = 0.6 * diameter / 30 if lw is None else lw

    def to_mm(points):
        return np.asarray(centre) + (np.asarray(points, float) - _PX_CENTRE) * scale

    ax.add_patch(Circle(centre, diameter / 2, fc="w", ec="k", lw=1.2 * lw, zorder=1))
    for points in _PX_CONNECTIONS:
        ax.add_patch(FancyArrowPatch(path=_smooth_path(to_mm(points)), arrowstyle="-|>",
                                     mutation_scale=5 * diameter / 30, lw=lw, color="k",
                                     joinstyle="miter", capstyle="butt", zorder=2))
    neurons, radius = to_mm(_PX_NEURONS), _PX_NEURON * scale
    for xy in neurons:
        draw_neuron(ax, xy, radius, lw=1.2 * lw)
    return neurons, radius


def draw_spikes(ax, right, middle, width=11.0, height=16.0, sheets=3, rows=7, shift=0.7, seed=3):
    """The evoked spikes across trials: a stack of `sheets` sheets, the front one with `rows`
    spike trains. `right` is the right edge of the whole stack and `middle` its vertical centre
    (mm), so arrows can start at x = right. The spikes are arbitrary; `seed` fixes them. Returns the
    left and top edges of the front sheet, for labels around it."""
    stack = shift * (sheets - 1)
    left, top = right - stack - width, middle - height / 2 + stack / 2
    for k in range(sheets - 1, -1, -1):
        ax.add_patch(Rectangle((left + k * shift, top - k * shift), width, height, fc="0.92", ec="0.5",
                               lw=0.5))
    rng = np.random.default_rng(seed)
    row_height, margin = height / (rows + 0.6), 0.07 * width
    for row in range(rows):
        y = top + (row + 0.8) * row_height
        for x in rng.uniform(left + margin, left + width - margin, rng.integers(3, 9)):
            ax.plot([x, x], [y - 0.32 * row_height, y + 0.32 * row_height], color="k", lw=0.6,
                    solid_capstyle="butt")
    return left, top                            # top left corner of the front sheet


def draw_projections(ax, arrows, lw=0.75, dashes=(2.2, 1.6), head=1.5, gap=1.6):
    """Dashed arrows with open triangular heads. `arrows` is a list of (start, tip, color), mm.
    Where two arrows cross, the one later in the list runs through unbroken and the earlier one
    is interrupted for `gap` mm, like a bridge; arrows that share their start are not counted as
    crossing. `head` is the length of the heads in mm; dashes=(1, 0) gives solid lines."""
    arrows = [(np.asarray(a, float), np.asarray(b, float), color) for a, b, color in arrows]

    def crossing(a0, a1, b0, b1):
        da, db = a1 - a0, b1 - b0
        det = da[0] * db[1] - da[1] * db[0]
        if abs(det) < 1e-9:
            return None
        u = ((b0[0] - a0[0]) * db[1] - (b0[1] - a0[1]) * db[0]) / det
        v = ((b0[0] - a0[0]) * da[1] - (b0[1] - a0[1]) * da[0]) / det
        return a0 + u * da if 0 < u < 1 and 0 < v < 1 else None

    for k, (start, tip, color) in enumerate(arrows):
        direction = (tip - start) / np.hypot(*(tip - start))
        normal, base, z = np.array([-direction[1], direction[0]]), tip - head * direction, 4 + 0.3 * k
        for start_under, tip_under, _ in arrows[:k]:
            point = None if np.allclose(start, start_under) else crossing(start, tip, start_under, tip_under)
            if point is not None:
                ax.plot(*zip(point - gap / 2 * direction, point + gap / 2 * direction), color="w",
                        lw=lw + 1.6, solid_capstyle="butt", zorder=z)
        ax.plot(*zip(start, base), color=color, lw=lw, ls=(0, dashes), zorder=z + 0.1)
        ax.add_patch(Polygon([tip, base + head / 2 * normal, base - head / 2 * normal], closed=True,
                             fc="w", ec=color, lw=lw, joinstyle="miter", zorder=z + 0.2))



# =============================================================================
# MANY ACCURACY CURVES: reading in parallel, the double-exponential fit, example reconstructions,
# and the component analysis. Paste this block at the end of plots/common.py.
# Used by plot_input_timescales.py and plot_input_timescales_supp.py. Nothing is saved in data/.
# =============================================================================
import argparse                                                                 # noqa: E402
import multiprocessing                                                          # noqa: E402
from collections import Counter                                                 # noqa: E402

from snn.model import build_network, simulate, make_rng                         # noqa: E402
from snn.params import n_inner, n_outer                                         # noqa: E402
from snn.readout import rates_from_spikes, split_fold, choose_lambda            # noqa: E402

G0_CONN = "p0.1"                                # g = 0 is shared by all connectivities: read from here


def worker_pool(workers):
    return multiprocessing.get_context("fork").Pool(workers)


# --- reading: accuracy against coupling of many readouts

def curve_job(input_spec, target_spec, conn, I0, gs, nets):
    """What read_curves needs for one curve; target_spec None: the input itself (encoding)."""
    return (conn, I0, input_spec, target_spec, list(gs), list(nets))


def _read_curve(job):
    """One curve: accuracy (nets, gs) of one readout, and the names of the missing files."""
    conn, I0, input_spec, target_spec, gs, nets = job
    values, missing = np.full((len(nets), len(gs)), np.nan), []
    for i, net in enumerate(nets):
        for j, g in enumerate(gs):
            params = {**network(net, G0_CONN if g == 0 else conn, g, I0),
                      "input": parse_spec(input_spec), "target": parse_spec(target_spec or input_spec)}
            path = store.path("decoded", params)
            if path.exists():
                with np.load(path) as data:
                    values[i, j] = data["r2_mean"]
            else:
                missing.append(path.name)
    return values, missing


def read_curves(jobs, workers=1):
    """jobs: {name: curve_job(...)}. Returns {name: accuracy (nets, gs)}; missing files are NaN
    and are added to the list that report_missing() prints."""
    names = list(jobs)
    if workers > 1:
        with worker_pool(workers) as p:
            results = p.map(_read_curve, [jobs[name] for name in names], chunksize=4)
    else:
        results = [_read_curve(jobs[name]) for name in names]
    for _, missing in results:
        MISSING.extend(missing)
    return {name: values for name, (values, _) in zip(names, results)}


def missing_summary():
    """After report_missing(): how many of the missing files belong to each stage and connectivity."""
    counts = Counter(re.sub(r"^(\w+?)__net=\d+__conn=([^_]+)__.*$", r"\1, \2", name) for name in set(MISSING))
    for group in sorted(counts):
        print(f"  missing in {group}: {counts[group]}")


# --- fit: R2(g) = C + A (exp(-g / gamma_d) - exp(-g / gamma_r)), gamma_d > gamma_r > 0

def fit_double_exponential(job):
    """Fit of one curve (the algorithm of fit_peak). job: (g, r2). Returns the optimal coupling g*,
    the maximal accuracy (the value of the fit at g*), and the four parameters
    (A, gamma_r, gamma_d - gamma_r, C) for double_exponential. NaN if fewer than 4 points."""
    g, r2 = (np.asarray(v, float) for v in job)
    ok = np.isfinite(r2)
    g, r2 = g[ok], r2[ok]
    if r2.size < 4:
        return np.nan, np.nan, np.full(4, np.nan)
    lower, upper = [0, 0.01, 0.01, -0.5], [20, 20, 50, 1.0]
    rng = np.random.default_rng(0)
    starts = [np.clip([2 * (r2.max() - r2.min()), 0.3, 3.0, r2.min()], lower, upper)]
    starts += list(rng.uniform(lower, upper, (15, 4)))
    best = min((least_squares(lambda p: double_exponential(g, *p) - r2, x0=s, bounds=(lower, upper),
                              max_nfev=10000) for s in starts), key=lambda result: result.cost)
    A, gamma_r, delta, C = best.x
    gamma_d = gamma_r + delta
    g_star = gamma_r * gamma_d / delta * np.log(gamma_d / gamma_r)
    g_star = float(np.clip(g_star, g.min(), g.max()))          # a peak outside the data is its edge
    return g_star, float(double_exponential(g_star, *best.x)), best.x


def fit_curves(curves, gs, workers=1):
    """curves: {name: accuracy (nets, gs)}. The fit is made to the accuracy averaged across
    networks. Returns {name: {"g": g*, "r2": maximal accuracy, "params": (4,), "mean": (gs,)}}."""
    names = list(curves)
    with warnings.catch_warnings():                            # a coupling without any file stays NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        means = [np.nanmean(curves[name], axis=0) for name in names]
    jobs = [(gs, mean) for mean in means]
    if workers > 1:
        with worker_pool(workers) as p:
            results = p.map(fit_double_exponential, jobs, chunksize=2)
    else:
        results = [fit_double_exponential(j) for j in jobs]
    return {name: {"g": g_star, "r2": r2, "params": params, "mean": mean}
            for name, mean, (g_star, r2, params) in zip(names, means, results)}


# --- component analysis: the combinations of sweeps/signals.sh

def combinations():
    """{number of components: [(frequencies, phases, amplitudes), ...]} of COMBO_2, COMBO_3, COMBO_5."""
    text = (ROOT / "sweeps" / "signals.sh").read_text()
    combos = {}
    for n, body in re.findall(r'COMBO_(\d+)\[\d+\]="([^"]+)"', text):
        combos.setdefault(int(n), []).append(tuple(part.split() for part in body.split("|")))
    return combos


def component_specs(combo):
    """The spec of each component alone and of their sum, as component_specs of sweep_lib.sh."""
    freqs, phases, amps = combo
    alone = [f"sinusoid:f={f},A={a},phase={p}" for f, p, a in zip(freqs, phases, amps)]
    return alone, f"multicomponent:f={','.join(freqs)},phase={','.join(phases)},A={','.join(amps)}"


def predicted_accuracy(amps, r2_components):
    """Accuracy of a sum predicted from its components: their accuracies weighted by A^2."""
    weights = np.array([float(a) for a in amps]) ** 2
    return float((weights * np.asarray(r2_components)).sum() / weights.sum())


# --- examples: the reconstruction of one held-out trial, trained as decode.py does

_CONTEXT = {}                                   # what the processes of one example share (fork)


def _trial(trial):
    """X'X, X'Y of one trial, and X if the trial is held out. The rates come from the saved
    spikes if there are any, otherwise the trial is simulated from its saved transient state."""
    c = _CONTEXT
    if c["evoked"] is not None:
        mask = c["evoked"]["trials"] == trial
        rates = rates_from_spikes(c["evoked"]["times"][mask], c["evoked"]["neurons"][mask], c["duration"])
    else:
        state = {key: value[trial] for key, value in c["states"].items()}
        (times, neurons), _ = simulate(c["net"], state, c["signal"], c["duration"])
        rates = rates_from_spikes(times, neurons, c["duration"])
    X = np.column_stack([rates, np.ones(len(rates))])
    return X.T @ X, X.T @ c["Y"], (X if trial == c["shown"] else None)


def readout_example(net, conn, g, I0, input_spec, target_specs=(None,), workers=1):
    """Readouts of one network for one input: one per target (None: the input itself, that is,
    encoding). Same rates, same folds and same choice of lambda as decode.py; trained on all
    outer folds but the first, shown on the first trial of that fold.
    Returns None if neither the spikes nor the transient states are saved, else
    {"input": (T,), "targets": [(T,), ...], "outputs": [(T,), ...], "r2": [...], "source": text},
    with r2 the accuracy of the shown trial."""
    params = network(net, conn, g, I0)
    evoked_params = {**params, "input": parse_spec(input_spec)}
    c = _CONTEXT
    c.clear()
    if store.path("evoked", evoked_params).exists():
        c["evoked"] = store.load("evoked", evoked_params)
        c["duration"], n_trials = float(c["evoked"]["duration"]), int(c["evoked"]["n_trials"])
        source = "saved spikes"
    elif store.path("transient", params).exists():
        c["evoked"], c["states"], c["duration"] = None, store.load("transient", params), t_stim
        n_trials = len(c["states"]["t"])
        source = f"{n_trials} trials simulated from the saved transient states"
    else:
        MISSING.extend([store.path("evoked", evoked_params).name, store.path("transient", params).name])
        return None
    c["signal"] = make_signal(parse_spec(input_spec), "input", c["duration"])            # (T, 1)
    targets = [c["signal"] if spec is None else make_signal(parse_spec(spec), "target", c["duration"])
               for spec in target_specs]
    c["Y"] = np.hstack(targets)
    if c["evoked"] is None:
        c["net"] = build_network(argparse.Namespace(**params), c["signal"].shape[1])

    rng = make_rng("cv", net)                                   # the folds of fit_readout_cv
    inner, outer = (np.array_split(rng.permutation(n_trials), k) for k in (n_inner, n_outer))
    test = outer[0]
    c["shown"] = int(test[0])
    print(f"  example {conn}, g = {g:g}, {input_spec}: {source}", flush=True)
    if workers > 1:
        with worker_pool(workers) as p:
            results = p.map(_trial, range(n_trials))
    else:
        results = [_trial(trial) for trial in range(n_trials)]
    gram, moment = [r[0] for r in results], [r[1] for r in results]
    X_shown = results[c["shown"]][2]
    gram_all, moment_all = sum(gram), sum(moment)
    folds = [split_fold(gram, moment, gram_all, moment_all, fold, c["Y"]) for fold in inner]
    gram_train = gram_all - sum(gram[i] for i in test)
    moment_train = moment_all - sum(moment[i] for i in test)
    result = {"input": c["signal"][:, 0], "targets": [], "outputs": [], "r2": [], "source": source}
    for k, target in enumerate(targets):
        lam = choose_lambda(folds, np.array([k]))
        W = np.linalg.solve(gram_train + lam * np.eye(len(gram_train)), moment_train[:, [k]])
        output, y = (X_shown @ W)[:, 0], target[:, 0]
        result["targets"].append(y)
        result["outputs"].append(output)
        result["r2"].append(float(1 - ((output - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()))
    c.clear()
    return result




# =============================================================================
# PASTE THIS BLOCK AT THE END OF common.py
# Measures of the evoked activity of multi-feature inputs, computed from the spikes a sweep
# kept (data/evoked/). Used by plot_input_dimensionality.py and plot_input_dimensionality_supp.py.
#
#     groups      neuron i receives k_i = sum_m B_im features (B: input matrix of the network):
#                 k_i = 1 feature-selective, k_i >= 2 mixed-selective, k_i = 0 non-selective.
#     rho_im      |corr_t(r_i(t), s_m(t))|, with r_i the rate of neuron i (causal exponential
#                 filter, tau_r) averaged over trials and s_m feature m.
#     response dimensionality   participation ratio of the trial-averaged rates.
#
# About a second per input, shared among the worker processes; nothing is saved in data/.
# A script that uses several workers must set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and
# MKL_NUM_THREADS to 1 before numpy (and so before common) is imported.
# =============================================================================
import multiprocessing as _multiprocessing
import warnings as _warnings

import numpy as _np

from snn.inputs import participation_ratio as _participation_ratio
from snn.params import N as _N
from snn.readout import rates_from_spikes as _rates_from_spikes

NEURON_GROUPS = ("feature-selective", "mixed-selective", "non-selective")


def input_measures(job):
    """The measures of one input from its spikes. job: (path of the evoked file, B), with B the
    (N, K) Boolean input matrix of the network. Returns None if the file is missing, else a
    dict of numbers."""
    path, B = job
    if not path.exists():
        return None
    with _np.load(path) as data:
        times, neurons, signal = data["times"], data["neurons"], data["signal"]
        duration, n_trials = float(data["duration"]), int(data["n_trials"])
    received = B.sum(axis=1)
    groups = dict(zip(NEURON_GROUPS, (received == 1, received >= 2, received == 0)))

    rate = _np.bincount(neurons, minlength=_N) / (n_trials * duration / 1000.0)    # Hz, per neuron
    # trial-averaged rates (T, N): the filter is linear, so it is the filter of the pooled spikes
    mean_rates = _rates_from_spikes(times, neurons, duration) / n_trials

    with _np.errstate(invalid="ignore", divide="ignore"), _warnings.catch_warnings():
        _warnings.simplefilter("ignore", RuntimeWarning)
        z_rates = (mean_rates - mean_rates.mean(axis=0)) / mean_rates.std(axis=0)
        z_features = (signal - signal.mean(axis=0)) / signal.std(axis=0)
        rho = _np.abs(z_rates.T @ z_features) / len(signal)            # (N, K); NaN: silent neuron
        rho_neuron = rho.mean(axis=1)                                   # all features
        rho_received = _np.nanmean(_np.where(B, rho, _np.nan), axis=1)  # NaN: receives none
        rho_other = _np.nanmean(_np.where(~B, rho, _np.nan), axis=1)    # NaN: receives all
        result = {"rate": rate.mean(), "rho": _np.nanmean(rho_neuron),
                  "response_dimensionality": _participation_ratio(mean_rates)}
        for name, group in groups.items():
            result[f"rate {name}"] = rate[group].mean()
            result[f"rho {name}"] = _np.nanmean(rho_neuron[group])
            result[f"rho received {name}"] = _np.nanmean(rho_received[group])
            result[f"rho non-received {name}"] = _np.nanmean(rho_other[group])
    return result


def measure_inputs(paths, B, n_workers=1):
    """input_measures of every evoked file of `paths`, in their order. Returns a dict of arrays,
    one value per file (NaN where the file is missing; an empty dict if none was found), and
    the names of the missing files."""
    jobs = [(path, B) for path in paths]
    print(f"reading the spikes of {len(jobs)} inputs with {n_workers} process(es)", flush=True)
    results = []
    if n_workers > 1:
        with _multiprocessing.get_context("fork").Pool(n_workers) as pool:
            for k, result in enumerate(pool.imap(input_measures, jobs, chunksize=4)):
                results.append(result)
                if (k + 1) % 50 == 0:
                    print(f"  {k + 1}/{len(jobs)}", flush=True)
    else:
        for k, job in enumerate(jobs):
            results.append(input_measures(job))
            if (k + 1) % 50 == 0:
                print(f"  {k + 1}/{len(jobs)}", flush=True)
    missing = [path.name for path, result in zip(paths, results) if result is None]
    keys = next((result.keys() for result in results if result is not None), [])
    return ({key: _np.array([_np.nan if result is None else result[key] for result in results])
             for key in keys}, missing)




# =============================================================================
# PASTE THIS BLOCK AT THE END OF common.py
# Measures of the evoked activity of multi-feature inputs, computed from the spikes a sweep
# kept (data/evoked/). Used by plot_input_dimensionality.py and plot_input_dimensionality_supp.py.
#
#     groups      neuron i receives k_i = sum_m B_im features (B: input matrix of the network):
#                 k_i = 1 feature-selective, k_i >= 2 mixed-selective, k_i = 0 non-selective.
#     rho_im      |corr_t(r_i(t), s_m(t))|, with r_i the rate of neuron i (causal exponential
#                 filter, tau_r) averaged over trials and s_m feature m.
#     response dimensionality   participation ratio of the trial-averaged rates.
#
# About a second per input, shared among the worker processes; nothing is saved in data/.
# A script that uses several workers must set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and
# MKL_NUM_THREADS to 1 before numpy (and so before common) is imported.
# =============================================================================
import multiprocessing as _multiprocessing
import warnings as _warnings

import numpy as _np

from snn.inputs import participation_ratio as _participation_ratio
from snn.params import N as _N
from snn.readout import rates_from_spikes as _rates_from_spikes

NEURON_GROUPS = ("feature-selective", "mixed-selective", "non-selective")


def input_measures(job):
    """The measures of one input from its spikes. job: (path of the evoked file, B), with B the
    (N, K) Boolean input matrix of the network. Returns None if the file is missing, else a
    dict of numbers."""
    path, B = job
    if not path.exists():
        return None
    with _np.load(path) as data:
        times, neurons, signal = data["times"], data["neurons"], data["signal"]
        duration, n_trials = float(data["duration"]), int(data["n_trials"])
    received = B.sum(axis=1)
    groups = dict(zip(NEURON_GROUPS, (received == 1, received >= 2, received == 0)))

    rate = _np.bincount(neurons, minlength=_N) / (n_trials * duration / 1000.0)    # Hz, per neuron
    # trial-averaged rates (T, N): the filter is linear, so it is the filter of the pooled spikes
    mean_rates = _rates_from_spikes(times, neurons, duration) / n_trials

    with _np.errstate(invalid="ignore", divide="ignore"), _warnings.catch_warnings():
        _warnings.simplefilter("ignore", RuntimeWarning)
        z_rates = (mean_rates - mean_rates.mean(axis=0)) / mean_rates.std(axis=0)
        z_features = (signal - signal.mean(axis=0)) / signal.std(axis=0)
        rho = _np.abs(z_rates.T @ z_features) / len(signal)            # (N, K); NaN: silent neuron
        rho_neuron = rho.mean(axis=1)                                   # all features
        rho_received = _np.nanmean(_np.where(B, rho, _np.nan), axis=1)  # NaN: receives none
        rho_other = _np.nanmean(_np.where(~B, rho, _np.nan), axis=1)    # NaN: receives all
        result = {"rate": rate.mean(), "rho": _np.nanmean(rho_neuron),
                  "response_dimensionality": _participation_ratio(mean_rates)}
        for name, group in groups.items():
            result[f"rate {name}"] = rate[group].mean()
            result[f"rho {name}"] = _np.nanmean(rho_neuron[group])
            result[f"rho received {name}"] = _np.nanmean(rho_received[group])
            result[f"rho non-received {name}"] = _np.nanmean(rho_other[group])
    return result


def measure_inputs(paths, B, n_workers=1):
    """input_measures of every evoked file of `paths`, in their order. Returns a dict of arrays,
    one value per file (NaN where the file is missing; an empty dict if none was found), and
    the names of the missing files."""
    jobs = [(path, B) for path in paths]
    print(f"reading the spikes of {len(jobs)} inputs with {n_workers} process(es)", flush=True)
    results = []
    if n_workers > 1:
        with _multiprocessing.get_context("fork").Pool(n_workers) as pool:
            for k, result in enumerate(pool.imap(input_measures, jobs, chunksize=4)):
                results.append(result)
                if (k + 1) % 50 == 0:
                    print(f"  {k + 1}/{len(jobs)}", flush=True)
    else:
        for k, job in enumerate(jobs):
            results.append(input_measures(job))
            if (k + 1) % 50 == 0:
                print(f"  {k + 1}/{len(jobs)}", flush=True)
    missing = [path.name for path, result in zip(paths, results) if result is None]
    keys = next((result.keys() for result in results if result is not None), [])
    return ({key: _np.array([_np.nan if result is None else result[key] for result in results])
             for key in keys}, missing)


# =============================================================================
# ALSO PASTE THIS: the inputs of run_input_dimensionality.sh, chosen by
# sweeps/design_dimensionality.py so that the input dimensionality is sampled uniformly
# =============================================================================
def dimensionality_inputs(path="sweeps/dimensionality_inputs.sh"):
    """The lists of sweeps/dimensionality_inputs.sh: {name: [(d, id), ...]}, for the names MAIN,
    BASE, K3, K7 and SET<number>. The path is relative to the repository root, like data/."""
    import re
    from pathlib import Path
    text = Path(path).read_text()
    return {name: [tuple(map(int, pair.split(":"))) for pair in pairs.split()]
            for name, pairs in re.findall(r'^DIM_(\w+)="([^"]*)"', text, re.M)}




# =============================================================================
# DESIGNED OUTPUTS of the transformation (sweeps/outputs.tsv, written by sweeps/design_signals.py).
# Paste this block at the end of plots/common.py, after the block of the accuracy curves.
# =============================================================================
_DESIGNED = {}                                  # {(kind, input, r, class): [(spec, measured r), ...]}


def designed_outputs(kind, number, r, cls, n=None, measured=False):
    """Specs of the designed outputs of one input, in the order of the file.
    kind "matched": a base that resembles the input plus a new slow or fast part, at correlation r.
    kind "ordinary": ordinary signals picked by their measured correlation r with the input.
    cls: "slow" or "fast". n: only the first n. measured=True: (spec, measured correlation) pairs."""
    if not _DESIGNED:
        for line in (ROOT / "sweeps" / "outputs.tsv").read_text().splitlines():
            if not line.startswith("#"):
                row_kind, row_input, row_r, row_cls, _, row_measured, spec = line.split("\t")
                _DESIGNED.setdefault((row_kind, int(row_input), float(row_r), row_cls), []).append((spec, float(row_measured)))
    rows = _DESIGNED.get((kind, int(number), float(r), cls), [])[:n]
    return rows if measured else [spec for spec, _ in rows]
