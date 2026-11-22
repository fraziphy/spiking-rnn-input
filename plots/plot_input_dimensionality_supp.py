# %% SETTINGS
"""Supplementary figure of Figure 4: why input dimensionality trades encoding
against transformation, and where the trade-off holds
(run_input_dimensionality.sh).

Main sweep (one network, K = 5 features), one dot per input:
a(i)    mean firing rate of the network against input dimensionality
a(ii)   the same for feature-selective, mixed-selective and non-selective neurons
b(i)    feature representation rho, averaged over all neurons and features
b(ii)   the same for the three groups of neurons
b(iii)  feature-selective neurons: rho of the received feature and of the
        non-received features
c       encoding accuracy against the representation of non-received features
        by feature-selective neurons
d(i)    dimensionality of the response against input dimensionality
d(ii)   transformation accuracy against the dimensionality of the response

Other conditions of the sweep:
e       the trade-off for different couplings: for each coupling, the line of
        encoding and transformation accuracy predicted by its two linear fits
        against input dimensionality (as in main Figure 4d)
f       every condition: Spearman correlation of encoding and of
        transformation accuracy with input dimensionality, with 95% bootstrap
        confidence intervals

Definitions
    groups      neuron i receives k_i = sum_m B_im features (B: input matrix of
                the network): k_i = 1 feature-selective, k_i >= 2
                mixed-selective, k_i = 0 non-selective. B depends only on the
                network and on K, so the groups are the same for every input.
    rho_im      |corr_t(r_i(t), s_m(t))|, with r_i the rate of neuron i (causal
                exponential filter, tau_r) averaged over trials and s_m feature m.
    response dimensionality   participation ratio of the trial-averaged rates.
    input dimensionality      participation ratio of the features.

The measures of a to d are computed here from the spikes the sweep kept
(data/evoked/), on every fresh run: about a second per input, shared among
N_WORKERS processes. Nothing is saved in data/.

The file has three blocks, separated by "# %%" lines (cells in Jupyter):
    SETTINGS  the values of the sweep, what each panel shows, colors
    DATA      reads data/ once into the dictionary D and prints every file
              that was not found; nothing is drawn
    PLOT      draws the figure from D only; no file is read
"""
import os

N_WORKERS = 32                                  # processes that read the spikes; 1: no parallel work
if N_WORKERS > 1:                               # one numerical thread per process, as in the sweep
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):    # scripts;
        os.environ[variable] = "1"              # must be set before numpy is imported

import multiprocessing                          # noqa: E402
import warnings                                 # noqa: E402

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from scipy.stats import linregress, spearmanr

from matplotlib.lines import Line2D             # noqa: E402

from common import (MISSING, SETS, FONT_SMALL, FONT_TINY, figure, axes_mm, label_mm, network,
                    decoded, save, report_missing)
from snn import store
from snn.inputs import parse_spec, make_signal, participation_ratio
from snn.model import build_input_matrix
from snn.params import N, t_stim
from snn.readout import rates_from_spikes

# --- the main sweep (keep in step with run_input_dimensionality.sh, phase 1)
NET, CONN, G, I0 = 0, "p0.1", 1.0, 1.8          # network id, connectivity, g (nA), I0 (nA)
F = "4:4:52"                                    # Hz, frequencies of every feature
A = 0.1                                         # nA, amplitude of every sinusoid
K = 5                                           # features
DS = [1, 2, 3, 4, 5]                            # nominal dimensionalities
N_IDS = 200                                     # inputs per nominal dimensionality


def input_spec(d, seed, freqs=F, k=K):
    return f"multifeature:F={freqs},A={A:g},k={k},d={d},id={seed}"


def target_spec(freqs=F):
    """The target of the transformation: one feature with the same frequencies."""
    return f"multifeature:F={freqs},A={A:g},k=1,d=1,id=0"


# --- the three groups of neurons of the main sweep
B = build_input_matrix(NET, K)                  # (N, K) Boolean: neuron i receives feature m
received = B.sum(axis=1)
GROUPS = {"feature-selective": received == 1, "mixed-selective": received >= 2,
          "non-selective": received == 0}
COLORS_GROUP = {"feature-selective": "#1b9e77", "mixed-selective": "#d95f02",
                "non-selective": "#7570b3"}

# --- the other conditions (phase 2 of the sweep): what differs from the main sweep
N_IDS_OTHER = 50


def condition(group, label, conn=CONN, g=G, current=I0, freqs=F, k=K, ds=None, n_ids=N_IDS_OTHER):
    return {"group": group, "label": label, "conn": conn, "g": g, "I0": current, "F": freqs,
            "K": k, "ds": ds or DS, "n_ids": n_ids}


def band_label(number):
    """Five-component sets by their range, three-component sets by their frequencies."""
    freqs = [int(f) for f in SETS[number][0].split(",")]
    return f"{min(freqs)}–{max(freqs)} Hz" if len(freqs) > 3 else ", ".join(map(str, freqs)) + " Hz"


CONDITIONS = (
    [condition("Main sweep", "Figure 4", n_ids=N_IDS)]
    + [condition("Coupling strength $g$", f"{g:g} nA", g=g) for g in (0.0, 0.1, 5.0)]
    + [condition("Number of features $K$", f"{k}", k=k, ds=[1, 2, k]) for k in (3, 7)]
    + [condition("Input frequencies", band_label(number), freqs=SETS[number][0])
       for number in (2, 3, 4, 10, 50)]
    + [condition("Connectivity", label, conn=conn)
       for conn, label in (("p0.4", "$p$ = 0.4"), ("p1", "$p$ = 1"), ("rank1", "$R$ = 1"),
                           ("rank2", "$R$ = 2"), ("rank10", "$R$ = 10"))]
    + [condition("Constant current $I_0$", f"{current:g} nA", current=current)
       for current in (1.6, 2.0)])
GS_TRADEOFF = [0.0, 0.1, 1.0, 5.0]              # nA, the couplings of panel e
N_BOOTSTRAP = 1000                              # resamples of the confidence intervals of panel f

CMAP_DIM = plt.cm.plasma                        # colours of the input dimensionality
NORM_DIM = Normalize(1, K)
COLOR_ENCODING, COLOR_TRANSFORMATION = "#3b6fb6", "#c9453d"
Y_RATE = "Firing rate (Hz)"
Y_RHO = r"Feature representation $\rho$"
X_DIM = "Input dimensionality"


def analyze_input(job):
    """The measures of one input of the main sweep, from its spikes. job: (d, id).
    Returns None if the evoked file is missing, else a dict of numbers."""
    spec = input_spec(*job)
    path = store.path("evoked", {**network(NET, CONN, G, I0), "input": parse_spec(spec)})
    if not path.exists():
        return None
    with np.load(path) as data:
        times, neurons, signal = data["times"], data["neurons"], data["signal"]
        duration, n_trials = float(data["duration"]), int(data["n_trials"])

    rate = np.bincount(neurons, minlength=N) / (n_trials * duration / 1000.0)      # Hz, per neuron
    # trial-averaged rates (T, N): the filter is linear, so it is the filter of the pooled spikes
    mean_rates = rates_from_spikes(times, neurons, duration) / n_trials

    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        z_rates = (mean_rates - mean_rates.mean(axis=0)) / mean_rates.std(axis=0)
        z_features = (signal - signal.mean(axis=0)) / signal.std(axis=0)
        rho = np.abs(z_rates.T @ z_features) / len(signal)             # (N, K); NaN: silent neuron
        rho_neuron = rho.mean(axis=1)                                   # all features
        rho_received = np.nanmean(np.where(B, rho, np.nan), axis=1)     # NaN: receives none
        rho_other = np.nanmean(np.where(~B, rho, np.nan), axis=1)       # NaN: receives all
        result = {"rate": rate.mean(), "rho": np.nanmean(rho_neuron),
                  "response_dimensionality": participation_ratio(mean_rates)}
        for name, group in GROUPS.items():
            result[f"rate {name}"] = rate[group].mean()
            result[f"rho {name}"] = np.nanmean(rho_neuron[group])
            result[f"rho received {name}"] = np.nanmean(rho_received[group])
            result[f"rho non-received {name}"] = np.nanmean(rho_other[group])
    return result


def read_condition(c):
    """Measured dimensionality, encoding and transformation accuracy of every
    input of one condition, three arrays."""
    dims, encoding, transformation = [], [], []
    for d in c["ds"]:
        for seed in range(c["n_ids"]):
            spec = input_spec(d, seed, c["F"], c["K"])
            dims.append(participation_ratio(make_signal(parse_spec(spec), "input", t_stim)))
            encoding.append(decoded(NET, c["conn"], c["g"], c["I0"], spec))
            transformation.append(decoded(NET, c["conn"], c["g"], c["I0"], spec, target_spec(c["F"])))
    return np.array(dims), np.array(encoding), np.array(transformation)


def spearman(x, y):
    """Spearman correlation of the pairs without NaN, and their number."""
    ok = np.isfinite(x) & np.isfinite(y)
    return (spearmanr(x[ok], y[ok])[0] if ok.sum() > 2 else np.nan), ok.sum()


def spearman_interval(x, y, rng):
    """Spearman correlation with its 95% bootstrap confidence interval: (r, low, high)."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 4:
        return np.nan, np.nan, np.nan
    draws = rng.integers(x.size, size=(N_BOOTSTRAP, x.size))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        samples = [spearmanr(x[i], y[i])[0] for i in draws]
    return spearmanr(x, y)[0], *np.nanpercentile(samples, [2.5, 97.5])


def fit_line(x, y):
    """Linear regression of the pairs without NaN, or None."""
    ok = np.isfinite(x) & np.isfinite(y)
    return linregress(x[ok], y[ok]) if ok.sum() > 2 else None


# %% DATA: everything the figure shows is read here, once, into the dictionary D
# =============================================================================
# DATA
# =============================================================================
D = {}

# --- every condition: dimensionality and the two accuracies of each input
D["conditions"] = []
for c in CONDITIONS:
    print(f"reading the accuracies: {c['group']}, {c['label']}", flush=True)
    dims, encoding, transformation = read_condition(c)
    D["conditions"].append({**c, "dimensionality": dims, "encoding": encoding,
                            "transformation": transformation})

# --- the main sweep (the first condition): the measures from the spikes of each input
main = D["conditions"][0]
jobs = [(d, seed) for d in DS for seed in range(N_IDS)]
print(f"reading the spikes of {len(jobs)} inputs with {N_WORKERS} process(es)", flush=True)
results = []
if N_WORKERS > 1:
    with multiprocessing.get_context("fork").Pool(N_WORKERS) as pool:
        for k, result in enumerate(pool.imap(analyze_input, jobs, chunksize=4)):
            results.append(result)
            if (k + 1) % 50 == 0:
                print(f"  {k + 1}/{len(jobs)}", flush=True)
else:
    for k, job in enumerate(jobs):
        results.append(analyze_input(job))
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(jobs)}", flush=True)
for job, result in zip(jobs, results):          # the evoked files that were not found
    if result is None:
        MISSING.append(store.path("evoked", {**network(NET, CONN, G, I0),
                                             "input": parse_spec(input_spec(*job))}).name)
keys = next((result.keys() for result in results if result is not None), [])
D["main"] = {key: np.array([np.nan if result is None else result[key] for result in results])
             for key in keys}
D["main"].update(dimensionality=main["dimensionality"], encoding=main["encoding"],
                 transformation=main["transformation"])
D["have_spikes"] = "rate" in D["main"]

# --- panel f: Spearman correlations of the two accuracies with input dimensionality
rng = np.random.default_rng(0)
print("computing the confidence intervals of panel f", flush=True)
for c in D["conditions"]:
    c["rs_encoding"] = spearman_interval(c["dimensionality"], c["encoding"], rng)
    c["rs_transformation"] = spearman_interval(c["dimensionality"], c["transformation"], rng)
    n = np.isfinite(c["encoding"]).sum()
    print(f"  {c['group']}, {c['label']}: r_s encoding {c['rs_encoding'][0]:.2f} "
          f"[{c['rs_encoding'][1]:.2f}, {c['rs_encoding'][2]:.2f}], transformation "
          f"{c['rs_transformation'][0]:.2f} [{c['rs_transformation'][1]:.2f}, "
          f"{c['rs_transformation'][2]:.2f}], n = {n} inputs")

report_missing()


# %% PLOT: draws from D only; run this block again after every change of the layout
# =============================================================================
# FIGURE: 180 mm wide, 157 mm high; all positions below in mm from the top left
# =============================================================================

fig = figure("double", 154, layout="none")
COLUMNS = [14.0, 58.5, 103.0, 147.5]            # mm, left edge of the axes of rows 1 and 2
LETTERS = [3.0, 47.5, 92.0, 136.5]              # mm, their panel letters
WIDTH, HEIGHT = 30.0, 27.0
ROWS = [9.0, 55.0, 102.0]                       # mm, top of the axes of each row
M = D["main"]
x_dim = M["dimensionality"]


def dots(ax, x, y, **kwargs):
    """One dot per input, coloured by its dimensionality unless a color is given."""
    if "color" not in kwargs:
        kwargs.update(c=x_dim, cmap=CMAP_DIM, norm=NORM_DIM)
    return ax.scatter(x, y, s=4, alpha=0.35, lw=0, **kwargs)


def write_rs(ax, x, y, where=(0.97, 0.95)):
    """The Spearman correlation of y with x, written into the panel."""
    r, n = spearman(x, y)
    ax.text(*where, f"$r_s$ = {r:.2f}", transform=ax.transAxes, ha="right", va="top",
            fontsize=FONT_SMALL)
    return r, n


def note(ax, text, x=0.5, ha="center"):
    """A small line above the axes: the network and the parameters of the panel."""
    ax.text(x, 1.03, text, transform=ax.transAxes, ha=ha, va="bottom", fontsize=FONT_TINY)

def line_with_dots(ax, y, pieces):
    """One line of black text above the axes, starting at its left edge. pieces: texts, and
    colors given as ("dot", color), each drawn as a dot at that place in the line."""
    renderer = ax.figure.canvas.get_renderer()
    to_axes = ax.transAxes.inverted()
    points = ax.figure.dpi / 72 / ax.bbox.width                 # one point, in units of the axes width
    x, middle = 0.05, y + 0.04
    for piece in pieces:
        if isinstance(piece, str):
            text = ax.text(x, y, piece, transform=ax.transAxes, ha="left", va="bottom",
                           fontsize=FONT_TINY)
            (_, low), (x, high) = to_axes.transform(text.get_window_extent(renderer).get_points())
            middle = (low + high) / 2
        else:
            ax.add_artist(Line2D([x + 2.2 * points], [middle], marker="o", ms=3, mew=0, color=piece[1],
                                 transform=ax.transAxes, clip_on=False))
            x += 5.2 * points


# the condition of panels a to c, as written above the panels of the other figures
CONDITION = f"$p$ = {CONN[1:]}, $g$ = {G:g} nA, $I_0$ = {I0:g} nA"


def share_ylim(*axes):
    """The same y limits for all axes: the widest range their data need."""
    low = min(ax.get_ylim()[0] for ax in axes)
    high = max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(low, high)


def group_legend(ax, **kwargs):
    """Legend of the three groups of neurons, above the axes."""
    handles = [Line2D([], [], marker="o", ls="", color=color, ms=3, mew=0)
               for color in COLORS_GROUP.values()]
    ax.legend(handles, list(COLORS_GROUP), title="Neuron group", title_fontsize=FONT_TINY,
              **{"loc": "lower left", "bbox_to_anchor": (0.0, 1.0), "fontsize": FONT_TINY,
                 "borderaxespad": 0, "handletextpad": 0.2, "labelspacing": 0.2, **kwargs})


# =============================================================================
# PANEL a (row 1, left): firing rate, (i) of the network and (ii) of the three groups
# =============================================================================
label_mm(fig, LETTERS[0], ROWS[0] - 6, r"$\mathbf{a}$(i)", fontweight="normal")
label_mm(fig, LETTERS[1], ROWS[0] - 6, "(ii)", fontweight="normal")
ax_a1 = axes_mm(fig, COLUMNS[0], ROWS[0], 21, HEIGHT)           # narrower: its colour bar is beside it
ax_a1_bar = axes_mm(fig, COLUMNS[0] + 22.5, ROWS[0], 2, HEIGHT)
ax_a2 = axes_mm(fig, COLUMNS[1], ROWS[0], WIDTH, HEIGHT)

if D["have_spikes"]:
    dots(ax_a1, x_dim, M["rate"])
    for name, color in COLORS_GROUP.items():
        dots(ax_a2, x_dim, M[f"rate {name}"], color=color)
    share_ylim(ax_a1, ax_a2)
    group_legend(ax_a2,bbox_to_anchor=(0.4, 0.19))
for ax in (ax_a1, ax_a2):
    ax.set_xlabel(X_DIM)
    ax.set_ylabel(Y_RATE)

note(ax_a1, CONDITION)
bar_a1 = fig.colorbar(plt.cm.ScalarMappable(NORM_DIM, CMAP_DIM), cax=ax_a1_bar, ticks=DS)
bar_a1.set_label(X_DIM, fontsize=FONT_SMALL, labelpad=1)
bar_a1.ax.tick_params(labelsize=FONT_TINY, length=1.5)
bar_a1.outline.set_linewidth(0.5)

ax_a1.text(0.4, 0.8, "averaged across\nall neurons", transform=ax_a1.transAxes,
          ha="center", va="bottom", fontsize=FONT_TINY)
ax_a2.text(0.6, 0.9, "averaged within\neach neuron group", transform=ax_a2.transAxes,
          ha="center", va="bottom", fontsize=FONT_TINY)

# =============================================================================
# PANEL c (row 1, right): (i) response against input dimensionality,
# (ii) transformation accuracy against the dimensionality of the response
# =============================================================================
label_mm(fig, LETTERS[2], ROWS[0] - 6, r"$\mathbf{c}$(i)", fontweight="normal")
label_mm(fig, LETTERS[3], ROWS[0] - 6, "(ii)", fontweight="normal")
ax_c1 = axes_mm(fig, COLUMNS[2], ROWS[0], WIDTH, HEIGHT)
ax_c2 = axes_mm(fig, COLUMNS[3], ROWS[0], WIDTH, HEIGHT)

if D["have_spikes"]:
    dots(ax_c1, x_dim, M["response_dimensionality"])
    dots(ax_c2, M["response_dimensionality"], M["transformation"])
    r, n = write_rs(ax_c2, M["response_dimensionality"], M["transformation"], where=(0.97, 0.12))
    print(f"panel c(ii): Spearman r_s = {r:.3f}, n = {n} inputs")
note(ax_c1, CONDITION)
note(ax_c2, CONDITION)
ax_c1.set_xlabel(X_DIM)
ax_c1.set_ylabel("Dimensionality of response")
ax_c2.set_xlabel("Dimensionality of response")
ax_c2.set_ylabel("Transformation accuracy $R^2$")

# =============================================================================
# PANEL b (row 2): feature representation, (i) all neurons, (ii) the three groups,
# (iii) feature-selective neurons: received and non-received features, (iv) encoding
# accuracy against the representation of non-received features
# =============================================================================
label_mm(fig, LETTERS[0], ROWS[1] - 6, r"$\mathbf{b}$(i)", fontweight="normal")
label_mm(fig, LETTERS[1], ROWS[1] - 6, "(ii)", fontweight="normal")
label_mm(fig, LETTERS[2], ROWS[1] - 6, "(iii)", fontweight="normal")
ax_b1 = axes_mm(fig, COLUMNS[0], ROWS[1], WIDTH, HEIGHT)
ax_b2 = axes_mm(fig, COLUMNS[1], ROWS[1], WIDTH, HEIGHT)
ax_b3 = axes_mm(fig, COLUMNS[2], ROWS[1], WIDTH, HEIGHT)

if D["have_spikes"]:
    dots(ax_b1, x_dim, M["rho"])
    for name, color in COLORS_GROUP.items():
        dots(ax_b2, x_dim, M[f"rho {name}"], color=color,
             zorder=3 if name == "feature-selective" else 2)
    group_legend(ax_b2,bbox_to_anchor=(0.5, 0.5))
    # (iii): the two clouds differ by the feature, not by the neurons, so they get their own colours
    COLOR_RECEIVED, COLOR_OTHER = "#e7298a", "#a6761d"
    dots(ax_b3, x_dim, M["rho received feature-selective"], color=COLOR_RECEIVED)
    dots(ax_b3, x_dim, M["rho non-received feature-selective"], color=COLOR_OTHER)
    line_with_dots(ax_b3, 1.05, ["averaged across feature-selective"])
    line_with_dots(ax_b3, 0.97, ["neurons, separately for ", ("dot", COLOR_RECEIVED), "received"])
    line_with_dots(ax_b3, 0.89, ["and", ("dot", COLOR_OTHER), "non-received features"])
    share_ylim(ax_b1, ax_b2, ax_b3)
note(ax_b1, CONDITION)
for ax in (ax_b1, ax_b2, ax_b3):
    ax.set_xlabel(X_DIM)
    ax.set_ylabel(Y_RHO)
ax_b1.text(0.5, 0.6, "averaged across\nall neurons and\nall input features", transform=ax_b1.transAxes,
          ha="center", va="bottom", fontsize=FONT_TINY)
ax_b2.text(0.5, 0.96, "averaged within each neuron group,\nacross all input features", transform=ax_b2.transAxes,
          ha="center", va="bottom", fontsize=FONT_TINY)


# --- (iv): encoding accuracy against the representation of non-received features
label_mm(fig, LETTERS[3], ROWS[1] - 6, "(iv)", fontweight="normal")
ax_b4 = axes_mm(fig, COLUMNS[3], ROWS[1], WIDTH, HEIGHT)

if D["have_spikes"]:
    dots(ax_b4, M["rho non-received feature-selective"], M["encoding"])
    r, n = write_rs(ax_b4, M["rho non-received feature-selective"], M["encoding"], where=(0.97, 0.12))
    print(f"panel b(iv): Spearman r_s = {r:.3f}, n = {n} inputs")
note(ax_b4, CONDITION)
ax_b4.set_xlabel(r"$\rho$ of non-received features" "\n(feature-selective neurons)")
ax_b4.set_ylabel("Encoding accuracy $R^2$")

# =============================================================================
# PANEL d(i): the trade-off for different couplings
# =============================================================================
label_mm(fig, LETTERS[0], ROWS[2] - 6, r"$\mathbf{d}$(i)", fontweight="normal")
ax_d1 = axes_mm(fig, COLUMNS[0], ROWS[2], 40, 40)
ax_d1_bar = axes_mm(fig, COLUMNS[0] + 42, ROWS[2], 2.5, 40)
note(ax_d1, f"unstructured network ($p$ = {CONN[1:]}), $I_0$ = {I0:g} nA")

for c in D["conditions"]:
    if c["group"] not in ("Main sweep", "Coupling strength $g$") or c["g"] not in GS_TRADEOFF:
        continue
    fit_encoding = fit_line(c["dimensionality"], c["encoding"])
    fit_transformation = fit_line(c["dimensionality"], c["transformation"])
    if fit_encoding is None or fit_transformation is None:
        continue
    ax_d1.scatter(c["encoding"], c["transformation"], c=c["dimensionality"], cmap=CMAP_DIM,
                 norm=NORM_DIM, s=3, alpha=0.15, lw=0)
    dims = np.linspace(np.nanmin(c["dimensionality"]), np.nanmax(c["dimensionality"]), 100)
    x_line = fit_encoding.intercept + fit_encoding.slope * dims
    y_line = fit_transformation.intercept + fit_transformation.slope * dims
    ax_d1.plot(x_line, y_line, color="k", lw=3.0, solid_capstyle="butt", zorder=3)       # black edge
    points = np.column_stack([x_line, y_line])
    ax_d1.add_collection(LineCollection(np.stack([points[:-1], points[1:]], axis=1), array=dims[:-1],
                                       cmap=CMAP_DIM, norm=NORM_DIM, lw=2.0, capstyle="butt",
                                       zorder=4))
    ax_d1.annotate(f"$g$ = {c['g']:g} nA", xy=(x_line[-1], y_line[-1]), xytext=(0, 4),
                  textcoords="offset points", ha="center", va="bottom", fontsize=FONT_SMALL,
                  zorder=5)

ax_d1.set_xlabel("Encoding accuracy $R^2$")
ax_d1.set_ylabel("Transformation accuracy $R^2$")
bar_d1 = fig.colorbar(plt.cm.ScalarMappable(NORM_DIM, CMAP_DIM), cax=ax_d1_bar, ticks=DS)
bar_d1.set_label(X_DIM, fontsize=FONT_SMALL)
bar_d1.ax.tick_params(labelsize=FONT_TINY, length=1.5)
bar_d1.outline.set_linewidth(0.5)

# =============================================================================
# PANEL d(ii): every condition as a column, correlation of the two accuracies with
# input dimensionality; the columns of one group stand together, with its name under them
# =============================================================================
label_mm(fig, 72, ROWS[2] - 6, "(ii)", fontweight="normal")
HEIGHT_D2 = 35                                 # mm; with its labels the panel ends where d(i) ends
ax_d2 = axes_mm(fig, 88, ROWS[2], 88, HEIGHT_D2)

REFERENCE = "Fig. 4c"                           # the column of the parameters of main Figure 4
HEADINGS = {"Main sweep": "Ref.", "Coupling strength $g$": "$g$ (nA)",
            "Number of features $K$": "$K$", "Input frequencies": "Input frequencies",
            "Connectivity": "Connectivity", "Constant current $I_0$": "$I_0$ (nA)"}
# the group lines and names are 15.5 and 16.5 mm under the axes, below the slanted labels
Y_BRACKET, Y_HEADING = -9.5 / HEIGHT_D2, -10.5 / HEIGHT_D2      # were -15.5 and -16.5
# the five frequency conditions: their names, in the order of the sweep (sets 2, 3, 4, 10, 50),
# and the order in which their columns are drawn (slow, middle, fast)
FREQUENCY_NAMES = ["slow set 1", "mid set", "fast set 1", "slow set 2",
                   "fast set 2"]
FREQUENCY_ORDER = [0, 3, 1, 2, 4]


def column_name(c, index_in_group):
    """The text under the column of one condition (units are in the heading)."""
    if c["group"] == "Main sweep":
        return REFERENCE
    if c["group"] == "Input frequencies":
        return FREQUENCY_NAMES[index_in_group]
    return c["label"].replace(" nA", "")


# the conditions with their place inside their group, the frequency conditions reordered
columns, counts = [], {}
for c in D["conditions"]:
    columns.append((c, counts.get(c["group"], 0)))
    counts[c["group"]] = counts.get(c["group"], 0) + 1
first = next(k for k, (c, _) in enumerate(columns) if c["group"] == "Input frequencies")
columns[first:first + len(FREQUENCY_ORDER)] = [columns[first + k] for k in FREQUENCY_ORDER]

position, ticks, names, groups, previous = 0.0, [], [], {}, None
for c, index_in_group in columns:
    if c["group"] != previous:                  # a new group: a wider gap before it
        if previous is not None:
            position += 0.7
        previous = c["group"]
    for key, color, shift in (("rs_encoding", COLOR_ENCODING, -0.17),
                              ("rs_transformation", COLOR_TRANSFORMATION, 0.17)):
        r, low, high = c[key]
        ax_d2.plot([position + shift, position + shift], [low, high], color=color, lw=0.8)
        ax_d2.plot(position + shift, r, "o", color=color, ms=2.6, mew=0)
    ticks.append(position)
    names.append(column_name(c, index_in_group))
    groups.setdefault(c["group"], []).append(position)
    position += 1.0

for group, positions in groups.items():         # under the columns of each group: a line and its name
    if positions[0] > 0:                        # a thin line between two groups
        ax_d2.axvline(positions[0] - 0.85, color="0.8", lw=0.4)
    ax_d2.plot([positions[0] - 0.35, positions[-1] + 0.35], [Y_BRACKET, Y_BRACKET], color="k", lw=0.5,
              transform=ax_d2.get_xaxis_transform(), clip_on=False)
    ax_d2.text(np.mean(positions), Y_HEADING, HEADINGS[group], transform=ax_d2.get_xaxis_transform(),
              ha="center", va="top", fontsize=FONT_SMALL)

ax_d2.axhline(0, color="k", lw=0.5)
ax_d2.set_ylim(-1, 1)
ax_d2.set_yticks([-1,-0.5,0,0.5,1])
ax_d2.set_xlim(-0.7, position - 0.3)
ax_d2.set_xticks(ticks, names, rotation=45, ha="right", rotation_mode="anchor")
ax_d2.tick_params(axis="x", length=0, pad=2)
ax_d2.spines["bottom"].set_visible(False)
ax_d2.set_ylabel("Spearman correlation $r_s$\nwith input dimensionality")
ax_d2.plot([], [], "o-", color=COLOR_ENCODING, ms=2.6, lw=0.8, label="encoding accuracy")
ax_d2.plot([], [], "o-", color=COLOR_TRANSFORMATION, ms=2.6, lw=0.8, label="transformation accuracy")
ax_d2.legend(loc="lower right", bbox_to_anchor=(1.0, 1.1), ncol=2, fontsize=FONT_TINY,
            borderaxespad=0, handlelength=1.5, columnspacing=1.0)

# =============================================================================
# SAVE
# =============================================================================
save(fig, "supp_figure_4")
