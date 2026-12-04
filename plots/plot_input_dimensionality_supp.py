# %% SETTINGS
"""Supplementary figure of Figure 4: the inputs, why input dimensionality trades
encoding against transformation, and where the trade-off holds
(run_input_dimensionality.sh).

Main sweep (one network, K = 5 features):
a(i)    dimensionality of an input against the mean |correlation| between its
        features, one dot per input: candidate inputs (ids 0 to N_CANDIDATES - 1
        of every d), before the choice, and the inputs chosen for the sweep
a(ii)   histogram of the dimensionality of the same two sets: the candidates
        are not uniform; the inputs of the sweep are chosen with equal numbers
        per bin from dimensionality 1.5 (sweeps/design_dimensionality.py). All panels from b on show
        the chosen inputs, one dot per input
b(i)    variance of the external input a neuron receives, averaged within
        feature-selective, mixed-selective and non-selective neurons, in units
        of the variance of one feature. A copied feature has a random sign, so
        two correlated features add or cancel: the mean of the mixed-selective
        neurons does not depend on the input dimensionality
b(ii)   mean firing rate against input dimensionality: of the whole network
        (black) and of the three groups of neurons
c(i)    feature representation rho, averaged over all neurons and features
c(ii)   the same for the three groups of neurons
d(i)    encoding accuracy against the representation of non-received features
        by feature-selective neurons (the measure of main Figure 4d)
d(ii)   transformation accuracy against the dimensionality of the response
        (the measure of main Figure 4e)
Dots are coloured by the input dimensionality only where it is not on an axis
(d, e(i)); the colour bar is beside d(ii).

Other conditions of the sweep:
e(i)    the trade-off for different couplings: for each coupling, the line of
        encoding and transformation accuracy predicted by its two linear fits
        against input dimensionality (as in main Figure 4f)
e(ii)   every condition: Pearson correlation of encoding and of
        transformation accuracy with input dimensionality (the r of main
        Figure 4c), with 95% bootstrap
        confidence intervals. "Target": a second target of the transformation
        (output id 1), decoded from the spikes of the main sweep

Definitions
    input dimensionality      participation ratio of the features: of the
                eigenvalues of their covariance, that is of the variances of
                panel a(i).
    groups, rho_im, response dimensionality: see input_measures in common.py,
                which computes them from the spikes the sweep kept
                (data/evoked/), on every fresh run: about a second per input,
                shared among N_WORKERS processes. Nothing is saved in data/.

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

import warnings                                 # noqa: E402

import numpy as np                              # noqa: E402
import matplotlib.pyplot as plt                 # noqa: E402
from matplotlib.collections import LineCollection   # noqa: E402
from matplotlib.colors import Normalize         # noqa: E402
from matplotlib.lines import Line2D             # noqa: E402
from scipy.stats import linregress, pearsonr, spearmanr      # noqa: E402

from common import (MISSING, SETS, FONT_SMALL, FONT_TINY, figure, axes_mm, label_mm, network,    # noqa: E402
                    decoded, save, report_missing, measure_inputs, dimensionality_inputs)
from snn import store                           # noqa: E402
from snn.inputs import parse_spec, make_signal, participation_ratio     # noqa: E402
from snn.model import build_input_matrix        # noqa: E402
from snn.params import t_stim                   # noqa: E402

# --- the main sweep (keep in step with run_input_dimensionality.sh, phase 1)
NET, CONN, G, I0 = 0, "p0.1", 1.0, 1.8          # network id, connectivity, g (nA), I0 (nA)
F = "4:4:52"                                    # Hz, frequencies of every feature
A = 0.1                                         # nA, amplitude of every sinusoid
K = 5                                           # features
DS = [1, 2, 3, 4, 5]                            # nominal dimensionalities
N_CANDIDATES = 200                              # panel a: candidate inputs per d (ids 0 to 199)
# the inputs of the sweep, pairs (d, id), by the name of their list: chosen by
# sweeps/design_dimensionality.py so that the input dimensionality is sampled uniformly
INPUTS = dimensionality_inputs()


def input_spec(d, seed, freqs=F, k=K):
    return f"multifeature:F={freqs},A={A:g},k={k},d={d},id={seed}"


def target_spec(freqs=F, target=0):
    """The target of the transformation: one feature with the same frequencies (output id)."""
    return f"multifeature:F={freqs},A={A:g},k=1,d=1,id={target}"

# --- the three groups of neurons (defined in common.py, input_measures) and their colours
B = build_input_matrix(NET, K)                  # (N, K) Boolean: neuron i receives feature m
received = B.sum(axis=1)
GROUPS = {"feature-selective": received == 1, "mixed-selective": received >= 2,
          "non-selective": received == 0}
COLORS_GROUP = {"feature-selective": "#1b9e77", "mixed-selective": "#d95f02",
                "non-selective": "#7570b3"}

# --- the other conditions of the sweep: what differs from the main sweep. inputs: the name of
# their list (BASE: 15 per bin, among the 60 per bin of MAIN); target: output id of the target
def condition(group, label, conn=CONN, g=G, current=I0, freqs=F, k=K, inputs="BASE", target=0):
    return {"group": group, "label": label, "conn": conn, "g": g, "I0": current, "F": freqs,
            "K": k, "inputs": inputs, "target": target}


def band_label(number):
    """Five-component sets by their range, three-component sets by their frequencies."""
    freqs = [int(f) for f in SETS[number][0].split(",")]
    return f"{min(freqs)}–{max(freqs)} Hz" if len(freqs) > 3 else ", ".join(map(str, freqs)) + " Hz"


CONDITIONS = (
    [condition("Main sweep", "Figure 4", inputs="MAIN")]
    + [condition("Target output", "2nd", target=1)]
    + [condition("Coupling strength $g$", f"{g:g} nA", g=g) for g in (0.0, 0.1, 5.0)]
    + [condition("Number of features $K$", f"{k}", k=k, inputs=f"K{k}") for k in (3, 7)]
    + [condition("Input frequencies", band_label(number), freqs=SETS[number][0], inputs=f"SET{number}")
       for number in (2, 3, 4, 10, 50)]
    + [condition("Connectivity", label, conn=conn)
       for conn, label in (("p0.4", "$p$ = 0.4"), ("p1", "$p$ = 1"), ("rank1", "$R$ = 1"),
                           ("rank2", "$R$ = 2"), ("rank10", "$R$ = 10"))]
    + [condition("Constant current $I_0$", f"{current:g} nA", current=current)
       for current in (1.6, 2.0)])
GS_TRADEOFF = [0.0, 0.1, 1.0, 5.0]              # nA, the couplings of panel e(i)
N_BOOTSTRAP = 1000                              # resamples of the confidence intervals of panel e(ii)

CMAP_DIM = plt.cm.plasma                        # colours of the input dimensionality
NORM_DIM = Normalize(1, K)
COLOR_ENCODING, COLOR_TRANSFORMATION = "#3b6fb6", "#c9453d"
COLOR_BEFORE, COLOR_AFTER = "0.6", "#2a9db5"     # panel a: inputs before and after the selection
COLOR_DOTS = "0.35"                             # dots of the panels whose x axis is the input dimensionality
COLOR_NETWORK = "k"                             # panel b: the whole network
Y_RATE = "Firing rate (Hz)"
Y_RHO = r"Feature representation $\rho$"
X_DIM = "Input dimensionality"



def input_structure(signal):
    """Of the features of one input, array (T, K): the mean |correlation| of two features, and
    the variance of the external input of a neuron (the sum of the features it receives),
    averaged within each group of neurons, in units of the variance of one feature."""
    correlations = np.corrcoef(signal.T)
    variance = (signal @ B.T.astype(float)).var(axis=0) / signal.var(axis=0).mean()        # (N,)
    return (np.abs(correlations[np.triu_indices(signal.shape[1], 1)]).mean(),
            {name: variance[group].mean() for name, group in GROUPS.items()})


def read_condition(c):
    """Measured dimensionality, encoding and transformation accuracy of every
    input of one condition, three arrays."""
    dims, encoding, transformation = [], [], []
    for d, seed in INPUTS[c["inputs"]]:
        spec = input_spec(d, seed, c["F"], c["K"])
        dims.append(participation_ratio(make_signal(parse_spec(spec), "input", t_stim)))
        encoding.append(decoded(NET, c["conn"], c["g"], c["I0"], spec))
        transformation.append(decoded(NET, c["conn"], c["g"], c["I0"], spec,
                                      target_spec(c["F"], c["target"])))
    return np.array(dims), np.array(encoding), np.array(transformation)


def spearman(x, y):
    """Spearman correlation of the pairs without NaN, and their number."""
    ok = np.isfinite(x) & np.isfinite(y)
    return (spearmanr(x[ok], y[ok])[0] if ok.sum() > 2 else np.nan), ok.sum()


def pearson_interval(x, y, rng):
    """Pearson correlation with its 95% bootstrap confidence interval: (r, low, high)."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 4:
        return np.nan, np.nan, np.nan
    draws = rng.integers(x.size, size=(N_BOOTSTRAP, x.size))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        samples = [pearsonr(x[i], y[i])[0] for i in draws]
    return pearsonr(x, y)[0], *np.nanpercentile(samples, [2.5, 97.5])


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
paths = [store.path("evoked", {**network(NET, CONN, G, I0), "input": parse_spec(input_spec(d, seed))})
         for d, seed in INPUTS["MAIN"]]
D["main"], missing = measure_inputs(paths, B, N_WORKERS)
MISSING.extend(missing)
D["have_spikes"] = "rate" in D["main"]
D["main"].update(dimensionality=main["dimensionality"], encoding=main["encoding"],
                 transformation=main["transformation"])

# --- panel b(i): from the signals of the inputs of the main sweep (same order)
structure = [input_structure(make_signal(parse_spec(input_spec(d, seed)), "input", t_stim))
             for d, seed in INPUTS["MAIN"]]
D["main"]["correlation"] = np.array([correlation for correlation, _ in structure])    # panel a(i)
for name in GROUPS:
    drive = D["main"][f"drive {name}"] = np.array([drive[name] for _, drive in structure])
    # no correlation where the value is the same for every input (non-selective: 0, feature-selective: 1)
    r = spearmanr(main["dimensionality"], drive)[0] if drive.std() > 1e-9 else np.nan
    print(f"panel b(i), {name}: variance of the external input {drive.mean():.2f} "
          f"(s.d. over inputs {drive.std():.2f}), Spearman with input dimensionality {r:.2f}")

# --- panel a: the candidate inputs, before the choice: dimensionality and mean |correlation|
signals = [make_signal(parse_spec(input_spec(d, seed)), "input", t_stim)
           for d in DS for seed in range(N_CANDIDATES)]
D["candidates"] = {"dimensionality": np.array([participation_ratio(signal) for signal in signals]),
                   "correlation": np.array([input_structure(signal)[0] for signal in signals])}

# --- panel e(ii): Pearson correlations of the two accuracies with input dimensionality
rng = np.random.default_rng(0)
print("computing the confidence intervals of panel e(ii)", flush=True)
for c in D["conditions"]:
    c["r_encoding"] = pearson_interval(c["dimensionality"], c["encoding"], rng)
    c["r_transformation"] = pearson_interval(c["dimensionality"], c["transformation"], rng)
    n = np.isfinite(c["encoding"]).sum()
    print(f"  {c['group']}, {c['label']}: r encoding {c['r_encoding'][0]:.2f} "
          f"[{c['r_encoding'][1]:.2f}, {c['r_encoding'][2]:.2f}], transformation "
          f"{c['r_transformation'][0]:.2f} [{c['r_transformation'][1]:.2f}, "
          f"{c['r_transformation'][2]:.2f}], n = {n} inputs")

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
    ax.text(x, 1.03, text, transform=ax.transAxes, ha=ha, va="bottom", fontsize=FONT_SMALL)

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
# PANEL a (row 1, left): the inputs before the selection (candidates) and after it (the inputs of
# the sweep). (i) input dimensionality against the mean |correlation| between the features,
# (ii) histogram of the input dimensionality
# =============================================================================
label_mm(fig, LETTERS[0], ROWS[0] - 6, r"$\mathbf{a}$(i)", fontweight="normal")
label_mm(fig, LETTERS[1], ROWS[0] - 6, "(ii)", fontweight="normal")
ax_a1 = axes_mm(fig, COLUMNS[0], ROWS[0], WIDTH, HEIGHT)
ax_a2 = axes_mm(fig, COLUMNS[1], ROWS[0], WIDTH, HEIGHT)

C = D["candidates"]                             # before the selection; M: after it
ax_a1.scatter(C["correlation"], C["dimensionality"], color=COLOR_BEFORE, s=4, alpha=0.5, lw=0)
ax_a1.scatter(M["correlation"], x_dim, color=COLOR_AFTER, s=4, alpha=0.5, lw=0)
ax_a1.set_xlim(0, 1)
ax_a1.set_xlabel("Mean |correlation|\nbetween input features")
ax_a1.set_ylabel(X_DIM)
note(ax_a1, f"$K$ = {K} features")
# the legend of both panels, in the empty upper right corner of (i)
ax_a1.legend([Line2D([], [], marker="o", ls="", color=color, ms=3, mew=0)
              for color in (COLOR_BEFORE, COLOR_AFTER)],
             [f"before selection ({len(C['dimensionality'])})", f"after selection ({len(x_dim)})"],
             title="Inputs", title_fontsize=FONT_TINY, loc="upper right", fontsize=FONT_TINY,
             borderaxespad=0, handletextpad=0.2, labelspacing=0.2)

BINS = np.linspace(1, K, 4 * (K - 1) + 1)       # the bins of sweeps/design_dimensionality.py
ax_a2.hist(C["dimensionality"], bins=BINS, color=COLOR_BEFORE, lw=0)            # not uniform
ax_a2.hist(x_dim, bins=BINS, color=COLOR_AFTER, alpha=0.6, lw=0)                # uniform
ax_a2.set_xlabel(X_DIM)
ax_a2.set_ylabel("Number of inputs")

# =============================================================================
# PANEL b (row 1, right): (i) variance of the external input of a neuron, averaged within the
# three groups; (ii) firing rate of the whole network and of the three groups
# =============================================================================
label_mm(fig, LETTERS[2], ROWS[0] - 6, r"$\mathbf{b}$(i)", fontweight="normal")
label_mm(fig, LETTERS[3], ROWS[0] - 6, "(ii)", fontweight="normal")
ax_b1 = axes_mm(fig, COLUMNS[2], ROWS[0], WIDTH, HEIGHT)
ax_b2 = axes_mm(fig, COLUMNS[3], ROWS[0], WIDTH, HEIGHT)

for name, color in COLORS_GROUP.items():
    dots(ax_b1, x_dim, M[f"drive {name}"], color=color)
low, high = ax_b1.get_ylim()
ax_b1.set_ylim(low, high + 0.45 * (high - low))             # room for the legend above the dots
group_legend(ax_b1, loc="upper right", bbox_to_anchor=(1.0, 1.0))
ax_b1.set_xlabel(X_DIM)
ax_b1.set_ylabel("Variance of external input\n(relative to one feature)")
note(ax_b1, CONDITION)

if D["have_spikes"]:
    for name, color in COLORS_GROUP.items():
        dots(ax_b2, x_dim, M[f"rate {name}"], color=color)
    dots(ax_b2, x_dim, M["rate"], color=COLOR_NETWORK, zorder=3)
    low, high = ax_b2.get_ylim()
    ax_b2.set_ylim(low, high + 0.55 * (high - low))         # room for the legend above the dots
handles = [Line2D([], [], marker="o", ls="", color=color, ms=3, mew=0)
           for color in [COLOR_NETWORK, *COLORS_GROUP.values()]]
ax_b2.legend(handles, ["all neurons", *COLORS_GROUP], title="Averaged across", title_fontsize=FONT_TINY,
             loc="upper right", fontsize=FONT_TINY, borderaxespad=0, handletextpad=0.2, labelspacing=0.2)
ax_b2.set_xlabel(X_DIM)
ax_b2.set_ylabel(Y_RATE)

# =============================================================================
# PANEL c (row 2, left): feature representation, (i) all neurons, (ii) the three groups
# =============================================================================
label_mm(fig, LETTERS[0], ROWS[1] - 6, r"$\mathbf{c}$(i)", fontweight="normal")
label_mm(fig, LETTERS[1], ROWS[1] - 6, "(ii)", fontweight="normal")
ax_c1 = axes_mm(fig, COLUMNS[0], ROWS[1], WIDTH, HEIGHT)
ax_c2 = axes_mm(fig, COLUMNS[1], ROWS[1], WIDTH, HEIGHT)

if D["have_spikes"]:
    dots(ax_c1, x_dim, M["rho"], color=COLOR_DOTS)
    for name, color in COLORS_GROUP.items():
        dots(ax_c2, x_dim, M[f"rho {name}"], color=color,
             zorder=3 if name == "feature-selective" else 2)
    group_legend(ax_c2, bbox_to_anchor=(0.4, 0.54))
    share_ylim(ax_c1, ax_c2)
note(ax_c1, CONDITION)
for ax in (ax_c1, ax_c2):
    ax.set_xlabel(X_DIM)
    ax.set_ylabel(Y_RHO)
ax_c1.text(0.5, 0.6, "averaged across\nall neurons and\nall input features", transform=ax_c1.transAxes,
           ha="center", va="bottom", fontsize=FONT_TINY)
ax_c2.text(0.5, 0.96, "averaged within each neuron group,\nacross all input features",
           transform=ax_c2.transAxes, ha="center", va="bottom", fontsize=FONT_SMALL)

# =============================================================================
# PANEL d (row 2, right): the two accuracies against what explains them, dots coloured by the
# input dimensionality, one colour bar for both. (i) encoding accuracy against the
# representation of non-received features, (ii) transformation accuracy against the
# dimensionality of the response
# =============================================================================
D_X, D_WIDTH = [103.0, 143.0], 26.0             # mm, left edges and width: narrower, the bar is beside (ii)
label_mm(fig, LETTERS[2], ROWS[1] - 6, r"$\mathbf{d}$(i)", fontweight="normal")
label_mm(fig, 132, ROWS[1] - 6, "(ii)", fontweight="normal")
ax_d1 = axes_mm(fig, D_X[0], ROWS[1], D_WIDTH, HEIGHT)
ax_d2 = axes_mm(fig, D_X[1], ROWS[1], D_WIDTH, HEIGHT)
ax_d_bar = axes_mm(fig, D_X[1] + D_WIDTH + 1.5, ROWS[1], 2, HEIGHT)

if D["have_spikes"]:
    dots(ax_d1, M["rho non-received feature-selective"], M["encoding"])
    r, n = write_rs(ax_d1, M["rho non-received feature-selective"], M["encoding"], where=(0.97, 0.12))
    print(f"panel d(i): Spearman r_s = {r:.3f}, n = {n} inputs")
    dots(ax_d2, M["response_dimensionality"], M["transformation"])
    r, n = write_rs(ax_d2, M["response_dimensionality"], M["transformation"], where=(0.97, 0.12))
    print(f"panel d(ii): Spearman r_s = {r:.3f}, n = {n} inputs")
note(ax_d1, CONDITION)
ax_d1.set_xlabel(r"$\rho$ of non-received features" "\n(feature-selective neurons)")
ax_d1.set_ylabel("Encoding accuracy $R^2$")
ax_d2.set_xlabel("Dimensionality of response")
ax_d2.set_ylabel("Transformation accuracy $R^2$")
bar_d = fig.colorbar(plt.cm.ScalarMappable(NORM_DIM, CMAP_DIM), cax=ax_d_bar, ticks=DS)
bar_d.set_label(X_DIM, fontsize=FONT_SMALL, labelpad=1)
bar_d.ax.tick_params(labelsize=FONT_TINY, length=1.5)
bar_d.outline.set_linewidth(0.5)

# =============================================================================
# PANEL e(i): the trade-off for different couplings
# =============================================================================
label_mm(fig, LETTERS[0], ROWS[2] - 6, r"$\mathbf{e}$(i)", fontweight="normal")
ax_e1 = axes_mm(fig, COLUMNS[0], ROWS[2], 40, 40)
ax_e1_bar = axes_mm(fig, COLUMNS[0] + 42, ROWS[2], 2.5, 40)
note(ax_e1, f"unstructured network ($p$ = {CONN[1:]}), $I_0$ = {I0:g} nA")

# where the label of a coupling goes: end of its line (-1: upper, 0: lower), offset in points,
# and which side of the text is anchored. Couplings not listed here use E1_LABEL_DEFAULT
E1_LABEL_DEFAULT = dict(end=-1, offset=(0, 4), ha="center", va="bottom")
E1_LABELS = {5: dict(end=0, offset=(0, -4), ha="center", va="top")}

for c in D["conditions"]:
    if c["group"] not in ("Main sweep", "Coupling strength $g$") or c["g"] not in GS_TRADEOFF:
        continue
    fit_encoding = fit_line(c["dimensionality"], c["encoding"])
    fit_transformation = fit_line(c["dimensionality"], c["transformation"])
    if fit_encoding is None or fit_transformation is None:
        continue
    ax_e1.scatter(c["encoding"], c["transformation"], c=c["dimensionality"], cmap=CMAP_DIM,
                 norm=NORM_DIM, s=3, alpha=0.15, lw=0)
    dims = np.linspace(np.nanmin(c["dimensionality"]), np.nanmax(c["dimensionality"]), 100)
    x_line = fit_encoding.intercept + fit_encoding.slope * dims
    y_line = fit_transformation.intercept + fit_transformation.slope * dims
    ax_e1.plot(x_line, y_line, color="k", lw=3.0, solid_capstyle="butt", zorder=3)       # black edge
    points = np.column_stack([x_line, y_line])
    ax_e1.add_collection(LineCollection(np.stack([points[:-1], points[1:]], axis=1), array=dims[:-1],
                                       cmap=CMAP_DIM, norm=NORM_DIM, lw=2.0, capstyle="butt",
                                       zorder=4))
    place = E1_LABELS.get(c["g"], E1_LABEL_DEFAULT)
    ax_e1.annotate(f"$g$ = {c['g']:g} nA", xy=(x_line[place["end"]], y_line[place["end"]]),
                   xytext=place["offset"], textcoords="offset points", ha=place["ha"], va=place["va"],
                   fontsize=FONT_SMALL, zorder=5)

ax_e1.set_xlabel("Encoding accuracy $R^2$")
ax_e1.set_ylabel("Transformation accuracy $R^2$")
bar_e1 = fig.colorbar(plt.cm.ScalarMappable(NORM_DIM, CMAP_DIM), cax=ax_e1_bar, ticks=DS)
bar_e1.set_label(X_DIM, fontsize=FONT_SMALL)
bar_e1.ax.tick_params(labelsize=FONT_TINY, length=1.5)
bar_e1.outline.set_linewidth(0.5)

# =============================================================================
# PANEL e(ii): every condition as a column, correlation of the two accuracies with
# input dimensionality; the columns of one group stand together, with its name under them
# =============================================================================
label_mm(fig, 72, ROWS[2] - 6, "(ii)", fontweight="normal")
HEIGHT_E2 = 35                                 # mm; with its labels the panel ends where e(i) ends
ax_e2 = axes_mm(fig, 88, ROWS[2], 88, HEIGHT_E2)

REFERENCE = "Fig. 4c"                           # the column of the parameters of main Figure 4
HEADINGS = {"Main sweep": "Ref.", "Target output": "Target", "Coupling strength $g$": "$g$ (nA)",
            "Number of features $K$": "$K$", "Input frequencies": "Input frequencies",
            "Connectivity": "Connectivity", "Constant current $I_0$": "$I_0$ (nA)"}
# the group lines and names are 15.5 and 16.5 mm under the axes, below the slanted labels
Y_BRACKET, Y_HEADING = -9.5 / HEIGHT_E2, -10.5 / HEIGHT_E2      # were -15.5 and -16.5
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
    for key, color, shift in (("r_encoding", COLOR_ENCODING, -0.17),
                              ("r_transformation", COLOR_TRANSFORMATION, 0.17)):
        r, low, high = c[key]
        ax_e2.plot([position + shift, position + shift], [low, high], color=color, lw=0.8)
        ax_e2.plot(position + shift, r, "o", color=color, ms=2.6, mew=0)
    ticks.append(position)
    names.append(column_name(c, index_in_group))
    groups.setdefault(c["group"], []).append(position)
    position += 1.0

for group, positions in groups.items():         # under the columns of each group: a line and its name
    if positions[0] > 0:                        # a thin line between two groups
        ax_e2.axvline(positions[0] - 0.85, color="0.8", lw=0.4)
    ax_e2.plot([positions[0] - 0.35, positions[-1] + 0.35], [Y_BRACKET, Y_BRACKET], color="k", lw=0.5,
              transform=ax_e2.get_xaxis_transform(), clip_on=False)
    ax_e2.text(np.mean(positions), Y_HEADING, HEADINGS[group], transform=ax_e2.get_xaxis_transform(),
              ha="center", va="top", fontsize=FONT_SMALL)

ax_e2.axhline(0, color="k", lw=0.5)
ax_e2.set_ylim(-1, 1)
ax_e2.set_yticks([-1,-0.5,0,0.5,1])
ax_e2.set_xlim(-0.7, position - 0.3)
ax_e2.set_xticks(ticks, names, rotation=45, ha="right", rotation_mode="anchor")
ax_e2.tick_params(axis="x", length=0, pad=2)
ax_e2.spines["bottom"].set_visible(False)
ax_e2.set_ylabel("Pearson correlation $r$\nwith input dimensionality")
ax_e2.plot([], [], "o-", color=COLOR_ENCODING, ms=2.6, lw=0.8, label="encoding accuracy")
ax_e2.plot([], [], "o-", color=COLOR_TRANSFORMATION, ms=2.6, lw=0.8, label="transformation accuracy")
ax_e2.legend(loc="lower right", bbox_to_anchor=(0.3, 1.), ncol=1, fontsize=FONT_TINY,
            borderaxespad=0, handlelength=1.5, columnspacing=1.0)

# =============================================================================
# SAVE
# =============================================================================
save(fig, "supp_figure_5")
