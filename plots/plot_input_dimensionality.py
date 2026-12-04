# %% SETTINGS
"""Main Figure 4: input dimensionality (run_input_dimensionality.sh, phase 1).

a(i), (ii)  two example inputs, of high and of low dimensionality: the five features
b(i)    space left empty for the schematic of the input features entering the
        network; printed are its text and the axis of the input features
b(ii)   space left empty for the schematic of the two readouts; printed are its
        text and one example: the features of an input with their
        reconstruction (encoding), and the target with the readout output
        (transformation), on one held-out trial. The example is the input of
        a(i), drawn at the same size
c(i), (ii)  encoding and transformation accuracy against the measured
        dimensionality of the input, one dot per input
d       under c(i), why encoding falls: feature-selective neurons, the
        representation rho of the feature they receive and of the features
        they do not receive, against input dimensionality
e       under c(ii), why transformation rises: dimensionality of the response
        against input dimensionality
f       transformation against encoding accuracy (square axes), one dot per input,
        coloured by its dimensionality; the coloured line joins the two regression lines of
        c: the point (encoding, transformation) they predict for each
        dimensionality

Input dimensionality: the participation ratio of the five features of the
input signal, computed by the function the simulation uses. The inputs are
those of sweeps/dimensionality_inputs.sh (list MAIN): chosen from the signals
alone so that their dimensionality is sampled uniformly from 1.5 to 5. The measures of d
and e are defined in common.py (input_measures) and computed from the spikes
the sweep kept (data/evoked/), on every fresh run: about a second per input,
shared among N_WORKERS processes.

The example of panel b(ii) is not simulated: the sweep kept the spikes
(data/evoked/). The readouts are trained as decode.py does (same rates, same
folds, lambda by the same inner cross-validation) on all outer folds but the
first and applied to the first. Nothing is saved in data/.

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

import numpy as np                              # noqa: E402
import matplotlib.pyplot as plt                 # noqa: E402
from matplotlib.collections import LineCollection   # noqa: E402
from matplotlib.colors import Normalize         # noqa: E402
from matplotlib.lines import Line2D             # noqa: E402
from scipy.stats import linregress              # noqa: E402

from common import (MISSING, FONT, FONT_SMALL, FONT_TINY, figure, axes_mm, label_mm, text_mm,     # noqa: E402
                    drawing_mm, draw_network, draw_spikes, draw_projections, draw_arrow, draw_neuron,
                    network, decoded, save, report_missing, measure_inputs,
                    dimensionality_inputs)
from snn import store                           # noqa: E402
from snn.inputs import parse_spec, make_signal, participation_ratio     # noqa: E402
from snn.model import make_rng, build_input_matrix      # noqa: E402
from snn.params import dt, t_stim, n_inner, n_outer     # noqa: E402
from snn.readout import trial_rates, split_fold, choose_lambda          # noqa: E402

# --- values of the sweep (keep in step with run_input_dimensionality.sh)
NET, CONN, G, I0 = 0, "p0.1", 1.0, 1.8          # network id, connectivity, g (nA), I0 (nA)
F = "4:4:52"                                    # Hz, frequencies of every feature
A = 0.1                                         # nA, amplitude of every sinusoid
K = 5                                           # features
DS = [1, 2, 3, 4, 5]                            # nominal dimensionalities
# the inputs of the sweep, pairs (d, id): chosen by sweeps/design_dimensionality.py so that the
# input dimensionality is sampled uniformly (14 bins from 1.5 to 5, 60 inputs per bin) and the
# mean |correlation| between the target and the features is the same at every dimensionality
INPUTS = dimensionality_inputs()["MAIN"]
TARGET = f"multifeature:F={F},A={A:g},k=1,d=1,id=0"         # target of the transformation


def input_spec(d, seed):
    return f"multifeature:F={F},A={A:g},k={K},d={d},id={seed}"

# --- panel a: the two example inputs (nominal dimensionality, id); they must be inputs of the
# sweep (INPUTS is ordered by dimensionality: the first are the lowest, the last the highest)
EXAMPLE_HIGH = INPUTS[-1]
EXAMPLE_LOW = INPUTS[0]
# --- panel b(ii): the example of the two readouts, the input of a(i)
READ_EXAMPLE = True                             # False: skip it (the panel then stays empty)
EXAMPLE = EXAMPLE_HIGH                          # nominal dimensionality, id

SCALE_BAR = 100.0                               # ms
COLORS_FEATURE = ["#999999", "#7f1010", "#984ea3", "#a65628", "#e78ac3"]    # features 1 to 5
COLOR_TRANSFORMATION = "#4daf4a"                # output of the transformation readout
CMAP_DIM = plt.cm.plasma                        # colours of the input dimensionality
NORM_DIM = Normalize(1, K)
COLOR_DOTS = "0.35"                             # dots of the panels whose x axis is the input dimensionality
COLOR_RECEIVED, COLOR_OTHER = "#e7298a", "#a6761d"    # panel d: received, non-received features


def example_readouts():
    """The two readouts of the example input, from the saved spikes. Returns None
    if the evoked file is missing, else a dict with the features (T, K), their
    reconstruction on one held-out trial (T, K), the target (T,), the readout
    output on that trial (T,), and the R^2 of the held-out fold for both."""
    params = {**network(NET, CONN, G, I0), "input": parse_spec(input_spec(*EXAMPLE))}
    if not store.path("evoked", params).exists():
        MISSING.append(store.path("evoked", params).name)
        return None
    print("panel b(ii): reading the spikes of the example and training the readouts", flush=True)
    evoked = store.load("evoked", params)
    signal = evoked["signal"]                                           # (T, K)
    target = make_signal(parse_spec(TARGET), "target", float(evoked["duration"]))      # (T, 1)
    Y = np.hstack([signal, target])
    columns = {"encoding": np.arange(K), "transformation": np.array([K])}
    n_trials = int(evoked["n_trials"])

    rng = make_rng("cv", NET)                                           # the folds of fit_readout_cv
    inner, outer = (np.array_split(rng.permutation(n_trials), k) for k in (n_inner, n_outer))
    test = outer[0]

    gram, moment, X_test = [], [], {}                                   # X'X and X'Y of each trial
    for trial, rates in enumerate(trial_rates(evoked)):
        X = np.column_stack([rates, np.ones(len(rates))])
        gram.append(X.T @ X)
        moment.append(X.T @ Y)
        if trial in test:
            X_test[trial] = X
    gram_all, moment_all = sum(gram), sum(moment)
    folds = [split_fold(gram, moment, gram_all, moment_all, fold, Y) for fold in inner]
    gram_train = gram_all - sum(gram[i] for i in test)
    moment_train = moment_all - sum(moment[i] for i in test)

    result = {"features": signal, "target": target[:, 0], "trial": test[0]}
    for name, cols in columns.items():
        lam = choose_lambda(folds, cols)
        W = np.linalg.solve(gram_train + lam * np.eye(len(gram_train)), moment_train[:, cols])
        outputs = np.array([X_test[trial] @ W for trial in test])       # (held-out trials, T, q)
        ss_res = ((outputs - Y[:, cols]) ** 2).sum(axis=(0, 1))
        ss_tot = len(test) * ((Y[:, cols] - Y[:, cols].mean(axis=0)) ** 2).sum(axis=0)
        result[name] = outputs[0]                                       # the first held-out trial
        result[f"r2_{name}"] = np.mean(1 - ss_res / ss_tot)             # as decode.py: mean over outputs
    return result


def stacked(ax, signals, colors, step, **kwargs):
    """The columns of signals (T, n) as traces one above the other, `step` apart."""
    t = np.arange(len(signals)) * dt
    for k in range(signals.shape[1]):
        ax.plot(t, signals[:, k] + k * step, color=colors[k], **kwargs)


def scale_bar(ax, y, length=SCALE_BAR):
    """A horizontal bar with caps of `length` ms under the traces, at height y (data)."""
    ax.plot([0, length], [y, y], color="k", lw=0.8, marker="|", ms=3, mew=0.8, clip_on=False)
    ax.annotate(f"{length:g} ms", xy=(length / 2, y), xytext=(0, -3), textcoords="offset points",
                ha="center", va="top", fontsize=FONT_SMALL, annotation_clip=False)


# %% DATA: everything the figure shows is read here, once, into the dictionary D
# =============================================================================
# DATA
# =============================================================================
D = {}

# --- every input of the sweep: nominal and measured dimensionality, the two accuracies
nominal, measured, encoding, transformation = [], [], [], []
print(f"reading the accuracies of {len(INPUTS)} inputs", flush=True)
for d, seed in INPUTS:
    spec = input_spec(d, seed)
    nominal.append(d)
    measured.append(participation_ratio(make_signal(parse_spec(spec), "input", t_stim)))
    encoding.append(decoded(NET, CONN, G, I0, spec))
    transformation.append(decoded(NET, CONN, G, I0, spec, TARGET))
D["nominal"], D["dimensionality"] = np.array(nominal), np.array(measured)
D["encoding"], D["transformation"] = np.array(encoding), np.array(transformation)

# --- the linear regressions of c(i) and c(ii): accuracy against dimensionality
for name in ("encoding", "transformation"):
    ok = np.isfinite(D[name])
    D[f"fit_{name}"] = linregress(D["dimensionality"][ok], D[name][ok]) if ok.sum() > 2 else None
    if D[f"fit_{name}"] is not None:
        fit = D[f"fit_{name}"]
        print(f"{name} accuracy against input dimensionality: slope {fit.slope:.4f} per dimension, "
              f"Pearson r = {fit.rvalue:.3f}, P = {fit.pvalue:.2g}, n = {ok.sum()} inputs")
ok = np.isfinite(D["encoding"]) & np.isfinite(D["transformation"])
if ok.sum() > 2:
    fit = linregress(D["encoding"][ok], D["transformation"][ok])
    print(f"transformation against encoding accuracy: Pearson r = {fit.rvalue:.3f}, "
          f"P = {fit.pvalue:.2g}, n = {ok.sum()} inputs")

# --- panel a: the two example inputs, arrays (T, K), and their dimensionality
for name, example in (("high", EXAMPLE_HIGH), ("low", EXAMPLE_LOW)):
    D[f"input_{name}"] = make_signal(parse_spec(input_spec(*example)), "input", t_stim)
    D[f"dim_{name}"] = participation_ratio(D[f"input_{name}"])

# --- panel b(ii): the example of the two readouts
D["example"] = example_readouts() if READ_EXAMPLE else None
if D["example"] is not None:
    print(f"panel b(ii): input d = {EXAMPLE[0]}, id = {EXAMPLE[1]}, held-out trial {D['example']['trial']}: "
          f"R2 of the fold, encoding {D['example']['r2_encoding']:.3f}, "
          f"transformation {D['example']['r2_transformation']:.3f}")

# --- panels d and e: the measures from the spikes of every input (same order as above)
paths = [store.path("evoked", {**network(NET, CONN, G, I0), "input": parse_spec(input_spec(d, seed))})
         for d, seed in INPUTS]
measures, missing = measure_inputs(paths, build_input_matrix(NET, K), N_WORKERS)
MISSING.extend(missing)
D.update(measures)
D["have_spikes"] = "rate" in D
report_missing()



# %% PLOT: draws from D only; run this block again after every change of the layout
# =============================================================================
# FIGURE: 180 mm wide, 120 mm high; all positions below in mm from the top left
# =============================================================================
fig = figure("double", 120, layout="none")
TRACES_TOP, TRACES_HEIGHT, TRACES_WIDTH = 13.0, 26.0, 26.0     # mm: the stacked features of a and b(ii)
STEP = 12 * A                                   # nA, vertical distance of the stacked features

# =============================================================================
# PANEL a: two example inputs, (i) high and (ii) low dimensionality
# =============================================================================
label_mm(fig, 3, 2, r"$\mathbf{a}$(i)", fontweight="normal")
label_mm(fig, 41, 2, "(ii)", fontweight="normal")
ax_a1 = axes_mm(fig, 12, TRACES_TOP, TRACES_WIDTH, TRACES_HEIGHT)
ax_a2 = axes_mm(fig, 47, TRACES_TOP, TRACES_WIDTH, TRACES_HEIGHT)

for ax, name in ((ax_a1, "high"),
                        (ax_a2, "low")):
    stacked(ax, D[f"input_{name}"], COLORS_FEATURE, STEP, lw=0.8)
    ax.set_ylim(-0.7 * STEP, (K - 0.3) * STEP)
    ax.set_yticks(np.arange(K) * STEP, [str(k + 1) for k in range(K)])
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    scale_bar(ax, -0.85 * STEP)
# --- headings of the two inputs, at the height of "Input" and "SRNN" in panel b
text_mm(fig, 25, 5, "High-dimensional input", ha="center", fontsize=FONT)
text_mm(fig, 25, 8.4, f"dimensionality = {D['dim_high']:.1f}", ha="center", fontsize=FONT_SMALL)
text_mm(fig, 60, 5, "Low-dimensional input", ha="center", fontsize=FONT)
text_mm(fig, 60, 8.4, f"dimensionality = {D['dim_low']:.1f}", ha="center", fontsize=FONT_SMALL)
ax_a1.set_ylabel("Input feature")

# =============================================================================
# PANEL b: (i) the input features into the network, (ii) the evoked spikes into the decoder,
# with one example of the two readouts. The schematic is drawn in code (common.py).
# =============================================================================
label_mm(fig, 77, 2, r"$\mathbf{b}$(i)", fontweight="normal")
label_mm(fig, 120, 2, "(ii)", fontweight="normal")

# --- places, in mm from the top left corner of the figure
X_AXIS = 88.0                                   # the vertical line of the input features
NET_CENTRE, NET_DIAMETER = (107.0, 25.5), 26.0  # the network
X_SOURCE, Y_SOURCES = 134.5, [19.5, 26.0, 32.5] # right edge of the spikes: the arrows start here
SHEET_WIDTH, SHEET_HEIGHT = 9.5, 16.0           # the sheets of the evoked spikes
X_NEURON, R_NEURON = 146.5, 1.4                 # the readout neurons
BOX_NEURON = (143.7, 5.6)                       # left edge and width of the two neuron boxes
X_TRACES = 151.0                                # left edge of the two boxes of the traces
TRANSFORMATION_TOP, TRANSFORMATION_HEIGHT = TRACES_TOP - 5.3, 4.2
RED, BLUE = "#e8392b", "#1a1aff"                # transformation, encoding
# which neurons of the network (0 to 9) each feature projects to; the arrows are drawn in this
# order, a later one passing over an earlier one where they cross
PROJECTIONS = {5: [1, 2, 7], 4: [0, 4], 3: [1, 6, 8], 2: [4, 5], 1: [8, 9]}

# --- the two boxes of the traces: the encoding box has the place and size of the traces of
# panel a, the transformation box is above it
ax_b2_transformation = axes_mm(fig, X_TRACES, TRANSFORMATION_TOP, TRACES_WIDTH, TRANSFORMATION_HEIGHT)
ax_b2_encoding = axes_mm(fig, X_TRACES, TRACES_TOP, TRACES_WIDTH, TRACES_HEIGHT)
if D["example"] is not None:
    example = D["example"]
    t = np.arange(len(example["target"])) * dt
    ax_b2_transformation.plot(t, example["transformation"][:, 0], color=COLOR_TRANSFORMATION, lw=0.8)
    ax_b2_transformation.plot(t, example["target"], color="k", lw=0.6)
    stacked(ax_b2_encoding, example["encoding"], COLORS_FEATURE, STEP, lw=0.8)
    stacked(ax_b2_encoding, example["features"], ["k"] * K, STEP, lw=0.6)
    ax_b2_transformation.text(1.0, 1.08, f"$R^2$ = {example['r2_transformation']:.2f}",
                              transform=ax_b2_transformation.transAxes, ha="right", va="bottom",
                              fontsize=FONT_TINY)
    ax_b2_encoding.text(1.0, -0.03, f"$R^2$ = {example['r2_encoding']:.2f}",
                        transform=ax_b2_encoding.transAxes, ha="right", va="top", fontsize=FONT_TINY)
ax_b2_encoding.set_ylim(-0.7 * STEP, (K - 0.3) * STEP)
for ax in (ax_b2_transformation, ax_b2_encoding):         # boxes without ticks
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
scale_bar(ax_b2_encoding, -0.95 * STEP)

# --- heights of the features: those of the traces in the encoding box (feature 5 on top); the
# ticks of the input axis and the readout neurons are at these heights
Y_FEATURES = [TRACES_TOP + TRACES_HEIGHT * (1 - (k + 0.7) / (K + 0.4)) for k in range(K)]
Y_TRANSFORMATION = TRANSFORMATION_TOP + TRANSFORMATION_HEIGHT / 2

ax_draw = drawing_mm(fig)                       # the drawing layer, in mm

# --- (i) the axis of the input features, the network, and the projections
ax_draw.plot([X_AXIS, X_AXIS], [Y_FEATURES[-1] - 4, Y_FEATURES[0] + 4], color="k", lw=0.6)
for k, y in enumerate(Y_FEATURES):
    ax_draw.plot([X_AXIS - 0.9, X_AXIS], [y, y], color="k", lw=0.6)
    ax_draw.text(X_AXIS - 1.6, y, str(k + 1), ha="right", va="center", fontsize=FONT_SMALL)
ax_draw.text(X_AXIS - 5.2, np.mean(Y_FEATURES), "Input feature", rotation=90, ha="center", va="center",
             fontsize=FONT)
neurons, r_neuron = draw_network(ax_draw, NET_CENTRE, NET_DIAMETER)
arrows = []
for feature, targets in PROJECTIONS.items():
    start = np.array([X_AXIS, Y_FEATURES[feature - 1]])
    for n in targets:
        direction = (neurons[n] - start) / np.hypot(*(neurons[n] - start))
        arrows.append((start, neurons[n] - (r_neuron + 0.25) * direction, COLORS_FEATURE[feature - 1]))
draw_projections(ax_draw, arrows)

# --- (ii) the evoked spikes, the arrows to the readout neurons, and the neuron boxes
draw_spikes(ax_draw, X_SOURCE, np.mean(Y_SOURCES), SHEET_WIDTH, SHEET_HEIGHT)
for top, height in ((TRANSFORMATION_TOP, TRANSFORMATION_HEIGHT), (TRACES_TOP, TRACES_HEIGHT)):
    ax_draw.add_patch(plt.Rectangle((BOX_NEURON[0], top), BOX_NEURON[1], height, fc="none", ec="k", lw=0.6))
for y_source in Y_SOURCES:                      # every source to every readout neuron
    for y in Y_FEATURES:
        draw_arrow(ax_draw, (X_SOURCE, y_source), (X_NEURON, y), BLUE, shrink=R_NEURON, head=4)
    draw_arrow(ax_draw, (X_SOURCE, y_source), (X_NEURON, Y_TRANSFORMATION), RED, shrink=R_NEURON, head=4)
for y in [Y_TRANSFORMATION] + Y_FEATURES:
    draw_neuron(ax_draw, (X_NEURON, y), R_NEURON)

# --- headings, at the height of the headings of panel a
text_mm(fig, X_AXIS, 5, "Input", ha="center", fontsize=FONT)
text_mm(fig, NET_CENTRE[0], 5, "SRNN", ha="center", fontsize=FONT)
text_mm(fig, X_NEURON, 5, "Decoder", ha="center", fontsize=FONT)
text_mm(fig, 130.5, 8.5, "Input\ntransformation", ha="center", fontsize=FONT, linespacing=1.0)
draw_arrow(ax_draw, (123, 15.0), (138, 15.0), RED, head=4)
draw_arrow(ax_draw, (123, 37.5), (138, 37.5), BLUE, head=4)
text_mm(fig, 130.5, 38.5, "Input encoding", ha="center", fontsize=FONT)

# =============================================================================
# ROW 2: a 2 x 2 block, encoding (left column) and transformation (right column), the result
# above (c) and what explains it below (d, e); beside it the trade-off (f), a square as high as
# the block
# =============================================================================
BLOCK_X = [16.0, 63.0]                          # mm, left edge of the two columns of the block
BLOCK_Y = [57.0, 98.0]                          # mm, top of its two rows
BLOCK_WIDTH = 30.0
BLOCK_HEIGHTS = [23.0, 13.0]                    # mm: the results (c) are higher than d and e
F_X = 110.0                                     # mm, left edge of panel f
F_SIDE = BLOCK_Y[1] + BLOCK_HEIGHTS[1] - BLOCK_Y[0]     # mm, width and height of panel f: 54
X_DIM = "Input dimensionality"

# =============================================================================
# PANEL c: (i) encoding and (ii) transformation accuracy against input dimensionality
# =============================================================================
label_mm(fig, 3, BLOCK_Y[0] - 7, r"$\mathbf{c}$(i)", fontweight="normal")
label_mm(fig, 50, BLOCK_Y[0] - 7, "(ii)", fontweight="normal")
ax_c1 = axes_mm(fig, BLOCK_X[0], BLOCK_Y[0], BLOCK_WIDTH, BLOCK_HEIGHTS[0])
ax_c2 = axes_mm(fig, BLOCK_X[1], BLOCK_Y[0], BLOCK_WIDTH, BLOCK_HEIGHTS[0])

x_fit = np.array([np.nanmin(D["dimensionality"]), np.nanmax(D["dimensionality"])])
for ax, name in ((ax_c1, "encoding"), (ax_c2, "transformation")):
    ax.scatter(D["dimensionality"], D[name], color=COLOR_DOTS, s=4, alpha=0.4, lw=0)
    fit = D[f"fit_{name}"]
    if fit is not None:
        ax.plot(x_fit, fit.intercept + fit.slope * x_fit, color="k", lw=1.2)
        ax.text(0.98, 0.97, f"$r$ = {fit.rvalue:.2f}", transform=ax.transAxes, ha="right", va="top",
                fontsize=FONT_SMALL)
ax_c1.set_ylabel("Encoding accuracy $R^2$")
ax_c2.set_ylabel("Transformation accuracy $R^2$")


ax_c1.text(0.5, 1.12, f"$I_0$ = 1.8 nA, $g$ = 1 nA", transform=ax_c1.transAxes, ha="center",
          va="bottom", fontsize=FONT_SMALL)

# =============================================================================
# PANEL d (under c(i)): feature-selective neurons, representation of the received feature and of
# the non-received features. PANEL e (under c(ii)): dimensionality of the response
# =============================================================================
label_mm(fig, 3, BLOCK_Y[1] - 7, "d")
label_mm(fig, 50, BLOCK_Y[1] - 7, "e")
ax_d = axes_mm(fig, BLOCK_X[0], BLOCK_Y[1], BLOCK_WIDTH, BLOCK_HEIGHTS[1])
ax_e = axes_mm(fig, BLOCK_X[1], BLOCK_Y[1], BLOCK_WIDTH, BLOCK_HEIGHTS[1])

if D["have_spikes"]:
    for key, color in (("rho received feature-selective", COLOR_RECEIVED),
                       ("rho non-received feature-selective", COLOR_OTHER)):
        ax_d.scatter(D["dimensionality"], D[key], color=color, s=4, alpha=0.35, lw=0)
    ax_e.scatter(D["dimensionality"], D["response_dimensionality"], color=COLOR_DOTS, s=4, alpha=0.4,
                 lw=0)
    low, high = ax_d.get_ylim()
    ax_d.set_ylim(low, high + 0.5 * (high - low))           # room for the legend above the dots
# the two clouds of d: a legend with black text, in the room above the dots
handles = [Line2D([], [], marker="o", ls="", color=color, ms=3, mew=0)
           for color in (COLOR_RECEIVED, COLOR_OTHER)]
ax_d.legend(handles, ["received feature", "non-received features"], loc="upper right",
            fontsize=FONT_TINY, borderaxespad=0, handletextpad=0.2, labelspacing=0.2)
ax_d.text(0.5, 1.12, "feature-selective neurons", transform=ax_d.transAxes, ha="center", va="bottom",
          fontsize=FONT_SMALL)
ax_d.set_ylabel("Feature\nrepresentation $\\rho$")
ax_e.set_ylabel("Dimensionality\nof response")
for top, bottom in ((ax_c1, ax_d), (ax_c2, ax_e)):      # every panel has its own x axis and label
    bottom.set_xlim(top.get_xlim())
    top.set_xlabel(X_DIM)
    bottom.set_xlabel(X_DIM)
fig.align_ylabels([ax_c1, ax_d])
fig.align_ylabels([ax_c2, ax_e])

# =============================================================================
# PANEL f: the trade-off, transformation against encoding accuracy, on square axes; its colour
# bar is the only one of the figure
# =============================================================================
label_mm(fig, 99, BLOCK_Y[0] - 7, "f")
ax_f = axes_mm(fig, F_X, BLOCK_Y[0], F_SIDE, F_SIDE)
ax_f_bar = axes_mm(fig, F_X + F_SIDE + 2, BLOCK_Y[0], 3, F_SIDE)

# --- every input in grey; on top, the inputs grouped in bins of dimensionality: the mean of each
# bin, coloured by its dimensionality, with the standard deviation of its inputs, joined from low to high
ax_f.scatter(D["encoding"], D["transformation"], color="0.75", s=5, alpha=0.35, lw=0)
F_BIN = 0.5                                     # width of a bin of input dimensionality
edges = np.arange(1.5, K + 1e-9, F_BIN)
ok = np.isfinite(D["encoding"]) & np.isfinite(D["transformation"])
bins = []                                       # (dimensionality, mean x, mean y, s.d. x, s.d. y)
for low, high in zip(edges[:-1], edges[1:]):
    inside = ok & (D["dimensionality"] >= low) & (D["dimensionality"] < high + (1e-9 if high >= K else 0))
    if inside.sum() >= 3:
        bins.append(((low + high) / 2, D["encoding"][inside].mean(), D["transformation"][inside].mean(),
                     D["encoding"][inside].std(), D["transformation"][inside].std()))
        print(f"panel f: dimensionality {low:g} to {high:g}: n = {inside.sum()} inputs, encoding "
              f"{bins[-1][1]:.3f} +- {bins[-1][3]:.3f}, transformation {bins[-1][2]:.3f} +- {bins[-1][4]:.3f}")
if bins:
    ax_f.plot([b[1] for b in bins], [b[2] for b in bins], color="k", lw=0.8, zorder=3)
    for dimensionality, x, y, sx, sy in bins:
        color = CMAP_DIM(NORM_DIM(dimensionality))
        ax_f.errorbar(x, y, xerr=sx, yerr=sy, color=color, lw=0.9, zorder=4)
        ax_f.plot(x, y, "o", ms=5, mfc=color, mec="k", mew=0.6, zorder=5)

ax_f.legend(handles=[Line2D([], [], marker="o", ls="", color="0.75", ms=3, mew=0, label="one input"),
                     Line2D([], [], marker="o", ls="-", color="k", lw=0.8, ms=5, mfc=CMAP_DIM(NORM_DIM(3.25)),
                            mec="k", mew=0.6, label="mean ± s.d. of both\naccuracies across inputs\nof similar dimensionality")],
            loc="upper right", fontsize=FONT_TINY, borderaxespad=0.3, handletextpad=0.4, labelspacing=0.8)
ax_f.set_xlabel("Encoding accuracy $R^2$")
ax_f.set_ylabel("Transformation accuracy $R^2$")
from matplotlib.colors import BoundaryNorm, ListedColormap
bin_colors = ListedColormap([CMAP_DIM(NORM_DIM((low + high) / 2)) for low, high in zip(edges[:-1], edges[1:])])
bar_f = fig.colorbar(plt.cm.ScalarMappable(BoundaryNorm(edges, bin_colors.N), bin_colors), cax=ax_f_bar,
                     ticks=edges)
bar_f.set_ticklabels([f"{edge:g}" for edge in edges])

bar_f.set_label(X_DIM, fontsize=FONT)
bar_f.ax.tick_params(labelsize=FONT_SMALL, length=1.5)
bar_f.outline.set_linewidth(0.5)

# =============================================================================
# SAVE
# =============================================================================
save(fig, "main_figure_4")
