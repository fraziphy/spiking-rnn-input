"""Supplementary Figure 4: transformation, and sparsity and rank (supplement of main Fig. 3d, e).

a      Ordinary outputs, with nothing added. (i) Measured correlation of slow and fast outputs
       with the slow input: no fast output is correlated with it. (ii) The slow input
       transformed into slow and fast outputs of correlation 0. (iii) The slow input transformed
       into slow outputs of increasing correlation. (iv) Maximal accuracy against the measured
       correlation, for the slow input (slow outputs) and the fast input (fast outputs).
b      Matched outputs of the slow input at three correlations: (i) maximal accuracy,
       (ii) optimal coupling, of the slow and of the fast outputs.
c      Five slow and five fast inputs at the correlation of the main figure: median over the
       slow outputs against median over the fast outputs of each input; (i) maximal accuracy,
       (ii) optimal coupling.
d      Sparsity and rank. (i) Encoding of one slow and one fast input for four connection
       probabilities. (ii) Encoding of the slow input for six ranks and the unstructured network.
       (iii) The fast input transformed: maximal accuracy across connectivities, one line per
       output. (iv) Optimal coupling of the transformations of the slow and of the fast input:
       median and range over the outputs.

g* and the maximal accuracy come from the double-exponential fit of the accuracy averaged across
networks. The outputs are those of sweeps/outputs.tsv (sweeps/design_signals.py).
The script reads data/decoded (sweeps/run_input_timescales.sh), plots, and prints every data
file that was missing. Nothing is saved in data/.

Run:  python plots/plot_input_timescales_supp_transformation.py  ->  figures/supp_figure_4.pdf and .svg
In Jupyter: run SETTINGS and DATA once, then PLOT after every change of the layout.
"""
# %% SETTINGS
import os

N_WORKERS = 32                                  # processes that read and fit; 1: no parallel work
if N_WORKERS > 1:                               # one numerical thread per process, as in the sweep
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
import matplotlib.pyplot as plt

from common import (FONT, FONT_SMALL, FONT_TINY, SLOW, FAST, G_LISTS, figure, axes_mm, label_mm, set_spec, save,
                    report_missing, curve_job, read_curves, fit_curves, missing_summary, designed_outputs)
from snn.inputs import parse_spec, make_signal
from snn.params import t_stim

# --- the sweep (sweeps/run_input_timescales.sh)
NETS = range(5)
GS = G_LISTS["G18"]                             # nA
I0 = 1.6                                        # nA
UNSTRUCTURED = "p0.1"
RANKS = [1, 2, 3, 5, 7, 10]
SPARSITIES = ["p0.1", "p0.4", "p0.7", "p1"]     # as in the file names (the sweep's p1.0 is saved as p1)
A_SETS = 0.4                                    # nA, amplitude of the inputs
R_MAIN = 0.7                                    # correlation of the matched outputs in the main figure
INPUT_SLOW, INPUT_FAST = 10, 50                 # the two inputs of main Fig. 3d
# --- panel a: the ordinary outputs
R_ORDINARY = [0, 0.3, 0.5, 0.7, 0.9]            # correlations with the input at which they were picked
N_HISTOGRAM = 5000                              # a(i): ordinary outputs of each class that are measured
OUT_BANDS = {"slow": np.arange(4, 29, 4), "fast": np.arange(52, 77, 4)}     # Hz, as in design_signals.py
# --- panel b: the correlations of the matched outputs and how many of each class are read
R_MATCHED, N_B = [0.5, 0.7, 0.9], 10
# --- panel c: the inputs and how many outputs of each class enter the median
C_SLOW_INPUTS, C_FAST_INPUTS, N_C = range(10, 15), range(50, 55), 10
# --- panel d: connectivities and the outputs of each class that are transformed there
E_CONNS = [f"rank{R}" for R in RANKS] + SPARSITIES
N_E_OUTPUTS = 5
E_MARKERS = ["o", "s", "^", "D", "v"]
GREY = "0.45"
DASHED = (0, (3, 1.5))
CLASSES = (("slow", SLOW), ("fast", FAST))      # the two classes of outputs and their colours


def job(input_spec, target_spec=None, conn=UNSTRUCTURED, I0_job=I0, gs=GS, nets=NETS):
    """One accuracy curve to read; the defaults are those of the main sweep."""
    return curve_job(input_spec, target_spec, conn, I0_job, gs, nets)


def shades(cmap, n):
    return [cmap(v) for v in np.linspace(0.35, 0.95, n)]


def band_of(number):
    return "slow" if number < 50 else "fast"




# %% DATA: everything the figure shows goes into D. Run once
D = {}
jobs = {}
for number in (INPUT_SLOW, INPUT_FAST):
    jobs["encoding", number] = job(set_spec(number, A_SETS))
    # --- a: ordinary outputs, with the correlation that was measured when they were designed
    for cls, _ in CLASSES:
        for r in R_ORDINARY:
            for k, (spec, measured) in enumerate(designed_outputs("ordinary", number, r, cls, measured=True)):
                jobs["ordinary", number, cls, r, k] = job(set_spec(number, A_SETS), spec)
                D["measured", number, cls, r, k] = measured
    # --- d: across connectivities
    for conn in E_CONNS:
        jobs["conn encoding", conn, number] = job(set_spec(number, A_SETS), conn=conn)
        for cls, _ in CLASSES:
            for k, spec in enumerate(designed_outputs("matched", number, R_MAIN, cls, N_E_OUTPUTS)):
                jobs["conn matched", conn, number, cls, k] = job(set_spec(number, A_SETS), spec, conn=conn)
# --- d(iii): the encoding of five slow and five fast inputs across connectivities          (NEW)
for conn in E_CONNS:                                                                          # (NEW)
    for number in [*C_SLOW_INPUTS, *C_FAST_INPUTS]:                                           # (NEW)
        jobs["conn encoding", conn, number] = job(set_spec(number, A_SETS), conn=conn)        # (NEW)
# --- b: the slow input at three correlations
for r in R_MATCHED:
    for cls, _ in CLASSES:
        for k, spec in enumerate(designed_outputs("matched", INPUT_SLOW, r, cls, N_B)):
            jobs["matched", INPUT_SLOW, r, cls, k] = job(set_spec(INPUT_SLOW, A_SETS), spec)
# --- c: five slow and five fast inputs at the correlation of the main figure
for number in [*C_SLOW_INPUTS, *C_FAST_INPUTS]:
    for cls, _ in CLASSES:
        for k, spec in enumerate(designed_outputs("matched", number, R_MAIN, cls, N_C)):
            jobs["matched", number, R_MAIN, cls, k] = job(set_spec(number, A_SETS), spec)
print(f"reading {len(jobs)} accuracy curves with {N_WORKERS} process(es)", flush=True)
D["curves"] = read_curves(jobs, N_WORKERS)
print(f"fitting {len(D['curves'])} curves", flush=True)
D["fits"] = fit_curves(D["curves"], GS, N_WORKERS)
# --- a(i): the measured correlation of ordinary outputs with the slow input (signals only)
rng = np.random.default_rng(0)
x = make_signal(parse_spec(set_spec(INPUT_SLOW, A_SETS)), "input", t_stim)[:, 0]
D["histogram"] = {}
for cls, _ in CLASSES:
    correlations = []
    for seed in range(N_HISTOGRAM):
        freqs = sorted(rng.choice(OUT_BANDS[cls], 3, replace=False))
        spec = f"multicomponent:f={','.join(str(int(f)) for f in freqs)},A=1,id={seed}"
        correlations.append(np.corrcoef(x, make_signal(parse_spec(spec), "target", t_stim)[:, 0])[0, 1])
    D["histogram"][cls] = np.array(correlations)
    print(f"panel a(i): {N_HISTOGRAM} ordinary {cls} outputs, measured correlation with input set {INPUT_SLOW}: "
          f"largest |r| = {np.abs(correlations).max():.3f}")

# --- the numbers of panels b and c
for r in R_MATCHED:
    row = []
    for cls, _ in CLASSES:
        g_star = np.array([D["fits"]["matched", INPUT_SLOW, r, cls, k]["g"] for k in range(N_B)])
        r2_max = np.array([D["fits"]["matched", INPUT_SLOW, r, cls, k]["r2"] for k in range(N_B)])
        row.append(f"{cls} outputs R2max = {np.nanmedian(r2_max):.2f}, g* = {np.nanmedian(g_star):.2f} nA")
    print(f"panel b, r = {r:g} (median over {N_B} outputs): " + "; ".join(row))
D["c"] = {}                                     # {(input, class): (median g*, median R2max)}
for number in [*C_SLOW_INPUTS, *C_FAST_INPUTS]:
    for cls, _ in CLASSES:
        g_star = np.array([D["fits"]["matched", number, R_MAIN, cls, k]["g"] for k in range(N_C)])
        r2_max = np.array([D["fits"]["matched", number, R_MAIN, cls, k]["r2"] for k in range(N_C)])
        D["c"][number, cls] = (np.nanmedian(g_star) if np.isfinite(g_star).any() else np.nan,
                               np.nanmedian(r2_max) if np.isfinite(r2_max).any() else np.nan)
for index, name in ((1, "R2max"), (0, "g*")):
    difference = np.array([D["c"][n, "fast"][index] - D["c"][n, "slow"][index] for n in [*C_SLOW_INPUTS, *C_FAST_INPUTS]])
    print(f"panel c, {name}, fast outputs minus slow outputs, one value per input (n = {difference.size}): "
          + ", ".join(f"{v:+.2f}" for v in difference))
report_missing()
missing_summary()





# %% PLOT: draws from D only; run this block again after every change of the layout
# =============================================================================
# FIGURE: 180 mm wide, 144 mm high; all positions below in mm from the top left
# =============================================================================
fig = figure("double", 144, layout="none")
G = np.array(GS)
H = 26.0                                        # mm: height of the panels
ROWS = [11.0, 57.0, 103.0]                      # mm: top of the three rows


def g_axis(ax, ylabel="Transformation accuracy $R^2$", title=None, color="k", short=False):
    ax.set_xlabel("$g$ (nA)" if short else "Coupling strength $g$ (nA)")
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, fontsize=FONT_SMALL, color=color, pad=3)


def values(name_of, count, quantity):
    """The fitted quantity ("g" or "r2") of `count` outputs; name_of(k) is the name of the k-th fit."""
    return np.array([D["fits"][name_of(k)][quantity] for k in range(count)])


def trace_mm(left, top, number, color, width=9.0, height=3.5):
    """The signal of one input set as a small trace without frame; position in mm."""
    ax = axes_mm(fig, left, top, width, height)
    signal = make_signal(parse_spec(set_spec(number, A_SETS)), "input", t_stim)[:, 0]
    ax.plot(signal, color=color, lw=0.5)
    ax.axis("off")
# =============================================================================
# PANEL a: ordinary outputs (nothing added)
# =============================================================================
for x_label, name in ((3, r"$\mathbf{a}$(i)"), (48, "(ii)"), (93, "(iii)"), (137, "(iv)")):
    label_mm(fig, x_label, ROWS[0] - 7, name, fontweight="normal")
# --- (i) no fast output is correlated with the slow input
ax_a1 = axes_mm(fig, 14, ROWS[0], 28, H)
for cls, color in CLASSES:
    ax_a1.hist(D["histogram"][cls], bins=np.linspace(-1, 1, 41), color=color, alpha=0.6, label=f"{cls} outputs")
ax_a1.set_yscale("log")
ax_a1.set_xlabel("Input-output correlation $r$")
ax_a1.set_ylabel(f"Outputs (of {N_HISTOGRAM:,})")
ax_a1.legend(fontsize=FONT_TINY, loc="upper right", bbox_to_anchor=(1.05, 1.0), handlelength=1.0)
ax_a1.text(0.5, 1.12, "one slow input, random outputs", transform=ax_a1.transAxes, ha="center",
           va="bottom", fontsize=FONT_SMALL)
ax_a1.set_xlabel("Input-output correlation $r$")
# --- (ii) the slow input, slow and fast outputs of correlation 0; dashed: the input encoded
ax_a2 = axes_mm(fig, 59, ROWS[0], 28, H)
ax_a2.plot(G, D["fits"]["encoding", INPUT_SLOW]["mean"], color=GREY, lw=0.8, ls=(0, (3, 2)), label="input encoding")
for cls, color in CLASSES:
    for k in range(len(designed_outputs("ordinary", INPUT_SLOW, 0, cls))):
        ax_a2.plot(G, D["fits"]["ordinary", INPUT_SLOW, cls, 0, k]["mean"], color=color, lw=0.5, alpha=0.8,
                   label=f"transf. to {cls} outputs" if k == 0 else None)
g_axis(ax_a2)
ax_a2.legend(fontsize=FONT_TINY, loc="upper center", bbox_to_anchor=(0.6, 1.08), handlelength=1.5)
ax_a2.text(0.5, 1.12, "one slow input, outputs with $r$ = 0", transform=ax_a2.transAxes, ha="center",
           va="bottom", fontsize=FONT_SMALL)
# --- (iii) the slow input, slow outputs of increasing correlation: mean over the outputs of a
# correlation, band from the lowest to the highest output
ax_a3 = axes_mm(fig, 104, ROWS[0], 28, H)
for r, shade in zip(R_ORDINARY, plt.cm.viridis(np.linspace(0.0, 0.9, len(R_ORDINARY)))):
    count = len(designed_outputs("ordinary", INPUT_SLOW, r, "slow"))
    curves = np.array([D["fits"]["ordinary", INPUT_SLOW, "slow", r, k]["mean"] for k in range(count)])
    if curves.size and np.isfinite(curves).any():
        ax_a3.fill_between(G, np.nanmin(curves, axis=0), np.nanmax(curves, axis=0), color=shade, alpha=0.2, lw=0)
        ax_a3.plot(G, np.nanmean(curves, axis=0), color=shade, lw=1.0, label=f"{r:g}")
g_axis(ax_a3)
low, high = ax_a3.get_ylim()
ax_a3.set_ylim(low, high + 0.22 * (high - low))                     # room on top for the legend
ax_a3.legend(title="Input-output correlation $r$", fontsize=FONT_TINY, title_fontsize=FONT_TINY, ncol=3,
             loc="upper center", bbox_to_anchor=(0.5, 1.08), handlelength=1.0, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.1)
ax_a3.text(0.5, 1.12, "one slow input, slow outputs", transform=ax_a3.transAxes, ha="center",
           va="bottom", fontsize=FONT_SMALL)
# --- (iv) maximal accuracy against the measured correlation of every ordinary output
ax_a4 = axes_mm(fig, 149, ROWS[0], 28, H)
A4_SHIFT, A4_WIDTH = 0.19, 0.34                 # blue left and red right of each r; width of a bar
for (number, cls, color, name), dx in zip(((INPUT_SLOW, "slow", SLOW, "one slow input to slow outputs"),
                                           (INPUT_FAST, "fast", FAST, "one fast input to fast outputs")),
                                          (-A4_SHIFT, A4_SHIFT)):
    for position, r in enumerate(R_ORDINARY):
        count = len(designed_outputs("ordinary", number, r, cls))
        v = values(lambda k: ("ordinary", number, cls, r, k), count, "r2")
        if np.isfinite(v).any():                # bar: the median of the outputs; dots: the outputs
            ax_a4.bar(position + dx, np.nanmedian(v), width=A4_WIDTH, color=color, alpha=0.35, lw=0,
                      label=name if position == 0 else None)
        ax_a4.plot(np.full(count, position + dx), v, "o", ms=1.8, color=color, mew=0)
ax_a4.set_xticks(range(len(R_ORDINARY)), [f"{r:g}" for r in R_ORDINARY])
ax_a4.set_xlim(-0.5, len(R_ORDINARY) - 0.5)
ax_a4.set_xlabel("Input-output correlation $r$")
ax_a4.set_ylabel("Transformation $R^2_{max}$")
ax_a4.legend(fontsize=FONT_TINY, loc="upper left", bbox_to_anchor=(0.0, 1.18), handlelength=1.0, handletextpad=0.4, borderaxespad=0.1)
ax_a4.text(0.15, 0.7, "dot: one output\nbar: median", transform=ax_a4.transAxes, ha="left", va="bottom",
           fontsize=FONT_TINY)

ax_a2.set_ylim(low, high + 0.22 * (high - low))
# =============================================================================
# PANEL b: matched outputs of the slow input at three correlations. Dot: one output; bar: median
# =============================================================================
for left, x_label, name, quantity, ylabel in ((14, 3, r"$\mathbf{b}$(i)", "r2", "Transformation $R^2_{max}$"),
                                              (59, 48, "(ii)", "g", "Optimal coupling $g$* (nA)")):
    label_mm(fig, x_label, ROWS[1] - 6, name, fontweight="normal")
    ax = axes_mm(fig, left, ROWS[1], 28, H)
    for position, r in enumerate(R_MATCHED):
        for (cls, color), dx in zip(CLASSES, (-0.16, 0.16)):
            v = values(lambda k: ("matched", INPUT_SLOW, r, cls, k), N_B, quantity)
            ax.plot(position + dx + np.linspace(-0.06, 0.06, v.size), v, "o", ms=2, color=color, alpha=0.6, mew=0)
            if np.isfinite(v).any():
                ax.plot([position + dx - 0.11, position + dx + 0.11], [np.nanmedian(v)] * 2, color=color, lw=1.3)
    ax.set_xticks(range(len(R_MATCHED)), [f"{r:g}" for r in R_MATCHED])
    ax.set_xlim(-0.5, len(R_MATCHED) - 0.5)
    ax.set_xlabel("Input-output correlation $r$")
    ax.set_ylabel(ylabel)
    if quantity == "r2":
        ax.text(0.5, 1.1, "one slow input, outputs with $r$", transform=ax.transAxes, ha="center",
                   va="bottom", fontsize=FONT_SMALL)

    for cls, color in CLASSES:
        ax.plot([], [], "o", ms=3, color=color, label=f"{cls} outputs")
    ax.legend(fontsize=FONT_TINY, loc="best", handletextpad=0.1)

# =============================================================================
# PANEL c: five slow and five fast inputs at the correlation of the main figure. The k-th slow
# and the k-th fast output of an input differ only in their new frequencies: one dot per pair,
# fast output minus slow output; one column per input. (i) maximal accuracy, (ii) optimal coupling
# =============================================================================
for left, x_label, name, quantity, ylabel in (
        (104, 93, r"$\mathbf{c}$(i)", "r2", "Difference in $R^2_{max}$\n(fast $-$ slow output)"),
        (149, 138, "(ii)", "g", "Difference in $g$* (nA)\n(fast $-$ slow output)")):
    label_mm(fig, x_label, ROWS[1] - 6, name, fontweight="normal")
    ax = axes_mm(fig, left, ROWS[1], 28, H)
    ax.axhline(0, color=GREY, lw=0.6, ls="--", zorder=1)
    x, centres = 0.0, []
    for numbers, color in ((C_SLOW_INPUTS, SLOW), (C_FAST_INPUTS, FAST)):
        centres.append(x + (len(numbers) - 1) / 2)
        for number in numbers:
            difference = (values(lambda k: ("matched", number, R_MAIN, "fast", k), N_C, quantity)
                          - values(lambda k: ("matched", number, R_MAIN, "slow", k), N_C, quantity))
            ax.plot(np.full(N_C, x), difference, "o", ms=1.8, color=color, alpha=0.7, mew=0, zorder=2)
            x += 1
        x += 0.8                                # a gap between the slow and the fast inputs
    ax.set_xticks(centres, ["Slow inputs", "Fast inputs"])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel(ylabel)
    if quantity == "r2":
        ax.text(0.5, 1.12, f"input-output correlation $r$ = {R_MAIN:g}", transform=ax.transAxes, ha="center",
                va="bottom", fontsize=FONT_SMALL)

    ax.set_xticks(centres, [f"{len(C_SLOW_INPUTS)} slow inputs", f"{len(C_FAST_INPUTS)} fast inputs"])
    if quantity == "r2":
        ax.text(0.4, 0.9, "column: one input\ndot: one pair of outputs", transform=ax.transAxes, ha="left",
                va="bottom", fontsize=FONT_TINY)

# =============================================================================
# PANEL d: sparsity and rank
# =============================================================================
for x_label, name in ((3, r"$\mathbf{d}$(i)"), (38, "(ii)"), (72, r"$\mathbf{e}$(i)"), (127, "(ii)")):
    label_mm(fig, x_label, ROWS[2] - 6, name, fontweight="normal")
# --- (i) sparsity: encoding of one slow and one fast input for four connection probabilities
ax_d1 = axes_mm(fig, 14, ROWS[2], 22, H)
STYLES_P = ["-", (0, (4, 1.5)), (0, (2, 1.5)), (0, (1, 1))]
for conn, ls in zip(SPARSITIES, STYLES_P):
    for number, color in ((INPUT_SLOW, SLOW), (INPUT_FAST, FAST)):
        ax_d1.plot(G, D["fits"]["conn encoding", conn, number]["mean"], color=color, lw=0.8, ls=ls)
    ax_d1.plot([], [], color="k", lw=0.8, ls=ls, label=f"$p$ = {float(conn[1:]):g}")
g_axis(ax_d1, "Encoding accuracy $R^2$", short=True)
ax_d1.legend(title="Connection probability", fontsize=FONT_TINY, title_fontsize=FONT_TINY, loc="best", handlelength=2.0, labelspacing=0.1)

# d(i): the slow and the fast input
trace_mm(15.0, ROWS[2] - 1.7, INPUT_SLOW, SLOW)
trace_mm(25.5, ROWS[2] - 1.7, INPUT_FAST, FAST)
# --- (ii) rank: encoding of the slow input for six ranks; black: the unstructured network
ax_d2 = axes_mm(fig, 47, ROWS[2], 22, H)
for R, shade in zip(RANKS, shades(plt.cm.YlGn, len(RANKS))):
    ax_d2.plot(G, D["fits"]["conn encoding", f"rank{R}", INPUT_SLOW]["mean"], color=shade, lw=0.9, label="$R$" + " = " + str(R))
ax_d2.plot(G, D["fits"]["conn encoding", UNSTRUCTURED, INPUT_SLOW]["mean"], color="k", lw=1.0, label="unstr.")
g_axis(ax_d2, "Encoding accuracy $R^2$", short=True)
ax_d2.legend(title="Connectivity rank", fontsize=FONT_TINY, title_fontsize=FONT_TINY, loc="best", handlelength=1.0, labelspacing=0.1,
             ncol=2, columnspacing=0.6)

# d(ii): the slow input
trace_mm(48.0, ROWS[2] - 1.7, INPUT_SLOW, SLOW)

low, high = min(ax_d1.get_ylim()[0], ax_d2.get_ylim()[0]), max(ax_d1.get_ylim()[1], ax_d2.get_ylim()[1])
high = 0.9
ax_d1.set_ylim(low, high)
ax_d2.set_ylim(low, high)

X_RANK, X_P = np.arange(len(RANKS)), len(RANKS) + 1 + np.arange(len(SPARSITIES))


def connectivity_axis(ax, ylabel, title):
    ax.axvspan(X_P[0] - 0.5, X_P[-1] + 0.5, color="0.93", lw=0, zorder=0)
    ax.set_xlim(-0.5, X_P[-1] + 0.5)                                # the columns only; the y axis is free
    ax.set_xticks([*X_RANK, *X_P], [str(R) for R in RANKS] + [f"{float(p[1:]):g}" for p in SPARSITIES])
    ax.set_ylabel(ylabel)
    ax.text(X_RANK.mean(), -0.24, "Rank $R$", transform=ax.get_xaxis_transform(), ha="center", fontsize=FONT)
    ax.text(X_P.mean(), -0.24, "Sparsity $p$", transform=ax.get_xaxis_transform(), ha="center", fontsize=FONT)
    ax.set_title(title, fontsize=FONT_SMALL, pad=3)


# --- e(i) optimal coupling of the encoding of five slow and five fast inputs, one line and marker per input
ax_d3 = axes_mm(fig, 83, ROWS[2], 42, H)
for numbers, color, name in ((C_SLOW_INPUTS, SLOW, "slow inputs"), (C_FAST_INPUTS, FAST, "fast inputs")):
    for number, marker in zip(numbers, E_MARKERS):                  # one line and marker per input
        v = np.array([D["fits"]["conn encoding", conn, number]["g"] for conn in E_CONNS])
        style = dict(color=color, lw=0.7, marker=marker, ms=2.4, mfc="w", mew=0.6)
        ax_d3.plot(X_RANK, v[:len(RANKS)], **style)
        ax_d3.plot(X_P, v[len(RANKS):], **style)
        ax_d3.plot([X_RANK[-1], X_P[0]], v[len(RANKS) - 1:len(RANKS) + 1], color=color, lw=0.5, ls=(0, (1, 1.5)), zorder=1)
    ax_d3.plot([], [], color=color, lw=1.0, label=name)
connectivity_axis(ax_d3, "Optimal coupling $g$* (nA)", None)
ax_d3.legend(fontsize=FONT_TINY, loc="best", handlelength=1.5)
# --- (ii) optimal coupling of the transformations: median and range over the outputs
ax_d4 = axes_mm(fig, 138, ROWS[2], 40, H)
for number, marker, ls, name in ((INPUT_SLOW, "o", "-", "slow input"), (INPUT_FAST, "s", DASHED, "fast input")):
    for (cls, color), dx in zip(CLASSES, (-0.1, 0.1)):
        v = np.array([[D["fits"]["conn matched", conn, number, cls, k]["g"] for conn in E_CONNS] for k in range(N_E_OUTPUTS)])
        ok = np.isfinite(v).any(axis=0)
        median = np.array([np.nanmedian(c) if o else np.nan for c, o in zip(v.T, ok)])
        low = np.array([np.nanmin(c) if o else np.nan for c, o in zip(v.T, ok)])
        high = np.array([np.nanmax(c) if o else np.nan for c, o in zip(v.T, ok)])
        for x, part in ((X_RANK, slice(0, len(RANKS))), (X_P, slice(len(RANKS), None))):
            ax_d4.errorbar(x + dx, median[part], yerr=[median[part] - low[part], high[part] - median[part]], color=color,
                           ls=ls, marker=marker, ms=2.4, mfc="w", lw=0.8, elinewidth=0.5,
                           label=f"{name} to {cls} outputs" if x is X_RANK else None)
connectivity_axis(ax_d4, "Optimal coupling $g$* (nA)", None)
ax_d4.legend(fontsize=FONT_TINY, loc="best", handlelength=2.4, labelspacing=0.1)

ax_d3.text(0.5, 1.12, "input encoding", transform=ax_d3.transAxes, ha="center",
        va="bottom", fontsize=FONT_SMALL)
ax_d4.text(0.5, 1.12, "input transformation", transform=ax_d4.transAxes, ha="center",
        va="bottom", fontsize=FONT_SMALL)

save(fig, "supp_figure_4")
plt.show()
