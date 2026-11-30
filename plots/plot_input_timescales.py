"""Main Figure 3: input timescales.

a(i)   One input through the network and the decoder, with the coupling strength as a dial,
       and how an accuracy curve is summarised by its optimal coupling g* and its maximum.
a(ii)  Transformation: a slow and a fast input, each with one slow and one fast output that
       have the same correlation with it (black: asked for; colour: decoded).
b      Encoding accuracy against coupling for three inputs at two amplitudes (sets 2, 4, 1).
c      Optimal coupling and maximal accuracy of 40 slow and 40 fast inputs.
d      Transformation into 20 slow and 20 fast outputs matched in their correlation with the
       input: (i) accuracy against coupling for the slow input; (ii) optimal coupling and
       maximal accuracy of every output, for the slow input (circles) and the fast input (stars).
e      Structured (rank R) and unstructured (connection probability p) networks:
       (i) maximal encoding of 5 slow and 5 fast inputs; (ii) maximal transformation of the slow
       input into 5 slow and 5 fast matched outputs; (iii) optimal coupling of the encoded inputs.

From panel c onwards, g* and the maximal accuracy come from the double-exponential fit of the
accuracy averaged across networks (common.fit_double_exponential). Panel b shows the measured
accuracy only. The matched outputs are those of sweeps/outputs.tsv (sweeps/design_signals.py).

The script reads data/decoded (sweeps/run_input_timescales.sh, phase 1), plots, and prints every
data file that was missing. With READ_EXAMPLES = True it also trains the readouts of the examples
of panel a from the saved spikes. Nothing is saved in data/.

Run:  python plots/plot_input_timescales.py     ->  figures/main_figure_3.pdf and .svg
In Jupyter: run SETTINGS and DATA once, then PLOT after every change of the layout.
"""
# %% SETTINGS
import os

N_WORKERS = 32                                  # processes that read, fit and decode; 1: no parallel work
if N_WORKERS > 1:                               # one numerical thread per process, as in the sweep
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
import matplotlib.pyplot as plt

from common import (FONT, FONT_SMALL, FONT_TINY, SLOW, FAST, G_LISTS, figure, axes_mm, label_mm, text_mm, drawing_mm,
                    draw_network, draw_neuron, draw_arrow, set_spec, double_exponential, save, report_missing,
                    curve_job, read_curves, fit_curves, readout_example, missing_summary, designed_outputs)
from snn.inputs import parse_spec, make_signal
from snn.params import dt, t_stim

# --- the sweep (sweeps/run_input_timescales.sh)
NETS = range(5)
GS = G_LISTS["G18"]                             # nA
I0 = 1.6                                        # nA
UNSTRUCTURED = "p0.1"
RANKS = [1, 2, 3, 5, 7, 10]
SPARSITIES = ["p0.1", "p0.4", "p0.7", "p1"]     # as in the file names (the sweep's p1.0 is saved as p1)
A_SETS = 0.4                                    # nA, amplitude of the slow and fast inputs
R_MAIN = 0.7                                    # correlation of the matched outputs with their input
SLOW_INPUTS, FAST_INPUTS = range(10, 50), range(50, 90)         # set numbers of sweeps/signals.sh
INPUT_SLOW, INPUT_FAST = 10, 50                 # the two inputs that are transformed
N_OUTPUTS = 20                                  # matched outputs of each class (panel d)
DASHED = (0, (3, 1.5))
BROAD = "#6a3d9a"                               # colour of the broadband input (set 1)
# --- panel b: set number, colour, (lower amplitude, higher amplitude) in nA
BANDS = [(2, SLOW, (0.1, 0.3)), (4, FAST, (0.1, 0.3)), (1, BROAD, (0.06, 0.18))]
# --- panel e: the inputs that are encoded; the slow input is transformed into N_E_OUTPUTS of each class
E_SLOW_INPUTS, E_FAST_INPUTS = range(10, 15), range(50, 55)
N_E_OUTPUTS = 5
E_CONNS = [f"rank{R}" for R in RANKS] + SPARSITIES
E_MARKERS = ["o", "s", "^", "D", "v"]           # one per input (i, iii) or output (ii), on both sides of the gap
# --- panel a: the examples. False: only the signals are drawn, without what the readout produces
READ_EXAMPLES = False
EXAMPLE_NET = 0
EXAMPLE_ENCODING = {"set": 2, "A": 0.1, "g": 0.8}               # a(i)
EXAMPLE_PAIR = {INPUT_SLOW: 0, INPUT_FAST: 0}                   # a(ii): which pair of matched outputs is drawn
EXAMPLE_G = {INPUT_SLOW: 1.2, INPUT_FAST: 1.2}                  # a(ii): the coupling of the example (nA)
# --- panel c: the fast input drawn inside the panel, and where the two examples sit: left and top
# of the pair, in mm from the top left corner of the axes
EXAMPLE_FAST_INPUT = 50
C_EXAMPLES = (15.0, 17.5)
SHOW_CENTROIDS = True                           # c: a star at the mean g* and mean R2max of each class
GREY = "0.45"
CLASSES = (("slow", SLOW), ("fast", FAST))      # the two classes of outputs and their colours


def job(input_spec, target_spec=None, conn=UNSTRUCTURED, I0_job=I0, gs=GS, nets=NETS):
    """One accuracy curve to read; the defaults are those of the main sweep."""
    return curve_job(input_spec, target_spec, conn, I0_job, gs, nets)


def signal_of(spec, role="input"):
    return make_signal(parse_spec(spec), role, t_stim)[:, 0]


def matched(number, cls, n):
    return designed_outputs("matched", number, R_MAIN, cls, n)


# %% DATA: everything the figure shows goes into D. Run once
D = {}

# --- accuracy against coupling, (nets, gs), of every readout of the figure
jobs = {}
for number, _, amplitudes in BANDS:                                         # b
    for A in amplitudes:
        jobs["b", number, A] = job(set_spec(number, A))
for number in [*SLOW_INPUTS, *FAST_INPUTS]:                                 # c
    jobs["encoding", number] = job(set_spec(number, A_SETS))
for number in (INPUT_SLOW, INPUT_FAST):                                     # d
    for cls, _ in CLASSES:
        for k, spec in enumerate(matched(number, cls, N_OUTPUTS)):
            jobs["matched", number, cls, k] = job(set_spec(number, A_SETS), spec)
for conn in E_CONNS:                                                        # e
    for number in [*E_SLOW_INPUTS, *E_FAST_INPUTS]:
        jobs["e encoding", conn, number] = job(set_spec(number, A_SETS), conn=conn)
    for cls, _ in CLASSES:
        for k, spec in enumerate(matched(INPUT_SLOW, cls, N_E_OUTPUTS)):
            jobs["e matched", conn, cls, k] = job(set_spec(INPUT_SLOW, A_SETS), spec, conn=conn)
print(f"reading {len(jobs)} accuracy curves with {N_WORKERS} process(es)", flush=True)
D["curves"] = read_curves(jobs, N_WORKERS)

# --- g* and maximal accuracy of every curve from panel c onwards
to_fit = {name: values for name, values in D["curves"].items() if name[0] != "b"}
print(f"fitting {len(to_fit)} curves", flush=True)
D["fits"] = fit_curves(to_fit, GS, N_WORKERS)

# --- the signals and the examples of panel a
D["input a1"] = signal_of(set_spec(EXAMPLE_ENCODING["set"], EXAMPLE_ENCODING["A"]))
D["fast input c"] = signal_of(set_spec(EXAMPLE_FAST_INPUT, A_SETS))
D["example a1"] = None
D["a2"] = {}                                    # per input: its signal, the two outputs, the examples
for number in (INPUT_SLOW, INPUT_FAST):
    specs = [matched(number, cls, N_OUTPUTS)[EXAMPLE_PAIR[number]] for cls, _ in CLASSES]
    D["a2"][number] = {"input": signal_of(set_spec(number, A_SETS)), "specs": specs,
                       "outputs": [signal_of(spec, "target") for spec in specs], "example": None}
if READ_EXAMPLES:
    print("panel a: training the readouts of the examples", flush=True)
    D["example a1"] = readout_example(EXAMPLE_NET, UNSTRUCTURED, EXAMPLE_ENCODING["g"], I0,
                                      set_spec(EXAMPLE_ENCODING["set"], EXAMPLE_ENCODING["A"]), workers=N_WORKERS)
    for number in (INPUT_SLOW, INPUT_FAST):
        D["a2"][number]["example"] = readout_example(EXAMPLE_NET, UNSTRUCTURED, EXAMPLE_G[number], I0,
                                                     set_spec(number, A_SETS), D["a2"][number]["specs"],
                                                     workers=N_WORKERS)

# --- the numbers of the figure
for name, numbers in (("slow inputs", SLOW_INPUTS), ("fast inputs", FAST_INPUTS)):
    g_star = np.array([D["fits"]["encoding", n]["g"] for n in numbers])
    r2_max = np.array([D["fits"]["encoding", n]["r2"] for n in numbers])
    print(f"panel c, {name}: g* = {np.nanmean(g_star):.2f} +- {np.nanstd(g_star):.2f} nA, "
          f"maximal accuracy = {np.nanmean(r2_max):.2f} +- {np.nanstd(r2_max):.2f} (mean +- s.d., n = {len(numbers)})")
for number in (INPUT_SLOW, INPUT_FAST):
    encoded = D["fits"]["encoding", number]
    print(f"panel d, input set {number}: encoded R2max = {encoded['r2']:.2f} at g* = {encoded['g']:.1f} nA; "
          f"matched outputs at r = {R_MAIN:g}, median (range) over {N_OUTPUTS}:")
    for cls, _ in CLASSES:
        g_star = np.array([D["fits"]["matched", number, cls, k]["g"] for k in range(N_OUTPUTS)])
        r2_max = np.array([D["fits"]["matched", number, cls, k]["r2"] for k in range(N_OUTPUTS)])
        if np.isfinite(r2_max).any():
            print(f"  {cls} outputs: R2max = {np.nanmedian(r2_max):.2f} ({np.nanmin(r2_max):.2f} to {np.nanmax(r2_max):.2f}), "
                  f"g* = {np.nanmedian(g_star):.2f} ({np.nanmin(g_star):.2f} to {np.nanmax(g_star):.2f}) nA")
    pairs = [(k, D["fits"]["matched", number, "slow", k]["r2"], D["fits"]["matched", number, "fast", k]["r2"])
             for k in range(N_OUTPUTS)]
    print("  pairs for the example of panel a(ii) (index: slow, fast R2max): "
          + ", ".join(f"{k}: {a:.2f}, {b:.2f}" for k, a, b in pairs))
report_missing()
missing_summary()


# %% PLOT: draws from D only; run this block again after every change of the layout
# =============================================================================
# FIGURE: 180 mm wide, 138 mm high; all positions below in mm from the top left
# =============================================================================
fig = figure("double", 138, layout="none")
G = np.array(GS)
G_FINE = np.linspace(G.min(), G.max(), 400)
t = np.arange(len(D["input a1"])) * dt


def little(left, top, width, height, lines):
    """A small axes without frame: lines is a list of (signal, colour, line width)."""
    ax = axes_mm(fig, left, top, width, height)
    for y, color, lw in lines:
        ax.plot(t, y, color=color, lw=lw)
    ax.axis("off")
    return ax



# =============================================================================
# PANEL a(i): one input through the network and the decoder; the coupling strength as a dial;
# how a curve is summarised
# =============================================================================
label_mm(fig, 3, 2, r"$\mathbf{a}$(i)", fontweight="normal")
A_MID = 27.0                                    # mm: the height of the row
NET_CENTRE, NET_DIAMETER = (36.0, A_MID), 17.0
X_DECODER, R_DECODER = 52.5, 1.6
ax_draw = drawing_mm(fig)

text_mm(fig, 12, 9, "Input", ha="center", fontsize=FONT)
ax_a_input = little(4, A_MID - 4, 15, 8, [(D["input a1"], SLOW, 0.7)])
for dy in (-6.0, -3.0, 0.0, 3.0, 6.0):         # the input fans out to the network
    draw_arrow(ax_draw, (20.5, A_MID), (26.5, A_MID + dy), "k", head=4)
text_mm(fig, NET_CENTRE[0], 9, "SRNN", ha="center", fontsize=FONT)
draw_network(ax_draw, NET_CENTRE, NET_DIAMETER)
# --- the coupling strength as a dial under the network
DIAL_Y, DIAL = A_MID + 14.5, (NET_CENTRE[0] - 8, NET_CENTRE[0] + 8)
ax_draw.plot(DIAL, [DIAL_Y, DIAL_Y], color="k", lw=0.8)
for x in np.linspace(*DIAL, 5):
    ax_draw.plot([x, x], [DIAL_Y - 0.7, DIAL_Y + 0.7], color="k", lw=0.5)
ax_draw.plot([DIAL[0] + 4], [DIAL_Y], marker="o", ms=5, mfc="w", mec="k", mew=0.9)
ax_draw.text(NET_CENTRE[0], DIAL_Y + 2.5, "coupling strength $g$", ha="center", va="top", fontsize=FONT_SMALL)
ax_draw.text(DIAL[0] - 0.8, DIAL_Y, "weak", ha="right", va="center", fontsize=FONT_TINY)
ax_draw.text(DIAL[1] + 0.8, DIAL_Y, "strong", ha="left", va="center", fontsize=FONT_TINY)
# --- the decoder and its output
text_mm(fig, X_DECODER, 9, "Decoder", ha="center", fontsize=FONT)
for dy in (-6.0, 0.0, 6.0):                     # the spikes converge on the readout neuron
    draw_arrow(ax_draw, (45.5, A_MID + dy), (X_DECODER, A_MID), "k", shrink=R_DECODER + 0.4, head=4)
draw_neuron(ax_draw, (X_DECODER, A_MID), R_DECODER)
text_mm(fig, 63.5, 9, "Encoding", ha="center", fontsize=FONT)
lines = [(D["input a1"], "k", 0.7)]
if D["example a1"] is not None:
    lines.append((D["example a1"]["outputs"][0], SLOW, 0.6))
    text_mm(fig, 63.5, A_MID + 4.5, f"$R^2$ = {D['example a1']['r2'][0]:.2f}", ha="center", fontsize=FONT_TINY)
ax_a_output = little(56, A_MID - 4, 15, 8, lines)
ax_a_output.set_ylim(ax_a_input.get_ylim())

# --- how the two numbers of the figure are read off an accuracy curve (a cartoon)
ax_cartoon = axes_mm(fig, 83, 17, 17, 20)
cartoon = double_exponential(G_FINE, 1.0, 0.6, 2.4, 0.0)
cartoon = 0.75 * cartoon / cartoon.max()
ax_cartoon.plot(G_FINE, cartoon, color="k", lw=1.0)
peak = G_FINE[cartoon.argmax()]
ax_cartoon.plot([peak, peak], [0, 0.75], color=GREY, lw=0.6, ls="--")
ax_cartoon.plot([0, peak], [0.75, 0.75], color=GREY, lw=0.6, ls="--")
ax_cartoon.plot(peak, 0.75, "o", ms=3.5, mfc="w", mec="k")
ax_cartoon.set_xticks([peak], ["$g^*$"])
ax_cartoon.set_yticks([0.75], ["$R^2_{max}$"])
ax_cartoon.set_xlim(0, G.max())
ax_cartoon.set_ylim(0, 0.95)
ax_cartoon.set_xlabel("Coupling strength $g$", labelpad=1)
ax_cartoon.set_ylabel("Accuracy $R^2$", labelpad=6)
text_mm(fig, 91, 9, "Summary of a curve", ha="center", fontsize=FONT)

# =============================================================================
# PANEL a(ii): transformation, without the network. A slow and a fast input, each with one slow
# and one fast output of the same correlation with it; black: asked for, colour: decoded
# =============================================================================
label_mm(fig, 108, 2, "(ii)", fontweight="normal")
text_mm(fig, 146, 4.5, f"Transformation: outputs at the same correlation with the input, $r$ = {R_MAIN:g}", ha="center",
        fontsize=FONT_SMALL)
for row, (number, name, color) in enumerate(((INPUT_SLOW, "Slow input", SLOW), (INPUT_FAST, "Fast input", FAST))):
    top, a2 = 12 + 20 * row, D["a2"][number]
    text_mm(fig, 121, top - 1.5, name, ha="center", fontsize=FONT_SMALL, color=color)
    limit = 1.05 * max(np.abs(output).max() for output in a2["outputs"])
    ax = little(112, top + 3.5, 18, 8, [(a2["input"], color, 0.6)])
    for k, (cls, output_color) in enumerate(CLASSES):
        draw_arrow(ax_draw, (131.5, top + 7.5), (139, top + 3.2 + 8.6 * k), "k", lw=0.5, head=3.5)
        lines, label = [(a2["outputs"][k], "k", 0.6)], f"{cls} output"
        if a2["example"] is not None:
            lines.append((a2["example"]["outputs"][k], output_color, 0.6))
            label += f"\n$R^2$ = {a2['example']['r2'][k]:.2f}"
        little(140, top - 0.5 + 8.6 * k, 22, 7.4, lines).set_ylim(-limit, limit)
        text_mm(fig, 163, top + 0.8 + 8.6 * k, label, fontsize=FONT_TINY, color=output_color, linespacing=1.1)

# =============================================================================
# PANEL b: encoding accuracy against coupling, three inputs at two amplitudes. The inputs are
# drawn to the right of the panel; circle: the maximum of the measured mean
# =============================================================================
ROW_2, ROW_3 = 64.0, 112.0                      # mm: top of the axes of the two lower rows
label_mm(fig, 3, ROW_2 - 7, "b")
ax_b = axes_mm(fig, 14, ROW_2, 36, 30)
for k, (number, color, amplitudes) in enumerate(BANDS):
    for A, ls in zip(amplitudes, ("-", DASHED)):
        per_net = D["curves"]["b", number, A]
        if not np.isfinite(per_net).any():                          # nothing of this curve is there yet
            continue
        mean = np.nanmean(per_net, axis=0)
        sem = np.nanstd(per_net, axis=0) / np.sqrt(np.isfinite(per_net).sum(axis=0).clip(1))
        ax_b.fill_between(G, mean - sem, mean + sem, color=color, alpha=0.18, lw=0)
        ax_b.plot(G, mean, color=color, lw=1.0, ls=ls)
        ax_b.plot(G[np.nanargmax(mean)], np.nanmax(mean), "o", ms=3.5, mfc="w", mec=color, mew=0.8, zorder=5)
    little(52, ROW_2 + 3.5 + 8.5 * k, 12, 6.5, [(signal_of(set_spec(number, amplitudes[0])), color, 0.6)])
ax_b.set_xlabel("Coupling strength $g$ (nA)")
ax_b.set_ylabel("Encoding accuracy $R^2$")
text_mm(fig, 58, ROW_2 - 0.5, "Input", ha="center", fontsize=FONT_SMALL)
ax_b.plot([], [], color="k", lw=1.0, label="$h$")
ax_b.plot([], [], color="k", lw=1.0, ls=DASHED, label="3$h$")
ax_b.legend(title="Input amplitude", fontsize=FONT_TINY, title_fontsize=FONT_TINY, loc="upper right",
            handlelength=2.0, borderaxespad=0.1)

# =============================================================================
# PANEL c: optimal coupling and maximal accuracy of every slow and fast input (from the fits).
# Inside: one slow and one fast input; the slow one is the input that panel d transforms
# =============================================================================
label_mm(fig, 70, ROW_2 - 7, "c")
C_LEFT, C_WIDTH = 81.0, 27.0
ax_c = axes_mm(fig, C_LEFT, ROW_2, C_WIDTH, 30)
for numbers, color in ((SLOW_INPUTS, SLOW), (FAST_INPUTS, FAST)):
    g_star = np.array([D["fits"]["encoding", n]["g"] for n in numbers])
    r2_max = np.array([D["fits"]["encoding", n]["r2"] for n in numbers])
    ax_c.scatter(g_star, r2_max, s=7, color=color, alpha=0.6, lw=0)
    if SHOW_CENTROIDS and np.isfinite(g_star).any():                # the centroid of the class
        ax_c.plot(np.nanmean(g_star), np.nanmean(r2_max), marker="*", ms=9, mfc=color, mec="k", mew=0.6, zorder=6)
ax_c.set_xlabel("Optimal coupling $g^*$ (nA)")
ax_c.set_ylabel("Maximal encoding $R^2_{max}$")
for row, (signal, color, name) in enumerate(((D["a2"][INPUT_SLOW]["input"], SLOW, "slow inputs"), (D["fast input c"], FAST, "fast inputs"))):
    left, top = C_LEFT + C_EXAMPLES[0], ROW_2 + C_EXAMPLES[1] + 6.0 * row
    text_mm(fig, left + 6, top, name, ha="center", fontsize=FONT_TINY, color=color)
    little(left, top + 1.9, 12, 3.6, [(signal, color, 0.5)])

# =============================================================================
# PANEL d: transformation into matched outputs. (i) the slow input: accuracy against coupling,
# one line per output; dashed: the input encoded. (ii) every output of the slow input (circles)
# and of the fast input (stars); open markers: the two inputs encoded
# =============================================================================
label_mm(fig, 113, ROW_2 - 7, r"$\mathbf{d}$(i)", fontweight="normal")
label_mm(fig, 147, ROW_2 - 7, "(ii)", fontweight="normal")
ax_d1 = axes_mm(fig, 123, ROW_2, 21, 30)
ax_d1.plot(G, D["fits"]["encoding", INPUT_SLOW]["mean"], color=GREY, lw=0.8, ls=(0, (3, 2)), label="encoding")
for cls, color in CLASSES:
    for k in range(N_OUTPUTS):                                      # one line per output
        ax_d1.plot(G, D["fits"]["matched", INPUT_SLOW, cls, k]["mean"], color=color, lw=0.4, alpha=0.6,
                   label=f"{cls} outputs" if k == 0 else None)
ax_d1.set_xlabel("Coupling strength $g$ (nA)")
ax_d1.set_ylabel("Transformation accuracy $R^2$")
ax_d1.set_title("Slow input", fontsize=FONT_SMALL, color=SLOW, pad=2)
legend = ax_d1.legend(fontsize=FONT_TINY, loc="best", handlelength=1.0, borderaxespad=0.1)
for handle in legend.legend_handles:                                # readable handles for the thin lines
    handle.set_linewidth(1.0)
    handle.set_alpha(1.0)

ax_d2 = axes_mm(fig, 157, ROW_2, 20, 30)
for number, marker, size, name in ((INPUT_SLOW, "o", 7, "slow input"), (INPUT_FAST, "*", 16, "fast input")):
    for cls, color in CLASSES:
        ax_d2.scatter([D["fits"]["matched", number, cls, k]["g"] for k in range(N_OUTPUTS)],
                      [D["fits"]["matched", number, cls, k]["r2"] for k in range(N_OUTPUTS)], s=size, marker=marker,
                      color=color, alpha=0.6, lw=0)
    encoded = D["fits"]["encoding", number]
    ax_d2.plot(encoded["g"], encoded["r2"], marker=marker, ms=5 if marker == "o" else 8, mfc="w", mec="k", mew=0.8,
               ls="none", zorder=5, label=f"{name}, encoded")
ax_d2.set_xlabel("Optimal coupling $g^*$ (nA)", x=0.4)
ax_d2.set_ylabel("Maximal transformation $R^2_{max}$", labelpad=1)
ax_d2.legend(fontsize=FONT_TINY, loc="best", handletextpad=0.1, borderaxespad=0.1)

# =============================================================================
# PANEL e: across connectivities. Left of each panel: structured networks of rank R; right,
# shaded: unstructured networks of sparsity p; the dotted line joins the two sides of the same
# input or output. (i) maximal encoding, one line and marker per input; (ii) maximal
# transformation of the slow input, one line per output; (iii) optimal coupling of the inputs of (i)
# =============================================================================
X_RANK, X_P = np.arange(len(RANKS)), len(RANKS) + 1 + np.arange(len(SPARSITIES))
E_PANELS = (
    (14, r"$\mathbf{e}$(i)", "Encoding", "Maximal encoding $R^2_{max}$", "r2",
     [("slow inputs", SLOW, [("e encoding", "{conn}", n) for n in E_SLOW_INPUTS]),
      ("fast inputs", FAST, [("e encoding", "{conn}", n) for n in E_FAST_INPUTS])]),
    (75, "(ii)", "Transformation of the slow input", "Maximal transformation $R^2_{max}$", "r2",
     [(f"{cls} outputs", color, [("e matched", "{conn}", cls, k) for k in range(N_E_OUTPUTS)]) for cls, color in CLASSES]),
    (136, "(iii)", "Encoding", "Optimal coupling $g^*$ (nA)", "g",
     [("slow inputs", SLOW, [("e encoding", "{conn}", n) for n in E_SLOW_INPUTS]),
      ("fast inputs", FAST, [("e encoding", "{conn}", n) for n in E_FAST_INPUTS])]))
for left, label, title, ylabel, quantity, groups in E_PANELS:
    label_mm(fig, left - 11, ROW_3 - 7, label, fontweight="normal")
    ax = axes_mm(fig, left, ROW_3, 42 if left > 130 else 45, 19)
    for name, color, names in groups:
        for fit_name, marker in zip(names, E_MARKERS):
            values = np.array([D["fits"][tuple(conn if part == "{conn}" else part for part in fit_name)][quantity]
                               for conn in E_CONNS])
            style = dict(color=color, lw=0.7, marker=marker, ms=2.4, mfc="w", mew=0.6)
            ax.plot(X_RANK, values[:len(RANKS)], **style)
            ax.plot(X_P, values[len(RANKS):], **style)
            ax.plot([X_RANK[-1], X_P[0]], values[len(RANKS) - 1:len(RANKS) + 1], color=color, lw=0.5,
                    ls=(0, (1, 1.5)), zorder=1)
        ax.plot([], [], color=color, lw=1.0, label=name)
    ax.axvspan(X_P[0] - 0.5, X_P[-1] + 0.5, color="0.93", lw=0, zorder=0)
    ax.set_xlim(-0.5, X_P[-1] + 0.5)                                # the columns only; the y axis is free
    ax.set_xticks([*X_RANK, *X_P], [str(R) for R in RANKS] + [f"{float(p[1:]):g}" for p in SPARSITIES])
    ax.tick_params(axis="x", labelsize=FONT_TINY)
    ax.set_ylabel(ylabel)
    ax.text(X_RANK.mean(), -0.36, "Rank $R$", transform=ax.get_xaxis_transform(), ha="center", fontsize=FONT)
    ax.text(X_P.mean(), -0.36, "Sparsity $p$", transform=ax.get_xaxis_transform(), ha="center", fontsize=FONT)
    ax.set_title(title, fontsize=FONT, pad=3)
    ax.legend(fontsize=FONT_TINY, loc="best", handlelength=1.5, labelspacing=0.2, borderaxespad=0.2)

save(fig, "main_figure_3")
plt.show()
