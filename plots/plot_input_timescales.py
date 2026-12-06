"""Main Figure 3: input timescales.

a(i)   One input of amplitude h through the network and the decoder, with the coupling strength as
       a dial, and how an accuracy curve is summarised by its optimal coupling g* and its maximum.
a(ii)  Transformation: the slow and the fast input of panels c, d and e(ii), each with one slow
       and one fast output that have the same correlation with it (colour: the signal; black:
       decoded, if examples are read).
b      The large panel. Encoding accuracy against coupling for three inputs at two amplitudes
       (sets 2, 4, 1; the inputs are drawn beside it); dotted: the fit; circle: its maximum.
c      Optimal coupling and maximal accuracy of 40 slow and 40 fast inputs. Beside it: the slow
       and the fast input that are transformed in a(ii), d and e(ii).
d      Transformation of those two inputs into 20 slow and 20 fast matched outputs, one dot per
       output: (i) maximal accuracy, (ii) optimal coupling. Dashed line: the same quantity for
       the input encoded.
e      Structured networks of rank R and the unstructured network (p = 0.1):
       (i) maximal encoding of 5 slow and 5 fast inputs, one column per input; (ii) maximal
       transformation of the slow and of the fast input into 5 slow and 5 fast matched outputs,
       one column per output.

Every signal is drawn in a box of the same size (TRACE) with the same line width (TRACE_LW), so
the same signal looks the same in every panel. Blue and red (SLOW, FAST in common.py) mean slow
and fast signals only; the three inputs of a(i) and b have their own colours (INPUT_COLORS).

g* and the maximal accuracy come from the double-exponential fit of the accuracy averaged across
networks (common.fit_double_exponential). The matched outputs are those of sweeps/outputs.tsv
(sweeps/design_signals.py).

The script reads data/decoded (sweeps/run_input_timescales.sh, blocks 1.1 to 1.3), plots, and
prints every data file that was missing. With READ_EXAMPLES = True it also trains the readout of
the example of a(i) from the saved spikes, and with READ_EXAMPLES_A2 = True those of a(ii).
Nothing is saved in data/.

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
from scipy.signal import hilbert
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerBase
from matplotlib.ticker import MaxNLocator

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
A_SETS = 0.4                                    # nA, amplitude of the slow and fast inputs
R_MAIN = 0.7                                    # correlation of the matched outputs with their input
SLOW_INPUTS, FAST_INPUTS = range(10, 50), range(50, 90)         # set numbers of sweeps/signals.sh
INPUT_SLOW, INPUT_FAST = 10, 50                 # the two inputs that are transformed
N_OUTPUTS = 20                                  # matched outputs of each class (panel d)
DASHED = (0, (3, 1.5))
BROAD = "#6a3d9a"                               # colour of the broadband input (set 1)
# --- panel b: set number, colour, (lower amplitude, higher amplitude) in nA
INPUT_COLORS = ["magenta", "orange", "green"]          # the three inputs of a(i) and b, from top to bottom in b
BANDS = [(2, INPUT_COLORS[0], (0.1, 0.3)), (4, INPUT_COLORS[1], (0.1, 0.3)), (1, INPUT_COLORS[2], (0.06, 0.18))]
# --- panel e: the inputs that are encoded; the two inputs of panel d are transformed into
# N_E_OUTPUTS matched outputs of each class
E_SLOW_INPUTS, E_FAST_INPUTS = range(10, 15), range(50, 55)
N_E_OUTPUTS = 5
E_CONNS = [f"rank{R}" for R in RANKS] + [UNSTRUCTURED]
RANK_COLORS = plt.cm.Greys(np.linspace(0.3, 1.0, len(RANKS)))
G_STAR_MAP = "viridis"                          # e(iii): colour map of the optimal coupling
# --- panel a: the examples. False: only the signals are drawn, without what the readout produces
READ_EXAMPLES = True                           # True: a(i) also shows what the readout produces
READ_EXAMPLES_A2 = False                        # True (with READ_EXAMPLES): the same for the outputs of a(ii)
EXAMPLE_NET = 0
EXAMPLE_ENCODING = {"set": 2, "A": 0.3, "g": 2.0}               # a(i)
EXAMPLE_PAIR = {INPUT_SLOW: 0, INPUT_FAST: 0}                   # a(ii): which pair of matched outputs is drawn
EXAMPLE_G = {INPUT_SLOW: 1.2, INPUT_FAST: 1.2}                  # a(ii): the coupling of the example (nA)
# --- panel c: the two inputs drawn at its top are INPUT_SLOW and INPUT_FAST, those of a(ii), d and e(ii)
ALPHA = 0.6                                     # one transparency for every coloured signal, curve and dot
E_HEADROOM = 0.50                               # e(i): the same, for the legend of e(i) and e(ii)
C_EXAMPLES = None                               # c: None: the four inputs of each class are chosen to differ in shape;
                                                # or ([10, 23, 31, 47], [50, 61, 72, 88]) to set them by hand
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
    for number in (INPUT_SLOW, INPUT_FAST):
        for cls, _ in CLASSES:
            for k, spec in enumerate(matched(number, cls, N_E_OUTPUTS)):
                jobs["e matched", conn, number, cls, k] = job(set_spec(number, A_SETS), spec, conn=conn)
print(f"reading {len(jobs)} accuracy curves with {N_WORKERS} process(es)", flush=True)
D["curves"] = read_curves(jobs, N_WORKERS)

# --- g* and maximal accuracy of every curve
print(f"fitting {len(D['curves'])} curves", flush=True)
D["fits"] = fit_curves(D["curves"], GS, N_WORKERS)

# --- the signals and the examples of panel a
D["input a1"] = signal_of(set_spec(EXAMPLE_ENCODING["set"], EXAMPLE_ENCODING["A"]))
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
    if READ_EXAMPLES_A2:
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
# FIGURE: 180 mm wide, 141 mm high; all positions below in mm from the top left
# =============================================================================
HEIGHT = 143.0
fig = figure("double", HEIGHT, layout="none")
G = np.array(GS)
G_FINE = np.linspace(G.min(), G.max(), 400)
t = np.arange(len(D["input a1"])) * dt
# --- the three rows (mm). ROW_2 and ROW_3 are the tops of the axes of the two lower rows; the
# panel letters sit 7 mm above them. The white space above the two rows of letters is the same
A_TITLE, A_MID = 6.5, 20.5                      # row 1: top of its titles, height of its mid line
TRACE = (16.0, 5.0)                             # mm: width and height of every signal drawn in the figure
TRACE_LW = 0.7                                  # pt: its line width
ROW_2, ROW_3 = 47.0, 116.0
D_ROW = 81.0                                    # top of panel d, under panel c


def little(left, top, width, height, lines):
    """A small axes without frame: lines is a list of (signal, colour, line width)."""
    ax = axes_mm(fig, left, top, width, height)
    for y, color, lw in lines:                  # coloured signals share ALPHA with the curves and the dots
        ax.plot(t, y, color=color, lw=lw, alpha=1.0 if color == "k" else ALPHA)
    ax.axis("off")
    return ax


def legend_mm(handles, left, top, **kwargs):
    """A legend of the figure with its top left corner at (left, top) in mm."""
    return fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(left / 180.0, 1 - top / HEIGHT),
                      borderaxespad=0, **{"fontsize": FONT_TINY, **kwargs})


class VerticalLine(HandlerBase):
    """Draws the line of a legend entry vertically: two full dashes of the pattern used in the plot."""
    def create_artists(self, legend, handle, x0, y0, width, height, fontsize, trans):
        x, y = x0 + width / 2, y0 + height / 2
        lw = handle.get_linewidth()
        half = (3 + 1.5 / 2) * lw               # points: one dash and half a gap, above and below the middle
        line = Line2D([x, x], [y - half, y + half], color=handle.get_color(), lw=lw, ls=(0, (3, 1.5)),
                      dash_capstyle="butt")
        line.set_transform(trans)
        return [line]


def different_inputs(numbers, first, count):
    """`count` set numbers that differ most in shape: starts with `first`, then adds, one at a time,
    the input whose envelope (how its amplitude waxes and wanes) and whose number of zero crossings
    are farthest from those already chosen."""
    def features(number):
        signal = signal_of(set_spec(number, A_SETS))
        envelope = np.abs(hilbert(signal))
        envelope = (envelope - envelope.mean()) / (envelope.std() + 1e-12)
        return envelope, np.sum(np.diff(np.sign(signal)) != 0)
    feature = {number: features(number) for number in numbers}
    crossings = np.array([feature[number][1] for number in numbers], dtype=float)
    spread = crossings.std() + 1e-12

    def distance(a, b):                         # 0: the same shape; larger: more different
        return (1 - np.corrcoef(feature[a][0], feature[b][0])[0, 1]) + abs(feature[a][1] - feature[b][1]) / spread
    chosen = [first]
    while len(chosen) < count:
        chosen.append(max((n for n in numbers if n not in chosen), key=lambda n: min(distance(n, c) for c in chosen)))
    return chosen


def fit_of(name, quantity):
    """One number of one fit; NaN if the curve is missing."""
    return D["fits"][name][quantity]


SIGNAL_HANDLES = [Line2D([], [], color=SLOW, lw=1.0, alpha=ALPHA, label="slow signal"),
                  Line2D([], [], color=FAST, lw=1.0, alpha=ALPHA, label="fast signal")]

# =============================================================================
# PANEL a(i): one input through the network and the decoder; the coupling strength as a dial;
# how a curve is summarised
# =============================================================================
label_mm(fig, 3, 2, r"$\mathbf{a}$(i)", fontweight="normal")
A1_X = 4.0                                      # mm: moves the whole schematic of a(i) to the right
NET_CENTRE, NET_DIAMETER = (36.0 + A1_X, A_MID), 17.0
X_DECODER, R_DECODER = 52.5 + A1_X, 1.6
ax_draw = drawing_mm(fig)

text_mm(fig, 12 + A1_X, A_TITLE, "Input", ha="center", fontsize=FONT)
ax_a_input = little(4.0 + A1_X, A_MID - TRACE[1] / 2, *TRACE, [(D["input a1"], INPUT_COLORS[0], TRACE_LW)])
text_mm(fig, 12 + A1_X, A_MID + 3.5, "amplitude $h$", ha="center", fontsize=FONT_TINY)
for dy in (-6.0, -3.0, 0.0, 3.0, 6.0):         # the input fans out to the network
    draw_arrow(ax_draw, (21.0 + A1_X, A_MID), (26.5 + A1_X, A_MID + dy), "k", head=4)
text_mm(fig, NET_CENTRE[0], A_TITLE, "SRNN", ha="center", fontsize=FONT)
draw_network(ax_draw, NET_CENTRE, NET_DIAMETER)
# --- the coupling strength as a dial under the network
DIAL_Y, DIAL = A_MID + 11.0, (NET_CENTRE[0] - 8, NET_CENTRE[0] + 8)
ax_draw.plot(DIAL, [DIAL_Y, DIAL_Y], color="k", lw=0.8)
for x in np.linspace(*DIAL, 5):
    ax_draw.plot([x, x], [DIAL_Y - 0.7, DIAL_Y + 0.7], color="k", lw=0.5)
ax_draw.plot([DIAL[0] + 6], [DIAL_Y], marker="o", ms=5, mfc="w", mec="k", mew=0.9)
ax_draw.text(NET_CENTRE[0], DIAL_Y + 2.5, "coupling strength $g$", ha="center", va="top", fontsize=FONT_SMALL)
ax_draw.text(DIAL[0] - 0.8, DIAL_Y, "weak", ha="right", va="center", fontsize=FONT_TINY)
ax_draw.text(DIAL[1] + 0.8, DIAL_Y, "strong", ha="left", va="center", fontsize=FONT_TINY)
A_BOTTOM = DIAL_Y + 5.5                         # mm: the bottom of the row (under the text of the dial)
# --- the decoder and its output (colour: the signal; black: what the readout produces)
text_mm(fig, X_DECODER, A_TITLE, "Decoder", ha="center", fontsize=FONT)
for dy in (-6.0, 0.0, 6.0):                     # the spikes converge on the readout neuron
    draw_arrow(ax_draw, (45.5 + A1_X, A_MID + dy), (X_DECODER, A_MID), "k", shrink=R_DECODER + 0.4, head=4)
draw_neuron(ax_draw, (X_DECODER, A_MID), R_DECODER)
text_mm(fig, 64.0 + A1_X, A_TITLE, "Encoding", ha="center", fontsize=FONT)
lines = [(D["input a1"], INPUT_COLORS[0], TRACE_LW)]
if D["example a1"] is not None:
    lines.append((D["example a1"]["outputs"][0], "k", 0.5))
    text_mm(fig, 64.0 + A1_X, A_MID + 3.5, f"$R^2$ = {D['example a1']['r2'][0]:.2f}", ha="center", fontsize=FONT_TINY)
ax_a_output = little(56 + A1_X, A_MID - TRACE[1] / 2, *TRACE, lines)
ax_a_output.set_ylim(ax_a_input.get_ylim())

# --- how the two numbers of the figure are read off an accuracy curve (a cartoon)
ax_cartoon = axes_mm(fig, 84 + A1_X, A_MID - 8, 17, 15)
cartoon = double_exponential(G_FINE, 1.0, 0.6, 2.4, 0.0)
cartoon = 0.75 * cartoon / cartoon.max()
ax_cartoon.plot(G_FINE, cartoon, color="k", lw=1.0)
peak = G_FINE[cartoon.argmax()]
ax_cartoon.plot([peak, peak], [0, 0.75], color=GREY, lw=0.6, ls="--")         # the maximum, marked on both axes
ax_cartoon.plot([0, peak], [0.75, 0.75], color=GREY, lw=0.6, ls="--")
ax_cartoon.plot(peak, 0.75, "o", ms=3.5, mfc="w", mec="k", zorder=5)
arrow = dict(arrowstyle="-|>", color="k", lw=0.5, mutation_scale=4, shrinkA=0.5,
             shrinkB=3.0)                       # points: the gap between the tip of an arrow and the axis
ax_cartoon.annotate("$R^2_{max}$", xy=(0, 0.75), xytext=(0.34 * G.max(), 0.89), fontsize=FONT_SMALL, va="center",
                    arrowprops=arrow)           # points at the maximal accuracy on the y axis
ax_cartoon.annotate("$g$*", xy=(peak, 0), xytext=(peak + 0.24 * G.max(), 0.15), fontsize=FONT_SMALL, va="center",
                    arrowprops=arrow)           # points at the optimal coupling on the x axis
ax_cartoon.set_xticks([])
ax_cartoon.set_yticks([])
ax_cartoon.set_xlim(0, G.max())
ax_cartoon.set_ylim(0, 0.95)
ax_cartoon.set_xlabel("Coupling strength $g$")
ax_cartoon.set_ylabel("Accuracy $R^2$")
text_mm(fig, 92.5 + A1_X, A_TITLE, "Summary of a curve", ha="center", fontsize=FONT)

# =============================================================================
# PANEL a(ii): transformation, without the network. A slow and a fast input, each with one slow
# and one fast output of the same correlation with it. The colour is the class of the signal;
# black: what the readout produces (only with READ_EXAMPLES). The panel ends at A_BOTTOM
# =============================================================================
A2_X = 10.0                                     # mm: moves the whole of a(ii) to the right
label_mm(fig, 108 + A2_X, 2, "(ii)", fontweight="normal")
text_mm(fig, 140 + A2_X, A_TITLE, "Input transformation", ha="center", fontsize=FONT)
A2_TOP, A2_HEIGHT, A2_GAP = A_TITLE + 5.0, TRACE[1], 0.8         # mm: first output, height of an output, gap
A2_PITCH = A2_HEIGHT + A2_GAP
for row, (number, color, name) in enumerate(((INPUT_SLOW, SLOW, "Slow input"), (INPUT_FAST, FAST, "Fast input"))):
    top, a2 = A2_TOP + (2 * A2_PITCH + 1.0) * row, D["a2"][number]
    text_mm(fig, 121 + A2_X, top + 0.2, name, ha="center", fontsize=FONT_SMALL)
    middle = top + A2_PITCH - A2_GAP / 2                    # mm: between the two outputs of the input
    limit = 1.05 * max(np.abs(output).max() for output in a2["outputs"])
    little(113 + A2_X, middle - TRACE[1] / 2 + 1.2, *TRACE, [(a2["input"], color, TRACE_LW)])
    for k, (cls, output_color) in enumerate(CLASSES):
        draw_arrow(ax_draw, (130.5 + A2_X, middle + 1.2), (138 + A2_X, top + A2_PITCH * k + A2_HEIGHT / 2), "k", lw=0.5, head=3.5)
        lines, label = [(a2["outputs"][k], output_color, TRACE_LW)], f"{cls} output"
        if a2["example"] is not None:
            lines.append((a2["example"]["outputs"][k], "k", 0.5))
            label += f"\n$R^2$ = {a2['example']['r2'][k]:.2f}"
        text_mm(fig, 157 + A2_X, top + A2_PITCH * k + (0.2 if "\n" in label else 1.3), label, fontsize=FONT_SMALL,
                linespacing=1.1)
        little(139 + A2_X, top + A2_PITCH * k, *TRACE, lines).set_ylim(-limit, limit)
handles = list(SIGNAL_HANDLES)
if D["a2"][INPUT_SLOW]["example"] is not None:
    handles.append(Line2D([], [], color="k", lw=0.8, label="decoded"))
legend_mm(handles, 122 + A2_X, A_BOTTOM - 2.4, ncol=len(handles), fontsize=FONT_SMALL, columnspacing=1.5)

# =============================================================================
# PANEL b: encoding accuracy against coupling, three inputs at two amplitudes. The inputs are
# drawn to the right of the panel. Dotted: the fit; circle: the maximum of the fit
# =============================================================================
label_mm(fig, 3, ROW_2 - 7, "b")
ax_b = axes_mm(fig, 14, ROW_2, 68, 52)
for k, (number, color, amplitudes) in enumerate(BANDS):
    for A, ls in zip(amplitudes, ("-", DASHED)):
        per_net = D["curves"]["b", number, A]
        if not np.isfinite(per_net).any():                          # nothing of this curve is there yet
            continue
        mean = np.nanmean(per_net, axis=0)
        sem = np.nanstd(per_net, axis=0) / np.sqrt(np.isfinite(per_net).sum(axis=0).clip(1))
        ax_b.fill_between(G, mean - sem, mean + sem, color=color, alpha=0.18, lw=0)
        ax_b.plot(G, mean, color=color, lw=1.0, ls=ls, alpha=ALPHA)
        fit = D["fits"]["b", number, A]
        if np.isfinite(fit["g"]):
            ax_b.plot(G_FINE, double_exponential(G_FINE, *fit["params"]), color="k", lw=0.6, ls=":", zorder=4)
            ax_b.plot(fit["g"], fit["r2"], "o", ms=3.5, mfc="w", mec=color, mew=0.8, zorder=5)
    little(84, ROW_2 + 8 + 13.0 * k, *TRACE, [(signal_of(set_spec(number, amplitudes[0])), color, TRACE_LW)])
ax_b.set_xlabel("Coupling strength $g$ (nA)")
ax_b.text(0.5, 1.02, f"unstructured network, $I_0$ = 1.6 nA", transform=ax_b.transAxes, ha="center",
          va="bottom", fontsize=FONT_SMALL)
ax_b.set_ylabel("Encoding accuracy $R^2$")
text_mm(fig, 92, ROW_2 + 3.5, "Input", ha="center", fontsize=FONT_SMALL)
amplitudes_legend = ax_b.legend(handles=[Line2D([], [], color="k", lw=1.0, label="$h$"),
                                         Line2D([], [], color="k", lw=1.0, ls=DASHED, label="3 × $h$")],
                                title="Input amplitude", fontsize=FONT_TINY, title_fontsize=FONT_TINY,
                                loc="upper right", bbox_to_anchor=(0.9, 0.70), handlelength=2.0, borderaxespad=0.1)
ax_b.add_artist(amplitudes_legend)              # the fit has its own legend, under this one
ax_b.legend(handles=[Line2D([], [], color="k", lw=0.6, ls=":", label="fit")], fontsize=FONT_TINY,
            loc="upper right", bbox_to_anchor=(0.9, 0.50), handlelength=2.0, borderaxespad=0.1)

# =============================================================================
# PANEL c: optimal coupling and maximal accuracy of every slow and fast input (from the fits).
# Inside: one slow and one fast input; the slow one is the input that panel d transforms
# =============================================================================
label_mm(fig, 108, ROW_2 - 7, "c")
C_LEFT, C_WIDTH = 116.0, 30.0
ax_c = axes_mm(fig, C_LEFT, ROW_2, C_WIDTH, 18)
for numbers, color, name in ((SLOW_INPUTS, SLOW, "slow inputs"), (FAST_INPUTS, FAST, "fast inputs")):
    g_star = np.array([fit_of(("encoding", n), "g") for n in numbers])
    r2_max = np.array([fit_of(("encoding", n), "r2") for n in numbers])
    ax_c.scatter(g_star, r2_max, s=7, color=color, alpha=ALPHA, lw=0, label=name)
    if SHOW_CENTROIDS and np.isfinite(g_star).any():                # the centroid of the class
        ax_c.plot(np.nanmean(g_star), np.nanmean(r2_max), marker="*", ms=10, mfc=color, mec="k", mew=1.0, zorder=6)
if SHOW_CENTROIDS:
    ax_c.plot([], [], marker="*", ms=7, mfc="0.7", mec="k", mew=0.6, ls="none", label="mean of a class")
ax_c.set_xlabel("Optimal coupling $g$* (nA)")
ax_c.text(0.5, 1.02, f"unstructured network, $h$ = 0.4 nA", transform=ax_c.transAxes, ha="center",
          va="bottom", fontsize=FONT_SMALL)
ax_c.set_ylabel("Encoding $R^2_{max}$")
ax_c.legend(fontsize=FONT_TINY, loc="lower right", bbox_to_anchor=(1.1, 0.0), handletextpad=0.1, borderaxespad=0.1, labelspacing=0.3)
# --- four slow and four fast inputs beside the axes, 2 x 2 each, drawn at C_SCALE of the size of the
# other signals (same width-to-height ratio). The first of each class is the input of a(ii) and d;
# the others are chosen to differ most in shape (see different_inputs)
C_SCALE = 0.8
C_X, C_GAP = 151.0, 0.8                         # mm: left edge of the examples, gap between two of them
width, height = C_SCALE * TRACE[0], C_SCALE * TRACE[1]
for block, (numbers, first, color, name) in enumerate(((SLOW_INPUTS, INPUT_SLOW, SLOW, "four slow inputs"),
                                                       (FAST_INPUTS, INPUT_FAST, FAST, "four fast inputs"))):
    top = ROW_2 - 3.2 + 11.6 * block
    text_mm(fig, C_X + width + C_GAP / 2, top, name, ha="center", fontsize=FONT_TINY)
    chosen = C_EXAMPLES[block] if C_EXAMPLES is not None else different_inputs(numbers, first, 4)
    print(f"panel c, {name}: sets {chosen}")
    for k, number in enumerate(chosen):
        little(C_X + (width + C_GAP) * (k % 2), top + 2.4 + (height + 0.5) * (k // 2), width, height,
               [(signal_of(set_spec(number, A_SETS)), color, C_SCALE * TRACE_LW)])

# =============================================================================
# PANEL d: transformation of the slow and of the fast input (those drawn in panel c) into matched
# outputs, one dot per output; a row of slow outputs and a row of fast outputs for each input.
# (i) maximal accuracy, (ii) optimal coupling. Dashed line over the rows of an input: the same quantity
# for the input encoded
# =============================================================================
D_INPUTS = ((INPUT_SLOW, 1.0, "Slow input"), (INPUT_FAST, 0.0, "Fast input"))     # set, y position, name
D_SHIFT, D_JITTER = 0.14, 0.07                  # the two rows of an input, and the spread of their dots
D_LINE = 0.33                                   # half the length of the line of the input encoded
jitter = np.random.default_rng(0).uniform(-D_JITTER, D_JITTER, N_OUTPUTS)
for left, x_label, label, quantity, xlabel in (
        (118, 108, "d", "r2", "Transformation $R^2_{max}$"),
        (153, None, None, "g", "Optimal coupling $g$* (nA)")):
    if label is not None:                       # one letter for the two plots (left and right in the caption)
        label_mm(fig, x_label, D_ROW - 7, label)
    ax = axes_mm(fig, left, D_ROW, 25, 18)
    for number, y, _ in D_INPUTS:
        for (cls, color), shift in zip(CLASSES, (D_SHIFT, -D_SHIFT)):
            values = [fit_of(("matched", number, cls, k), quantity) for k in range(N_OUTPUTS)]
            ax.scatter(values, y + shift + jitter, s=7, color=color, alpha=ALPHA, lw=0)
        encoded = fit_of(("encoding", number), quantity)            # dashed: the input encoded, over its own rows
        ax.plot([encoded, encoded], [y - D_LINE, y + D_LINE], color="k", lw=0.8, ls=(0, (3, 1.5)), zorder=4)
    ax.set_ylim(-0.5, 1.5)
    ax.set_yticks([y for _, y, _ in D_INPUTS], [name.replace(" ", "\n") for _, _, name in D_INPUTS], linespacing=1.0)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(xlabel)
handles = [Line2D([], [], marker="o", ms=3, color=color, mew=0, ls="none", alpha=ALPHA, label=f"to {cls} outputs")
           for cls, color in CLASSES]
encoded_handle = Line2D([], [], color="k", lw=0.8, label="encoding of the input")
legend_mm([*handles, encoded_handle], 116, D_ROW - 3.6, ncol=3, handletextpad=0.3, columnspacing=1.2, handlelength=1.4,
          handler_map={encoded_handle: VerticalLine()})

# =============================================================================
# PANEL e: structured networks of rank R (dots, light to dark) and the unstructured network (bar).
# (i) maximal encoding, one column per input; (ii) maximal transformation, one column per
# matched output; (iii) optimal coupling of the inputs of (i), one row per input
# =============================================================================
E_HEIGHT = 17.0
E_SIZE = 6                                      # size of the dots of (i) and (ii)
RANK_CONNS = E_CONNS[:len(RANKS)]


def ladder(ax, x, name, quantity="r2"):
    """One column: a dot per rank and a black bar for the unstructured network. name: the name of
    the fit with "{conn}" where the connectivity goes."""
    of = lambda conn: fit_of(tuple(conn if part == "{conn}" else part for part in name), quantity)
    values, top = np.array([of(conn) for conn in RANK_CONNS]), of(UNSTRUCTURED)
    both = np.array([*values, top])
    if np.isfinite(both).any():
        ax.plot([x, x], [np.nanmin(both), np.nanmax(both)], color="0.8", lw=0.5, zorder=1)
    ax.scatter(np.full(len(RANKS), x), values, c=RANK_COLORS, s=E_SIZE, lw=0, zorder=2)
    ax.plot([x - 0.33, x + 0.33], [top, top], color="k", lw=1.3, zorder=3, solid_capstyle="butt")


# --- (i) encoding: 5 slow and 5 fast inputs
label_mm(fig, 3, ROW_3 - 7, r"$\mathbf{e}$(i)", fontweight="normal")
ax_e1 = axes_mm(fig, 14, ROW_3, 60, E_HEIGHT)
E_BAR = Line2D([], [], color="k", lw=1.3, label="unstr.")
E_GAP = 0.8                                     # (i): columns left free between the two groups
E2_GAP = 1.8                                    # (ii): the same between two groups of outputs
x_slow, x_fast = np.arange(5), 5 + E_GAP + np.arange(5)
for xs, numbers in ((x_slow, E_SLOW_INPUTS), (x_fast, E_FAST_INPUTS)):
    for x, number in zip(xs, numbers):
        ladder(ax_e1, x, ("e encoding", "{conn}", number))
ax_e1.set_xticks([x_slow.mean(), x_fast.mean()], ["Slow inputs", "Fast inputs"])
ax_e1.tick_params(axis="x", length=0, labelsize=FONT)
ax_e1.text(0.5, 1.02, f"$I_0$ = 1.6 nA, $h$ = 0.4 nA", transform=ax_e1.transAxes, ha="center",
          va="bottom", fontsize=FONT_SMALL)
ax_e1.set_ylabel("Encoding $R^2_{max}$")

ax_e1.set_xticks([x_slow.mean(), x_fast.mean()],
                 [f"{len(E_SLOW_INPUTS)} slow inputs", f"{len(E_FAST_INPUTS)} fast inputs"])

# --- (ii) transformation: the slow and the fast input, each into 5 slow and 5 fast matched outputs
label_mm(fig, 80, ROW_3 - 7, "(ii)", fontweight="normal")
ax_e2 = axes_mm(fig, 93, ROW_3, 85, E_HEIGHT)
groups, x = [], 0.0                             # centre and name of each group of five columns
for number, name in ((INPUT_SLOW, "One slow input"), (INPUT_FAST, "One fast input")):
    first = x
    for cls, _ in CLASSES:
        for k in range(N_E_OUTPUTS):
            ladder(ax_e2, x + k, ("e matched", "{conn}", number, cls, k))
        groups.append((x + (N_E_OUTPUTS - 1) / 2, f"{N_E_OUTPUTS} {cls} outputs"))
        x += N_E_OUTPUTS + E2_GAP
    ax_e2.text((first + x - E2_GAP - 1) / 2, -0.19, name, transform=ax_e2.get_xaxis_transform(), ha="center",
               va="top", fontsize=FONT)
    x += E2_GAP
ax_e2.set_xticks([centre for centre, _ in groups], [name for _, name in groups])
ax_e2.tick_params(axis="x", length=0, labelsize=FONT_SMALL)
ax_e2.set_ylabel("Transformation $R^2_{max}$")

# --- the legend of both panels, inside (i): the ranks and the unstructured network
low, high = ax_e1.get_ylim()                    # room on top for the legend
ax_e1.set_ylim(low, high + E_HEADROOM * (high - low))
handles = [Line2D([], [], marker="o", ms=3, color=color, mew=0, ls="none", label=str(R))
           for R, color in zip(RANKS, RANK_COLORS)]
ax_e1.legend(handles=[*handles, E_BAR], title="Connectivity rank $R$", title_fontsize=FONT_TINY, fontsize=FONT_TINY,
             ncol=7, loc="upper right", handlelength=1.0, handletextpad=0.2, columnspacing=0.8, labelspacing=0.3,
             borderaxespad=0.1)
ax_e2.legend(handles=[*handles, E_BAR], title="Connectivity rank $R$", title_fontsize=FONT_TINY, fontsize=FONT_TINY,
             ncol=7, loc="upper right", bbox_to_anchor=(0.9, 1.10), handlelength=1.0, handletextpad=0.2, columnspacing=0.8, labelspacing=0.3,
             borderaxespad=0.1)

ax_e1.text(0.01, 0.03, "column: one input", transform=ax_e1.transAxes, ha="left", va="bottom", fontsize=FONT_TINY)
ax_e2.text(0.01, 0.03, "column: one output", transform=ax_e2.transAxes, ha="left", va="bottom", fontsize=FONT_TINY)
save(fig, "main_figure_3")
plt.show()
