"""Main Figure 3: input timescales.

a(i)   One input through the network and the decoder, with the coupling strength as a dial,
       and how an accuracy curve is summarised by its optimal coupling g* and its maximum.
a(ii)  Transformation: the slow and the fast input of panels c, d and e(ii), each with one slow
       and one fast output that have the same correlation with it (colour: the signal; black:
       decoded, if examples are read).
b      Encoding accuracy against coupling for three inputs at two amplitudes (sets 2, 4, 1);
       dotted: the fit; circle: the maximum of the fit.
c      Optimal coupling and maximal accuracy of 40 slow and 40 fast inputs. On top: the slow and
       the fast input that are transformed in a(ii), d and e(ii).
d      Transformation of those two inputs into 20 slow and 20 fast matched outputs, one dot per
       output: (i) maximal accuracy, (ii) optimal coupling. Dashed line: the same quantity for
       the input encoded.
e      Structured networks of rank R and the unstructured network (p = 0.1):
       (i) maximal encoding of 5 slow and 5 fast inputs, one column per input; (ii) maximal
       transformation of the slow and of the fast input into 5 slow and 5 fast matched outputs,
       one column per output; (iii) optimal coupling of the encoded inputs of (i).

g* and the maximal accuracy come from the double-exponential fit of the accuracy averaged across
networks (common.fit_double_exponential). The matched outputs are those of sweeps/outputs.tsv
(sweeps/design_signals.py).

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
from matplotlib.lines import Line2D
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
BANDS = [(2, SLOW, (0.1, 0.3)), (4, FAST, (0.1, 0.3)), (1, BROAD, (0.06, 0.18))]
# --- panel e: the inputs that are encoded; the two inputs of panel d are transformed into
# N_E_OUTPUTS matched outputs of each class
E_SLOW_INPUTS, E_FAST_INPUTS = range(10, 15), range(50, 55)
N_E_OUTPUTS = 5
E_CONNS = [f"rank{R}" for R in RANKS] + [UNSTRUCTURED]
RANK_COLORS = plt.cm.Greys(np.linspace(0.3, 1.0, len(RANKS)))
G_STAR_MAP = "viridis"                          # e(iii): colour map of the optimal coupling
# --- panel a: the examples. False: only the signals are drawn, without what the readout produces
READ_EXAMPLES = True
READ_EXAMPLES_A2 = False                        # a(ii): also the examples of the transformation
EXAMPLE_NET = 0
EXAMPLE_ENCODING = {"set": 2, "A": 0.3, "g": 2.0}               # a(i)
EXAMPLE_PAIR = {INPUT_SLOW: 0, INPUT_FAST: 0}                   # a(ii): which pair of matched outputs is drawn
EXAMPLE_G = {INPUT_SLOW: 1.2, INPUT_FAST: 1.2}                  # a(ii): the coupling of the example (nA)
# --- panel c: the two inputs drawn at its top are INPUT_SLOW and INPUT_FAST, those of a(ii), d and e(ii)
C_HEADROOM = 0.30                               # c: share of the y range added on top for the two examples
E_HEADROOM = 0.15                               # e(i): the same, for the legend of e(i) and e(ii)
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
HEIGHT = 141.0
fig = figure("double", HEIGHT, layout="none")
G = np.array(GS)
G_FINE = np.linspace(G.min(), G.max(), 400)
t = np.arange(len(D["input a1"])) * dt
# --- the three rows (mm). ROW_2 and ROW_3 are the tops of the axes of the two lower rows; the
# panel letters sit 7 mm above them. The white space above the two rows of letters is the same
A_TITLE, A_MID = 6.5, 24.5                      # row 1: top of its titles, height of its mid line
ROW_2, ROW_3 = 57.0, 108.0


def little(left, top, width, height, lines):
    """A small axes without frame: lines is a list of (signal, colour, line width)."""
    ax = axes_mm(fig, left, top, width, height)
    for y, color, lw in lines:
        ax.plot(t, y, color=color, lw=lw)
    ax.axis("off")
    return ax


def legend_mm(handles, left, top, **kwargs):
    """A legend of the figure with its top left corner at (left, top) in mm."""
    return fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(left / 180.0, 1 - top / HEIGHT),
                      borderaxespad=0, **{"fontsize": FONT_TINY, **kwargs})


def fit_of(name, quantity):
    """One number of one fit; NaN if the curve is missing."""
    return D["fits"][name][quantity]


SIGNAL_HANDLES = [Line2D([], [], color=SLOW, lw=1.0, label="slow signal"),
                  Line2D([], [], color=FAST, lw=1.0, label="fast signal")]

# =============================================================================
# PANEL a(i): one input through the network and the decoder; the coupling strength as a dial;
# how a curve is summarised
# =============================================================================
label_mm(fig, 3, 2, r"$\mathbf{a}$(i)", fontweight="normal")
NET_CENTRE, NET_DIAMETER = (36.0, A_MID), 17.0
X_DECODER, R_DECODER = 52.5, 1.6
ax_draw = drawing_mm(fig)

text_mm(fig, 12, A_TITLE, "Input", ha="center", fontsize=FONT)
ax_a_input = little(4, A_MID - 4, 15, 8, [(D["input a1"], SLOW, 0.7)])
for dy in (-6.0, -3.0, 0.0, 3.0, 6.0):         # the input fans out to the network
    draw_arrow(ax_draw, (20.5, A_MID), (26.5, A_MID + dy), "k", head=4)
text_mm(fig, NET_CENTRE[0], A_TITLE, "SRNN", ha="center", fontsize=FONT)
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
A_BOTTOM = DIAL_Y + 5.0                         # mm: the bottom of the row (under the text of the dial)
# --- the decoder and its output (colour: the signal; black: what the readout produces)
text_mm(fig, X_DECODER, A_TITLE, "Decoder", ha="center", fontsize=FONT)
for dy in (-6.0, 0.0, 6.0):                     # the spikes converge on the readout neuron
    draw_arrow(ax_draw, (45.5, A_MID + dy), (X_DECODER, A_MID), "k", shrink=R_DECODER + 0.4, head=4)
draw_neuron(ax_draw, (X_DECODER, A_MID), R_DECODER)
text_mm(fig, 63.5, A_TITLE, "Encoding", ha="center", fontsize=FONT)
lines = [(D["input a1"], SLOW, 0.7)]
if D["example a1"] is not None:
    lines.append((D["example a1"]["outputs"][0], "k", 0.5))
    text_mm(fig, 63.5, A_MID + 4.5, f"$R^2$ = {D['example a1']['r2'][0]:.2f}", ha="center", fontsize=FONT_TINY)
ax_a_output = little(56, A_MID - 4, 15, 8, lines)
ax_a_output.set_ylim(ax_a_input.get_ylim())

# --- how the two numbers of the figure are read off an accuracy curve (a cartoon)
ax_cartoon = axes_mm(fig, 83, A_MID - 10, 17, 20)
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
ax_cartoon.annotate("$g^*$", xy=(peak, 0), xytext=(peak + 0.24 * G.max(), 0.15), fontsize=FONT_SMALL, va="center",
                    arrowprops=arrow)           # points at the optimal coupling on the x axis
ax_cartoon.set_xticks([])
ax_cartoon.set_yticks([])
ax_cartoon.set_xlim(0, G.max())
ax_cartoon.set_ylim(0, 0.95)
ax_cartoon.set_xlabel("Coupling strength $g$")
ax_cartoon.set_ylabel("Accuracy $R^2$")
text_mm(fig, 91, A_TITLE, "Summary of a curve", ha="center", fontsize=FONT)

# =============================================================================
# PANEL a(ii): transformation, without the network. A slow and a fast input, each with one slow
# and one fast output of the same correlation with it. The colour is the class of the signal;
# black: what the readout produces (only with READ_EXAMPLES). The panel ends at A_BOTTOM
# =============================================================================
label_mm(fig, 108, 2, "(ii)", fontweight="normal")
text_mm(fig, 143, A_TITLE, "Input transformation", ha="center", fontsize=FONT)
A2_TOP, A2_HEIGHT, A2_GAP = A_TITLE + 5.0, 6.0, 1.0         # mm: first output, height of an output, gap
A2_PITCH = A2_HEIGHT + A2_GAP
for row, (number, color, name) in enumerate(((INPUT_SLOW, SLOW, "Slow input"), (INPUT_FAST, FAST, "Fast input"))):
    top, a2 = A2_TOP + (2 * A2_PITCH + 1.0) * row, D["a2"][number]
    text_mm(fig, 121, top - 0.8, name, ha="center", fontsize=FONT_SMALL)
    middle = top + A2_PITCH - A2_GAP / 2                    # mm: between the two outputs of the input
    limit = 1.05 * max(np.abs(output).max() for output in a2["outputs"])
    little(112, middle - 4, 18, 8, [(a2["input"], color, 0.6)])
    for k, (cls, output_color) in enumerate(CLASSES):
        draw_arrow(ax_draw, (131.5, middle), (139, top + A2_PITCH * k + A2_HEIGHT / 2), "k", lw=0.5, head=3.5)
        lines, label = [(a2["outputs"][k], output_color, 0.6)], f"{cls} output"
        if a2["example"] is not None:
            lines.append((a2["example"]["outputs"][k], "k", 0.5))
            label += f"\n$R^2$ = {a2['example']['r2'][k]:.2f}"
        text_mm(fig, 163, top + A2_PITCH * k + (0.8 if "\n" in label else 1.9), label, fontsize=FONT_SMALL,
                linespacing=1.1)
        little(140, top + A2_PITCH * k, 22, A2_HEIGHT, lines).set_ylim(-limit, limit)
handles = list(SIGNAL_HANDLES)
if D["a2"][INPUT_SLOW]["example"] is not None:
    handles.append(Line2D([], [], color="k", lw=0.8, label="decoded"))
legend_mm(handles, 124, A_BOTTOM - 2.6, ncol=len(handles), fontsize=FONT_SMALL, columnspacing=1.5)

# =============================================================================
# PANEL b: encoding accuracy against coupling, three inputs at two amplitudes. The inputs are
# drawn to the right of the panel. Dotted: the fit; circle: the maximum of the fit
# =============================================================================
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
        fit = D["fits"]["b", number, A]
        if np.isfinite(fit["g"]):
            ax_b.plot(G_FINE, double_exponential(G_FINE, *fit["params"]), color="k", lw=0.6, ls=":", zorder=4)
            ax_b.plot(fit["g"], fit["r2"], "o", ms=3.5, mfc="w", mec=color, mew=0.8, zorder=5)
    little(52, ROW_2 + 3.5 + 8.5 * k, 12, 6.5, [(signal_of(set_spec(number, amplitudes[0])), color, 0.6)])
ax_b.set_xlabel("Coupling strength $g$ (nA)")
ax_b.set_ylabel("Encoding accuracy $R^2$")
text_mm(fig, 58, ROW_2 - 0.5, "Input", ha="center", fontsize=FONT_SMALL)
amplitudes_legend = ax_b.legend(handles=[Line2D([], [], color="k", lw=1.0, label="$h$"),
                                         Line2D([], [], color="k", lw=1.0, ls=DASHED, label="3$h$")],
                                title="Input amplitude", fontsize=FONT_TINY, title_fontsize=FONT_TINY,
                                loc="upper right", bbox_to_anchor=(1.0, 0.75), handlelength=1.6,
                                borderaxespad=0.1)
ax_b.add_artist(amplitudes_legend)              # the fit has its own legend, under this one
ax_b.legend(handles=[Line2D([], [], color="k", lw=0.6, ls=":", label="fit")], fontsize=FONT_TINY,
            loc="upper right", bbox_to_anchor=(1.0, 0.98), handlelength=2.0, borderaxespad=0.1)
ax_b.text(0.5, 1.02, f"unstructured network, $I_0$ = 1.6 nA", transform=ax_b.transAxes, ha="center",
          va="bottom", fontsize=FONT_SMALL)

# =============================================================================
# PANEL c: optimal coupling and maximal accuracy of every slow and fast input (from the fits).
# Inside: one slow and one fast input; the slow one is the input that panel d transforms
# =============================================================================
label_mm(fig, 70, ROW_2 - 7, "c")
C_LEFT, C_WIDTH = 81.0, 27.0
ax_c = axes_mm(fig, C_LEFT, ROW_2, C_WIDTH, 30)
for numbers, color, name in ((SLOW_INPUTS, SLOW, "slow inputs"), (FAST_INPUTS, FAST, "fast inputs")):
    g_star = np.array([fit_of(("encoding", n), "g") for n in numbers])
    r2_max = np.array([fit_of(("encoding", n), "r2") for n in numbers])
    ax_c.scatter(g_star, r2_max, s=7, color=color, alpha=0.6, lw=0, label=name)
    if SHOW_CENTROIDS and np.isfinite(g_star).any():                # the centroid of the class
        ax_c.plot(np.nanmean(g_star), np.nanmean(r2_max), marker="*", ms=9, mfc=color, mec="k", mew=0.6, zorder=6)
if SHOW_CENTROIDS:
    ax_c.plot([], [], marker="*", ms=6, mfc="0.7", mec="k", mew=0.5, ls="none", label="mean of a class")
ax_c.set_xlabel("Optimal coupling $g^*$ (nA)")
ax_c.set_ylabel("Maximal encoding $R^2_{max}$")
low, high = ax_c.get_ylim()                     # room on top for the two examples
ax_c.set_ylim(low, high + C_HEADROOM * (high - low))
ax_c.legend(fontsize=FONT_TINY, loc="lower right", bbox_to_anchor=(1.17, 0.03), handletextpad=0.1, borderaxespad=0.1, labelspacing=0.3)
for column, (number, color, name) in enumerate(((INPUT_SLOW, SLOW, "one slow input"), (INPUT_FAST, FAST, "one fast input"))):
    left = C_LEFT + 1.0 + 13.0 * column         # the two examples side by side at the top of the axes
    text_mm(fig, left + 6, ROW_2 + 0.3, name, ha="center", fontsize=FONT_TINY)
    little(left, ROW_2 + 2.4, 12, 3.6, [(D["a2"][number]["input"], color, 0.5)])
ax_c.text(0.5, 1.02, f"unstructured network, $h$ = 0.4 nA", transform=ax_c.transAxes, ha="center",
          va="bottom", fontsize=FONT_SMALL)
# =============================================================================
# PANEL d: transformation of the slow and of the fast input (those drawn in panel c) into matched
# outputs, one dot per output; a row of slow outputs and a row of fast outputs for each input.
# (i) maximal accuracy, (ii) optimal coupling. Dashed line over the rows of an input: the same quantity
# for the input encoded
# =============================================================================
from matplotlib.legend_handler import HandlerBase


class VerticalLine(HandlerBase):
    """Draws the line of a legend entry vertically, in its own colour, width and dashes."""
    def create_artists(self, legend, handle, x0, y0, width, height, fontsize, trans):
        x = x0 + width / 2
        line = Line2D([x, x], [y0 - 0.4 * height, y0 + 1.4 * height], color=handle.get_color(),
                      lw=handle.get_linewidth(), ls=(0, (2.5, 1.2)))
        line.set_transform(trans)
        return [line]

D_INPUTS = ((INPUT_SLOW, 1.0, "Slow input"), (INPUT_FAST, 0.0, "Fast input"))     # set, y position, name
D_SHIFT, D_JITTER = 0.14, 0.07                  # the two rows of an input, and the spread of their dots
D_LINE = 0.33                                   # half the length of the line of the input encoded
jitter = np.random.default_rng(0).uniform(-D_JITTER, D_JITTER, N_OUTPUTS)
for left, width, x_label, label, quantity, xlabel in (
        (119, 25, 113, r"$\mathbf{d}$(i)", "r2", "Maximal transformation $R^2_{max}$"),
        (153, 25, 147.5, "(ii)", "g", "Optimal coupling $g^*$ (nA)")):
    label_mm(fig, x_label, ROW_2 - 7, label, fontweight="normal")
    ax = axes_mm(fig, left, ROW_2, width, 30)
    for number, y, _ in D_INPUTS:
        for (cls, color), shift in zip(CLASSES, (D_SHIFT, -D_SHIFT)):
            values = [fit_of(("matched", number, cls, k), quantity) for k in range(N_OUTPUTS)]
            ax.scatter(values, y + shift + jitter, s=7, color=color, alpha=0.7, lw=0)
        encoded = fit_of(("encoding", number), quantity)            # dashed: the input encoded, over its own rows
        ax.plot([encoded, encoded], [y - D_LINE, y + D_LINE], color="k", lw=0.8, ls=(0, (3, 1.5)), zorder=4)
    ax.set_ylim(-0.5, 1.5)
    ax.set_yticks([y for _, y, _ in D_INPUTS], [name for _, _, name in D_INPUTS],
                  rotation=90, va="center")
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(xlabel)
    if quantity == "r2":
        ax.set_xlabel(xlabel, x=0.5)                               # wider than the axes: kept clear of (ii)
handles = [Line2D([], [], marker="o", ms=3, color=color, mew=0, ls="none", alpha=0.8, label=f"to {cls} outputs")
           for cls, color in CLASSES]
encoded_handle = Line2D([], [], color="k", lw=0.9, label="encoding of the input")
handles.append(encoded_handle)
legend_mm(handles, 120, ROW_2 - 5.5, ncol=1, handletextpad=0.3, columnspacing=1.2, handlelength=1.6,
          handler_map={encoded_handle: VerticalLine()})

# =============================================================================
# PANEL e: structured networks of rank R (dots, light to dark) and the unstructured network (bar).
# (i) maximal encoding, one column per input; (ii) maximal transformation, one column per
# matched output; (iii) optimal coupling of the inputs of (i), one row per input
# =============================================================================
E_HEIGHT = 24.0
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
ax_e1 = axes_mm(fig, 14, ROW_3, 38, E_HEIGHT)
E_BAR = Line2D([], [], color="k", lw=1.3, label="unstr.")
E_GAP = 0.8                                     # (i): columns left free between the two groups
E2_GAP = 1.8                                    # (ii): the same between two groups of outputs
x_slow, x_fast = np.arange(5), 5 + E_GAP + np.arange(5)
for xs, numbers in ((x_slow, E_SLOW_INPUTS), (x_fast, E_FAST_INPUTS)):
    for x, number in zip(xs, numbers):
        ladder(ax_e1, x, ("e encoding", "{conn}", number))
ax_e1.set_xticks([x_slow.mean(), x_fast.mean()], ["Slow inputs", "Fast inputs"])
ax_e1.tick_params(axis="x", length=0)
ax_e1.set_ylabel("Maximal encoding $R^2_{max}$")

# --- (ii) transformation: the slow and the fast input, each into 5 slow and 5 fast matched outputs
label_mm(fig, 57, ROW_3 - 7, "(ii)", fontweight="normal")
ax_e2 = axes_mm(fig, 67, ROW_3, 57, E_HEIGHT)
groups, x = [], 0.0                             # centre and name of each group of five columns
for number, name in ((INPUT_SLOW, "Slow input"), (INPUT_FAST, "Fast input")):
    first = x
    for cls, _ in CLASSES:
        for k in range(N_E_OUTPUTS):
            ladder(ax_e2, x + k, ("e matched", "{conn}", number, cls, k))
        groups.append((x + (N_E_OUTPUTS - 1) / 2, f"{cls} outputs"))
        x += N_E_OUTPUTS + E2_GAP
    ax_e2.text((first + x - E2_GAP - 1) / 2, -0.19, name, transform=ax_e2.get_xaxis_transform(), ha="center",
               va="top", fontsize=FONT)
    x += E2_GAP
ax_e2.set_xticks([centre for centre, _ in groups], [name for _, name in groups])
ax_e2.tick_params(axis="x", length=0, labelsize=FONT_SMALL)
ax_e2.set_ylabel("Maximal transformation $R^2_{max}$")

# --- the legend of both panels, inside (i): the ranks and the unstructured network
low, high = ax_e1.get_ylim()                    # room on top for the legend
ax_e1.set_ylim(low, high + E_HEADROOM * (high - low))
handles = [Line2D([], [], marker="o", ms=3, color=color, mew=0, ls="none", label=str(R))
           for R, color in zip(RANKS, RANK_COLORS)]
ax_e1.legend(handles=[*handles, E_BAR], title="Connectivity rank $R$", title_fontsize=FONT_TINY, fontsize=FONT_TINY,
             ncol=4, bbox_to_anchor=(0.7, 1.02), loc="upper center", handlelength=1.0, handletextpad=0.4, columnspacing=0.9, labelspacing=0.3,
             borderaxespad=0.1)
low, high = ax_e2.get_ylim()                    # room on top for the legend
ax_e2.set_ylim(low, high + E_HEADROOM * (high - low))
ax_e2.legend(handles=[*handles, E_BAR], title="Connectivity rank $R$", title_fontsize=FONT_TINY, fontsize=FONT_TINY,
             ncol=4, bbox_to_anchor=(0.7, 1.02), loc="upper center", handlelength=1.0, handletextpad=0.4, columnspacing=0.9, labelspacing=0.3,
             borderaxespad=0.1)

ax_e1.text(0.5, 1.02, f"$I_0$ = 1.6 nA, $h$ = 0.4 nA", transform=ax_e1.transAxes, ha="center",
          va="bottom", fontsize=FONT_SMALL)
# --- (iii) optimal coupling of the encoded inputs: rows are inputs, columns the ranks and,
# set apart, the unstructured network
label_mm(fig, 129, ROW_3 - 7, "(iii)", fontweight="normal")
ax_e3 = axes_mm(fig, 145, ROW_3, 23, E_HEIGHT)
ax_e3_bar = axes_mm(fig, 169.5, ROW_3, 1.5, E_HEIGHT)
numbers = [*E_SLOW_INPUTS, *E_FAST_INPUTS]
g_star = np.array([[fit_of(("e encoding", conn, n), "g") for conn in E_CONNS] for n in numbers])
n_ranks, n_slow = len(RANKS), len(E_SLOW_INPUTS)
X_UNSTRUCTURED = n_ranks + 0.6                  # centre of the column of the unstructured network
limits = dict(vmin=np.nanmin(g_star), vmax=np.nanmax(g_star)) if np.isfinite(g_star).any() else {}
limits = dict(vmin=1, vmax=np.nanmax(g_star)) if np.isfinite(g_star).any() else {}               # nA, the range of the colour bar
image = ax_e3.imshow(g_star[:, :n_ranks], cmap=G_STAR_MAP, aspect="auto", interpolation="nearest",
                     extent=(-0.5, n_ranks - 0.5, len(numbers) - 0.5, -0.5), **limits)
ax_e3.imshow(g_star[:, n_ranks:], cmap=G_STAR_MAP, aspect="auto", interpolation="nearest",
             extent=(X_UNSTRUCTURED - 0.5, X_UNSTRUCTURED + 0.5, len(numbers) - 0.5, -0.5), **limits)
ax_e3.axhline(n_slow - 0.5, color="w", lw=1.5)                      # between the slow and the fast inputs
ax_e3.set_xlim(-0.5, X_UNSTRUCTURED + 0.5)
ax_e3.set_ylim(len(numbers) - 0.5, -0.5)
E3_TICKS = [1, 3, 7]                            # the ranks that get a tick label
ax_e3.set_xticks([*(RANKS.index(R) for R in E3_TICKS), X_UNSTRUCTURED], [*map(str, E3_TICKS), "unstr."])
ax_e3.tick_params(axis="x", length=0)
ax_e3.set_yticks([])
for spine in ax_e3.spines.values():
    spine.set_visible(False)
ax_e3.set_xlabel("Connectivity rank $R$", x=0.39)
for first, last, color, name in ((0, n_slow - 1, SLOW, "Slow\ninputs"), (n_slow, len(numbers) - 1, FAST, "Fast\ninputs")):
    ax_e3.plot([-0.8, -1.1, -1.1, -0.8], [first - 0.4, first - 0.4, last + 0.4, last + 0.4], color=color, lw=1.0,
               clip_on=False)                                       # a bracket around the inputs of a class
    ax_e3.text(-1.5, (first + last) / 2, name, ha="right", va="center", fontsize=FONT, linespacing=1.0)
bar = fig.colorbar(image, cax=ax_e3_bar)
bar.set_ticks([1, 2, 3])
bar.set_label("Optimal coupling $g^*$ (nA)")
bar.ax.tick_params(length=1.5)
bar.outline.set_linewidth(0.5)

ax_e3.text(0.5, 1.02, "Input encoding", transform=ax_e3.transAxes, ha="center",
          va="bottom", fontsize=FONT)

save(fig, "main_figure_3")
plt.show()
