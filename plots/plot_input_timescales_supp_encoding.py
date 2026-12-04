"""Supplementary Figure 3: encoding of inputs of different timescales (supplement of main Fig. 3b, c).

a      The slow and the fast band of main Fig. 3b: (i) at four input amplitudes; (ii) the slow
       band at three background currents and two amplitudes.
b      How the optimal coupling g* and the maximal accuracy are obtained: accuracy averaged
       across networks, its double-exponential fit, and the two numbers, for the broadband input
       of main Fig. 3b (set 1) at its two amplitudes.
c      Encoding of a sum of sinusoids predicted from its components: (i) one combination, each
       component alone and their sum, with what the readout produces; (ii),(iii) predicted
       against measured accuracy of all combinations at two couplings.
d      The slow and fast inputs of main Fig. 3c: (i) their accuracy curves; (ii) optimal coupling
       and maximal accuracy at a second input amplitude.

The script reads data/decoded (panel c: the component analysis of
sweeps/run_frequency_response_profile.sh; the rest: sweeps/run_input_timescales.sh), plots, and
prints every data file that was missing. With READ_EXAMPLE = True it also reconstructs the
example of panel c(i): the spikes of the component analysis are not kept, so its trials are
simulated again from the saved transient states (data/transient must be on this machine), on
N_WORKERS processes. Nothing is saved in data/.

Run:  python plots/plot_input_timescales_supp_encoding.py   ->  figures/supp_figure_3.pdf and .svg
In Jupyter: run SETTINGS and DATA once, then PLOT after every change of the layout.
"""
# %% SETTINGS
import os

N_WORKERS = 32                                  # processes that read, fit and simulate; 1: no parallel work
if N_WORKERS > 1:                               # one numerical thread per process, as in the sweep
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import (FONT, FONT_SMALL, FONT_TINY, SLOW, FAST, G_LISTS, figure, axes_mm, label_mm, text_mm, set_spec,
                    double_exponential, save, report_missing, curve_job, read_curves, fit_curves, readout_example,
                    missing_summary, combinations, component_specs, predicted_accuracy)
from snn.inputs import parse_spec, make_signal
from snn.params import dt, t_stim

# --- the sweep (sweeps/run_input_timescales.sh)
NETS = range(5)
GS = G_LISTS["G18"]                             # nA
I0 = 1.6                                        # nA
UNSTRUCTURED = "p0.1"
A_SETS = 0.4                                    # nA, amplitude of the slow and fast inputs in the main figure
A_SECOND = 0.7                                  # nA, their second amplitude
SLOW_INPUTS, FAST_INPUTS = range(10, 50), range(50, 90)         # d(i): the inputs of main Fig. 3c
SECOND_SLOW, SECOND_FAST = range(10, 30), range(50, 70)         # d(ii): the inputs run at the second amplitude
SHOW_CENTROIDS = True                           # d(ii): a star at the mean g* and mean R2max of each class
DASHED = (0, (3, 1.5))
GREY = "0.45"
# --- panel a: set number and colour map of the two bands, their amplitudes (nA); the background
# currents (nA) of set I0_SET at two amplitudes (nA)
BANDS = [(2, plt.cm.Blues), (4, plt.cm.Reds)]
BAND_AMPLITUDES = [0.1, 0.2, 0.3, 0.4]
I0S, I0_SET, I0_AMPLITUDES = [1.6, 1.8, 2.0], 2, (0.1, 0.3)
# --- panel b: the fit, shown for the broadband input of main Fig. 3b at its two amplitudes (nA)
FIT_SET, FIT_AMPLITUDES, FIT_COLOR = 1, (0.06, 0.18), "#6a3d9a"
# --- the y limits of panels a(i), a(ii) and b: None: from the data; (low, high): set by hand,
# for example to make room for a legend
YLIM_A1 = None
YLIM_A2 = None
YLIM_B = None
# --- panel c: the component analysis (one network, two couplings)
COMPONENT_NET, COMPONENT_GS = 0, [1.2, 5]
G_PREDICTION = [1.2, 5]                         # nA: the couplings of c(ii) and c(iii)
EXAMPLE_N = 3                                   # c(i): number of components of the example
EXAMPLE_INDEX = 47                            # c(i): index in COMBO_<n>; None: the combination whose sum
                                                # is encoded most accurately at EXAMPLE_G
EXAMPLE_G = 1.2                                 # nA
READ_EXAMPLE = True                             # True: also draw what the readout produces in c(i) (simulates)
COLORS_N = {2: "#1b9e77", 3: "#7570b3", 5: "#e7298a"}
MARKERS_N = {2: "o", 3: "s", 5: "^"}
RECONSTRUCTION = "#d95f02"


def job(input_spec, target_spec=None, conn=UNSTRUCTURED, I0_job=I0, gs=GS, nets=NETS):
    """One accuracy curve to read; the defaults are those of the main sweep."""
    return curve_job(input_spec, target_spec, conn, I0_job, gs, nets)


def shades(cmap, n):
    return [cmap(v) for v in np.linspace(0.35, 0.95, n)]


# %% DATA: everything the figure shows goes into D. Run once
D = {}
jobs = {}
# --- c: every component alone and every sum, at the couplings of the component analysis
D["combinations"] = combinations()
for n, combos in D["combinations"].items():
    for k, combo in enumerate(combos):
        alone, total = component_specs(combo)
        for c, spec in enumerate(alone):
            jobs["component", n, k, c] = job(spec, gs=COMPONENT_GS, nets=[COMPONENT_NET])
        jobs["sum", n, k] = job(total, gs=COMPONENT_GS, nets=[COMPONENT_NET])
# --- a: the bands
for number, _ in BANDS:
    for A in BAND_AMPLITUDES:
        jobs["band", number, A] = job(set_spec(number, A))
for current in I0S:
    for A in I0_AMPLITUDES:
        jobs["current", current, A] = job(set_spec(I0_SET, A), I0_job=current)
# --- b: the input of the fit at its two amplitudes
for A in FIT_AMPLITUDES:
    jobs["fit", A] = job(set_spec(FIT_SET, A))
# --- d: encoding of the slow and fast inputs at the two amplitudes
for number in [*SLOW_INPUTS, *FAST_INPUTS]:
    jobs["encoding", A_SETS, number] = job(set_spec(number, A_SETS))
for number in [*SECOND_SLOW, *SECOND_FAST]:
    jobs["encoding", A_SECOND, number] = job(set_spec(number, A_SECOND))
print(f"reading {len(jobs)} accuracy curves with {N_WORKERS} process(es)", flush=True)
D["curves"] = read_curves(jobs, N_WORKERS)
to_fit = {name: values for name, values in D["curves"].items() if name[0] in ("encoding", "fit")}
print(f"fitting {len(to_fit)} curves", flush=True)
D["fits"] = fit_curves(to_fit, GS, N_WORKERS)

# --- c(ii),(iii): predicted and measured accuracy of every sum, per coupling
D["prediction"] = {}                            # {g: [(number of components, predicted, measured), ...]}
for g in G_PREDICTION:
    j = COMPONENT_GS.index(g)
    D["prediction"][g] = [(n, predicted_accuracy(combo[2], [D["curves"]["component", n, k, c][0, j] for c in range(n)]),
                           D["curves"]["sum", n, k][0, j])
                          for n, combos in D["combinations"].items() for k, combo in enumerate(combos)]
    values = np.array(D["prediction"][g])
    ok = np.isfinite(values[:, 1:]).all(axis=1)
    if ok.sum() > 2:
        error = values[ok, 2] - values[ok, 1]
        print(f"panel c, g = {g:g} nA: n = {ok.sum()} combinations, measured - predicted = "
              f"{error.mean():+.3f} +- {error.std():.3f} (mean +- s.d.), r = {np.corrcoef(values[ok, 1], values[ok, 2])[0, 1]:.3f}")

# --- c(i): the example combination: signals, accuracies, and (optionally) what the readout produces
n, j = EXAMPLE_N, COMPONENT_GS.index(EXAMPLE_G)
k = EXAMPLE_INDEX
if k is None:                                   # the combination whose sum is encoded most accurately
    of_sums = np.array([D["curves"]["sum", n, index][0, j] for index in range(len(D["combinations"][n]))])
    k = int(np.nanargmax(of_sums)) if np.isfinite(of_sums).any() else 0
combo = D["combinations"][n][k]
alone, total = component_specs(combo)
D["example"] = {"names": [f"{float(f):g} Hz" for f in combo[0]] + ["sum"],
                "signals": [make_signal(parse_spec(spec), "input", t_stim)[:, 0] for spec in alone + [total]],
                "r2": [D["curves"]["component", n, k, c][0, j] for c in range(n)] + [D["curves"]["sum", n, k][0, j]],
                "outputs": [None] * (n + 1)}
D["example"]["predicted"] = predicted_accuracy(combo[2], D["example"]["r2"][:n])
print(f"panel c(i): combination {k} of COMBO_{n}, frequencies {', '.join(D['example']['names'][:n])}; "
      f"R2 of the sum = {D['example']['r2'][-1]:.3f}, predicted = {D['example']['predicted']:.3f}")
if READ_EXAMPLE:
    print("panel c(i): reconstructing the example (simulates its trials; nothing is saved)", flush=True)
    for c, spec in enumerate(alone + [total]):
        result = readout_example(COMPONENT_NET, UNSTRUCTURED, EXAMPLE_G, I0, spec, workers=N_WORKERS)
        if result is None:
            print(f"panel c(i): no transient state for {spec}: its reconstruction is not drawn")
        else:
            D["example"]["outputs"][c] = result["outputs"][0]

report_missing()
missing_summary()


# %% PLOT: draws from D only; run this block again after every change of the layout
# =============================================================================
# FIGURE: 180 mm wide, 95 mm high; all positions below in mm from the top left
# =============================================================================
HEIGHT = 95.0
fig = figure("double", HEIGHT, layout="none")
G = np.array(GS)
G_FINE = np.linspace(G.min(), G.max(), 400)
H = 26.0                                        # mm: height of the panels
ROWS = [9.0, 56.0]                              # mm: top of the two rows; the panel letters sit 7 mm above
t = np.arange(len(D["example"]["signals"][0])) * dt


def mean_curve(name):
    """Accuracy averaged across networks, (gs,); NaN where no file was found."""
    per_net = D["curves"][name]
    return np.array([np.nanmean(column) if np.isfinite(column).any() else np.nan for column in per_net.T])


def g_axis(ax, ylabel=True, title=None, ylim=None):
    ax.set_xlabel("Coupling strength $g$ (nA)")
    if ylabel:
        ax.set_ylabel("Encoding accuracy $R^2$")
    if title:
        ax.set_title(title, fontsize=FONT_SMALL, pad=3)
    if ylim is not None:
        ax.set_ylim(ylim)

def trace_mm(left, top, number, color, width=9.0, height=3.5):
    """The signal of one input set as a small trace without frame; position in mm."""
    ax = axes_mm(fig, left, top, width, height)
    signal = make_signal(parse_spec(set_spec(number, 0.1)), "input", t_stim)[:, 0]
    ax.plot(np.arange(len(signal)) * dt, signal, color=color, lw=0.5)
    ax.axis("off")
# =============================================================================
# PANEL a: the two bands of main Fig. 3b. (i) four input amplitudes (colour: input, shade:
# amplitude); (ii) background current (shade), slow band at two amplitudes (solid, dashed)
# =============================================================================
label_mm(fig, 3, ROWS[0] - 7, r"$\mathbf{a}$(i)", fontweight="normal")
label_mm(fig, 47, ROWS[0] - 7, "(ii)", fontweight="normal")
ax_a1 = axes_mm(fig, 14, ROWS[0], 28, H)
for column, (number, cmap) in enumerate(BANDS):
    for row, (A, shade) in enumerate(zip(BAND_AMPLITUDES, shades(cmap, len(BAND_AMPLITUDES)))):
        ax_a1.plot(G, mean_curve(("band", number, A)), color=shade, lw=0.9, label=f"{A:g}" if column == 0 else None)

ax_a1.legend(title="Input amplitude $h$ (nA)", fontsize=FONT_TINY, ncol=4, title_fontsize=FONT_TINY, loc="upper center",
             handlelength=1.0, labelspacing=0.2, columnspacing=0.6)
for column, (number, cmap) in enumerate(BANDS):
    trace_mm(15.0 + 10.0 * column, ROWS[0] - 2.2, number, cmap(0.8))
ax_a1.text(0.5, 1.12, f"unstr. network ($p$ = 0.1), " f"$I_0$ = 1.6 nA", transform=ax_a1.transAxes, ha="center",
          va="bottom", fontsize=FONT_SMALL)
g_axis(ax_a1)

ax_a2 = axes_mm(fig, 58, ROWS[0], 28, H)
for current, shade in zip(I0S, shades(plt.cm.Blues, len(I0S))):
    ax_a2.plot(G, mean_curve(("current", current, I0_AMPLITUDES[0])), color=shade, lw=0.9, label=f"{current:g}")
    ax_a2.plot(G, mean_curve(("current", current, I0_AMPLITUDES[1])), color=shade, lw=0.9, ls=DASHED)
g_axis(ax_a2)
legend = ax_a2.legend(title="Background input $I_0$ (nA)", fontsize=FONT_TINY, ncol=3, title_fontsize=FONT_TINY,
                      loc="upper left", bbox_to_anchor=(0.2, 0.95), borderaxespad=0,
                      handlelength=1.0, labelspacing=0.2, columnspacing=0.6)
ax_a2.add_artist(legend)
ax_a2.legend(handles=[Line2D([], [], color="k", lw=0.9, label=f"{I0_AMPLITUDES[0]:g} nA"),
                      Line2D([], [], color="k", lw=0.9, ls=DASHED, label=f"{I0_AMPLITUDES[1]:g} nA")],
             title="Input amplitude $h$", title_fontsize=FONT_TINY, fontsize=FONT_TINY,
             loc="upper left", bbox_to_anchor=(0.15, 0.3), borderaxespad=0,
             handlelength=2.0, labelspacing=0.2)
trace_mm(59.0, ROWS[0] - 2.2, I0_SET, plt.cm.Blues(0.8))
ax_a2.text(0.5, 1.12, f"unstr. network ($p$ = 0.1)", transform=ax_a2.transAxes, ha="center",
          va="bottom", fontsize=FONT_SMALL)
ax_a1.set_ylim(-0.02, 0.95)
ax_a2.set_ylim(-0.02, 0.95)

# =============================================================================
# PANEL b: the fit that gives g* and the maximal accuracy, for the broadband input of main
# Fig. 3b at its two amplitudes (solid and dashed fit)
# =============================================================================
label_mm(fig, 91, ROWS[0] - 7, "b")
ax_b = axes_mm(fig, 102, ROWS[0], 28, H)
for A, ls in zip(FIT_AMPLITUDES, ("-", DASHED)):
    result = D["fits"]["fit", A]
    ax_b.plot(G, result["mean"], "o", ms=2.5, color=FIT_COLOR, mew=0, alpha=0.8)
    if np.isfinite(result["g"]):
        ax_b.plot(G_FINE, double_exponential(G_FINE, *result["params"]), color=FIT_COLOR, lw=0.9, ls=ls)
        ax_b.plot(result["g"], result["r2"], "o", ms=3.5, mfc="w", mec=FIT_COLOR, mew=0.8, zorder=5)
        # ax_b.annotate("", xy=(result["g"], 0), xycoords=("data", "axes fraction"), xytext=(result["g"], result["r2"]),
        #               textcoords="data", arrowprops=dict(arrowstyle="-", color=FIT_COLOR, lw=0.5, ls=":"))
YLIM_B = (0, 0.46)
g_axis(ax_b, ylim=YLIM_B)
legend = ax_b.legend(handles=[Line2D([], [], marker="o", ms=2.5, color="k", ls="none",
                                     label="mean over 5\nnetwork realizations"),
                              Line2D([], [], marker="o", ms=3.5, mfc="w", mec="k", mew=0.8, ls="none",
                                     label="$g^*$, $R^2_{max}$")],
                     fontsize=FONT_TINY, loc="upper right", bbox_to_anchor=(1.1, 1.03), handlelength=1.2, handletextpad=0.3, borderaxespad=0.1)
ax_b.add_artist(legend)
ax_b.legend(handles=[Line2D([], [], color="k", lw=0.9, label=f"fit, $h$ = {FIT_AMPLITUDES[0]:g} nA"),
                     Line2D([], [], color="k", lw=0.9, ls=DASHED, label=f"fit, $h$ = {FIT_AMPLITUDES[1]:g} nA")],
            fontsize=FONT_TINY, loc="lower right", bbox_to_anchor=(1.05, 0.13), handlelength=1.4, labelspacing=0.2, borderaxespad=0.1)
trace_mm(103.0, ROWS[0] - 2.2, FIT_SET, FIT_COLOR)
ax_b.text(0.5, 1.12, f"unstr. network ($p$ = 0.1)", transform=ax_b.transAxes, ha="center",
          va="bottom", fontsize=FONT_SMALL)

# =============================================================================
# PANEL c(i): one combination: each component alone and their sum, with its accuracy
# (black: the signal; orange: what the readout produces, with READ_EXAMPLE)
# =============================================================================
label_mm(fig, 3, ROWS[1] - 7, r"$\mathbf{c}$(i)", fontweight="normal")
example_data = D["example"]
limit = 1.1 * np.abs(example_data["signals"][-1]).max()
C_TOP = ROWS[1] - 1.0                           # mm: top of the first trace
STEP = 28.0 / len(example_data["names"])        # mm between the traces
for row, (name, signal, r2, output) in enumerate(zip(example_data["names"], example_data["signals"],
                                                     example_data["r2"], example_data["outputs"])):
    ax = axes_mm(fig, 16, C_TOP + STEP * row, 22, 0.85 * STEP)
    ax.plot(t, signal, color="k", lw=0.7)
    if output is not None:
        ax.plot(t, output, color=RECONSTRUCTION, lw=0.5)
    ax.set_ylim(-limit, limit)
    ax.axis("off")
    text_mm(fig, 14.5, C_TOP + STEP * (row + 0.2), name, ha="right", fontsize=FONT_SMALL)
    prefix = "measured " if name == "sum" else ""
    text_mm(fig, 39.5, C_TOP + STEP * (row + 0.2), f"{prefix}$R^2$ = {r2:.2f}", fontsize=FONT_TINY)
text_mm(fig, 39.5, C_TOP + STEP * (len(example_data["names"]) - 0.45),
        rf"predicted $\hat{{R}}^2$ = {example_data['predicted']:.2f}", fontsize=FONT_TINY)

handles = [Line2D([], [], color="k", lw=0.7, label="input")]
if any(output is not None for output in example_data["outputs"]):
    handles.append(Line2D([], [], color=RECONSTRUCTION, lw=0.7, label="decoded"))
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(27 / 180.0, 1 - (C_TOP + 28.5) / HEIGHT), ncol=2,
           fontsize=FONT_TINY, borderaxespad=0, handlelength=1.6, columnspacing=1.5)

ax_c1 = axes_mm(fig, 16, ROWS[1], 22, H)        # invisible: only carries the title of c(i)
ax_c1.axis("off")
ax_c1.text(0.5, 1.02, f"components encoded alone,\nand their sum ($g$ = {EXAMPLE_G:g} nA)", transform=ax_c1.transAxes,
           ha="center", va="bottom", fontsize=FONT_SMALL)
# =============================================================================
# PANELS c(ii),(iii): predicted against measured accuracy of every combination, one coupling each
# =============================================================================
for left, x_label, g, name in ((66, 55, G_PREDICTION[0], "(ii)"), (104, 93, G_PREDICTION[1], "(iii)")):
    label_mm(fig, x_label, ROWS[1] - 7, name, fontweight="normal")
    ax = axes_mm(fig, left, ROWS[1], H, H)
    for n in sorted(COLORS_N):
        points = np.array([(p, m) for count, p, m in D["prediction"][g] if count == n])
        ax.scatter(points[:, 0], points[:, 1], s=7, marker=MARKERS_N[n], color=COLORS_N[n], lw=0, label=str(n))
    low, high = ax.get_xlim()
    ax.plot([low, high], [low, high], color=GREY, lw=0.6, ls="--", zorder=0)
    ax.text(0.5, 1.12, f"$g$ = {g:g} nA", transform=ax.transAxes, ha="center", va="bottom", fontsize=FONT_SMALL)
    ax.set_xlabel(r"Predicted $\hat{R}^2$")
    ax.set_ylabel("Measured $R^2$")
    ax.legend(title="Components", fontsize=FONT_TINY, title_fontsize=FONT_TINY, loc="upper left",
                handletextpad=0.1, borderaxespad=0.1)

# =============================================================================
# PANEL d: the slow and fast inputs of main Fig. 3c. (i) one curve per input; (ii) optimal
# coupling and maximal accuracy at the second amplitude (star: the mean of a class)
# =============================================================================
label_mm(fig, 137, ROWS[0] - 7, r"$\mathbf{d}$(i)", fontweight="normal")
label_mm(fig, 137, ROWS[1] - 7, r"$\mathbf{d}$(ii)", fontweight="normal")
ax_d1 = axes_mm(fig, 149, ROWS[0], 28, H)
for numbers, color in ((SLOW_INPUTS, SLOW), (FAST_INPUTS, FAST)):
    for number in numbers:
        ax_d1.plot(G, D["fits"]["encoding", A_SETS, number]["mean"], color=color, lw=0.35, alpha=0.45)
g_axis(ax_d1)
ax_d1.legend(handles=[Line2D([], [], color=SLOW, lw=0.9, label=f"{len(SLOW_INPUTS)} slow inputs"),
                      Line2D([], [], color=FAST, lw=0.9, label=f"{len(FAST_INPUTS)} fast inputs")],
             fontsize=FONT_TINY, loc="upper right", handlelength=1.2, borderaxespad=0.1)
# --- two slow and two fast inputs in a strip under the curves: in each class the input with
# the fewest and the one with the most zero crossings. D1_EXAMPLES = [10, 23, 50, 77] sets them by hand
D1_EXAMPLES = None
D1_STRIP = 0.22                                 # the y axis is extended below zero by this much
if D1_EXAMPLES is None:
    D1_EXAMPLES = []
    for numbers in (SLOW_INPUTS, FAST_INPUTS):
        crossings = []
        for number in numbers:
            signal = make_signal(parse_spec(set_spec(number, A_SETS)), "input", t_stim)[:, 0]
            crossings.append(np.sum(np.diff(np.sign(signal)) != 0))
        D1_EXAMPLES += [numbers[int(np.argmin(crossings))], numbers[int(np.argmax(crossings))]]
    print("panel d(i): example inputs", D1_EXAMPLES)
ax_d1.set_ylim(-D1_STRIP, ax_d1.get_ylim()[1])
ax_d1.set_yticks([tick for tick in ax_d1.get_yticks() if 0 <= tick <= ax_d1.get_ylim()[1]])
D1_SHIFT = 1.0                                  # mm: moves the traces and their text to the right
for column, number in enumerate(D1_EXAMPLES):
    trace_mm(150.0 + D1_SHIFT + 6.8 * column, ROWS[0] + H - 4.3, number, SLOW if number in SLOW_INPUTS else FAST,
             width=6.0, height=3.5)
text_mm(fig, 156.4 + D1_SHIFT, ROWS[0] + H - 6.8, "two slow inputs", ha="center", fontsize=FONT_TINY)
text_mm(fig, 170.0 + D1_SHIFT, ROWS[0] + H - 6.8, "two fast inputs", ha="center", fontsize=FONT_TINY)

ax_d2 = axes_mm(fig, 149, ROWS[1], 28, H)
for name, numbers, color in (("slow inputs", SECOND_SLOW, SLOW), ("fast inputs", SECOND_FAST, FAST)):
    g_star = np.array([D["fits"]["encoding", A_SECOND, number]["g"] for number in numbers])
    r2_max = np.array([D["fits"]["encoding", A_SECOND, number]["r2"] for number in numbers])
    ax_d2.scatter(g_star, r2_max, s=7, color=color, alpha=0.6, lw=0, label=name)
    if SHOW_CENTROIDS and np.isfinite(g_star).any():                # the centroid of the class
        ax_d2.plot(np.nanmean(g_star), np.nanmean(r2_max), marker="*", ms=9, mfc=color, mec="k", mew=0.6, zorder=6)
if SHOW_CENTROIDS:
    ax_d2.plot([], [], marker="*", ms=6, mfc="0.7", mec="k", mew=0.5, ls="none", label="mean of a class")
ax_d2.set_xlabel("Optimal coupling $g^*$ (nA)")
ax_d2.set_ylabel("Maximal encoding $R^2_{max}$")

ax_d2.legend(fontsize=FONT_TINY, loc="upper center", bbox_to_anchor=(0.74, 0.33), handletextpad=0.1, borderaxespad=0.1, labelspacing=0.3)

ax_d1.text(0.5, 1.12, f"input amplitude $h$ = {A_SETS:g} nA", transform=ax_d1.transAxes, ha="center",
          va="bottom", fontsize=FONT_SMALL)
ax_d2.text(0.5, 1.12, f"input amplitude $h$ = {A_SECOND:g} nA", transform=ax_d2.transAxes, ha="center",
          va="bottom", fontsize=FONT_SMALL)

save(fig, "supp_figure_3")
plt.show()
