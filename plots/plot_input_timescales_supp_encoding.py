"""Supplementary Figure 3: encoding of inputs of different timescales (supplement of main Fig. 3b, c).

a      Encoding of a sum of sinusoids predicted from its components: (i) one combination, each
       component alone and their sum, with what the readout produces; (ii),(iii) predicted
       against measured accuracy of all combinations at two couplings.
b      The slow and the fast band of main Fig. 3b: (i) at four input amplitudes; (ii) the slow
       band at three background currents and two amplitudes.
c      How the optimal coupling g* and the maximal accuracy are obtained: accuracy averaged
       across networks, its double-exponential fit, and the two numbers.
d      The slow and fast inputs of main Fig. 3c: (i) their accuracy curves; (ii) optimal coupling
       and maximal accuracy at a second input amplitude.

The script reads data/decoded (panel a: the component analysis of
sweeps/run_frequency_response_profile.sh; the rest: sweeps/run_input_timescales.sh), plots, and
prints every data file that was missing. With READ_EXAMPLE = True it also reconstructs the
example of panel a(i): the spikes of the component analysis are not kept, so its trials are
simulated again from the saved transient states, on N_WORKERS processes. Nothing is saved in data/.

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
FIT_EXAMPLES = (10, 50)                         # c: one slow and one fast input
DASHED = (0, (3, 1.5))
# --- panel a: the component analysis (one network, four couplings)
COMPONENT_NET, COMPONENT_GS = 0, [0, 0.1, 1.2, 5]
G_PREDICTION = [1.2, 5]                         # nA: the couplings of a(ii) and a(iii)
EXAMPLE_COMBINATION = (3, 0)                    # a(i): number of components, index in COMBO_3
EXAMPLE_G = 1.2                                 # nA
READ_EXAMPLE = False                            # True: also draw what the readout produces in a(i) (simulates)
COLORS_N = {2: "#1b9e77", 3: "#7570b3", 5: "#e7298a"}
MARKERS_N = {2: "o", 3: "s", 5: "^"}
RECONSTRUCTION = "#d95f02"
# --- panel b: set number and colour map of the two bands, their amplitudes (nA); the background
# currents (nA) of set I0_SET at two amplitudes (nA)
BANDS = [(2, plt.cm.Blues), (4, plt.cm.Reds)]
BAND_AMPLITUDES = [0.1, 0.2, 0.3, 0.4]
I0S, I0_SET, I0_AMPLITUDES = [1.6, 1.8, 2.0], 2, (0.1, 0.3)
GREY = "0.45"


def job(input_spec, target_spec=None, conn=UNSTRUCTURED, I0_job=I0, gs=GS, nets=NETS):
    """One accuracy curve to read; the defaults are those of the main sweep."""
    return curve_job(input_spec, target_spec, conn, I0_job, gs, nets)


def shades(cmap, n):
    return [cmap(v) for v in np.linspace(0.35, 0.95, n)]


# %% DATA: everything the figure shows goes into D. Run once
D = {}
jobs = {}
# --- a: every component alone and every sum, at the four couplings of the component analysis
D["combinations"] = combinations()
for n, combos in D["combinations"].items():
    for k, combo in enumerate(combos):
        alone, total = component_specs(combo)
        for c, spec in enumerate(alone):
            jobs["component", n, k, c] = job(spec, gs=COMPONENT_GS, nets=[COMPONENT_NET])
        jobs["sum", n, k] = job(total, gs=COMPONENT_GS, nets=[COMPONENT_NET])
# --- b: the bands
for number, _ in BANDS:
    for A in BAND_AMPLITUDES:
        jobs["band", number, A] = job(set_spec(number, A))
for current in I0S:
    for A in I0_AMPLITUDES:
        jobs["current", current, A] = job(set_spec(I0_SET, A), I0_job=current)
# --- c, d: encoding of the slow and fast inputs at the two amplitudes
for number in [*SLOW_INPUTS, *FAST_INPUTS]:
    jobs["encoding", A_SETS, number] = job(set_spec(number, A_SETS))
for number in [*SECOND_SLOW, *SECOND_FAST]:
    jobs["encoding", A_SECOND, number] = job(set_spec(number, A_SECOND))
print(f"reading {len(jobs)} accuracy curves with {N_WORKERS} process(es)", flush=True)
D["curves"] = read_curves(jobs, N_WORKERS)
to_fit = {name: values for name, values in D["curves"].items() if name[0] == "encoding"}
print(f"fitting {len(to_fit)} curves", flush=True)
D["fits"] = fit_curves(to_fit, GS, N_WORKERS)

# --- a(ii),(iii): predicted and measured accuracy of every sum, per coupling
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
        print(f"panel a, g = {g:g} nA: n = {ok.sum()} combinations, measured - predicted = "
              f"{error.mean():+.3f} +- {error.std():.3f} (mean +- s.d.), r = {np.corrcoef(values[ok, 1], values[ok, 2])[0, 1]:.3f}")

# --- a(i): the example combination: signals, accuracies, and (optionally) what the readout produces
n, k = EXAMPLE_COMBINATION
combo = D["combinations"][n][k]
alone, total = component_specs(combo)
j = COMPONENT_GS.index(EXAMPLE_G)
D["example"] = {"names": [f"{float(f):g} Hz" for f in combo[0]] + ["sum"],
                "signals": [make_signal(parse_spec(spec), "input", t_stim)[:, 0] for spec in alone + [total]],
                "r2": [D["curves"]["component", n, k, c][0, j] for c in range(n)] + [D["curves"]["sum", n, k][0, j]],
                "outputs": [None] * (n + 1)}
D["example"]["predicted"] = predicted_accuracy(combo[2], D["example"]["r2"][:n])
if READ_EXAMPLE:
    print("panel a(i): reconstructing the example (simulates its trials; nothing is saved)", flush=True)
    for c, spec in enumerate(alone + [total]):
        result = readout_example(COMPONENT_NET, UNSTRUCTURED, EXAMPLE_G, I0, spec, workers=N_WORKERS)
        if result is not None:
            D["example"]["outputs"][c] = result["outputs"][0]

report_missing()
missing_summary()


# %% PLOT: draws from D only; run this block again after every change of the layout
# =============================================================================
# FIGURE: 180 mm wide, 100 mm high; all positions below in mm from the top left
# =============================================================================
fig = figure("double", 100, layout="none")
G = np.array(GS)
G_FINE = np.linspace(G.min(), G.max(), 400)
H = 26.0                                        # mm: height of the panels
ROWS = [11.0, 59.0]                             # mm: top of the two rows
t = np.arange(len(D["example"]["signals"][0])) * dt


def mean_curve(name):
    """Accuracy averaged across networks, (gs,); NaN where no file was found."""
    per_net = D["curves"][name]
    return np.array([np.nanmean(column) if np.isfinite(column).any() else np.nan for column in per_net.T])


def g_axis(ax, ylabel=True, title=None):
    ax.set_xlabel("Coupling strength $g$ (nA)")
    if ylabel:
        ax.set_ylabel("Encoding accuracy $R^2$")
    if title:
        ax.set_title(title, fontsize=FONT_SMALL, pad=3)


# =============================================================================
# PANEL a(i): one combination: each component alone and their sum, with its accuracy
# (black: the signal; orange: what the readout produces, with READ_EXAMPLE)
# =============================================================================
label_mm(fig, 3, ROWS[0] - 9, r"$\mathbf{a}$(i)", fontweight="normal")
example_data = D["example"]
limit = 1.1 * np.abs(example_data["signals"][-1]).max()
STEP = 30.0 / len(example_data["names"])        # mm between the traces
for row, (name, signal, r2, output) in enumerate(zip(example_data["names"], example_data["signals"],
                                                     example_data["r2"], example_data["outputs"])):
    ax = axes_mm(fig, 16, ROWS[0] - 3 + STEP * row, 22, 0.85 * STEP)
    ax.plot(t, signal, color="k", lw=0.7)
    if output is not None:
        ax.plot(t, output, color=RECONSTRUCTION, lw=0.5)
    ax.set_ylim(-limit, limit)
    ax.axis("off")
    text_mm(fig, 14.5, ROWS[0] - 3 + STEP * (row + 0.2), name, ha="right", fontsize=FONT_SMALL)
    text_mm(fig, 39.5, ROWS[0] - 3 + STEP * (row + 0.2), f"$R^2$ = {r2:.2f}", fontsize=FONT_TINY)
text_mm(fig, 39.5, ROWS[0] - 3 + STEP * (len(example_data["names"]) - 0.45),
        rf"predicted $\hat{{R}}^2$ = {example_data['predicted']:.2f}", fontsize=FONT_TINY, color="crimson")
text_mm(fig, 27, ROWS[0] - 7.5, f"$g$ = {EXAMPLE_G:g} nA", ha="center", fontsize=FONT_SMALL)

# =============================================================================
# PANELS a(ii),(iii): predicted against measured accuracy of every combination, one coupling each
# =============================================================================
for left, x_label, g, name in ((66, 55, G_PREDICTION[0], "(ii)"), (104, 93, G_PREDICTION[1], "(iii)")):
    label_mm(fig, x_label, ROWS[0] - 9, name, fontweight="normal")
    ax = axes_mm(fig, left, ROWS[0], H, H)
    for n in sorted(COLORS_N):
        points = np.array([(p, m) for count, p, m in D["prediction"][g] if count == n])
        ax.scatter(points[:, 0], points[:, 1], s=7, marker=MARKERS_N[n], color=COLORS_N[n], lw=0, label=str(n))
    low, high = ax.get_xlim()
    ax.plot([low, high], [low, high], color=GREY, lw=0.6, ls="--", zorder=0)
    ax.set_xlabel(r"Predicted $\hat{R}^2$")
    ax.set_title(f"$g$ = {g:g} nA", fontsize=FONT, pad=3)
    if name == "(ii)":
        ax.set_ylabel("Measured $R^2$ of the sum")
        ax.legend(title="Components", fontsize=FONT_TINY, title_fontsize=FONT_TINY, loc="upper left",
                  handletextpad=0.1, borderaxespad=0.1)

# =============================================================================
# PANEL b: the two bands of main Fig. 3b. (i) four input amplitudes (colour: input, shade:
# amplitude); (ii) background current (shade), slow band at two amplitudes (solid, dashed)
# =============================================================================
label_mm(fig, 3, ROWS[1] - 7, r"$\mathbf{b}$(i)", fontweight="normal")
label_mm(fig, 47, ROWS[1] - 7, "(ii)", fontweight="normal")
ax_b1 = axes_mm(fig, 14, ROWS[1], 28, H)
for column, (number, cmap) in enumerate(BANDS):
    for row, (A, shade) in enumerate(zip(BAND_AMPLITUDES, shades(cmap, len(BAND_AMPLITUDES)))):
        ax_b1.plot(G, mean_curve(("band", number, A)), color=shade, lw=0.9, label=f"{A:g}" if column == 0 else None)
g_axis(ax_b1, title="Input amplitude")
ax_b1.legend(title="$h$ (nA)", fontsize=FONT_TINY, title_fontsize=FONT_TINY, loc="best", handlelength=1.0,
             labelspacing=0.2)

ax_b2 = axes_mm(fig, 58, ROWS[1], 28, H)
for current, shade in zip(I0S, shades(plt.cm.Blues, len(I0S))):
    ax_b2.plot(G, mean_curve(("current", current, I0_AMPLITUDES[0])), color=shade, lw=0.9, label=f"{current:g}")
    ax_b2.plot(G, mean_curve(("current", current, I0_AMPLITUDES[1])), color=shade, lw=0.9, ls=DASHED)
g_axis(ax_b2, ylabel=False, title="Background current")
legend = ax_b2.legend(title="$I_0$ (nA)", fontsize=FONT_TINY, title_fontsize=FONT_TINY, loc="upper right",
                      handlelength=1.0, labelspacing=0.2)
ax_b2.add_artist(legend)
handles = [plt.Line2D([], [], color="k", lw=0.9, ls=ls) for ls in ("-", DASHED)]
ax_b2.legend(handles, [f"$h$ = {I0_AMPLITUDES[0]:g} nA", f"{I0_AMPLITUDES[1]:g} nA"], fontsize=FONT_TINY,
             loc="lower right", handlelength=2.0, labelspacing=0.2)

# =============================================================================
# PANEL c: the fit that gives g* and the maximal accuracy, for one slow and one fast input
# =============================================================================
label_mm(fig, 91, ROWS[1] - 7, "c")
ax_c = axes_mm(fig, 102, ROWS[1], 28, H)
for number, color in zip(FIT_EXAMPLES, (SLOW, FAST)):
    result = D["fits"]["encoding", A_SETS, number]
    ax_c.plot(G, result["mean"], "o", ms=2.5, color=color, mew=0, alpha=0.8)
    if np.isfinite(result["g"]):
        ax_c.plot(G_FINE, double_exponential(G_FINE, *result["params"]), color=color, lw=0.9)
        ax_c.plot(result["g"], result["r2"], "o", ms=3.5, mfc="w", mec=color, mew=0.8, zorder=5)
        ax_c.axvline(result["g"], ymax=0.0, color=color)            # keeps the limits free
        ax_c.annotate("", xy=(result["g"], 0), xycoords=("data", "axes fraction"), xytext=(result["g"], result["r2"]),
                      textcoords="data", arrowprops=dict(arrowstyle="-", color=color, lw=0.5, ls="--"))
ax_c.plot([], [], "o", ms=2.5, color="k", ls="none", label="mean over networks")
ax_c.plot([], [], color="k", lw=0.9, label="fit")
ax_c.plot([], [], "o", ms=3.5, mfc="w", mec="k", mew=0.8, ls="none", label="$g^*$, $R^2_{max}$")
ax_c.legend(fontsize=FONT_TINY, loc="best", handlelength=1.2)
g_axis(ax_c)

# =============================================================================
# PANEL d: the slow and fast inputs of main Fig. 3c. (i) one curve per input; (ii) optimal
# coupling and maximal accuracy at the second amplitude
# =============================================================================
label_mm(fig, 137, ROWS[0] - 9, r"$\mathbf{d}$(i)", fontweight="normal")
label_mm(fig, 137, ROWS[1] - 7, "(ii)", fontweight="normal")
ax_d1 = axes_mm(fig, 149, ROWS[0], 28, H)
for numbers, color in ((SLOW_INPUTS, SLOW), (FAST_INPUTS, FAST)):
    for number in numbers:
        ax_d1.plot(G, D["fits"]["encoding", A_SETS, number]["mean"], color=color, lw=0.35, alpha=0.45)
g_axis(ax_d1, title=f"{len(SLOW_INPUTS)} slow, {len(FAST_INPUTS)} fast inputs")

ax_d2 = axes_mm(fig, 149, ROWS[1], 28, H)
for name, numbers, color in (("slow inputs", SECOND_SLOW, SLOW), ("fast inputs", SECOND_FAST, FAST)):
    ax_d2.scatter([D["fits"]["encoding", A_SECOND, number]["g"] for number in numbers],
                  [D["fits"]["encoding", A_SECOND, number]["r2"] for number in numbers], s=7, color=color, alpha=0.6,
                  lw=0, label=name)
ax_d2.set_xlabel("Optimal coupling $g^*$ (nA)")
ax_d2.set_ylabel("Maximal encoding $R^2_{max}$")
ax_d2.set_title(f"Input amplitude {A_SECOND:g} nA", fontsize=FONT_SMALL, pad=3)
ax_d2.legend(fontsize=FONT_TINY, loc="best", handletextpad=0.1)

save(fig, "supp_figure_3")
plt.show()
