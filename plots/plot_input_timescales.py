"""Input timescales (run_input_timescales.sh): encoding and transformation of
one-feature inputs versus coupling and connectivity rank. R^2 curves are means
over networks. Optimal couplings and maximal R^2 come from a double-exponential
fit of R^2 versus g (common.fit_peak): the dot is the fit of the mean curve,
error bars the spread of the fits to the single networks."""
import numpy as np
import matplotlib.pyplot as plt

from common import (G_LISTS, SLOW, FAST, set_spec, decoded, curves, peak_stats, band, trace,
                    strip, save, report_missing)

# --- values of the sweep (keep in step with run_input_timescales.sh)
NETS = range(5)
GS = G_LISTS["G18"]
CONN = "p0.1"
I0 = 1.6                                        # nA
A = 0.5                                         # nA, amplitude of the slow and fast sets
BROADBAND = [(2, 0.2, "input 1"), (3, 0.2, "input 2"), (1, 0.1, "input 3"),
             (4, 0.1, "input 4"), (4, 0.3, "input 4, 3× amp")]     # (set, amplitude, label)
SLOW_INPUTS, FAST_INPUTS = range(10, 30), range(30, 50)
SLOW_TARGETS, FAST_TARGETS = range(50, 60), range(70, 80)
TRANSFORMATION_INPUTS = {"slow": 19, "fast": 36}
RANKS = [1, 2, 3, 5, 7, 10]
RANK_INPUTS = {"slow": [13, 16, 19, 22, 26], "fast": [31, 36, 37, 43, 48]}
RANK_TARGETS = {"slow": range(50, 55), "fast": range(70, 75)}
COLOR = {"slow": SLOW, "fast": FAST}
BROADBAND_COLORS = ["#3aa6b9", "#ef8a2f", "#5aa02c", "#8c564b", "#8e5bbd"]


def encoding(conn, gs, spec):
    return curves(NETS, gs, lambda net, g: decoded(net, conn, g, I0, spec))


def transformation(conn, gs, spec, target):
    return curves(NETS, gs, lambda net, g: decoded(net, conn, g, I0, spec, target))


# --- data and fits
print("unstructured networks: encoding")
broadband = [encoding(CONN, GS, set_spec(s, a)) for s, a, _ in BROADBAND]
enc = {kind: [peak_stats(GS, encoding(CONN, GS, set_spec(s, A))) for s in sets]
       for kind, sets in (("slow", SLOW_INPUTS), ("fast", FAST_INPUTS))}
print("unstructured networks: transformation")
trans_curves, trans = {}, {}
for kind, number in TRANSFORMATION_INPUTS.items():
    for out, targets in (("slow", SLOW_TARGETS), ("fast", FAST_TARGETS)):
        rows = [transformation(CONN, GS, set_spec(number, A), set_spec(t, A)) for t in targets]
        trans_curves[kind, out] = rows
        trans[kind, out] = [peak_stats(GS, r) for r in rows]
print("structured networks")
gs_ranks = [g for g in GS if g > 0]
rank_enc = {kind: {s: [peak_stats(gs_ranks, encoding(f"rank{r}", gs_ranks, set_spec(s, A)))
                       for r in RANKS] + [enc[kind][list(sets).index(s)]]      # + unstructured
                   for s in RANK_INPUTS[kind]}
            for kind, sets in (("slow", SLOW_INPUTS), ("fast", FAST_INPUTS))}
rank_trans = {}
for kind, number in TRANSFORMATION_INPUTS.items():
    for out, targets in RANK_TARGETS.items():
        rank_trans[kind, out] = {
            t: [peak_stats(gs_ranks, transformation(f"rank{r}", gs_ranks, set_spec(number, A),
                                                     set_spec(t, A))) for r in RANKS]
               + [trans[kind, out][list((SLOW_TARGETS, FAST_TARGETS)[out == "fast"]).index(t)]]
            for t in targets}


# --- panels
def panel_strip(ax, stats, key, error, xlabel, headroom=0.0):
    """Dots of the slow and fast groups for key "g" or "r2" of peak_stats."""
    groups = [(kind, COLOR[kind], [s[key] for s in stats[kind]],
               [s[key + "_nets"] for s in stats[kind]]) for kind in ("slow", "fast")]
    strip(ax, groups, error, headroom=headroom)
    ax.set_xlabel(xlabel)


def panel_rank(ax, series, ylabel):
    """Maximal R^2 versus rank, one line per input or target, plus the unstructured value.
    series: {kind: {number: [peak_stats per rank, unstructured]}}"""
    x = np.arange(len(RANKS))
    for kind, lines in series.items():
        for number, stats in lines.items():
            mean = np.array([s["r2"] for s in stats])
            sd = np.array([np.nanstd(s["r2_nets"]) for s in stats])
            ax.plot(x, mean[:-1], color=COLOR[kind], lw=1.2)
            ax.fill_between(x, (mean - sd)[:-1], (mean + sd)[:-1], color=COLOR[kind], alpha=0.15, lw=0)
            ax.plot([x[-1], x[-1] + 1.5], [mean[-2], mean[-1]], color=COLOR[kind], ls=":", lw=1)
            ax.plot(x[-1] + 1.5, mean[-1], "o", color=COLOR[kind], ms=4)
    ax.set_xticks(list(x) + [x[-1] + 1.5], [str(r) for r in RANKS] + ["unstr."])
    ax.set_xlabel("Connectivity rank R")
    ax.set_ylabel(ylabel)


fig, axes = plt.subplots(3, 4, figsize=(20, 11), gridspec_kw={"wspace": 0.8, "hspace": 0.45})
(ax_b, ax_c1, ax_c2, ax_f1), (ax_d_slow, ax_e_slow, ax_f2_slow, ax_x1), \
    (ax_d_fast, ax_e_fast, ax_f2_fast, ax_x2) = axes
ax_x1.axis("off")
ax_x2.axis("off")

# b: broadband inputs
for (s, a, label), rows, color in zip(BROADBAND, broadband, BROADBAND_COLORS):
    ax_b.plot(GS, rows.mean(axis=0), color=color, label=label)
for i, ((s, a, label), color) in enumerate(zip(BROADBAND, BROADBAND_COLORS)):
    trace(ax_b, set_spec(s, a), color, 1.08, 0.82 - 0.2 * i, w=0.35, label=label)
ax_b.set_xlabel("Coupling strength g (nA)")
ax_b.set_ylabel("Encoding accuracy R²")
ax_b.set_title("b")

# c: maximal encoding and optimal coupling, slow vs fast
panel_strip(ax_c1, enc, "r2", "sd", "Max encoding R²", headroom=1.0)
ax_c1.set_title("c(i)")
trace(ax_c1, set_spec(TRANSFORMATION_INPUTS["slow"], A), SLOW, 0.05, 0.82, w=0.4, label="slow input")
trace(ax_c1, set_spec(TRANSFORMATION_INPUTS["fast"], A), FAST, 0.55, 0.82, w=0.4, label="fast input")
panel_strip(ax_c2, enc, "g", "sd", "Optimal coupling g* (nA)")
ax_c2.set_title("c(ii)")

# d, e: transformation
for kind, ax_d, ax_e in (("slow", ax_d_slow, ax_e_slow), ("fast", ax_d_fast, ax_e_fast)):
    for out in ("slow", "fast"):
        for rows in trans_curves[kind, out]:
            ax_d.plot(GS, rows.mean(axis=0), color=COLOR[out], lw=1, alpha=0.8)
    ax_d.set_xlabel("Coupling strength g (nA)")
    ax_d.set_ylabel("Transformation R²")
    ax_d.set_title(f"d: {kind} input")
    trace(ax_d, set_spec(TRANSFORMATION_INPUTS[kind], A), "k", 1.08, 0.72, w=0.35, label=f"{kind} input")
    trace(ax_d, set_spec(SLOW_TARGETS[0], A), SLOW, 1.08, 0.42, w=0.35, label="slow output", role="target")
    trace(ax_d, set_spec(FAST_TARGETS[0], A), FAST, 1.08, 0.12, w=0.35, label="fast output", role="target")
    groups = [(f"{out} output", COLOR[out], [s["g"] for s in trans[kind, out]],
               [s["g_nets"] for s in trans[kind, out]]) for out in ("slow", "fast")]
    strip(ax_e, groups, "sd")
    ax_e.set_xlabel("Optimal coupling g* (nA)")
    ax_e.set_title(f"e: {kind} input")

# f: ranks
panel_rank(ax_f1, rank_enc, "Max encoding R²")
ax_f1.set_title("f(i)")
ax_f1.set_ylim(top=ax_f1.get_ylim()[1] * 1.3)
trace(ax_f1, set_spec(RANK_INPUTS["slow"][1], A), SLOW, 0.05, 0.85, w=0.4, label="slow input")
trace(ax_f1, set_spec(RANK_INPUTS["fast"][1], A), FAST, 0.55, 0.85, w=0.4, label="fast input")
for kind, ax in (("slow", ax_f2_slow), ("fast", ax_f2_fast)):
    panel_rank(ax, {out: rank_trans[kind, out] for out in ("slow", "fast")}, "Max transformation R²")
    ax.set_title(f"f(ii): {kind} input")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.3)
    trace(ax, set_spec(SLOW_TARGETS[0], A), SLOW, 0.05, 0.85, w=0.4, label="slow output", role="target")
    trace(ax, set_spec(FAST_TARGETS[0], A), FAST, 0.55, 0.85, w=0.4, label="fast output", role="target")

save(fig, "input_timescales")

# --- c(i) and c(ii) with the three kinds of error bars
fig2, axes2 = plt.subplots(2, 3, figsize=(12, 5), gridspec_kw={"wspace": 0.4, "hspace": 0.5})
for j, error in enumerate((None, "sd", "sem")):
    panel_strip(axes2[0, j], enc, "r2", error, "Max encoding R²")
    panel_strip(axes2[1, j], enc, "g", error, "Optimal coupling g* (nA)")
    axes2[0, j].set_title({None: "no error bar", "sd": "± s.d. over networks",
                           "sem": "± s.e.m. over networks"}[error])
save(fig2, "input_timescales_errorbars")
report_missing()
from common import MISSING
print("\n".join(MISSING))
plt.show()
