"""Spontaneous activity (run_spontaneous_activity.sh): firing rate and
dimensionality versus coupling, for the constant currents and for the
connectivity ranks. Lines are means over networks, bands one s.d."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap

from common import G_LISTS, load, network, band, save, report_missing

# --- values of the sweep (keep in step with run_spontaneous_activity.sh)
NETS = range(5)
GS = G_LISTS["G18"]
CONN = "p0.1"
I0S = [1.6, 1.7, 1.8, 1.9, 2.0]                 # nA
RANKS = [1, 2, 3, 5, 10, 20, 50]
I0_RANKS = 2.0                                  # nA, constant current of the rank sweep
OPTIONS = {"transient": 1000.0, "duration": 10000.0, "kernel": 5.0,
           "pr_windows": [10000.0], "pr_bins": []}      # the script's other arguments


def spontaneous(net, conn, g, I0, key):
    value = load("spontaneous", {**network(net, conn, g, I0), **OPTIONS}, key)
    return np.nan if np.isscalar(value) and np.isnan(value) else value


def measures(nets, conn, gs, I0):
    """Mean firing rate (Hz) and dimensionality, arrays (nets, gs)."""
    rate = np.array([[np.mean(spontaneous(net, conn, g, I0, "rates")) for g in gs] for net in nets])
    pr = np.array([[np.ravel(spontaneous(net, conn, g, I0, "pr"))[0] for g in gs] for net in nets])
    return rate, pr


fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
blues = plt.cm.Blues(np.linspace(0.35, 0.95, len(I0S)))

for I0, color in zip(I0S, blues):
    rate, pr = measures(NETS, CONN, GS, I0)
    band(axes[0], GS, rate, color, label=f"$I_0$ = {I0:g} nA")
    band(axes[1], GS, pr, color, label=f"$I_0$ = {I0:g} nA")
axes[0].set_ylabel("Firing rate (Hz)")
axes[1].set_ylabel("Dimensionality of activity")
axes[0].legend(ncol=2)
axes[1].legend()
for ax in axes[:2]:
    ax.text(0.98, 0.03, f"unstr. network ({CONN[0]}={CONN[1:]})", transform=ax.transAxes, ha="right")

greys = plt.cm.Greys(np.linspace(0.3, 1.0, len(RANKS)))
gs_ranks = [g for g in GS if g > 0]
for rank, color in zip(RANKS, greys):
    _, pr = measures(NETS, f"rank{rank}", gs_ranks, I0_RANKS)
    band(axes[2], gs_ranks, pr, color)
_, pr = measures(NETS, CONN, GS, I0_RANKS)
band(axes[2], GS, pr, blues[-1], ls="--", label=f"unstr. network\n$I_0$ = {I0_RANKS:g} nA")
axes[2].legend(loc="lower right")
axes[2].set_ylabel("Dimensionality of activity")
norm = BoundaryNorm(np.arange(len(RANKS) + 1), len(RANKS))
bar = fig.colorbar(plt.cm.ScalarMappable(norm, ListedColormap(greys)), ax=axes[2],
                   ticks=np.arange(len(RANKS)) + 0.5)
bar.set_ticklabels([str(r) for r in RANKS])
bar.set_label("connectivity rank")

for ax in axes:
    ax.set_xlabel("Coupling strength g (nA)")
fig.tight_layout()
save(fig, "spontaneous")
report_missing()
from common import MISSING
print("\n".join(MISSING))
plt.show()
