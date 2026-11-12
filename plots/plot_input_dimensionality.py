"""Input dimensionality (run_input_dimensionality.sh): encoding and
transformation accuracy versus the measured dimensionality of the input, and
against each other. One point per input; lines are linear fits."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

from common import load, network, decoded, save, report_missing
from snn.inputs import parse_spec

# --- values of the sweep (keep in step with run_input_dimensionality.sh)
NET, CONN, G, I0 = 0, "p0.1", 1.0, 1.8
K, DS, IDS = 5, range(1, 6), range(30)
INPUT = "multifeature:F=4:4:52,A=0.1,k=5,d={d},id={id}"
TARGET = "multifeature:F=4:4:52,A=0.1,k=1,d=1,id=0"
CMAP = plt.cm.plasma

# --- data
rows = []
for d in DS:
    for i in IDS:
        spec = INPUT.format(d=d, id=i)
        dim = load("evoked", {**network(NET, CONN, G, I0), "input": parse_spec(spec)}, "input_pr")
        rows.append((float(dim), decoded(NET, CONN, G, I0, spec), decoded(NET, CONN, G, I0, spec, TARGET)))
dim, enc, trans = np.array(rows).T
ok = np.isfinite(dim) & np.isfinite(enc) & np.isfinite(trans)
dim, enc, trans = dim[ok], enc[ok], trans[ok]

fit_enc, fit_trans = np.polyfit(dim, enc, 1), np.polyfit(dim, trans, 1)
norm = Normalize(dim.min(), dim.max())
d_line = np.linspace(dim.min(), dim.max(), 300)

# --- figure
fig = plt.figure(figsize=(10, 3.8))
grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.3], wspace=0.45, hspace=0.5)
ax_enc, ax_trans = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0])
ax_both = fig.add_subplot(grid[:, 1])

for ax, y, fit, label in ((ax_enc, enc, fit_enc, "Encoding\naccuracy"),
                          (ax_trans, trans, fit_trans, "Transformation\naccuracy")):
    ax.scatter(dim, y, c=dim, cmap=CMAP, norm=norm, s=14, alpha=0.4, lw=0)
    ax.plot(d_line, np.polyval(fit, d_line), color="k", lw=1.5)
    ax.set_ylabel(label)
ax_trans.set_xlabel("Input dimensionality")
ax_enc.tick_params(labelbottom=False)

ax_both.scatter(enc, trans, c=dim, cmap=CMAP, norm=norm, s=14, alpha=0.4, lw=0)
# the two fits traced together as the dimensionality runs from its minimum to its maximum
points = np.column_stack([np.polyval(fit_enc, d_line), np.polyval(fit_trans, d_line)])
ax_both.plot(points[:, 0], points[:, 1], color="k", lw=7, solid_capstyle="round")
segments = np.stack([points[:-1], points[1:]], axis=1)
ax_both.add_collection(LineCollection(segments, colors=CMAP(norm(d_line[:-1])), lw=5))
ax_both.set_xlabel("Encoding accuracy")
ax_both.set_ylabel("Transformation accuracy")
bar = fig.colorbar(plt.cm.ScalarMappable(norm, CMAP), ax=ax_both)
bar.set_label("Input dimensionality")

print(f"encoding = {fit_enc[1]:.3f} + {fit_enc[0]:+.3f} D;  "
      f"transformation = {fit_trans[1]:.3f} + {fit_trans[0]:+.3f} D;  n = {dim.size}")
save(fig, "input_dimensionality")
report_missing()
from common import MISSING
print("\n".join(MISSING))
plt.show()
