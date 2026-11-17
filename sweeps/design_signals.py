"""Design of the input and target signals, written once into sweeps/signals.sh.

    python sweeps/design_signals.py            # design and report, write nothing
    python sweeps/design_signals.py --write    # also write sweeps/signals.sh

Every signal is a sum of sinusoids of 250 ms. All frequencies are distinct
multiples of 4 Hz between 4 and 68 Hz: over the 250 ms window such sinusoids
are mutually uncorrelated and have zero mean. Phases are drawn from a seed id
by the simulation code itself (snn.inputs.make_signal), with separate streams
for inputs and targets, so a set is fully described by its frequencies and id.

Groups (set numbers as used by the sweep scripts):
  1          broadband, 4-52 Hz, all 13 grid frequencies (input dimensionality,
             and the broadband encoding at two amplitudes)
  2, 3, 4    three five-component sets, slow (4-20 Hz), middle (20-36 Hz) and
             fast (44-60 Hz): frequency content at equal power and equal number
             of components
  10-49      40 slow inputs, three components in 4-28 Hz; 10 is the
             transformation input
  50-89      40 fast inputs, three components in 52-68 Hz; 50 is the
             transformation input
  90-109     20 slow targets, 110-129 20 fast targets: |correlation| < 0.3
             with both transformation inputs
  COMBO_n    50 combinations of n = 2, 3, 5 sinusoids with explicit phases and
             amplitudes (component analysis); frequencies drawn with weight 1/f

Within every group of inputs or targets, the pairwise |correlation| of the
signals is kept below a threshold found automatically: the search starts at
0.3 and raises it by 0.05 until the group is full. The thresholds reached are
reported and written into signals.sh. The search is seeded, hence reproducible.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snn.inputs import parse_spec, make_signal      # noqa: E402
from snn.params import t_stim                       # noqa: E402

GRID = np.arange(4, 69, 4)                          # Hz
BANDS = {"slow": GRID[GRID <= 28], "fast": GRID[GRID >= 52]}
BROADBAND_5 = [(4, 8, 12, 16, 20), (20, 24, 28, 32, 36), (44, 48, 52, 56, 60)]   # sets 2, 3, 4
N_INPUTS, N_TARGETS, N_COMBOS = 40, 20, 50
NUMBERS = {"slow input": 10, "fast input": 50, "slow target": 90, "fast target": 110}
MAX_IO = 0.3                # largest |corr| of a target with a transformation input
THETA_START, THETA_STEP = 0.3, 0.05
MAX_TRIES = 20000           # candidate ids per threshold
A_DESIGN = 1.0              # amplitude used for the correlations (they do not depend on it)
SEED = 2026


def signal(freqs, seed, role):
    spec = f"multicomponent:f={','.join(map(str, freqs))},A={A_DESIGN},id={seed}"
    return make_signal(parse_spec(spec), role, t_stim)[:, 0]


def corr(a, b):
    return abs(np.corrcoef(a, b)[0, 1])


def fill(rng, band, role, n, kept, against=()):
    """Add sets of three band frequencies to `kept` [(freqs, id, signal), ...]
    until it has n, keeping |corr| within the group below a threshold raised
    from THETA_START until the group is full, and below MAX_IO with `against`.
    Returns the threshold reached."""
    theta = THETA_START
    while len(kept) < n:
        seed = 0
        while len(kept) < n and seed < MAX_TRIES:
            freqs = tuple(sorted(rng.choice(band, 3, replace=False)))
            if (freqs, seed) not in {(k[0], k[1]) for k in kept}:
                s = signal(freqs, seed, role)
                if (all(corr(s, k[2]) < theta for k in kept)
                        and all(corr(s, a) < MAX_IO for a in against)):
                    kept.append((freqs, seed, s))
            seed += 1
        if len(kept) < n:
            theta = round(theta + THETA_STEP, 2)
    return theta


def design():
    """All groups: {"sets": {name: [(freqs, id), ...]}, "theta": {name: value},
    "combos": {n: [(freqs, phases, amplitudes), ...]}}"""
    rng = np.random.default_rng(SEED)
    sets, theta = {}, {}
    # broadband: fixed
    sets["broadband"] = [(tuple(GRID[GRID <= 52]), 0)] + [(freqs, seed) for seed, freqs in
                                                          enumerate(BROADBAND_5)]
    # transformation inputs, then targets constrained by them, then the other inputs
    drivers = {}
    for band in ("slow", "fast"):
        freqs = tuple(sorted(rng.choice(BANDS[band], 3, replace=False)))
        drivers[band] = [(freqs, 0, signal(freqs, 0, "input"))]
    for band in ("slow", "fast"):
        kept = []
        theta[f"{band} target"] = fill(rng, BANDS[band], "target", N_TARGETS, kept,
                                       against=[d[0][2] for d in drivers.values()])
        sets[f"{band} target"] = [(k[0], k[1]) for k in kept]
    for band in ("slow", "fast"):
        kept = list(drivers[band])
        theta[f"{band} input"] = fill(rng, BANDS[band], "input", N_INPUTS, kept)
        sets[f"{band} input"] = [(k[0], k[1]) for k in kept]
    # component combinations
    weights = 1.0 / GRID
    combos = {}
    for n in (2, 3, 5):
        combos[n] = [(tuple(rng.choice(GRID, n, replace=False, p=weights / weights.sum())),
                      tuple(np.round(rng.uniform(0, 2, n), 1)),
                      tuple(np.round(rng.uniform(0.06, 0.24, n), 3)))
                     for _ in range(N_COMBOS)]
    return {"sets": sets, "theta": theta, "combos": combos}


def report(d):
    for name, items in d["sets"].items():
        role = "target" if "target" in name else "input"
        sig = np.array([signal(f, i, role) for f, i in items])
        c = np.abs(np.corrcoef(sig))
        np.fill_diagonal(c, 0)
        line = f"{name:12s} {len(items):3d} sets, max |corr| within group {c.max():.2f}"
        if name in d["theta"]:
            line += f" (threshold {d['theta'][name]:.2f})"
        if "target" in name:
            drivers = [signal(*d["sets"][f"{b} input"][0], "input") for b in ("slow", "fast")]
            io = max(corr(s, drv) for s in sig for drv in drivers)
            line += f", max |corr| with the transformation inputs {io:.2f}"
        print(line)


def table(prefix, first, items, per_line, fmt):
    """Lines of `per_line` aligned entries prefix[number]=value."""
    cells = [f"{prefix}[{first + i}]={fmt(item)}" for i, item in enumerate(items)]
    width = max(len(c) for c in cells) + 3
    lines = []
    for i in range(0, len(cells), per_line):
        row = cells[i:i + per_line]
        lines.append(";  ".join(c.ljust(width - 3) if k < len(row) - 1 else c
                                for k, c in enumerate(row)).rstrip())
    return lines


def write(d, path):
    lines = ["# Input and target signals, written by sweeps/design_signals.py (seed "
             f"{SEED}); do not edit.", "# SET_F[number] = frequencies (Hz), SET_ID[number] = "
             "seed id of the phases.", "# Pairwise |correlation| thresholds reached: "
             + ", ".join(f"{k} {v:.2f}" for k, v in d["theta"].items()) + "."]
    groups = [("broadband", 1)] + [(name, NUMBERS[name]) for name in NUMBERS]
    for name, first in groups:
        items = d["sets"][name]
        lines.append(f"# {name} sets {first}-{first + len(items) - 1}")
        left = [f"SET_F[{first + i}]={','.join(map(str, f))};" for i, (f, _) in enumerate(items)]
        right = [f"SET_ID[{first + i}]={s}" for i, (_, s) in enumerate(items)]
        w_left = max(len(c) for c in left) + 2
        both = [l.ljust(w_left) + r for l, r in zip(left, right)]
        w_both = max(len(b) for b in both) + 3
        for i in range(0, len(both), 2):
            row = both[i:i + 2]
            lines.append((row[0].ljust(w_both - 3) + ";  " + row[1]) if len(row) == 2 else row[0])
    lines += ["", '# Component analysis: COMBO_n[i] = "frequencies (Hz)|phases (units of pi)|'
              'amplitudes (nA)"', "# with n components; frequencies drawn with weight 1/f, "
              "phases uniform in [0, 2),", "# amplitudes uniform in [0.06, 0.24] nA."]
    for n, items in d["combos"].items():
        lines.append(f"# {n} components")
        lines += table(f"COMBO_{n}", 0, items, 3 if n == 2 else 2,
                       lambda c: '"' + "|".join(" ".join(f"{x:g}" for x in part) for part in c) + '"')
    path.write_text("\n".join(lines) + "\n")
    print(f"written {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write sweeps/signals.sh")
    args = parser.parse_args()
    d = design()
    report(d)
    if args.write:
        write(d, ROOT / "sweeps" / "signals.sh")
