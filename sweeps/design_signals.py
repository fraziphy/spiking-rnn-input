"""Design of the input and target signals, written once into sweeps/signals.sh.

    python sweeps/design_signals.py            # design and report, write nothing
    python sweeps/design_signals.py --write    # also write sweeps/signals.sh and sweeps/outputs.tsv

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

Outputs of the transformation (written to sweeps/outputs.tsv, read by decode_outputs.py and by
the plot scripts through common.designed_outputs):
  matched    for the inputs 10-14 and 50-54 and each correlation r of R_MATCHED, 20 slow and 20
             fast outputs whose measured correlation with the input is r. Each output is
             a * base + b * new, where the base is an ordinary signal with the three frequencies
             of the input whose measured correlation with the input is at least BASE_MIN, and
             the new part has two frequencies that the input does not have, slow (4-28 Hz) or
             fast (52-76 Hz). The k-th slow and the k-th fast output share their base and the
             positions and phases of their new part: they differ only in the band of the new part.
             The new part is drawn from four frequencies in either band: those at the positions
             that the input leaves free in its own band of seven.
  ordinary   for the inputs 10 and 50, ordinary three-frequency outputs (nothing added) picked
             from a pool by their measured correlation with the input: R_ORDINARY for the band
             of the input, 0 for the other band; different sets of frequencies are preferred.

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
from snn.model import make_rng                      # noqa: E402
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
# --- outputs of the transformation (sweeps/outputs.tsv)
OUT_BANDS = {"slow": np.arange(4, 29, 4), "fast": np.arange(52, 77, 4)}     # Hz, seven frequencies each
TRANSFORMED = {"slow": range(10, 15), "fast": range(50, 55)}                # set numbers of the inputs
R_MATCHED, N_MATCHED = (0.5, 0.7, 0.9), 20      # correlations with the input; outputs of each class
BASE_MIN = 0.95                                 # smallest measured correlation of a base with the input
A_OUT = 0.8                                     # nA; three components of this amplitude set the power
ORDINARY_INPUTS = (10, 50)
R_ORDINARY, N_ORDINARY = (0.0, 0.3, 0.5, 0.7, 0.9), 5
TOLERANCE, POOL = 0.03, 20000                   # accepted distance from r; candidates per band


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


def input_of(d, number):
    """(band, frequencies, id, signal) of the input with this set number."""
    band = "slow" if number < NUMBERS["fast input"] else "fast"
    freqs, seed = d["sets"][f"{band} input"][number - NUMBERS[f"{band} input"]]
    return band, freqs, seed, signal(freqs, seed, "input")


def explicit(spec):
    return make_signal(parse_spec(spec), "target", t_stim)[:, 0]


def matched_outputs(d, number, r):
    """N_MATCHED pairs (slow output, fast output) of one input at correlation r:
    [(spec_slow, measured r, spec_fast, measured r), ...]."""
    band, freqs, _, x = input_of(d, number)
    used = [int(np.flatnonzero(OUT_BANDS[band] == f)[0]) for f in freqs]
    free = [p for p in range(len(OUT_BANDS[band])) if p not in used]         # four positions
    rng = np.random.default_rng([SEED, number, int(round(100 * r))])
    pairs, seed = [], 0
    while len(pairs) < N_MATCHED:
        seed += 1                                                           # the next base
        phases = make_rng("target", seed).uniform(0.0, 2 * np.pi, len(freqs)) / np.pi
        base = f"multicomponent:f={','.join(map(str, freqs))},phase={','.join(f'{p:.4f}' for p in phases)},A=1"
        c = np.corrcoef(x, explicit(base))[0, 1]
        if c < BASE_MIN:
            continue
        q = (r / c) ** 2                        # share of the power of the output in its base
        a, b = np.sqrt(q) * A_OUT, np.sqrt((1 - q) * 3 / 2) * A_OUT
        positions = sorted(rng.choice(free, 2, replace=False))
        new_phases = np.round(rng.uniform(0, 2, 2), 2)
        row = []
        for name in ("slow", "fast"):
            new = [int(OUT_BANDS[name][p]) for p in positions]
            spec = ("multicomponent:f=" + ",".join(map(str, list(freqs) + new))
                    + ",phase=" + ",".join([f"{p:.4f}" for p in phases] + [f"{p:g}" for p in new_phases])
                    + ",A=" + ",".join([f"{a:.4f}"] * 3 + [f"{b:.4f}"] * 2))
            row += [spec, float(np.corrcoef(x, explicit(spec))[0, 1])]
        pairs.append(tuple(row))
    return pairs


def ordinary_outputs(d, number):
    """Ordinary outputs of one input picked by their measured correlation with it:
    [(class, r, spec, measured r), ...]."""
    band, freqs, _, x = input_of(d, number)
    rows = []
    for name, frequencies in OUT_BANDS.items():
        triplets = [(a, b, c) for i, a in enumerate(frequencies) for j, b in enumerate(frequencies[i + 1:], i + 1)
                    for c in frequencies[j + 1:]]
        pool = []
        for seed in range(POOL // len(triplets)):
            for triplet in triplets:
                spec = f"multicomponent:f={','.join(str(int(f)) for f in triplet)},A={A_OUT:g},id={1000 + seed}"
                pool.append((float(np.corrcoef(x, explicit(spec))[0, 1]), spec))
        if name == band:                        # high correlations need the frequencies of the input itself
            pool += [(float(np.corrcoef(x, explicit(spec))[0, 1]), spec) for spec in
                     (f"multicomponent:f={','.join(map(str, freqs))},A={A_OUT:g},id={seed}" for seed in range(5000, 5000 + POOL))]
        for r in (R_ORDINARY if name == band else (0.0,)):
            close = sorted((round(abs(c - r), 3), spec, c) for c, spec in pool if abs(c - r) <= TOLERANCE)
            chosen, triplets_used = [], set()
            for use_new_triplets in (True, False):          # first one output per set of frequencies, then fill
                for _, spec, c in close:
                    triplet = spec.split(",A=")[0]
                    if len(chosen) < N_ORDINARY and (spec, c) not in chosen and (triplet not in triplets_used or not use_new_triplets):
                        chosen.append((spec, c))
                        triplets_used.add(triplet)
            rows += [(name, r, spec, c) for spec, c in chosen]
    return rows


def design_outputs(d):
    """All designed outputs as rows (kind, input, r, class, index, measured r, spec)."""
    rows = []
    for band in ("slow", "fast"):
        for number in TRANSFORMED[band]:
            for r in R_MATCHED:
                for k, (spec_slow, r_slow, spec_fast, r_fast) in enumerate(matched_outputs(d, number, r)):
                    rows.append(("matched", number, r, "slow", k, r_slow, spec_slow))
                    rows.append(("matched", number, r, "fast", k, r_fast, spec_fast))
    for number in ORDINARY_INPUTS:
        counts = {}
        for name, r, spec, measured in ordinary_outputs(d, number):
            k = counts[name, r] = counts.get((name, r), -1) + 1
            rows.append(("ordinary", number, r, name, k, measured, spec))
    return rows


def report_outputs(rows):
    matched = np.array([abs(row[5] - row[2]) for row in rows if row[0] == "matched"])
    print(f"matched outputs: {matched.size}, largest |measured - asked| correlation {matched.max():.4f}")
    for number in ORDINARY_INPUTS:
        found = {}
        for row in rows:
            if row[0] == "ordinary" and row[1] == number:
                found.setdefault((row[3], row[2]), []).append(row[5])
        print(f"ordinary outputs of input {number}: " + "; ".join(
            f"{name} r={r:g}: {len(v)} (measured {min(v):+.2f} to {max(v):+.2f})" for (name, r), v in sorted(found.items())))


def write_outputs(rows, path):
    lines = [f"# Outputs of the transformation, written by sweeps/design_signals.py (seed {SEED}); do not edit.",
             "# kind\tinput\tr\tclass\tindex\tmeasured_r\tspec"]
    lines += [f"{kind}\t{number}\t{r:g}\t{name}\t{k}\t{measured:.4f}\t{spec}" for kind, number, r, name, k, measured, spec in rows]
    path.write_text("\n".join(lines) + "\n")
    print(f"written {path}")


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
    parser.add_argument("--write", action="store_true", help="write sweeps/signals.sh and sweeps/outputs.tsv")
    args = parser.parse_args()
    d = design()
    report(d)
    outputs = design_outputs(d)
    report_outputs(outputs)
    if args.write:
        write(d, ROOT / "sweeps" / "signals.sh")
        write_outputs(outputs, ROOT / "sweeps" / "outputs.tsv")
