# Recurrent spiking network: simulation and linear readouts

A network of 1000 leaky integrate-and-fire neurons with current-based
exponential synapses is driven by time-varying inputs; linear readouts of its
filtered spike trains reconstruct the input (encoding) or another signal
(transformation). Requires Python 3 with NumPy, SciPy and Matplotlib; bash and
GNU xargs for the sweeps.

The work has three steps, in this order:

1. design the input and target signals, once (`sweeps/design_signals.py`);
2. run the sweeps (`sweeps/run_*.sh`);
3. make the figures (`plots/plot_*.py`).

## Layout

| File | Content |
|---|---|
| `snn/params.py` | constants with units, and the defaults of the command-line arguments |
| `snn/model.py` | seeds, connectivity, input matrix, initial state, integrator |
| `snn/inputs.py` | signal families, the signal spec syntax, participation ratio |
| `snn/readout.py` | spike counts, filtered rates, cross-validated ridge readout |
| `snn/measures.py` | firing rates, ISI CVs, participation ratio over windows |
| `snn/store.py` | file names and saving/loading under `data/` |
| `simulate_spontaneous.py` | spontaneous activity and its measures |
| `simulate_transient.py` | post-transient states of 100 trials |
| `simulate_evoked.py` | spikes evoked by one input, from those states |
| `decode.py` | readout of one target from the spikes of one input |
| `sweeps/design_signals.py` | design of the input and target signals; writes `signals.sh` |
| `sweeps/signals.sh` | the designed frequency sets and component combinations (generated; do not edit) |
| `sweeps/sweep_lib.sh` | coupling values, sweep functions; reads `signals.sh` |
| `sweeps/run_*.sh` | the sweeps, one script per figure and its supplementary figure |
| `plots/common.py` | figure format, reading `data/`, helpers shared by the plot scripts |
| `plots/plot_*.py` | the figures, one script per figure |

`data/`, `figures/` and `logs/` are written by the simulations, the plot
scripts and the sweeps.

## Signals: how `sweeps/signals.sh` is generated

The frequency sets of the multicomponent inputs and targets, and the
combinations of sinusoids of the component analysis, are not written by hand.
They are designed by one script and stored in `sweeps/signals.sh`, which the
sweep scripts (through `sweep_lib.sh`) and the plot scripts both read.

```
python sweeps/design_signals.py            # design and report, write nothing
python sweeps/design_signals.py --write    # also write sweeps/signals.sh
```

- Run it without `--write` first: it prints, for each group of signals, the
  number of sets and the largest pairwise |correlation| within the group.
- `--write` replaces `sweeps/signals.sh`. Never edit that file by hand: the
  next `--write` would overwrite the change, and the file would no longer match
  the design.
- The search is seeded (`SEED` in the script), so the same script always
  writes the same file.
- Every signal is a sum of sinusoids of 250 ms whose frequencies are distinct
  multiples of 4 Hz between 4 and 68 Hz: over the 250-ms window such sinusoids
  are mutually uncorrelated and have zero mean. The phases are not stored; the
  simulation draws them from the seed id of the set, with separate streams for
  inputs and targets, so a set is fully described by its frequencies and its
  id (`SET_F[number]`, `SET_ID[number]`).
- Within every group the pairwise |correlation| is kept below a threshold that
  starts at 0.3 and is raised by 0.05 until the group is full; the thresholds
  reached are printed and written into the header of `signals.sh`. Targets are
  also kept below 0.3 with both transformation inputs.
- Regenerating `signals.sh` with other settings changes the frequencies and
  ids of the sets: every sweep and figure that uses them must then be run
  again, in a fresh `data/` directory.

| Set numbers | Group |
|---|---|
| 1 | broadband, 4-52 Hz, all 13 grid frequencies |
| 2, 3, 4 | five-component sets: slow (4-20 Hz), middle (20-36 Hz), fast (44-60 Hz) |
| 10-49 | slow inputs, three components in 4-28 Hz; 10 is the transformation input |
| 50-89 | fast inputs, three components in 52-68 Hz; 50 is the transformation input |
| 90-109 | slow targets |
| 110-129 | fast targets |
| `COMBO_2`, `COMBO_3`, `COMBO_5` | 50 combinations each of 2, 3 and 5 sinusoids with explicit phases and amplitudes |

## One call, one file

Each Python call handles one parameter combination and writes one `.npz` file
under `data/`. The entry points are run from the top-level folder; the sweep
scripts can be started from anywhere. A call does nothing if its file exists, so an interrupted sweep
can be restarted. Every argument has a default (`--help` lists them).

```
python simulate_spontaneous.py --net 0 --conn p0.1 --g 1 --I0 1.6 \
       --pr_windows 500 1000 10000 --pr_bins 2 10 --save_spikes
python simulate_transient.py --net 0 --conn rank5 --g 1 --I0 1.6
python simulate_evoked.py    --net 0 --conn rank5 --g 1 --I0 1.6 --input multicomponent:f=20,24,28,A=0.25,id=34
python decode.py             --net 0 --conn rank5 --g 1 --I0 1.6 --input multicomponent:f=20,24,28,A=0.25,id=34 \
                             --target multicomponent:f=4,8,16,A=0.25,id=0
```

`--conn pP` is unstructured connectivity with connection probability P,
`--conn rankR` structured connectivity of rank R. `simulate_evoked.py` needs
the file of `simulate_transient.py` for the same network, and `decode.py` the
file of `simulate_evoked.py` for the same network and input; a missing file is
reported by name.

### Signal specs

`--input` and `--target` use the same syntax, `family:key=value,...`:

| Spec | Signal |
|---|---|
| `sinusoid:f=12,A=0.25,phase=0.5` | one sinusoid; phase in units of π, default 0 |
| `multicomponent:f=20,24,28,A=0.25,id=34` | sum of sinusoids, phases drawn from the id |
| `multicomponent:f=20,24,28,phase=0.3,1.1,0.7,A=0.25` | the same with explicit phases |
| `multicomponent:f=20,28,phase=0.3,0.7,A=0.1,0.25` | one amplitude per component |
| `multifeature:F=4:4:52,A=0.1,k=5,d=3,id=7` | k features of nominal dimensionality d |
| `none` | no signal (unstimulated activity) |

Frequencies are in Hz and amplitudes in nA. A value can be a list (`4,8,12`) or
a range `first:step:last`; the order of the keys does not matter.

A target identical to the input is the input signal itself (encoding). Any
other target is generated from its spec, and an `id` in it is an output id:
input id n and output id n give different phases. The control is
`--input none --target sinusoid:f=...`.

### File names and contents

Files are stored as `data/<kind>/<connectivity>/<name>.npz`. Names are built by
`store.key_from_params`, for example
`data/evoked/p0.1/evoked__net=0__conn=p0.1__g=1__I0=1.6__input=sinusoid_A=0.3_f=4_phase=0.npz`.

| File | Name contains | Arrays |
|---|---|---|
| `spontaneous` | network and all other arguments | `rates` (Hz), `cv` (NaN below 10 spikes), `pr` per window, `pr_windows`; with `--pr_bins`: `pr_counts` (bins × windows), `pr_bins`; with `--save_spikes`: `times`, `neurons` |
| `transient` | network | `v`, `refrac` (steps), `I`, `spiked`, `t`, one row per trial |
| `evoked` | network, input | `times` (ms from stimulus onset), `neurons`, `trials`, `signal`, `duration`, `n_trials`; with `--save_pr`: `input_pr`, `rate_pr_trials`, `rate_pr_mean`, `rate_pr_sd` |
| `decoded` | network, input, target | `r2_mean`, `r2_sd` (over the 20 folds), `r2_folds`, `lam` |

`--n_trials`, `--transient` of `simulate_transient.py` and `--duration` of
`simulate_evoked.py` are stored in the files but are not part of their names:
use a fresh `data/` directory when changing them. The same holds for
`--save_spikes` and `--save_pr`, which do not rewrite an existing file.

## Sweeps

Each script in `sweeps/` produces the data of one figure and of its
supplementary figure. A script sets the
arrays `NETS`, `CONNS`, `GS`, `I0S` (and `INPUTS`, `TARGETS`) and then calls
functions of `sweeps/sweep_lib.sh`, each of which runs one job per combination,
`NUM_PARALLEL` at a time. The arrays stay set until they are assigned again, so
one set of arrays can serve several calls. g = 0 is skipped for structured
connectivity. In `TARGETS`, `same` stands for the input.

Only what is plotted is simulated: the blocks of the sweep scripts are kept in
step with the plot scripts, and a simulation that no figure uses is removed
from the sweeps.

| Function | Runs, for every network | Needs |
|---|---|---|
| `sweep_spontaneous [options]` | `simulate_spontaneous.py` | |
| `sweep_transients` | `simulate_transient.py` | |
| `sweep_evoked [options]` | `simulate_evoked.py` for every input | transients |
| `sweep_decode` | `decode.py` for every input and target | evoked spikes |
| `sweep_evoked_decode` | one job per input: simulate, decode every target, delete the spikes | transients |

There is no separate script for the transients: each script calls
`sweep_transients` before its first evoked sweep, with the same arrays. It
ignores `INPUTS` and `TARGETS`, and finished files are skipped.

| Script | Content |
|---|---|
| `run_spontaneous_activity.sh` | rates, CVs and dimensionality of spontaneous activity |
| `run_frequency_response_profile.sh` | encoding of single sinusoids, 4-160 Hz; spikes are not kept |
| `run_input_timescales.sh` | encoding of broadband, slow and fast inputs; transformation |
| `run_input_dimensionality.sh` | multi-feature inputs of controlled dimensionality |

```
./sweeps/run_frequency_response_profile.sh
DRY_RUN=1 ./sweeps/run_input_timescales.sh      # print the command lines only
PYTHON=python3 ./sweeps/run_input_timescales.sh # choose the interpreter
```

A typical group of calls:

```
NETS=(0 1 2 3 4)
CONNS=(p0.1)
GS=("${G18[@]}")
I0S=(1.6)
mapfile -t INPUTS < <(set_specs 0.5 {10..49})
TARGETS=(same)
NUM_PARALLEL=60
sweep_transients
sweep_evoked
NUM_PARALLEL=15
sweep_decode
```

`NUM_PARALLEL` times the number of threads (`OMP_NUM_THREADS`, 1 in the
scripts) should not exceed the available cores. If jobs fail, the script goes
on to the next sweep; running it again redoes only the missing files.
Everything a sweep prints also goes to `logs/<script name>.log`, where a
failed job appears as a line starting with `FAILED`.

`sweep_lib.sh` holds the coupling lists `G18` and `G16` and reads the frequency
sets (`SET_F[number]`, `SET_ID[number]`) and the component combinations from
`signals.sh` (see "Signals" above). `set_specs A number...`
prints the multicomponent spec of each set, and `component_specs` the specs of
a sum of sinusoids and of each of its components.

## Figures

```
python plots/plot_spontaneous.py
```

| Script | Figure | Reads the data of |
|---|---|---|
| `plot_spontaneous.py` | spontaneous activity, main figure | `run_spontaneous_activity.sh` |
| `plot_spontaneous_supp.py` | its supplementary figure | `run_spontaneous_activity.sh` |
| `plot_frequency_response_profile.py` | frequency response, main figure | `run_frequency_response_profile.sh` |
| `plot_frequency_response_profile_supp.py` | its supplementary figure | `run_frequency_response_profile.sh` |
| `plot_input_dimensionality.py` | input dimensionality, main figure | `run_input_dimensionality.sh` |
| `plot_input_dimensionality_supp.py` | its supplementary figure | `run_input_dimensionality.sh` |

Each script can be run from anywhere and saves a PDF and an SVG in `figures/`;
the file name is the argument of `save(...)` in its last lines.

- Format. The figures follow the Nature Neuroscience artwork guide: 180 mm
  wide, sans-serif text between 5 and 7 pt kept as editable text, vector
  output. This is set once in `plots/common.py`. A script prints the size of
  the saved figure and any text outside 5 to 7 pt. The figures use Arial if it
  is installed; otherwise `common.py` prints a warning and uses another
  sans-serif font.
- Missing data. A plot script does not stop for a missing file: it draws what
  it has and prints the name of every file it did not find.
- Values of the sweep. Each script lists near its top the networks, couplings
  and inputs it reads; they must be kept in step with the sweep script.
- No coupling. At g = 0 the connectivity plays no role, and g = 0 is simulated
  only for the unstructured network p = 0.1; the plot scripts use those files
  as the g = 0 point of every other connectivity.
- Panels have fixed places. Every axes is created by
  `axes_mm(fig, left, top, width, height)`, in mm from the top left corner of
  the figure, so one panel is moved or resized without changing the others.
- Schematics. Network drawings are added by hand afterwards; the scripts leave
  their space empty and print only the text.
- Blocks. The newer scripts are divided by `# %%` lines into SETTINGS, DATA
  (reads `data/` once into the dictionary `D`) and PLOT (draws from `D` only).
  As a script they run top to bottom; in Jupyter the DATA cell is run once and
  the PLOT cell after every change of the layout.
- Plot scripts do not write into `data/`. Some compute something on every run
  instead:
  - `plot_spontaneous.py` and `plot_spontaneous_supp.py` simulate the short
    spike trains of their example panels, because the spontaneous sweep does
    not keep spikes;
  - `plot_frequency_response_profile.py` simulates the trials of its example
    reconstruction from the saved transient states, because that sweep deletes
    its spikes (`SIMULATE_EXAMPLE = False` skips it);
  - `plot_input_dimensionality.py` trains the readouts of its example from the
    kept spikes of one input (`READ_EXAMPLE = False` skips it);
  - `plot_input_dimensionality_supp.py` reads the kept spikes of every input
    of the main sweep and computes the neuron measures from them, in
    `N_WORKERS` processes.

## Method notes

- Randomness comes only from `model.make_rng(role, id)`: network id for the
  connectivity and the input matrix, input id and output id for phases,
  network id and trial id for the initial state, network id for the
  cross-validation folds. There is
  no noise; trials differ only in their initial state.
- Readout: ridge regression on the rates plus a column of ones, with the
  penalty on all columns. λ is chosen once on all trials by 5-fold
  cross-validation over trials with an iteratively refined grid; R² is then
  measured by 20-fold cross-validation over trials on the held-out
  (trial, time) samples, per output dimension and averaged over dimensions.
- Participation ratio: (Σλ)² / Σλ² with λ the squared singular values of the
  centered matrix. For multi-feature inputs d is nominal; the measured value is
  saved by `--save_pr`.

## Cost per call (one thread)

| Call | Time | Memory | File |
|---|---|---|---|
| `simulate_spontaneous.py`, one 10-s window | 17 s | 2.5 GB | small |
| `simulate_spontaneous.py`, 7 windows and 4 bins | 38 s | 2.6 GB | small |
| `simulate_transient.py` | 23 s | 0.1 GB | 1.6 MB |
| `simulate_evoked.py` | 7 s (60 s with `--save_pr`) | 0.2 GB | 2–3 MB |
| `decode.py` | 15–18 s | 1.2 GB | small |