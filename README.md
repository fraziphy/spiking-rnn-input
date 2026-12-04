# Recurrent spiking network: simulation and linear readouts

A network of 1000 leaky integrate-and-fire neurons with current-based
exponential synapses is driven by time-varying inputs; linear readouts of its
filtered spike trains reconstruct the input (encoding) or another signal
(transformation). Requires Python 3 with NumPy, SciPy and Matplotlib; bash and
GNU xargs for the sweeps.

The work has three steps, in this order:

1. design the signals, once: `python sweeps/design_signals.py --write` and
   `python sweeps/design_dimensionality.py` (see "Signals" below);
2. run the sweeps (`sweeps/run_*.sh`);
3. make the figures (`plots/plot_*.py`).

The files written by step 1 are in the repository, so step 1 is only needed
after changing a design script.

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
| `decode_outputs.py` | readouts of several outputs from the spikes of one input, read once |
| `sweeps/design_signals.py` | design of the input and target signals and of the outputs of the transformation; writes `signals.sh` and `outputs.tsv` |
| `sweeps/signals.sh` | the designed frequency sets and component combinations (generated; do not edit) |
| `sweeps/outputs.tsv` | the designed outputs of the transformation (generated; do not edit) |
| `sweeps/design_dimensionality.py` | choice of the multi-feature inputs of the dimensionality sweep; writes `dimensionality_inputs.sh` |
| `sweeps/dimensionality_inputs.sh` | the chosen multi-feature inputs (generated; do not edit) |
| `sweeps/sweep_lib.sh` | coupling values, sweep functions; reads `signals.sh` |
| `sweeps/run_*.sh` | the sweeps, one script per figure and its supplementary figure |
| `plots/common.py` | figure format, reading `data/`, helpers shared by the plot scripts |
| `plots/plot_*.py` | the figures, one script per figure |

`data/`, `figures/` and `logs/` are written by the simulations, the plot
scripts and the sweeps.

## Signals: the generated files

No signal is chosen by hand. Two scripts design them from the signals alone,
without any simulation, and write three files that the sweep scripts and the
plot scripts read. Run both before the first sweep, and again only after
changing a design:

```
python sweeps/design_signals.py --write     # sweeps/signals.sh and sweeps/outputs.tsv
python sweeps/design_dimensionality.py      # sweeps/dimensionality_inputs.sh
```

| Written file | Content | Read by |
|---|---|---|
| `sweeps/signals.sh` | frequency sets of the inputs and targets, component combinations | every sweep (through `sweep_lib.sh`), the plot scripts |
| `sweeps/outputs.tsv` | outputs of the transformation of the timescales sweep | `decode_outputs.py`, the plot scripts |
| `sweeps/dimensionality_inputs.sh` | multi-feature inputs of the dimensionality sweep | `run_input_dimensionality.sh`, the plot scripts |

### `sweeps/signals.sh`

The frequency sets of the multicomponent inputs and targets, and the
combinations of sinusoids of the component analysis.

```
python sweeps/design_signals.py            # design and report, write nothing
python sweeps/design_signals.py --write    # also write sweeps/signals.sh and sweeps/outputs.tsv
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

### `sweeps/outputs.tsv`: outputs of the transformation

Written by the same run of `design_signals.py`; it does not change
`signals.sh`. One row per output: kind, set number of the input, correlation
asked for, class (slow or fast), index, measured correlation, signal spec.

An output of three fast frequencies cannot be correlated with a slow input (and
the reverse), so slow and fast outputs are compared at a matched correlation
with the input. The correlation is always measured across the 250 ms of the
two signals.

- Matched outputs, for the inputs 10-14 and 50-54 at the correlations 0.5, 0.7
  and 0.9, 20 slow and 20 fast each. An output is a base plus a new part. The
  base is an ordinary signal with the three frequencies of the input whose
  measured correlation with the input is at least 0.95. The new part has two
  frequencies that the input does not have, slow (4-28 Hz) or fast (52-76 Hz),
  drawn from the four positions that the input leaves free in its own band of
  seven. The two parts are scaled so that the output has the correlation asked
  for and the power of a three-component signal of 0.8 nA.
- The k-th slow and the k-th fast output of an input share their base and the
  positions and phases of their new part: they differ only in the band of the
  new part.
- Ordinary outputs, for the inputs 10 and 50: three-frequency signals with
  nothing added, picked from a pool by their measured correlation with the
  input (0, 0.3, 0.5, 0.7, 0.9 in the band of the input; 0 in the other band).

### `sweeps/dimensionality_inputs.sh`: multi-feature inputs

Written by `sweeps/design_dimensionality.py` (its header describes the
settings). Candidates are the ids 0 to POOL-1 for every nominal d = 1..K. An
input is kept if

1. its dimensionality (participation ratio) is at least 1.5;
2. the mean |correlation| between each target and its features is in
   [0.10, 0.20);
3. it is among the first 60 inputs, by id, of its dimensionality bin (bins of
   width 0.25).

The file lists the inputs as `d:id` pairs: `DIM_MAIN` (840 inputs, 60 per bin
from 1.5 to 5, targets 0 and 1), `DIM_BASE` (210, a subset of `DIM_MAIN`),
`DIM_K3`, `DIM_K7` and `DIM_SET2`, `DIM_SET3`, `DIM_SET4`, `DIM_SET10`,
`DIM_SET50`.

Why a rule: with a fixed number of inputs per nominal d the dimensionality is
unevenly sampled; inputs below 1.5 are nearly aligned copies of one signal,
and their encoding depends on how closely the copies are aligned; and the
spread of the input-target correlation was wider at low dimensionality, which
the band removes.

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
| `sweep_decode_outputs A options` | `decode_outputs.py` for every set number of `INPUT_SETS` at amplitude A | evoked spikes |
| `sweep_evoked_decode` | one job per input: simulate, decode every target, delete the spikes | transients |

`decode.py` reads the spikes of an input for every target. Reading the spikes
and building the matrices of the readout is almost all of that work, so
`decode_outputs.py` reads them once and decodes every output chosen by its
options, each into its own file with its own λ, exactly as `decode.py` would:
`--encoding` (the input itself), `--matched R:N` (the first N slow and N fast
matched outputs at correlation R; `R:N:SETS` only for the listed set numbers)
and `--ordinary`. The number of outputs therefore does not change the number
of jobs.

There is no separate script for the transients: each script calls
`sweep_transients` before its first evoked sweep, with the same arrays. It
ignores `INPUTS` and `TARGETS`, and finished files are skipped.

| Script | Content |
|---|---|
| `run_spontaneous_activity.sh` | rates, CVs and dimensionality of spontaneous activity |
| `run_frequency_response_profile.sh` | encoding of single sinusoids, 4-160 Hz; spikes are not kept |
| `run_input_timescales.sh` | encoding of broadband, slow and fast inputs; transformation into matched outputs; ranks and sparsity |
| `run_input_dimensionality.sh` | the multi-feature inputs of `dimensionality_inputs.sh`; two transformation targets |

`run_input_timescales.sh` has two phases: phase 1 is what the main figure
reads, phase 2 what the two supplementary figures add. Each block names the
panels that read it, sets all of its own variables and runs all of its own
steps, so a block can be commented out or run alone on another machine. A
block marked "uses block X" decodes the spikes of block X: run it on the same
machine, or it simulates the few spikes it needs again.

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

| Script | Saves | Reads the data of |
|---|---|---|
| `plot_spontaneous.py` | `main_figure_1` | `run_spontaneous_activity.sh` |
| `plot_spontaneous_supp.py` | `supp_figure_1` | `run_spontaneous_activity.sh` |
| `plot_frequency_response_profile.py` | `main_figure_2` | `run_frequency_response_profile.sh`, phase 1 |
| `plot_frequency_response_profile_supp.py` | `supp_figure_2` | `run_frequency_response_profile.sh` |
| `plot_input_timescales.py` | `main_figure_3` | `run_input_timescales.sh`, blocks 1.1 to 1.3 |
| `plot_input_timescales_supp_encoding.py` | `supp_figure_3` | `run_input_timescales.sh`; component analysis of `run_frequency_response_profile.sh` |
| `plot_input_timescales_supp_transformation.py` | `supp_figure_4` | `run_input_timescales.sh` |
| `plot_input_dimensionality.py` | `main_figure_4` | `run_input_dimensionality.sh` |
| `plot_input_dimensionality_supp.py` | `supp_figure_5` | `run_input_dimensionality.sh` |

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
- Schematics. The network, the evoked spikes across trials and the arrows are
  drawn by the scripts (`drawing_mm`, `draw_network`, `draw_spikes`,
  `draw_neuron`, `draw_arrow`, `draw_projections` in `common.py`), so the PDF
  needs no editing afterwards.
- Several processes. The scripts that read many files, fit many curves or
  read spikes do so with `N_WORKERS` processes, set at their top
  (`read_curves`, `fit_curves`, `readout_example`, `measure_inputs` in
  `common.py`); the results are the same as with one process.
- Optimal coupling. In Figure 3 and its supplements, the optimal coupling and
  the maximal accuracy of a curve come from the double-exponential fit of the
  accuracy averaged across networks (`fit_double_exponential`). Sparsity
  (block 1.4 of the sweep) is shown in Supplementary Figure 4 only.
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
  - `plot_input_dimensionality.py` and `plot_input_dimensionality_supp.py`
    read the kept spikes of the selected inputs and compute the neuron
    measures from them (`measure_inputs`), in `N_WORKERS` processes;
  - `plot_input_timescales.py` trains the readouts of the examples of its
    panel a from the kept spikes (`READ_EXAMPLES = False` skips it);
  - `plot_input_timescales_supp_encoding.py` simulates the trials of the
    example of its panel c(i) from the saved transient states, because the
    component analysis deletes its spikes; `data/transient` must be on the
    machine that plots (`READ_EXAMPLE = False` skips it).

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
| `decode_outputs.py` | about the time of one `decode.py` call, for all outputs | about the same | one small file per output |

## Use of AI tools

The research questions, the model, the design of the simulations and analyses,
and the interpretation of the results are the authors' own. A large language
model (Claude, Anthropic) was used as a programming aid to make the simulation
and decoding code faster and to assist in writing the plotting scripts. The authors
checked the code and its outputs and take full responsibility for them.
## Citation and licence

Version 1.0 of this code, which produces the figures of the first submitted
version of the manuscript, is archived at Zenodo:
https://doi.org/10.5281/zenodo.24824560

The code is released under the MIT License (see `LICENSE`).
