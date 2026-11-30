"""Linear readout of several outputs from the activity evoked by one input, in one pass.

decode.py reads the spikes of an input and decodes one target. Reading the spikes and building
the matrices of the readout is almost all of that work, so this script reads them once and
decodes every requested output from them. Each output gets its own lambda, its own R^2 and its
own file in data/decoded, exactly as decode.py would write it; outputs whose file exists are
skipped, and a job with nothing left to do does not read the spikes.

The outputs are chosen by options:
  --encoding          the input itself
  --matched R:N       the first N slow and N fast matched outputs of this input at correlation R
                      (sweeps/outputs.tsv, written by sweeps/design_signals.py); may be repeated.
                      R:N:SETS applies only if the input is one of SETS (set numbers, commas)
  --ordinary          the ordinary outputs of this input picked by correlation (same file)
  --targets SPEC ...  any other signal specs
--set is the set number of the input in sweeps/signals.sh; it is needed for --matched and
--ordinary. An input without designed outputs simply has none.
"""
import argparse
from pathlib import Path

import numpy as np

from snn import store
from snn.inputs import parse_spec, make_signal
from snn.model import network_arguments, network_params
from snn.params import default_input
from snn.readout import trial_rates, fit_readout_cv

OUTPUTS = Path(__file__).resolve().parent / "sweeps" / "outputs.tsv"


def designed(kind, number, r=None, n=None):
    """Specs of the designed outputs of one input: kind "matched" (correlation r, the first n of
    each class) or "ordinary" (all of them)."""
    specs = []
    for line in OUTPUTS.read_text().splitlines():
        if line.startswith("#"):
            continue
        row_kind, row_input, row_r, _, index, _, spec = line.split("\t")
        if row_kind != kind or int(row_input) != number:
            continue
        if kind == "matched" and (abs(float(row_r) - r) > 1e-9 or int(index) >= n):
            continue
        specs.append(spec)
    return specs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    network_arguments(parser)
    parser.add_argument("--input", default=default_input, help="signal spec, see inputs.py")
    parser.add_argument("--set", type=int, help="set number of the input in sweeps/signals.sh")
    parser.add_argument("--encoding", action="store_true", help="decode the input itself")
    parser.add_argument("--matched", action="append", default=[], metavar="R:N[:SETS]",
                        help="matched outputs at correlation R, the first N of each class; only for the inputs SETS")
    parser.add_argument("--ordinary", action="store_true", help="the ordinary outputs picked by correlation")
    parser.add_argument("--targets", nargs="*", default=[], help="further signal specs")
    parser.add_argument("--delete_spikes", action="store_true", help="remove the evoked file afterwards")
    args = parser.parse_args()
    evoked_params = {**network_params(args), "input": parse_spec(args.input)}

    specs = list(args.targets)
    if (args.matched or args.ordinary) and args.set is None:
        parser.error("--matched and --ordinary need --set")
    for item in args.matched:
        r, n, *sets = item.split(":")
        if not sets or str(args.set) in sets[0].split(","):
            specs += designed("matched", args.set, float(r), int(n))
    if args.ordinary:
        specs += designed("ordinary", args.set)
    targets = ([parse_spec(args.input)] if args.encoding else []) + [parse_spec(spec) for spec in specs]
    missing = [t for t in targets if not store.path("decoded", {**evoked_params, "target": t}).exists()]

    failed = []
    if missing:
        evoked = store.load("evoked", evoked_params)
        signals = [evoked["signal"] if t == evoked_params["input"]
                   else make_signal(t, "target", float(evoked["duration"])) for t in missing]
        r2, lam = fit_readout_cv(trial_rates(evoked), signals, args.net)
        for k, target in enumerate(missing):
            if not np.all(r2[k] > -1):          # the check of decode.py: such an output is not saved
                failed.append(f"implausible fold R^2 {r2[k].min():.3g}")
                continue
            store.save("decoded", {**evoked_params, "target": target}, r2_mean=r2[k].mean(), r2_sd=r2[k].std(),
                       r2_folds=r2[k], lam=lam[k])
    if args.delete_spikes:
        store.path("evoked", evoked_params).unlink(missing_ok=True)
    if failed:
        raise RuntimeError(f"{len(failed)} of {len(missing)} outputs not saved: {failed[0]}")


if __name__ == "__main__":
    main()
