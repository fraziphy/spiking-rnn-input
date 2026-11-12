"""Linear readout of a target from the activity evoked by an input (spec 4.2).

Loads the spikes written by simulate_evoked.py for --input and reconstructs
--target from the rates. A target equal to the input is the input signal itself
(encoding); any other target is generated from its spec, with ids taken as
output ids (transformation, or the control with --input none). Saves R^2 (mean
and s.d. over folds, and per fold) and lambda; does nothing if the file exists.
"""
import argparse
import numpy as np

from snn import store
from snn.inputs import parse_spec, make_signal
from snn.model import network_arguments, network_params
from snn.params import default_input
from snn.readout import trial_rates, fit_readout_cv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    network_arguments(parser)
    parser.add_argument("--input", default=default_input, help="signal spec, see inputs.py")
    parser.add_argument("--target", help="signal spec; default: the input")
    parser.add_argument("--delete_spikes", action="store_true",
                        help="remove the evoked file afterwards")
    args = parser.parse_args()
    evoked_params = {**network_params(args), "input": parse_spec(args.input)}
    params = {**evoked_params, "target": parse_spec(args.target or args.input)}

    if not store.path("decoded", params).exists():
        evoked = store.load("evoked", evoked_params)
        if params["target"] == params["input"]:
            target = evoked["signal"]
        else:
            target = make_signal(params["target"], "target", float(evoked["duration"]))
        r2, lam = fit_readout_cv(trial_rates(evoked), [target], args.net)
        if not np.all(r2 > -1):
            raise RuntimeError(f"implausible fold R^2 {r2.min():.3g}: the job is not saved")
        store.save("decoded", params, r2_mean=r2[0].mean(), r2_sd=r2[0].std(), r2_folds=r2[0],
                   lam=lam[0])
    if args.delete_spikes:
        store.path("evoked", evoked_params).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
