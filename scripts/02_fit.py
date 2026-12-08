# /// script
# requires-python = ">=3.11, <3.15"
# dependencies = ["fcc-loco"]
# [tool.uv.sources]
# fcc-loco = { path = "..", editable = true }
# ///
"""Fit one seed with one method; run each method alone so the timings are clean."""

import argparse
import json
import socket

import numpy as np

from fcc_loco.accelmo_fit import fit_accelmo
from fcc_loco.analysis import beat_rms, beta_beats, gain_errors, knob_errors
from fcc_loco.config import RESULTS_DIR
from fcc_loco.data import load_data
from fcc_loco.pyloco_fit import SOLVERS, fit_pyloco

# accelmo uses one worker per trim (40); pyLOCO splits the quadrupoles over its pool
WORKERS = {"accelmo": 20, **{f"pyloco-{s}": 60 for s in SOLVERS}}

parser = argparse.ArgumentParser()
parser.add_argument("method", choices=list(WORKERS))
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--workers", type=int, help=f"default {WORKERS}")


def main() -> None:
    args = parser.parse_args()
    seed_dir = RESULTS_DIR / f"seed{args.seed}"
    out = seed_dir / args.method
    out.mkdir(parents=True, exist_ok=True)
    data = load_data(seed_dir)
    workers = args.workers or WORKERS[args.method]

    if args.method == "accelmo":
        fit = fit_accelmo(data, out, workers)
    else:
        fit = fit_pyloco(data, out, workers, args.method.removeprefix("pyloco-"))

    before, after = beta_beats(data.truth, fit.dk1l)
    names = sorted(data.truth)
    gain_names = sorted(data.gains)
    np.savez(
        out / "fit.npz",
        gain_names=gain_names,
        gain_true=[data.gains[n] for n in gain_names],
        gain_fit=[fit.gains[n] for n in gain_names],
        names=names,
        **{c: after[c].to_numpy() for c in ("s", "bbx", "bby")},
        true=[data.truth[n] for n in names],
        fit=[fit.dk1l.get(n, 0.0) for n in names],
    )
    seconds = dict(fit.watch.seconds)
    other = seconds.pop("total")
    total = other + sum(seconds.values())
    metrics = {
        "host": socket.gethostname(),
        "workers": workers,
        "accepted_iterations": len(fit.chi2),
        "chi2": fit.chi2,
        "total_s": total,
        "stage_s": {**seconds, "other": other},
        "stage_calls": dict(fit.watch.calls),
        "beta_beat_before": beat_rms(before),
        "beta_beat_after": beat_rms(after),
        "knobs": knob_errors(fit.dk1l, data.truth),
        "gains": gain_errors(fit.gains, data.gains),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
