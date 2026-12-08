# /// script
# requires-python = ">=3.11, <3.15"
# dependencies = ["fcc-loco"]
# [tool.uv.sources]
# fcc-loco = { path = "..", editable = true }
# ///
"""Write results/seed<S>/data.pkl, the xsuite scan that every method fits."""

import argparse

import numpy as np

from fcc_loco.config import BPM_NOISE, N_CORRECTORS, RESULTS_DIR
from fcc_loco.data import ScanData, save_data
from fcc_loco.lattice import draw_truth, load_line, quadrupoles, select_correctors, twiss_at_bpms
from fcc_loco.scan import draw_gains, measured, truth_delta_orbits

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--jobs", type=int, default=8, help="xsuite scan processes")


def main() -> None:
    args = parser.parse_args()
    line = load_line()
    correctors = select_correctors(line, N_CORRECTORS)
    k1l = {name: k1 * length for name, (k1, length) in quadrupoles(line).items()}
    truth = draw_truth(args.seed)
    gains = draw_gains(args.seed, list(twiss_at_bpms(line).index), correctors)
    delta = truth_delta_orbits(truth, gains, correctors, args.jobs)
    targets = measured(delta, gains, np.random.default_rng(3000 + args.seed), BPM_NOISE)
    save_data(RESULTS_DIR / f"seed{args.seed}", ScanData(correctors, k1l, truth, gains, targets))


if __name__ == "__main__":
    main()
