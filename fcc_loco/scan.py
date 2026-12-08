"""Synthetic LOCO scan: xsuite orbit changes of the perturbed line for +-TRIM_STEP trims."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from fcc_loco.config import BPM_GAIN_ERROR, CORRECTOR_CAL_ERROR, TRIM_STEP
from fcc_loco.lattice import Corrector, apply_dk1l, load_line, set_kick, twiss_at_bpms


def draw_gains(seed: int, bpms: list[str], correctors: list[Corrector]) -> dict[str, float]:
    """``bpmgain.<x|y>.<BPM>`` and ``corrgain.<CORRECTOR>`` relative errors."""
    rng = np.random.default_rng(2000 + seed)
    gains = {
        f"bpmgain.{plane}.{bpm.upper()}": float(rng.normal(0, BPM_GAIN_ERROR))
        for plane in "xy"
        for bpm in bpms
    }
    for corrector in correctors:
        gains[f"corrgain.{corrector.name.upper()}"] = float(rng.normal(0, CORRECTOR_CAL_ERROR))
    return gains


def _solve_chunk(args) -> dict[tuple[str, float], pd.DataFrame]:
    dk1l, gains, correctors = args
    line = apply_dk1l(load_line(), dk1l)
    reference = twiss_at_bpms(line)[["x", "y"]]
    out = {}
    for corrector in correctors:
        calibration = 1.0 + gains[f"corrgain.{corrector.name.upper()}"]
        for step in (TRIM_STEP, -TRIM_STEP):
            set_kick(line, corrector, step * calibration)
            out[(corrector.name, step)] = twiss_at_bpms(line)[["x", "y"]] - reference
        set_kick(line, corrector, 0.0)
    return out


def truth_delta_orbits(
    dk1l: dict[str, float], gains: dict[str, float], correctors: list[Corrector], jobs: int
) -> dict[tuple[str, float], pd.DataFrame]:
    """Noise-free ``orbit(trim) - orbit(untrimmed)`` at the BPMs for every (corrector, step)."""
    jobs = max(1, min(jobs, len(correctors)))
    chunks = [correctors[i::jobs] for i in range(jobs)]
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
        parts = pool.map(_solve_chunk, [(dk1l, gains, chunk) for chunk in chunks])
    return {key: frame for part in parts for key, frame in part.items()}


def measured(
    delta_orbits: dict[tuple[str, float], pd.DataFrame],
    gains: dict[str, float],
    rng: np.random.Generator,
    noise: float,
) -> dict[tuple[str, float], pd.DataFrame]:
    """BPM gains then noise, as ``X/ERRX/Y/ERRY``; a difference carries both orbits' noise."""
    sigma = np.sqrt(2.0) * noise
    out = {}
    for key, delta in sorted(delta_orbits.items()):
        n = len(delta)
        names = pd.Index(delta.index.astype(str)).str.upper()  # MAD-NG's BPM names
        columns = {}
        for plane in "xy":
            gain = np.array([gains[f"bpmgain.{plane}.{bpm}"] for bpm in names])
            columns[plane.upper()] = delta[plane].to_numpy() * (1 + gain) + rng.normal(0, sigma, n)
            columns[f"ERR{plane.upper()}"] = np.full(n, sigma)
        out[key] = pd.DataFrame(columns, index=names)
    return out
