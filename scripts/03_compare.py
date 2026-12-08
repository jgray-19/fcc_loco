# /// script
# requires-python = ">=3.11, <3.15"
# dependencies = ["fcc-loco"]
# [tool.uv.sources]
# fcc-loco = { path = "..", editable = true }
# ///
"""Plot every finished fit against the others: results/comparison.md and its figures."""

import json

import numpy as np
import pandas as pd

from fcc_loco.config import RESULTS_DIR
from fcc_loco.lattice import load_line
from fcc_loco.plots import (
    COLOURS,
    plot_beta_beat,
    plot_beta_beat_seeds,
    plot_correlations,
    plot_metrics,
    plot_quad_errors,
    plot_time_summary,
    plot_timing,
)


def _metrics(m: dict) -> dict[str, float]:
    return {
        "quad": m["knobs"]["dk1l_error_rms"],
        "corr": m["knobs"]["dk1l_correlation"],
        "bbx": m["beta_beat_after"]["bbx"],
        "bby": m["beta_beat_after"]["bby"],
        "bpm": m["gains"]["bpm_gain_error_rms"],
        "corrector": m["gains"]["corrector_gain_error_rms"],
    }


def _stages(m: dict) -> dict[str, float]:
    """pyLOCO times the Jacobian and JᵀJ apart; the two short setup stages go into ``other``."""
    stages = dict(m["stage_s"])
    if "Jacobian" in stages:
        stages["Jacobian + JᵀJ"] = stages.pop("Jacobian") + stages.pop("JᵀJ")
    for name in ("model setup", "start workers"):
        stages["other"] += stages.pop(name, 0.0)
    return stages


def _optics(names: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """Nominal optics at the BPMs and the s of every quadrupole."""
    line = load_line()
    twiss = line.twiss(method="4d")
    optics = pd.DataFrame({c: np.asarray(twiss[c]) for c in ("s", "betx", "bety", "dx")})
    optics = optics[np.char.startswith(np.asarray(twiss.name, dtype=str), "bpm_")]
    table = line.get_table()
    return optics, np.array([float(table["s", n.rsplit(".", 1)[0]]) for n in names])


def main() -> None:
    metrics, stages, times, fits = {}, {}, {}, {}
    text = ["# FCC-ee LOCO comparison", ""]
    for method in COLOURS:
        dirs = sorted(f.parent for f in RESULTS_DIR.glob(f"seed*/{method}/metrics.json"))
        if not dirs:
            continue
        runs = [json.loads((d / "metrics.json").read_text()) for d in dirs]
        metrics[method] = pd.DataFrame([_metrics(m) for m in runs])
        stages[method] = pd.DataFrame([_stages(m) for m in runs])
        times[method] = pd.DataFrame(
            {
                "total": [m["total_s"] for m in runs],
                "per_iteration": [m["total_s"] / m["accepted_iterations"] for m in runs],
            }
        )
        fits[method] = [dict(np.load(d / "fit.npz")) for d in dirs]
        iterations = np.mean([m["accepted_iterations"] for m in runs])
        text.append(f"- {method}: {len(runs)} seed(s), {iterations:g} accepted iterations")
    before = 100 * pd.DataFrame([m["beta_beat_before"] for m in runs])
    text.append(
        "- RMS beta beat before correction: "
        + ", ".join(
            f"{p} {before[f'bb{p}'].mean():.1f} ± {np.std(before[f'bb{p}']):.1f} %" for p in "xy"
        )
    )
    text.append("- POCO is accelmo; pyLOCO in the physics figures is the Cholesky solve")
    optics, quad_s = _optics(fits["accelmo"][0]["names"])
    figures = {
        "beta_beat.png": (plot_beta_beat, fits),
        "beta_beat_y_seeds.png": (plot_beta_beat_seeds, fits, "y"),
        "correlations.png": (plot_correlations, fits),
        "quad_errors.png": (plot_quad_errors, optics, quad_s, fits),
        "accuracy.png": (plot_metrics, metrics),
        "time_summary.png": (plot_time_summary, times),
        "timing_breakdown.png": (plot_timing, stages),
    }
    for name, (plot, *args) in figures.items():
        plot(*args, RESULTS_DIR / name)
        text += ["", f"![{name}]({name})"]
        print(RESULTS_DIR / name)
    (RESULTS_DIR / "comparison.md").write_text("\n".join(text) + "\n")
    print(RESULTS_DIR / "comparison.md")


if __name__ == "__main__":
    main()
