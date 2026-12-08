"""Fit every quadrupole, BPM gain and corrector calibration with accelmo."""

from pathlib import Path
from typing import ClassVar

from accelmo.config import WorkerRuntime
from accelmo.fitting.config import OutputConfig, SequenceConfig
from accelmo.machine.accelerators.base import MagnetFamily
from accelmo.machine.accelerators.fcc import FCC
from accelmo.optimisers.levenberg_marquardt import (
    LevenbergMarquardtConfig,
    LevenbergMarquardtOptimiser,
)
from accelmo.poco import ClosedOrbitMeasurement, ClosedOrbitSeries, calibrated

from fcc_loco.config import BPM_GAIN_ERROR, CORRECTOR_CAL_ERROR, QUAD_PRIOR, SEQUENCE_FILE
from fcc_loco.data import FitOutcome, ScanData
from fcc_loco.timing import Stopwatch, patched

MAX_ITERATIONS = 100
INITIAL_LAMBDA = 1.0
LAMBDA_DECREASE = 0.05  # per accepted step
# Stop when an accepted step lowers the chi² by less than this fraction
LOSS_TOLERANCE = 1e-3


class AllQuadFCC(FCC):
    """FCC with a knob on every powered quadrupole, not only the arcs."""

    FAMILIES: ClassVar = {
        **FCC.FAMILIES,
        "quad": MagnetFamily({"quadrupole": "^Q"}, errors=frozenset({"k1"}), nonzero_attr="k1"),
    }

    def copy_with(self, **overrides):
        kwargs = {
            "sequence_file": self.sequence_file,
            "kinetic_energy": self.kinetic_energy,
            "particle": self.particle,
            "bpm_pattern": self.bpm_pattern,
            "mode": self.mode,
            **self.selection_kwargs(),
        }
        return AllQuadFCC(**{**kwargs, **overrides})


def _series(data: ScanData) -> list[ClosedOrbitSeries]:
    """One series per trim. The untrimmed model orbit is zero, so differences fit as orbits."""
    by_name = {c.name: c for c in data.correctors}
    return [
        ClosedOrbitSeries(
            measurements=(ClosedOrbitMeasurement(orbit=orbit),),
            machine_state={by_name[name].variable: step},
            absolute_planes=("x", "y"),
            label=f"{name}{step:+.1e}",
        )
        for (name, step), orbit in sorted(data.targets.items())
    ]


def fit_accelmo(data: ScanData, output: Path, workers: int) -> FitOutcome:
    watch = Stopwatch()
    with watch.stage("total"):
        with watch.stage("model setup"):
            fitter = calibrated.CalibratedClosedOrbitFitter(
                accelerator=AllQuadFCC(
                    sequence_file=str(SEQUENCE_FILE), mode="z", errors={"quad": {"k1"}}
                ),
                sequence_config=SequenceConfig(magnet_range="$start/$end"),
                series=_series(data),
                # 4D like the truth (cavities off); every corrector at zero kick
                machine_state={**{c.variable: 0.0 for c in data.correctors}, "rf_on": 0.0},
                lm_config=LevenbergMarquardtConfig(
                    max_iterations=MAX_ITERATIONS,
                    initial_lambda=INITIAL_LAMBDA,
                    lambda_decrease=LAMBDA_DECREASE,
                    loss_relative_tolerance=LOSS_TOLERANCE,
                ),
                knob_sigmas={
                    f"{name}.dk1l": QUAD_PRIOR * abs(k1l) for name, k1l in data.k1l.items()
                },
                sigma_bpm=BPM_GAIN_ERROR,
                sigma_corrector=CORRECTOR_CAL_ERROR,
                output_config=OutputConfig(
                    run_log_root=output / "runlog", include_uncertainty=False
                ),
                runtime=WorkerRuntime(num_workers=workers),
            )
        fitter.start_workers = watch.wrap("start workers", fitter.start_workers)
        fitter.collect_calibrated = watch.wrap("Jacobian + JᵀJ", fitter.collect_calibrated)
        fitter.collect_loss_only = watch.wrap("trial model", fitter.collect_loss_only)
        solve = watch.wrap("linear solve", LevenbergMarquardtOptimiser.solve_step)
        try:
            with (
                patched(LevenbergMarquardtOptimiser, "solve_step", solve),
                patched(
                    calibrated,
                    "reduce_blocks",
                    watch.wrap("eliminate BPM gains", calibrated.reduce_blocks),
                ),
            ):
                result = fitter.run()
        finally:
            fitter.close()
    return FitOutcome(
        dk1l={k.lower(): v for k, v in result.knobs.items()},
        gains=dict(result.extra),
        chi2=[loss for _, loss in fitter.history],
        watch=watch,
    )
