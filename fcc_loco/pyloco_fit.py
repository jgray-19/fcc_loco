"""Fit the same scan with pyLOCO (pyAT model, analytical quadrupole Jacobian)."""

import functools
from pathlib import Path

import at
import numpy as np
from pyLOCO.config import ConstraintConfig, FitInitConfig

from fcc_loco import solvers
from fcc_loco.config import (
    BPM_GAIN_ERROR,
    BPM_NOISE,
    CORRECTOR_CAL_ERROR,
    QUAD_PRIOR,
    TRIM_STEP,
    XSUITE_JSON,
)
from fcc_loco.data import FitOutcome, ScanData
from fcc_loco.solvers import PYLOCO, solve_step_lm_cholesky
from fcc_loco.timing import Stopwatch, patched

N_ITERATIONS = 5  # chi² is flat after 3, more overfits the noise
N_LM_ITERATIONS = 8
STARTING_LAMBDA = 1e-5
MAX_LAMBDA = 15.0
SVD_THRESHOLD = 1e-16
SOLVERS = ("svd", "cholesky")


def _orm(data: ScanData, bpms: list[str]) -> np.ndarray:
    """Columns ``(d+ - d-)/2`` per corrector (x BPMs then y), the orbit change per ``TRIM_STEP``."""
    columns = []
    for corrector in data.correctors:
        plus = data.targets[(corrector.name, TRIM_STEP)].loc[bpms]
        minus = data.targets[(corrector.name, -TRIM_STEP)].loc[bpms]
        columns.append(0.5 * np.concatenate([plus[c] - minus[c] for c in ("X", "Y")]))
    return np.column_stack(columns)


def _timed_svd_solve(watch: Stopwatch, solve):
    """pyLOCO's own solver, with its SVD timed apart from the normal-matrix products."""

    @functools.wraps(solve)
    def wrapper(*args, **kwargs):
        with patched(np.linalg, "svd", watch.wrap("linear solve", np.linalg.svd)):
            return solve(*args, **kwargs)

    return wrapper


def _solver(watch: Stopwatch, name: str):
    if name == "svd":
        return watch.wrap("JᵀJ", _timed_svd_solve(watch, PYLOCO.solve_step_lm))

    @functools.wraps(solve_step_lm_cholesky)
    def cholesky(*args, **kwargs):
        with (
            watch.stage("JᵀJ"),
            patched(solvers, "cho_factor", watch.wrap("linear solve", solvers.cho_factor)),
        ):
            return solve_step_lm_cholesky(*args, **kwargs)

    return cholesky


def fit_pyloco(data: ScanData, output: Path, workers: int, solver: str) -> FitOutcome:
    watch = Stopwatch()
    with watch.stage("total"):
        with watch.stage("model setup"):
            ring = at.load_xsuite(str(XSUITE_JSON))
            ring.disable_6d()
            index = {element.FamName: i for i, element in enumerate(ring)}
            first = next(iter(data.targets.values()))
            bpm_names = list(first.index)
            bpms = np.array([index[name.lower()] for name in bpm_names])
            planes = {p: [c.name for c in data.correctors if c.plane == p] for p in "xy"}
            hcor, vcor = (np.array([index[n] for n in planes[p]]) for p in "xy")
            quad_names = list(data.k1l)
            quads = np.array([index[name] for name in quad_names])
            lengths = np.array([ring[i].Length for i in quads])
            k0 = np.array([ring[i].PolynomB[1] for i in quads])
            cavity = int(at.get_refpts(ring, at.RFCavity)[0])
            # _orm takes columns in data.correctors order: all H, then all V
            measured = _orm(data, bpm_names)

        n_bpm, n_h, n_v = len(bpms), len(hcor), len(vcor)
        kicks = [[TRIM_STEP] * n_h, [TRIM_STEP] * n_v]
        fit_list = ["quads", "hbpm_gain", "vbpm_gain", "hcor_cal", "vcor_cal"]
        constraints = ConstraintConfig(
            enable=True,
            quad_sigma=QUAD_PRIOR * np.abs(k0),
            hbpm_gain_sigma=BPM_GAIN_ERROR,
            hbpm_gain_weights=np.ones(n_bpm),
            vbpm_gain_sigma=BPM_GAIN_ERROR,
            vbpm_gain_weights=np.ones(n_bpm),
            hcor_cal_sigma=CORRECTOR_CAL_ERROR * TRIM_STEP,  # these parameters are kicks [rad]
            hcor_cal_weights=np.ones(n_h),
            vcor_cal_sigma=CORRECTOR_CAL_ERROR * TRIM_STEP,
            vcor_cal_weights=np.ones(n_v),
        )
        iterations: list[dict] = []
        with (
            patched(PYLOCO, "compute_jacobian", watch.wrap("Jacobian", PYLOCO.compute_jacobian)),
            patched(PYLOCO, "response_matrix", watch.wrap("trial model", PYLOCO.response_matrix)),
            patched(PYLOCO, "solve_step_lm", _solver(watch, solver)),
        ):
            result = PYLOCO.pyloco(
                ring.deepcopy(),
                algorithm="lm",
                nIter=N_ITERATIONS,
                nLMIter=N_LM_ITERATIONS,
                Starting_Lambda=STARTING_LAMBDA,
                max_lm_lambda=MAX_LAMBDA,
                scaled=True,
                used_bpms_ords=bpms,
                used_cor_ords=[hcor, vcor],
                quads_ords=quads,
                quads_tilt_ind=quads,
                skew_ords=np.array([], dtype=int),
                CAVords=np.array([cavity]),
                nHBPM=n_bpm,
                nVBPM=n_bpm,
                nHorCOR=n_h,
                nVerCOR=n_v,
                orm_measured=measured,
                weights=np.full(2 * n_bpm, BPM_NOISE),  # noise of (d+ - d-)/2
                includeDispersion=False,
                measured_eta_x=np.zeros(n_bpm),
                measured_eta_y=np.zeros(n_bpm),
                CMstep=kicks,
                rfStep=200.0,
                Frequency=float(ring[cavity].Frequency),
                fit_list=fit_list,
                quad_individuals=True,
                orm_terms="diagonal",
                outlier_rejection=False,
                apply_normalization=False,
                svd_selection_method="threshold",
                svd_threshold=SVD_THRESHOLD,
                show_svd_plot=False,
                constraint_cfg=constraints,
                plot_fit_parameters=False,
                auto_correct_delta=True,
                fixedpathlength=False,
                fixedmomentum=False,
                fit_cfg=FitInitConfig(
                    fit_list=fit_list,
                    CMstep=kicks,
                    individuals=True,
                    quads_attr="PolynomB",
                    quads_attr_index=1,
                ),
                quad_jacobian_calculator="Analytical",
                analytical_implementation="vectorized",
                analytical_use_mp=True,
                analytical_formula_workers=workers,
                response_matrix_calculator="Linear",
                iteration_metrics_callback=iterations.append,
                output_dir=str(output / "pyloco_output"),
            )
    _, fit_dict, fitted_ring, *_ = result
    k_fit = np.array([fitted_ring[i].PolynomB[1] for i in quads])
    last = fit_dict[max(fit_dict)]
    gains = {}
    for plane, block in (("x", "hbpm_gain"), ("y", "vbpm_gain")):
        for bpm, gain in zip(bpm_names, np.ravel(last[block]), strict=True):
            gains[f"bpmgain.{plane}.{bpm}"] = float(gain) - 1.0
    for plane, block in (("x", "hcor_cal"), ("y", "vcor_cal")):
        for name, kick in zip(planes[plane], np.ravel(last[block]), strict=True):
            gains[f"corrgain.{name.upper()}"] = float(kick) / TRIM_STEP - 1.0
    return FitOutcome(
        dk1l={
            f"{name}.dk1l": float(value)
            for name, value in zip(quad_names, (k_fit - k0) * lengths, strict=True)
        },
        gains=gains,
        chi2=[float(m["chi2_after"]) for m in iterations],
        watch=watch,
    )
