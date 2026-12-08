"""The Cholesky patch must take the same LM step as pyLOCO's SVD solve."""

import numpy as np
from pyLOCO.config import ConstraintConfig

from fcc_loco.solvers import PYLOCO, solve_step_lm_cholesky
from fcc_loco.timing import Stopwatch

N_DATA, N_PARAMS = 400, 60


def test_cholesky_step_matches_pyloco_svd_step():
    rng = np.random.default_rng(1)
    jacobian = rng.normal(size=(N_DATA, N_PARAMS)) * np.logspace(0, 2, N_PARAMS)
    residual = rng.normal(size=(N_DATA, 1))
    kwargs = {
        "scaled": True,
        "Starting_Lambda": 1e-3,
        "svd_threshold": 1e-16,
        "constraint_cfg": ConstraintConfig(enable=True, quad_sigma=0.1),
        "blocks": {"quads": slice(0, N_PARAMS)},
        "fit_list": ["quads"],
    }
    flat = np.ones(N_DATA)
    svd, *_ = PYLOCO.solve_step_lm(jacobian, residual, flat, flat, flat, **kwargs)
    cholesky, *_ = solve_step_lm_cholesky(jacobian, residual, flat, flat, flat, **kwargs)
    assert np.linalg.norm(cholesky - svd) < 1e-10 * np.linalg.norm(svd)


def test_stopwatch_does_not_count_nested_time_twice():
    watch = Stopwatch()
    with watch.stage("outer"), watch.stage("inner"):
        sum(range(10**6))
    assert watch.seconds["inner"] > 10 * watch.seconds["outer"]
