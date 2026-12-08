"""Drop-in replacement for pyLOCO's ``solve_step_lm``: Cholesky instead of SVD."""

import importlib

import numpy as np
from scipy.linalg import cho_factor, cho_solve

# pyLOCO/__init__ may shadow the submodule with the function of the same name
PYLOCO = importlib.import_module("pyLOCO.pyloco")


def solve_step_lm_cholesky(
    J_weighted,
    y,
    weights_flat,
    model_orm_flat,
    measured_orm_flat,
    scaled=True,
    Starting_Lambda=1e-3,
    constraint_cfg=None,
    blocks=None,
    fit_list=None,
    param_scale=None,
    **_svd_options,
):
    """The same damped normal equations as pyLOCO, solved without a decomposition into modes.

    ``JᵀJ + GᵀG + lambda diag`` is symmetric positive definite, so no singular values are cut.
    """
    normal = J_weighted.T @ J_weighted
    rhs = J_weighted.T @ y
    if constraint_cfg is not None:
        _, _, G, yc = PYLOCO.augment_system_with_constraints(
            J_weighted,
            y,
            blocks,
            fit_list,
            constraint_cfg=constraint_cfg,
            param_scale=param_scale,
        )
        if G is not None:
            normal += G.T @ G
            rhs += G.T @ yc
    diagonal = np.diag(normal).copy() if scaled else np.ones(len(normal))
    normal[np.diag_indices_from(normal)] += Starting_Lambda * diagonal
    step = cho_solve(cho_factor(normal, overwrite_a=True), rhs)
    return step.ravel(), Starting_Lambda, np.arange(step.size), diagonal
