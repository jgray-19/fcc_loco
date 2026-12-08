"""Xsuite FCC-ee line, random quadrupole errors and the corrector selection."""

import json
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xtrack as xt

from fcc_loco.config import (
    ARC_QUAD,
    ARC_REL_DK1,
    ERROR_STAGES,
    FF_QUAD,
    FF_REL_DK1,
    IR_REL_DK1,
    XSUITE_JSON,
    XSUITE_LINE,
    XSUITE_MODELS,
)

CORRECTOR = r"^[hv]cor_"


@dataclass(frozen=True)
class Corrector:
    name: str
    plane: str  # "x" or "y"
    s: float  # m

    @property
    def variable(self) -> str:
        return f"k_{self.name}"


def load_line() -> xt.Line:
    """The line with cavities off, ``XSUITE_MODELS``, exact drifts and full bend edges."""
    dct = json.loads(XSUITE_JSON.read_text())
    valid = set(xt.Quadrupole.get_available_integrators())
    for element in dct["elements"].values():
        if "integrator" in element and element["integrator"] not in valid:
            element["integrator"] = "yoshida4"
    line = xt.Environment.from_dict(dct).lines[XSUITE_LINE]
    for element in line.element_dict.values():
        kind = type(element).__name__
        if kind in XSUITE_MODELS:
            element.model, element.integrator, element.num_multipole_kicks = XSUITE_MODELS[kind]
        if kind in ("Bend", "RBend"):
            element.edge_entry_model = "full"
            element.edge_exit_model = "full"
        elif kind == "Drift":
            element.model = "exact"
        elif kind == "Cavity":
            element.voltage = 0.0
    return line


def quadrupoles(line: xt.Line) -> dict[str, tuple[float, float]]:
    """``{name: (k1, length)}`` of every powered quadrupole."""
    return {
        name: (float(element.k1), float(element.length))
        for name in line.element_names
        if type(element := line.element_dict[name]).__name__ == "Quadrupole" and element.k1 != 0.0
    }


def apply_dk1l(line: xt.Line, dk1l: dict[str, float]) -> xt.Line:
    """Add ``dk1l`` (keys ``<quad>.dk1l``) to the quadrupoles' integrated strengths, in place."""
    for key, value in dk1l.items():
        element = line.element_dict[key.rsplit(".", 1)[0]]
        element.k1 = float(element.k1) + value / float(element.length)
    return line


def _ramp_errors(line: xt.Line, errors: dict[str, float], qx: float, qy: float) -> dict[str, float]:
    """Add ``errors`` to ``line`` in ``ERROR_STAGES`` steps, restoring the tunes after each with one
    arc QF and one arc QD trim knob; returns the final trims as ``dk1l``."""
    for knob in ("error_ramp", "dkqf_trim", "dkqd_trim"):
        line.vars[knob] = 0.0
    full = {}  # arc quads: integrated strength with the full error, before trimming
    for name, (k1, length) in quadrupoles(line).items():
        error = errors[f"{name}.dk1l"]
        strength = k1 + line.vars["error_ramp"] * (error / length)
        if re.match(ARC_QUAD, name):
            knob = "dkqf_trim" if name.startswith("qf") else "dkqd_trim"
            strength = strength * (1.0 + line.vars[knob])
            full[name] = k1 * length + error
        line.element_refs[name].k1 = strength
    for stage in range(1, ERROR_STAGES + 1):
        line.vars["error_ramp"] = stage / ERROR_STAGES
        line.match(
            method="4d",
            vary=xt.VaryList(["dkqf_trim", "dkqd_trim"], step=1e-6),
            targets=xt.TargetSet(qx=qx, qy=qy, tol=1e-7),
        )
    trims = {"f": float(line.vars["dkqf_trim"]._value), "d": float(line.vars["dkqd_trim"]._value)}
    return {
        f"{name}.dk1l": k1l * trims["f" if name.startswith("qf") else "d"]
        for name, k1l in full.items()
    }


def rel_error(name: str) -> float:
    """Rms relative k1L error of quadrupole ``name``."""
    if re.match(ARC_QUAD, name):
        return ARC_REL_DK1
    return FF_REL_DK1 if re.match(FF_QUAD, name) else IR_REL_DK1


def draw_truth(seed: int) -> dict[str, float]:
    """``{<quad>.dk1l: error}``, sigma ``rel_error(quad) * |k1L|``, plus tune-restoring arc trims."""
    line = load_line()
    quads = quadrupoles(line)
    rng = np.random.default_rng(seed)
    errors = {
        f"{name}.dk1l": float(rng.normal(0, rel_error(name) * abs(k1 * length)))
        for name, (k1, length) in quads.items()
    }
    nominal = line.twiss(method="4d")
    trims = _ramp_errors(load_line(), errors, float(nominal.qx), float(nominal.qy))
    return {key: value + trims.get(key, 0.0) for key, value in errors.items()}


def select_correctors(line: xt.Line, n_per_plane: int) -> list[Corrector]:
    """``n_per_plane`` H and V correctors at evenly spaced s, next to arc quadrupoles."""
    candidates = [
        name
        for name in line.element_names
        if re.match(CORRECTOR, name) and re.match(ARC_QUAD, name.split("_", 1)[1])
    ]
    table = line.get_table()
    circumference = float(line.get_length())
    chosen = []
    for prefix, plane in (("h", "x"), ("v", "y")):
        pool = [Corrector(n, plane, float(table["s", n])) for n in candidates if n[0] == prefix]
        positions = np.array([c.s for c in pool])
        for target in (np.arange(n_per_plane) + 0.5) * circumference / n_per_plane:
            chosen.append(pool[int(np.argmin(np.abs(positions - target)))])
    return chosen


def set_kick(line: xt.Line, corrector: Corrector, kick: float) -> None:
    """MAD-X kick convention: ``hkick`` is ``knl[0] = -kick``, ``vkick`` is ``ksl[0] = kick``."""
    element = line.element_dict[corrector.name]
    if corrector.plane == "x":
        element.knl[0] = -kick
    else:
        element.ksl[0] = kick


def twiss_at_bpms(line: xt.Line) -> pd.DataFrame:
    """x, y, betx, bety, s at every BPM (4D, on momentum), index = BPM name."""
    names = [name for name in line.element_names if name.startswith("bpm_")]
    rows = line.twiss(method="4d", delta0=0.0, chrom=False).rows[names]
    columns = ("x", "y", "betx", "bety", "s")
    return pd.DataFrame({c: np.asarray(rows[c]) for c in columns}, index=list(rows.name))
