"""Physical checks of the xsuite side of the example (no MAD-NG)."""

import re

import numpy as np
import pytest

from fcc_loco.config import ARC_QUAD, FF_QUAD
from fcc_loco.lattice import (
    apply_dk1l,
    draw_truth,
    load_line,
    quadrupoles,
    select_correctors,
    twiss_at_bpms,
)

ARC_REL_RMS = 5e-3
IR_REL_RMS = 5e-4
FF_REL_RMS = 1e-5
TUNE_TOL = 1e-6


@pytest.fixture(scope="module")
def line():
    return load_line()


def test_element_models(line):
    expected = {
        "RBend": ("bend-kick-bend", "uniform", 1),
        "Quadrupole": ("mat-kick-mat-exact", "yoshida-6", 1),
        "Sextupole": ("drift-kick-drift-exact", "yoshida-6", 1),
    }
    seen = set()
    for name in line.element_names:
        element = line.element_dict[name]
        kind = type(element).__name__
        seen.add(kind)
        if kind in expected:
            found = (element.model, element.integrator, element.num_multipole_kicks)
            assert found == expected[kind], name
        if kind == "RBend":
            assert (element.edge_entry_model, element.edge_exit_model) == ("full", "full"), name
        elif kind == "Drift":
            assert element.model == "exact", name
    assert set(expected) | {"Drift"} <= seen


def test_truth_restores_nominal_tunes(line):
    nominal = line.twiss(method="4d")
    perturbed = apply_dk1l(load_line(), draw_truth(1))
    tw = perturbed.twiss(method="4d")
    assert abs(tw.qx - nominal.qx) < TUNE_TOL
    assert abs(tw.qy - nominal.qy) < TUNE_TOL


def test_truth_is_a_beta_beat(line):
    nominal = twiss_at_bpms(line)
    truth = draw_truth(1)
    perturbed = twiss_at_bpms(apply_dk1l(load_line(), truth))
    beat = perturbed["betx"] / nominal["betx"] - 1
    assert 1e-3 < np.sqrt(np.mean(beat**2)) < 0.5
    quads = quadrupoles(line)
    assert set(truth) == {f"{n}.dk1l" for n in quads}
    relative = {n: truth[f"{n}.dk1l"] / (k1 * length) for n, (k1, length) in quads.items()}
    arc = [v for n, v in relative.items() if re.match(ARC_QUAD, n)]
    non_arc = {n: v for n, v in relative.items() if not re.match(ARC_QUAD, n)}
    ff = [v for n, v in non_arc.items() if re.match(FF_QUAD, n)]
    ir = [v for n, v in non_arc.items() if not re.match(FF_QUAD, n)]
    assert np.std(arc) == pytest.approx(ARC_REL_RMS, rel=0.05)
    assert np.std(ir) == pytest.approx(IR_REL_RMS, rel=0.1)
    assert ff and np.max(np.abs(ff)) < 5 * FF_REL_RMS


def test_correctors_are_spread_and_next_to_arc_quads(line):
    chosen = select_correctors(line, 5)
    assert len(chosen) == 10
    assert len({c.name for c in chosen}) == 10
    assert all(re.match(ARC_QUAD, c.name.split("_", 1)[1]) for c in chosen)
    circumference = float(line.get_length())
    for plane in "xy":
        s = np.sort([c.s for c in chosen if c.plane == plane])
        assert np.all(np.diff(s) < 0.4 * circumference)
