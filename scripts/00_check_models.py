# /// script
# requires-python = ">=3.11, <3.15"
# dependencies = ["fcc-loco"]
# [tool.uv.sources]
# fcc-loco = { path = "..", editable = true }
# ///
"""MAD-NG, set up as in the accelmo fit, against xsuite: tunes, beta and orbit response."""

import argparse

import numpy as np
from accelmo.backend.madng.interface import MadInterface

from fcc_loco.accelmo_fit import AllQuadFCC
from fcc_loco.config import BPM_NOISE, N_CORRECTORS, RESULTS_DIR, SEQUENCE_FILE, TRIM_STEP
from fcc_loco.data import load_data
from fcc_loco.lattice import apply_dk1l, load_line, select_correctors, set_kick, twiss_at_bpms

COTOL = 1e-10  # closed-orbit tolerance, m

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=1)


def rms(values) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def xsuite_results(dk1l, correctors):
    line = apply_dk1l(load_line(), dk1l)
    tw = line.twiss(method="4d")
    optics = twiss_at_bpms(line)
    optics.index = optics.index.str.upper()
    response = {}
    for c in correctors:
        set_kick(line, c, TRIM_STEP)
        kicked = twiss_at_bpms(line)[["x", "y"]]
        set_kick(line, c, 0.0)
        kicked.index = kicked.index.str.upper()
        response[c.name] = kicked - optics[["x", "y"]]
    return (float(tw.qx), float(tw.qy)), optics, response


def madng_twiss(mad):
    mad.send(
        f"tws = MAD.twiss{{sequence=loaded_sequence, observe=1, method={AllQuadFCC.CLOSED_ORBIT_METHOD}, coupling=true, "
        f"cotol={COTOL}}}"
    )
    tunes = mad.tws.q1, mad.tws.q2
    table = mad.tws.to_df(columns=["name", "x", "y", "beta11", "beta22"]).set_index("name")
    return tunes, table


def madng_results(dk1l, correctors):
    accelerator = AllQuadFCC(sequence_file=str(SEQUENCE_FILE), mode="z", errors={"quad": {"k1"}})
    with MadInterface(accelerator, create_knobs=True) as interface:
        mad = interface.mad
        knobs = {name.lower(): name for name in interface.knob_names}
        for key, value in dk1l.items():
            mad.send(f"loaded_sequence['{knobs[key]}'] = {value:.17g}")
        tunes, optics = madng_twiss(mad)
        response = {}
        for c in correctors:
            mad.send(f"MADX['{c.variable}'] = {TRIM_STEP}")
            response[c.name] = madng_twiss(mad)[1][["x", "y"]] - optics[["x", "y"]]
            mad.send(f"MADX['{c.variable}'] = 0")
    return tunes, optics, response


def main() -> None:
    args = parser.parse_args()
    data = load_data(RESULTS_DIR / f"seed{args.seed}")
    chosen = select_correctors(load_line(), N_CORRECTORS)
    correctors = [chosen[0], chosen[N_CORRECTORS]]  # one H, one V
    for case, dk1l in (("nominal", {}), (f"seed {args.seed} errors", data.truth)):
        (qx, qy), optics, response = xsuite_results(dk1l, correctors)
        print(f"\n== {case}: xsuite tunes {qx:.6f} {qy:.6f}", flush=True)
        tunes, ng, ng_response = madng_results(dk1l, correctors)
        bpms = ng.index
        beat_x = rms(ng["beta11"] / optics.loc[bpms, "betx"] - 1)
        beat_y = rms(ng["beta22"] / optics.loc[bpms, "bety"] - 1)
        print(
            f"-- MAD-NG: {len(bpms)} BPMs, dQ {tunes[0] - qx:+.2e} {tunes[1] - qy:+.2e}, "
            f"beta rel rms {beat_x:.2e} {beat_y:.2e}"
        )
        for c in correctors:
            xs, own = response[c.name].loc[bpms], ng_response[c.name]
            diff = own[c.plane] - xs[c.plane]
            print(
                f"   {c.name} {c.plane}: response rel diff "
                f"{rms(diff) / rms(xs[c.plane]):.2e}, max {np.abs(diff).max():.2e} m "
                f"(noise {np.sqrt(2) * BPM_NOISE:.1e} m)",
                flush=True,
            )


if __name__ == "__main__":
    main()
