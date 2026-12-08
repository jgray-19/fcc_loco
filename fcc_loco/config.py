"""Constants of the FCC-ee LCC_107 Z LOCO comparison (4D, cavities off, no radiation)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

# scripts/00_fetch_lattice.sh clones acc-models-fcc-ee (LCC_107) here
LATTICE_DIR = ROOT / "data" / "acc-models-fcc-ee" / "lattices" / "z"
MADX_NAME = "fccee_z.madx"
XSUITE_JSON = LATTICE_DIR / "fccee_z.json"
XSUITE_LINE = "fccee_p_ring"
# scripts/00_make_model.py: lattice with corrector kicks deferred to MAD-X variables k_<name>
SEQUENCE_FILE = ROOT / "data" / "fccee_z_loco.madx"

# Correctors sit next to arc quadrupoles; the tune re-match also uses only these
ARC_QUAD = r"^q[df][123]a(m)?\.\d+$"
# xsuite (model, integrator, num_multipole_kicks) per element type; drifts are exact
XSUITE_MODELS = {
    "Bend": ("bend-kick-bend", "uniform", 1),
    "RBend": ("bend-kick-bend", "uniform", 1),
    "Quadrupole": ("mat-kick-mat-exact", "yoshida-6", 1),
    "Sextupole": ("drift-kick-drift-exact", "yoshida-6", 1),
}
FF_QUAD = r"^q(d0|f1)"  # final-focus quads (checked after ARC_QUAD)
ERROR_STAGES = 3  # errors are ramped in, with a tune match after each stage
N_CORRECTORS = 10  # per plane
# relative k1L errors, rms; larger non-arc errors make the lattice unstable
ARC_REL_DK1 = 5e-3
IR_REL_DK1 = 5e-4  # other non-arc quads
FF_REL_DK1 = 1e-5
TRIM_STEP = 1e-6  # corrector kick, rad; every corrector is scanned at +-step
BPM_NOISE = 1e-6  # m, rms per BPM reading
BPM_GAIN_ERROR = 1e-2  # rms, also the prior width in both fits
CORRECTOR_CAL_ERROR = 1e-2  # rms, also the prior width in both fits
QUAD_PRIOR = 1e-2  # prior width relative to |k1L|, in both fits
