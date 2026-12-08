"""The scan both codes fit, and what each fit returns."""

import pickle
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from fcc_loco.lattice import Corrector
from fcc_loco.timing import Stopwatch


@dataclass
class ScanData:
    correctors: list[Corrector]
    k1l: dict[str, float]  # nominal k1L of every fitted quadrupole
    truth: dict[str, float]  # <quad>.dk1l
    gains: dict[str, float]  # bpmgain.<x|y>.<BPM> and corrgain.<CORRECTOR>
    targets: dict[tuple[str, float], pd.DataFrame]  # (corrector, step) -> X, ERRX, Y, ERRY


@dataclass
class FitOutcome:
    dk1l: dict[str, float]
    gains: dict[str, float]
    chi2: list[float]  # one per accepted iteration
    watch: Stopwatch


def data_path(directory: Path) -> Path:
    return directory / "data.pkl"


def load_data(directory: Path) -> ScanData:
    return pickle.loads(data_path(directory).read_bytes())


def save_data(directory: Path, data: ScanData) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    data_path(directory).write_bytes(pickle.dumps(data))
