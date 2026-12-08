"""Figures comparing the fit methods, as mean ± std over seeds."""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fcc_loco.config import ARC_QUAD, TRIM_STEP

plt.rcParams.update({"font.size": 16, "axes.grid": True, "grid.alpha": 0.3})

COLOURS = {"accelmo": "#2a78d6", "pyloco-svd": "#eb6834", "pyloco-cholesky": "#1baf7a"}
# key: (panel label, factor applied before plotting)
METRICS = {
    "quad": (r"quad $k_1L$ RMSE $[10^{-5}\,\mathrm{m^{-1}}]$", 1e5),
    "corr": (r"quad $k_1L$ correlation $r$", 1.0),
    "bbx": (r"RMS $\Delta\beta_x/\beta_x$ [%]", 100.0),
    "bby": (r"RMS $\Delta\beta_y/\beta_y$ [%]", 100.0),
    "bpm": (r"BPM gain RMSE $[10^{-3}]$", 1e3),
    "corrector": (r"corrector gain RMSE $[10^{-3}]$", 1e3),
}
STAGE_COLOURS = {
    "Jacobian + JᵀJ": "#4c4c6d",
    "eliminate BPM gains": "#9d6b9e",
    "linear solve": "#d1495b",
    "trial model": "#edae49",
    "other": "#b8b8b8",
}
MIN_LABELLED_FRACTION = 0.06  # of the longest bar
# The two pyLOCO solvers give the same fit, so the physics figures show one; drawn in this order
SHOWN = {"pyloco-cholesky": ("pyLOCO", "#d55e00"), "accelmo": ("POCO", "#0072b2")}
SLIDE_STYLE = {"font.size": 14}
BETA_LIMITS = (1e-3, 1e2)  # per cent


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _std(values) -> np.ndarray | None:
    return np.std(values, axis=0) if len(values) > 1 else None


def plot_metrics(tables: dict[str, pd.DataFrame], path: Path) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(13, 13), constrained_layout=True)
    for ax, (key, (label, factor)) in zip(axes.flat, METRICS.items(), strict=True):
        for x, (method, table) in enumerate(tables.items()):
            values = factor * table[key].to_numpy()
            bar = ax.bar(x, values.mean(), yerr=_std(values), capsize=6, color=COLOURS[method])
            ax.bar_label(bar, fmt="%.2f", padding=3)
        ax.set_xticks(range(len(tables)), list(tables))
        ax.set_ylabel(label)
        ax.margins(y=0.15)
        ax.grid(False, axis="x")
    fig.suptitle("Fit accuracy")
    _save(fig, path)


def plot_timing(stages: dict[str, pd.DataFrame], path: Path) -> None:
    """Stacked wall-clock time per stage, one bar per method."""
    totals = {method: table.sum(axis=1) for method, table in stages.items()}
    longest = max(total.mean() for total in totals.values())
    fig, ax = plt.subplots(figsize=(13, 2 + len(stages)), constrained_layout=True)
    for y, (method, table) in enumerate(stages.items()):
        left = 0.0
        for stage, colour in STAGE_COLOURS.items():
            width = table[stage].mean() if stage in table else 0.0
            bar = ax.barh(y, width, left=left, color=colour, label=stage if y == 0 else None)
            if width > MIN_LABELLED_FRACTION * longest:
                ax.bar_label(bar, [f"{width:.0f}"], label_type="center", color="white")
            left += width
        error = _std(totals[method].to_numpy())
        if error is not None:
            ax.errorbar(left, y, xerr=error, color="black", capsize=6)
        spread = 0.0 if error is None else error
        ax.text(left + spread + 0.015 * longest, y, f"{left:.0f} s", va="center")
    ax.set_yticks(range(len(stages)), list(stages))
    widest = max(t.mean() + t.std(ddof=0) for t in totals.values())
    ax.set_xlim(0, widest + 0.12 * longest)
    ax.invert_yaxis()
    ax.grid(False, axis="y")
    ax.set_xlabel("wall-clock time [s]")
    # Stages only one method has must still reach the legend
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in STAGE_COLOURS.values()]
    fig.legend(handles, list(STAGE_COLOURS), frameon=False, loc="outside lower center", ncols=3)
    fig.suptitle("Fit time by stage")
    _save(fig, path)


def _pm(values, scale: float, digits: int = 1) -> str:
    return rf"{scale * np.mean(values):.{digits}f} \pm {scale * np.std(values):.{digits}f}"


def _rms(a) -> float:
    return float(np.sqrt(np.mean(np.square(a))))


def _beta_axis(ax, plane: str) -> None:
    ax.set_yscale("log")
    ax.set_ylim(*BETA_LIMITS)
    ax.set_ylabel(rf"$|\Delta\beta_{plane}/\beta_{plane}|$ [%]")


@plt.rc_context(SLIDE_STYLE)
def plot_beta_beat(fits: dict[str, list], path: Path) -> None:
    """``|Δβ/β|`` along the ring; the band spans the seeds at each position."""
    fig, axes = plt.subplots(2, 1, figsize=(15, 6), sharex=True, constrained_layout=True)
    for ax, plane in zip(axes, "xy", strict=True):
        for method, (label, colour) in SHOWN.items():
            beat = 100 * np.abs([seed[f"bb{plane}"] for seed in fits[method]])
            rms = [_rms(seed) for seed in beat]
            ax.fill_between(
                fits[method][0]["s"] / 1e3,
                beat.min(axis=0),
                beat.max(axis=0),
                color=colour,
                alpha=0.5,
                lw=0.5,
                label=rf"{label}: rms ${_pm(rms, 1, 2)}$ %",
            )
        _beta_axis(ax, plane)
        ax.legend(loc="upper right", ncols=2)
    axes[1].set_xlabel("s [km]")
    _save(fig, path)


@plt.rc_context(SLIDE_STYLE)
def plot_beta_beat_seeds(fits: dict[str, list], plane: str, path: Path) -> None:
    """One plane, one panel per seed."""
    n = len(fits["accelmo"])
    fig, axes = plt.subplots(n, 1, figsize=(15, 2.6 * n), sharex=True, constrained_layout=True)
    for i, ax in enumerate(axes):
        for method, (label, colour) in SHOWN.items():
            beat = 100 * np.abs(fits[method][i][f"bb{plane}"])
            ax.plot(
                fits[method][i]["s"] / 1e3,
                beat,
                color=colour,
                lw=0.7,
                label=f"{label}: rms {_rms(beat):.2f} %",
            )
        _beta_axis(ax, plane)
        ax.legend(loc="upper right", ncols=2, title=f"seed {i + 1}")
    axes[-1].set_xlabel("s [km]")
    _save(fig, path)


@plt.rc_context(SLIDE_STYLE)
def plot_correlations(fits: dict[str, list], path: Path) -> None:
    """Reconstructed against true errors, all seeds; legends give the rmse as mean ± std."""
    names = fits["accelmo"][0]["names"]
    arc = np.array([bool(re.match(ARC_QUAD, n.rsplit(".", 1)[0])) for n in names])
    bpm = np.char.startswith(fits["accelmo"][0]["gain_names"], "bpmgain.")
    # title, axis name, unit, scale, keys, [(legend suffix, mask, marker)], rmse format
    panels = (
        (
            rf"All quads ({len(names)})",
            r"$\Delta K_1L$",
            r" [$10^{-4}$ m$^{-1}$]",
            1e4,
            ("true", "fit"),
            [(" arc", arc, "o"), (" non-arc", ~arc, "x")],
            lambda v: rf"$({_pm(v, 10)})\times10^{{-5}}$ m$^{{-1}}$",
        ),
        (
            f"BPM gains (x, y) ({bpm.sum()})",
            "gain error",
            "",
            1.0,
            ("gain_true", "gain_fit"),
            [("", bpm, "o")],
            lambda v: rf"$({_pm(v, 1e3)})\times10^{{-3}}$",
        ),
        (
            f"Corrector calibrations ({(~bpm).sum()})",
            "kick error",
            " [nrad]",
            1e9 * TRIM_STEP,
            ("gain_true", "gain_fit"),
            [("", ~bpm, "o")],
            lambda v: rf"${_pm(v, 1)}$ nrad",
        ),
    )
    fig, axes = plt.subplots(1, 3, figsize=(17, 6), constrained_layout=True)
    for ax, (title, name, unit, scale, keys, groups, text) in zip(axes, panels, strict=True):
        lim = 0.0
        for method, (label, colour) in reversed(SHOWN.items()):
            for suffix, mask, marker in groups:
                true, fit = (
                    scale * np.array([seed[key][mask] for seed in fits[method]]) for key in keys
                )
                rmse = [_rms(f - t) for f, t in zip(fit, true, strict=True)]
                ax.scatter(
                    true,
                    fit,
                    s=36 if mask.sum() < 100 else 5,
                    marker=marker,
                    color=colour,
                    alpha=0.6,
                    label=f"{label}{suffix}: {text(rmse)}",
                    zorder=3 if method == "accelmo" else 2,
                )
                lim = max(lim, 1.05 * np.abs([true, fit]).max())
        ax.plot([-lim, lim], [-lim, lim], color="black", lw=1, ls="--", zorder=4)
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", title=title)
        ax.set_xlabel(f"True {name}{unit}")
        ax.set_ylabel(f"Reconstructed {name}{unit}")
        ax.legend(loc="upper left", fontsize=10, markerscale=1.5)
    _save(fig, path)


@plt.rc_context(SLIDE_STYLE)
def plot_quad_errors(
    optics: pd.DataFrame, quad_s: np.ndarray, fits: dict[str, list], path: Path
) -> None:
    """Nominal optics above the residual quadrupole error along the ring (seed 1)."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(17, 9), sharex=True, constrained_layout=True)
    s = optics["s"] / 1e3
    top.plot(s, optics["betx"], color="black", lw=1, label=r"$\beta_x$")
    top.plot(s, optics["bety"], color="#7b3fb5", lw=1, ls="--", label=r"$\beta_y$")
    top.set_yscale("log")
    top.set_ylabel(r"$\beta$ [m]")
    twin = top.twinx()
    twin.plot(s, optics["dx"], color="#009e73", lw=1, label=r"$D_x$")
    twin.set_ylabel(r"$D_x$ [m]", color="#009e73")
    twin.grid(False)
    handles = top.get_legend_handles_labels()[0] + twin.get_legend_handles_labels()[0]
    top.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3)
    for method, (label, colour) in SHOWN.items():
        seed = fits[method][0]
        residual = 1e4 * (seed["fit"] - seed["true"])
        bottom.scatter(
            quad_s / 1e3,
            residual,
            s=7,
            color=colour,
            alpha=0.8,
            label=rf"{label}: rms ${10 * _rms(residual):.1f}\times10^{{-5}}$ m$^{{-1}}$",
        )
    bottom.axhline(0, color="black", lw=0.8)
    bottom.set_ylabel(r"$\Delta K_1L_{\rm rec} - \Delta K_1L_{\rm true}$ [$10^{-4}$ m$^{-1}$]")
    bottom.set_xlabel("s [km]")
    bottom.set_xlim(s.min(), s.max())
    bottom.legend(loc="upper right", ncols=2, markerscale=2)
    _save(fig, path)


@plt.rc_context(SLIDE_STYLE)
def plot_time_summary(times: dict[str, pd.DataFrame], path: Path) -> None:
    panels = (
        ("total", "Total time", "Time [min]", 1 / 60, "min"),
        ("per_iteration", "Time per accepted iteration", "Time [s]", 1.0, "s"),
    )
    colours = {"accelmo": "#0072b2", "pyloco-svd": "#888888", "pyloco-cholesky": "#d55e00"}
    labels = {"accelmo": "POCO", "pyloco-svd": "pyLOCO\nSVD", "pyloco-cholesky": "pyLOCO\nCholesky"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, (key, title, ylabel, factor, unit) in zip(axes, panels, strict=True):
        for x, (method, table) in enumerate(times.items()):
            values = factor * table[key].to_numpy()
            bar = ax.bar(
                x, values.mean(), width=0.6, yerr=_std(values), capsize=7, color=colours[method]
            )
            ax.bar_label(
                bar, [f"{values.mean():.1f} ± {values.std():.1f} {unit}"], padding=4, fontsize=12
            )
        ax.set_xticks(range(len(times)), [labels[m] for m in times])
        ax.set(title=title, ylabel=ylabel)
        ax.margins(y=0.15)
        ax.grid(False, axis="x")
    _save(fig, path)
