"""Publication-quality plotting utilities for DeePC experiments.

Every function writes its figure directly to *save_path* and **never**
calls ``plt.show()``.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — no windows

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

# ── Global style ──────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "lines.linewidth": 2,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

# Colour palette
_C_REF = "#2196F3"   # blue  – reference
_C_ACT = "#FF5722"   # red   – actual
_C_ERR = "#4CAF50"   # green – error
_C_IN1 = "#9C27B0"   # purple – input ch-1
_C_IN2 = "#FF9800"   # orange – input ch-2


def _save(fig: plt.Figure, path: str) -> None:
    """Save and close a figure."""
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ── Public API ────────────────────────────────────────────────────────

def plot_xy_trajectory(
    reference: NDArray,
    actual: NDArray,
    save_path: str,
) -> None:
    """XY bird's-eye plot.

    Parameters
    ----------
    reference : (N, 2) – columns are ``[X_ref, Y_ref]``.
    actual    : (N, 2) – columns are ``[X_act, Y_act]``.
    save_path : str – file path for the saved figure.
    """
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot(reference[:, 0], reference[:, 1],
            "--", color=_C_REF, linewidth=1.8, label="Reference")
    ax.plot(actual[:, 0], actual[:, 1],
            color=_C_ACT, linewidth=1.5, label="Actual")
    # Mark start
    ax.plot(actual[0, 0], actual[0, 1], "o", color=_C_ACT,
            markersize=8, zorder=5, label="Start")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("XY Trajectory")
    ax.legend()
    ax.set_aspect("equal", adjustable="datalim")
    _save(fig, save_path)


def plot_yaw(
    time: NDArray,
    yaw_ref: NDArray,
    yaw_actual: NDArray,
    save_path: str,
) -> None:
    """Yaw angle vs. time."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(time, np.rad2deg(yaw_ref), "--", color=_C_REF, label="Reference")
    ax.plot(time, np.rad2deg(yaw_actual), color=_C_ACT, label="Actual")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Yaw (deg)")
    ax.set_title("Yaw Angle vs Time")
    ax.legend()
    _save(fig, save_path)


def plot_velocity(
    time: NDArray,
    v_ref: NDArray,
    v_actual: NDArray,
    save_path: str,
) -> None:
    """Longitudinal velocity vs. time."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(time, v_ref, "--", color=_C_REF, label="Reference")
    ax.plot(time, v_actual, color=_C_ACT, label="Actual")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Velocity (m/s)")
    ax.set_title("Longitudinal Velocity vs Time")
    ax.legend()
    _save(fig, save_path)


def plot_steering_input(
    time: NDArray,
    delta: NDArray,
    save_path: str,
) -> None:
    """Steering angle input vs. time."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(time, np.rad2deg(delta), color=_C_IN1, linewidth=1.4)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Steering δ (deg)")
    ax.set_title("Steering Input vs Time")
    _save(fig, save_path)


def plot_acceleration_input(
    time: NDArray,
    acceleration: NDArray,
    save_path: str,
) -> None:
    """Acceleration input vs. time."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(time, acceleration, color=_C_IN2, linewidth=1.4)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Acceleration (m/s²)")
    ax.set_title("Acceleration Input vs Time")
    _save(fig, save_path)


def plot_output_error(
    time: NDArray,
    error: NDArray,
    title: str,
    save_path: str,
) -> None:
    """Generic per-channel tracking-error plot."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(time, error, color=_C_ERR, linewidth=1.4)
    ax.axhline(0, color="grey", linewidth=0.8, linestyle=":")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Error")
    ax.set_title(title)
    _save(fig, save_path)
