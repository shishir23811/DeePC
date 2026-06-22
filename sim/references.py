"""Reference trajectory generators.

Only the figure-eight reference is implemented.  Additional trajectories
(circles, lane-changes, …) can be added following the same signature
convention.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from numpy.typing import NDArray


def figure_eight(
    t: NDArray | float,
    A_x: float = 2.0,
    A_y: float = 1.0,
    period: float = 20.0,
) -> Tuple[NDArray, NDArray, NDArray, NDArray]:
    """Compute figure-eight reference at time *t*.

    The path is a Lissajous curve:
        X(t) = A_x · sin(ω·t)
        Y(t) = A_y · sin(2·ω·t)

    The heading ``psi`` and speed ``v`` are derived analytically from
    the time derivatives of the position.

    Parameters
    ----------
    t : float or 1-D array
        Time instant(s) at which to evaluate the reference.
    A_x : float
        Amplitude in the X direction (metres).
    A_y : float
        Amplitude in the Y direction (metres).
    period : float
        Duration of one full figure-eight loop (seconds).

    Returns
    -------
    x_ref, y_ref, psi_ref, v_ref : NDArray
        Reference position, yaw, and longitudinal velocity.
        If *t* is an array, each return value has the same shape.
        ``psi_ref`` is unwrapped for continuity when *t* is an array.
    """
    t = np.asarray(t, dtype=float)
    omega = 2.0 * np.pi / period

    # Position
    x_ref = A_x * np.sin(omega * t)
    y_ref = A_y * np.sin(2.0 * omega * t)

    # Velocity components (analytic derivatives)
    dx = A_x * omega * np.cos(omega * t)
    dy = 2.0 * A_y * omega * np.cos(2.0 * omega * t)

    # Heading and speed
    psi_ref = np.arctan2(dy, dx)
    v_ref = np.sqrt(dx ** 2 + dy ** 2)

    # Unwrap heading for smooth tracking when given an array of times
    if psi_ref.ndim >= 1 and psi_ref.size > 1:
        psi_ref = np.unwrap(psi_ref)

    return x_ref, y_ref, psi_ref, v_ref
