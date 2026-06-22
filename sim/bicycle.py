"""Discrete-time kinematic bicycle model simulator.

State:  x = [X, Y, psi, v]
Input:  u = [delta, a]
Output: y = [X, Y, psi]

The dynamics follow the standard kinematic bicycle equations:
    X_{k+1}   = X_k   + v_k * cos(psi_k) * dt
    Y_{k+1}   = Y_k   + v_k * sin(psi_k) * dt
    psi_{k+1} = psi_k + (v_k / L) * tan(delta_k) * dt
    v_{k+1}   = v_k   + a_k * dt
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class KinematicBicycle:
    """Discrete-time kinematic bicycle simulator.

    Parameters
    ----------
    wheel_base : float
        Distance between front and rear axles (metres).
    dt : float
        Sampling period (seconds).
    noise_std : NDArray | float | None
        Standard deviation of additive Gaussian process noise applied to
        each state after every integration step.  If a scalar, the same
        std is used for every state dimension.  *None* disables noise.
    """

    # Dimensions
    NX: int = 4  # state dimension
    NU: int = 2  # input dimension
    NY: int = 3  # output dimension

    def __init__(
        self,
        wheel_base: float = 0.3,
        dt: float = 0.05,
        noise_std: NDArray | float | None = None,
    ) -> None:
        self.wheel_base = wheel_base
        self.dt = dt

        # Normalise noise_std to an array or None
        if noise_std is not None:
            self.noise_std: NDArray | None = (
                np.full(self.NX, noise_std)
                if np.isscalar(noise_std)
                else np.asarray(noise_std, dtype=float)
            )
        else:
            self.noise_std = None

        # Initialise state at the origin
        self.state: NDArray = np.zeros(self.NX)

    # ------------------------------------------------------------------
    def reset(self, state: NDArray | None = None) -> NDArray:
        """Reset the simulator state.

        Parameters
        ----------
        state : array-like of shape (4,), optional
            Desired initial state ``[X, Y, psi, v]``.
            Defaults to the origin ``[0, 0, 0, 0]``.

        Returns
        -------
        y : NDArray
            Output at the reset state.
        """
        if state is not None:
            self.state = np.asarray(state, dtype=float).copy()
        else:
            self.state = np.zeros(self.NX)
        return self.output()

    # ------------------------------------------------------------------
    def step(self, u: NDArray) -> NDArray:
        """Advance the simulator by one time step.

        Parameters
        ----------
        u : array-like of shape (2,)
            Control input ``[delta, a]`` where *delta* is the steering
            angle (rad) and *a* is the longitudinal acceleration (m/s²).

        Returns
        -------
        y : NDArray
            Output after the transition.
        """
        u = np.asarray(u, dtype=float)
        delta, a = u[0], u[1]

        X, Y, psi, v = self.state

        X_next = X + v * np.cos(psi) * self.dt
        Y_next = Y + v * np.sin(psi) * self.dt
        psi_next = psi + (v / self.wheel_base) * np.tan(delta) * self.dt
        v_next = v + a * self.dt

        self.state = np.array([X_next, Y_next, psi_next, v_next])

        # Add process noise if configured
        if self.noise_std is not None:
            self.state += np.random.randn(self.NX) * self.noise_std

        return self.output()

    # ------------------------------------------------------------------
    def output(self) -> NDArray:
        """Return the measured output ``[X, Y, psi]``."""
        return self.state[:self.NY].copy()
