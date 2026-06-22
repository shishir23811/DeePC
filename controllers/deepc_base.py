"""Abstract base class for Data-enabled Predictive Control (DeePC) variants.

All concrete DeePC controllers (Vanilla, Robust, Reduced-order, …) should
inherit from :class:`BaseDeePC` and implement the :meth:`solve` method.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

from sim.check_pe import hankel


class BaseDeePC(ABC):
    """Base class for DeePC controllers.

    This class owns the offline data and the Hankel-matrix construction,
    which are shared across all DeePC formulations.

    Parameters
    ----------
    U_data : NDArray, shape (T, m)
        Offline input trajectory.
    Y_data : NDArray, shape (T, p)
        Offline output trajectory.
    horizon : int
        Prediction horizon *N*.
    n : int
        Number of past (initial-condition) steps *T_ini*.
    Q : NDArray, shape (p, p), optional
        Output tracking weight matrix.
    R : NDArray, shape (m, m), optional
        Input penalty weight matrix.
    u_min : NDArray, shape (m,), optional
        Element-wise lower bound on the control input.
    u_max : NDArray, shape (m,), optional
        Element-wise upper bound on the control input.
    """

    def __init__(
        self,
        U_data: NDArray,
        Y_data: NDArray,
        horizon: int,
        n: int,
        Q: NDArray | None = None,
        R: NDArray | None = None,
        u_min: NDArray | None = None,
        u_max: NDArray | None = None,
    ) -> None:
        self.U_data = np.asarray(U_data, dtype=float)
        self.Y_data = np.asarray(Y_data, dtype=float)
        self.horizon = horizon
        self.n = n  # T_ini

        self.m: int = self.U_data.shape[1]  # input dimension
        self.p: int = self.Y_data.shape[1]  # output dimension

        # Weight matrices (concrete sub-classes set proper defaults)
        self.Q = Q
        self.R = R

        # Input constraints
        self.u_min = np.asarray(u_min, dtype=float) if u_min is not None else None
        self.u_max = np.asarray(u_max, dtype=float) if u_max is not None else None

        # Placeholders filled by build_hankel()
        self.U_p: NDArray | None = None
        self.U_f: NDArray | None = None
        self.Y_p: NDArray | None = None
        self.Y_f: NDArray | None = None

    # ------------------------------------------------------------------
    def build_hankel(self) -> None:
        """Construct and partition Hankel matrices from the stored data.

        The total Hankel depth is ``L = n + horizon``.  The matrices are
        split into **past** blocks (depth *n*) and **future** blocks
        (depth *horizon*).
        """
        L = self.n + self.horizon
        m, p = self.m, self.p

        H_u = hankel(self.U_data, L)
        H_y = hankel(self.Y_data, L)

        self.U_p = H_u[: m * self.n, :]
        self.U_f = H_u[m * self.n :, :]
        self.Y_p = H_y[: p * self.n, :]
        self.Y_f = H_y[p * self.n :, :]

    # ------------------------------------------------------------------
    @abstractmethod
    def solve(
        self,
        u_ini: NDArray,
        y_ini: NDArray,
        y_ref: NDArray,
    ) -> NDArray:
        """Compute the optimal control action for the current time step.

        Parameters
        ----------
        u_ini : NDArray, shape (n, m)
            Most recent *n* applied inputs (initial-condition window).
        y_ini : NDArray, shape (n, p)
            Most recent *n* measured outputs (initial-condition window).
        y_ref : NDArray, shape (horizon, p)
            Reference output over the prediction horizon.

        Returns
        -------
        u : NDArray, shape (m,)
            First element of the optimal input sequence (receding-horizon).
        """
        raise NotImplementedError
