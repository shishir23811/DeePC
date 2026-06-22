"""Vanilla (regularised) Data-enabled Predictive Control.

Implements the standard DeePC optimisation from:

    J. Coulson, J. Lygeros, F. Dörfler,
    "Data-Enabled Predictive Control: In the Shallows of the DeePC,"
    European Control Conference, 2019.

The CVXPY problem is compiled **once** using a DPP-compliant formulation
(``sum_squares`` with Cholesky factors instead of ``quad_form``).
``cp.Parameter`` objects allow hot-swapping of initial conditions and
references between solves, enabling OSQP warm-starting.
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np
from numpy.typing import NDArray

from controllers.deepc_base import BaseDeePC


class VanillaDeePC(BaseDeePC):
    """Vanilla DeePC with ℓ₂ regularisation and soft initial conditions.

    Optimisation (DPP-compliant):

        min  ‖L_Q^T (y_f − r)‖²  +  ‖L_R^T u_f‖²
             + λ   ‖g‖²
             + λ_y ‖σ_y‖²
             + λ_u ‖σ_u‖²

        s.t. U_p · g  = u_ini + σ_u
             Y_p · g  = y_ini + σ_y
             u_min  ≤  U_f · g  ≤  u_max

    Both initial-condition constraints are **soft** (via slack variables
    ``σ_u``, ``σ_y``).  This is essential for nonlinear plants where the
    Hankel data cannot perfectly reproduce arbitrary initial windows.

    Parameters
    ----------
    U_data, Y_data : NDArray
        Offline input / output trajectories.
    horizon : int
        Prediction horizon *N*.
    n : int
        Initial-condition depth *T_ini*.
    lam : float
        ℓ₂ regularisation weight on *g*.
    Q : NDArray, optional
        Output weight (p × p).  Defaults to ``I_p``.
    R : NDArray, optional
        Input weight (m × m).  Defaults to ``0.01 · I_m``.
    u_min, u_max : NDArray, optional
        Element-wise input bounds.
    """

    def __init__(
        self,
        U_data: NDArray,
        Y_data: NDArray,
        horizon: int = 20,
        n: int = 6,
        lam: float = 1e-3,
        lam_y: float = 1e3,
        lam_u: float = 1e3,
        Q: NDArray | None = None,
        R: NDArray | None = None,
        u_min: NDArray | None = None,
        u_max: NDArray | None = None,
    ) -> None:
        super().__init__(U_data, Y_data, horizon, n, Q, R, u_min, u_max)
        self.n_ini = n
        self.lam = lam
        self._lam_y = lam_y
        self._lam_u = lam_u

        # Default weight matrices
        if self.Q is None:
            self.Q = np.eye(self.p)
        if self.R is None:
            self.R = 0.01 * np.eye(self.m)

        self.build_hankel()

        # Compile CVXPY problem (done once, DPP-compliant)
        self._compile_problem()

    # ------------------------------------------------------------------
    def _compile_problem(self) -> None:
        """Build a DPP-compliant CVXPY problem for warm-started solves.

        Key change vs. naive ``quad_form``:  we decompose the block-
        diagonal weight matrices via Cholesky and use ``sum_squares``
        so that CVXPY recognises the problem as Disciplined Parametrized
        Programming (DPP).  This enables caching of the compiled problem
        and OSQP warm-starting across calls to :meth:`solve`.
        """
        m, p = self.m, self.p
        N = self.horizon
        n_ini = self.n_ini
        
        # BaseDeePC populated U_p, etc.
        n_cols = self.U_p.shape[1]

        # ── Parameters (updated every call to solve) ──────────────────
        self._u_ini_par = cp.Parameter(m * n_ini)
        self._y_ini_par = cp.Parameter(p * n_ini)
        self._y_ref_par = cp.Parameter(p * N)

        # ── Variables ─────────────────────────────────────────────────
        self._g = cp.Variable(n_cols)
        self._sigma_y = cp.Variable(p * n_ini)
        self._sigma_u = cp.Variable(m * n_ini)

        # ── Predicted future sequences ────────────────────────────────
        u_f = self.U_f @ self._g     # (m·N,)
        y_f = self.Y_f @ self._g     # (p·N,)

        # ── DPP-compliant cost via Cholesky + sum_squares ─────────────
        #    quad_form(x, P) ≡ ‖L^T x‖²  where P = L L^T (Cholesky)
        #    sum_squares(L^T @ affine_expr) is always DPP.
        Q_blk = np.kron(np.eye(N), self.Q)
        R_blk = np.kron(np.eye(N), self.R)

        L_Q = np.linalg.cholesky(Q_blk)   # lower-triangular
        L_R = np.linalg.cholesky(R_blk)

        tracking_err = y_f - self._y_ref_par   # affine in g and y_ref_par
        cost = (
            cp.sum_squares(L_Q.T @ tracking_err)
            + cp.sum_squares(L_R.T @ u_f)
            + self.lam    * cp.sum_squares(self._g)
            + self._lam_y * cp.sum_squares(self._sigma_y)
            + self._lam_u * cp.sum_squares(self._sigma_u)
        )

        constraints: list[cp.Constraint] = [
            self.U_p @ self._g == self._u_ini_par + self._sigma_u,
            self.Y_p @ self._g == self._y_ini_par + self._sigma_y,
            cp.sum(self._g) == 1.0,
        ]

        if self.u_min is not None:
            u_min_tiled = np.tile(self.u_min, N)
            constraints.append(u_f >= u_min_tiled)
        if self.u_max is not None:
            u_max_tiled = np.tile(self.u_max, N)
            constraints.append(u_f <= u_max_tiled)

        self._problem = cp.Problem(cp.Minimize(cost), constraints)

    # ------------------------------------------------------------------
    def solve(
        self,
        u_ini: NDArray,
        y_ini: NDArray,
        y_ref: NDArray,
    ) -> NDArray:
        """Solve the DeePC QP and return the first optimal input.

        See :meth:`BaseDeePC.solve` for parameter descriptions.
        """
        m = self.m

        self._u_ini_par.value = np.asarray(u_ini, dtype=float).flatten()
        self._y_ini_par.value = np.asarray(y_ini, dtype=float).flatten()
        self._y_ref_par.value = np.asarray(y_ref, dtype=float).flatten()

        try:
            self._problem.solve(
                solver=cp.OSQP,
                warm_start=True,
                verbose=False,
            )
        except (cp.SolverError, Exception):
            return np.zeros(m)

        if self._problem.status in ("optimal", "optimal_inaccurate"):
            g_val = self._g.value
            if g_val is None:
                return np.zeros(m)
                
            self.latest_g = g_val
            self.latest_Y_f = self.Y_f @ g_val
            self.latest_U_f = self.U_f @ g_val
            self.latest_sigma_y = self._sigma_y.value

            u_f_val = self.U_f @ g_val          # full future input sequence
            return u_f_val[:m].copy()            # first control action
        else:
            # Fallback: zero input (safe stop)
            return np.zeros(m)
