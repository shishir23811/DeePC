"""Collect open-loop input-output data from the bicycle simulator.

The collected trajectories are used to build the Hankel matrices in the
DeePC controller.  Data is saved to ``data/open_loop.npz`` for later
re-use.
"""

from __future__ import annotations

import os
from typing import Tuple

import numpy as np
from numpy.typing import NDArray

from sim.bicycle import KinematicBicycle
from sim.excitation import generate_pe_input


def collect_open_loop_data(
    simulator: KinematicBicycle,
    N: int,
    dt: float,
    seed: int = 0,
    initial_state: NDArray | None = None,
) -> Tuple[NDArray, NDArray]:
    """Drive the simulator open-loop with PE inputs and record the data.

    Parameters
    ----------
    simulator : KinematicBicycle
        Bicycle simulator instance.
    N : int
        Number of time steps to collect.
    dt : float
        Sampling period (must match the simulator's dt).
    seed : int
        Random seed for the PE input generator.
    initial_state : NDArray, optional
        State to reset the simulator to before collection.  Defaults to
        ``[0, 0, 0, 0.8]`` so that data is collected at a representative
        cruising velocity.

    Returns
    -------
    U_data : NDArray, shape (N, 2)
        Recorded input sequence ``[delta, a]``.
    Y_data : NDArray, shape (N, 3)
        Recorded output sequence ``[X, Y, psi]``.
    """
    # Generate PE inputs
    U_pe = generate_pe_input(N, dt, seed=seed)

    # Reset simulator
    if initial_state is None:
        initial_state = np.array([0.0, 0.0, 0.0, 0.8])
    simulator.reset(state=initial_state)

    U_data: list[NDArray] = []
    Y_data: list[NDArray] = []

    for k in range(N):
        y_k = simulator.output()
        u_k = U_pe[k]
        simulator.step(u_k)
        U_data.append(u_k)
        Y_data.append(y_k)

    U_arr = np.array(U_data)
    Y_arr = np.array(Y_data)

    # Persist to disk
    os.makedirs("data", exist_ok=True)
    np.savez("data/open_loop.npz", U_data=U_arr, Y_data=Y_arr)

    return U_arr, Y_arr
