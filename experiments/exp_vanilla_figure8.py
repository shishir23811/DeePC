"""Vanilla DeePC -- Figure-Eight Tracking Experiment.

End-to-end workflow
-------------------
1. Compute feedforward control for the figure-eight trajectory.
2. Collect open-loop data *near* the figure-eight by applying
   feedforward + PE perturbation.
3. Verify the persistency-of-excitation (PE) rank condition.
4. Build and compile a Vanilla DeePC controller.
5. Generate a figure-eight reference trajectory.
6. Run a closed-loop receding-horizon simulation.
7. Save all diagnostic plots to ``results/``.
8. Print per-channel tracking metrics.

Key design decisions
~~~~~~~~~~~~~~~~~~~~
* **Augmented output**: y_aug = [X, Y, sin(psi), cos(psi), v].
  - sin/cos heading eliminates angle-wrapping.
  - Including velocity prevents acceleration runaway.

* **Feedforward + PE data collection**: keeps data near the figure-eight
  operating region, critical for nonlinear DeePC.

Run from the project root::

    python experiments/exp_vanilla_figure8.py
"""

from __future__ import annotations

import os
import sys
import time
import warnings
import cvxpy as cp
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning, module="cvxpy")

# ---------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from sim.bicycle import KinematicBicycle
from sim.check_pe import check_persistency
from sim.excitation import generate_pe_input
from sim.references import figure_eight

from controllers.deepc_vanilla import VanillaDeePC

from analysis.metrics import compute_output_statistics
from analysis.plots import (
    plot_xy_trajectory,
    plot_yaw,
    plot_velocity,
    plot_steering_input,
    plot_acceleration_input,
    plot_output_error,
)


# == Helpers ================================================================

def _augment_state(state: np.ndarray) -> np.ndarray:
    """Full state [X, Y, psi, v] -> augmented [X, Y, sin psi, cos psi, v].

    Works for single (4,) or batch (N, 4) inputs.
    """
    s = np.atleast_2d(state)
    out = np.column_stack([
        s[:, 0],              # X
        s[:, 1],              # Y
        np.sin(s[:, 2]),      # sin(psi)
        np.cos(s[:, 2]),      # cos(psi)
        s[:, 3],              # v
    ])
    if state.ndim == 1:
        return out.ravel()
    return out


def _wrap_angle(a: np.ndarray) -> np.ndarray:
    """Wrap angle to [-pi, pi]."""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _compute_feedforward(
    psi_ref: np.ndarray,
    v_ref: np.ndarray,
    dt: float,
    wheel_base: float,
) -> np.ndarray:
    """Feedforward [delta, a] from the reference trajectory."""
    N = len(psi_ref) - 1
    delta_ff = np.zeros(N)
    a_ff = np.zeros(N)

    for k in range(N):
        dpsi = psi_ref[k + 1] - psi_ref[k]
        dv = v_ref[k + 1] - v_ref[k]
        if abs(v_ref[k]) > 1e-3:
            delta_ff[k] = np.arctan(dpsi * wheel_base / (v_ref[k] * dt))
        a_ff[k] = dv / dt

    return np.column_stack([delta_ff, a_ff])


# == Main ===================================================================

def run_vanilla_figure8_experiment() -> None:

    # ------------------------------------------------------------------
    # 0.  Paths
    # ------------------------------------------------------------------
    os.chdir(_PROJECT_ROOT)
    os.makedirs("data", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # ------------------------------------------------------------------
    # 1.  Experiment hyper-parameters
    # ------------------------------------------------------------------
    dt = 0.05
    N_data = 1200               # 60 s = 3 full figure-eight periods
    horizon = 20
    n_ini = 20
    T_sim = 20.0
    N_sim = int(T_sim / dt)     # 400

    m = 2                       # [delta, a]
    p = 4                       # [X, Y, psi, v]

    u_min = np.array([-1.0, -2.0])
    u_max = np.array([1.0,   2.0])

    print("=" * 60)
    print("  Vanilla DeePC -- Figure-Eight Tracking Experiment")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 2.  Offline data collection (feedforward + PE)
    # ------------------------------------------------------------------
    print("\n[1/6] Collecting open-loop data near the figure-eight ...")

    bike = KinematicBicycle(dt=dt)

    # Reference for the data window
    t_data_ref = np.arange(N_data + 1) * dt
    x_d, y_d, psi_d, v_d = figure_eight(t_data_ref)

    # Feedforward
    U_ff = _compute_feedforward(psi_d, v_d, dt, bike.wheel_base)

    # PE perturbation
    U_pe = generate_pe_input(N_data, dt, seed=42)
    pe_scale = 0.005
    U_data = np.clip(U_ff + pe_scale * U_pe, u_min, u_max)
    
    # Initial state = figure-eight start
    init_state = np.array([
        float(x_d[0]), float(y_d[0]),
        float(psi_d[0]), float(v_d[0]),
    ])

    # We will overwrite U_data with the actual inputs applied
    U_data_actual = np.zeros_like(U_data)

    bike.reset(state=init_state)
    S_list: list[np.ndarray] = []
    for k in range(N_data):
        S_list.append(bike.state.copy())
        
        # Simple P-controller to keep data collection near the reference
        psi_err = psi_d[k] - bike.state[2]
        v_err = v_d[k] - bike.state[3]
        
        u_fb = np.array([1.0 * psi_err, 2.0 * v_err])
        
        # Applied input = Feedforward + Feedback + PE
        u_k = U_ff[k] + u_fb + pe_scale * U_pe[k]
        u_k = np.clip(u_k, u_min, u_max)
        
        U_data_actual[k] = u_k
        bike.step(u_k)
        
    S_data = np.array(S_list)  # (N, 4)
    U_data = U_data_actual     # Use the true applied inputs for the Hankel matrix

    # We do NOT augment with sin/cos. We just use [X, Y, psi, v].
    Y_data_clean = S_data.copy()
    Y_data_aug = Y_data_clean.copy()
    
    print(f"      Augmented to 4D [X, Y, psi, v]")

    np.savez("data/open_loop.npz", U_data=U_data, S_data=S_data)
    print(f"      Collected {N_data} samples (feedforward + PE)")
    print(f"      X range:   [{S_data[:,0].min():.2f}, {S_data[:,0].max():.2f}]")
    print(f"      Y range:   [{S_data[:,1].min():.2f}, {S_data[:,1].max():.2f}]")
    print(f"      v range:   [{S_data[:,3].min():.2f}, {S_data[:,3].max():.2f}]")

    # ------------------------------------------------------------------
    # 3.  PE check
    # ------------------------------------------------------------------
    L = n_ini + horizon
    is_pe, rank, req = check_persistency(U_data, L)
    print(f"\n[2/6] PE check: {'PASS' if is_pe else 'FAIL'}  "
          f"(rank = {rank}, required >= {req})")
    if not is_pe:
        print("      WARNING: NOT persistently exciting!")

    # ------------------------------------------------------------------
    # 4.  Build Vanilla DeePC controller
    # ------------------------------------------------------------------
    print("\n[3/6] Building Vanilla DeePC controller ...")

    Q = np.diag([500.0, 500.0, 100.0, 10.0])  # [X, Y, psi, v]
    R = np.diag([0.01, 0.01])                 # [delta, a]

    controller = VanillaDeePC(
        U_data, Y_data_aug,
        horizon=horizon, n=n_ini,
        lam=100.0, lam_y=10.0, lam_u=10.0,
        Q=Q, R=R,
        u_min=u_min, u_max=u_max,
    )
    print("      Controller compiled (DPP, 4D output).")

    # ------------------------------------------------------------------
    # 5.  Generate figure-eight reference
    # ------------------------------------------------------------------
    print("\n[4/6] Generating figure-eight reference ...")
    t_ref = np.arange(N_sim + horizon + 1) * dt
    x_ref, y_ref_arr, psi_ref, v_ref = figure_eight(t_ref)
    print(f"      Reference for t in [0, {t_ref[-1]:.1f}] s  "
          f"({len(t_ref)} points)")

    # ------------------------------------------------------------------
    # 6.  Closed-loop simulation
    # ------------------------------------------------------------------
    print("\n[5/6] Running closed-loop simulation (800 steps) ...", flush=True)

    psi0 = float(psi_ref[0])
    v0   = float(v_ref[0])
    x0   = np.array([float(x_ref[0]), float(y_ref_arr[0]), psi0, v0])
    bike.reset(state=x0)

    # Pre-compute simulation feedforward for warm-up
    U_ff_sim = _compute_feedforward(psi_ref, v_ref, dt, bike.wheel_base)

    # FIFO buffers (4D)
    s0_aug = bike.state.copy()
    u_buffer = np.zeros((n_ini, m))
    y_buffer = np.tile(s0_aug, (n_ini, 1))

    # Logging
    states  = np.zeros((N_sim + 1, 4))
    inputs  = np.zeros((N_sim, m))
    states[0] = bike.state.copy()

    t_start = time.time()
    t0 = t_start
    n_fallback = 0

    for k in range(N_sim):
        s_k_aug = bike.state.copy()

        if k < n_ini:
            u_k = U_ff_sim[k]
        else:
            ref_block = np.column_stack([
                x_ref[k + 1 : k + horizon + 1],
                y_ref_arr[k + 1 : k + horizon + 1],
                psi_ref[k + 1 : k + horizon + 1],
                v_ref[k + 1 : k + horizon + 1],
            ])
            u_k = controller.solve(u_buffer, y_buffer, ref_block)

            if np.allclose(u_k, 0.0) and controller._problem.status not in (
                "optimal", "optimal_inaccurate"
            ):
                n_fallback += 1

        bike.step(u_k)

        inputs[k]     = u_k
        states[k + 1] = bike.state.copy()

        # Divergence check
        err_x = abs(bike.state[0] - x_ref[k + 1])
        err_y = abs(bike.state[1] - y_ref_arr[k + 1])
        if (err_x > 1.0 or err_y > 1.0) and hasattr(controller, 'latest_g'):
            print(f"\n!!! DIVERGENCE DETECTED at step {k} (t={k*dt:.2f}s) !!!")
            print(f"Current State: X={bike.state[0]:.2f}, Y={bike.state[1]:.2f}, psi={np.rad2deg(bike.state[2]):.2f}deg")
            print(f"Reference: X={x_ref[k+1]:.2f}, Y={y_ref_arr[k+1]:.2f}, psi={np.rad2deg(psi_ref[k+1]):.2f}deg")
            print(f"Action taken: delta={np.rad2deg(u_k[0]):.2f}deg, a={u_k[1]:.2f}")
            
            g = controller.latest_g
            top_idx = np.argsort(np.abs(g))[-5:][::-1]
            print(f"Top 5 columns used by solver:")
            for idx in top_idx:
                print(f"  Col {idx}: weight={g[idx]:.4f}")
            
            print(f"Predicted Y_f (first step): X={controller.latest_Y_f[0]:.2f}, Y={controller.latest_Y_f[1]:.2f}")
            print(f"Predicted U_f (first step): delta={np.rad2deg(controller.latest_U_f[0]):.2f}deg")

        u_buffer = np.vstack([u_buffer[1:], u_k.reshape(1, -1)])
        y_buffer = np.vstack([y_buffer[1:], s_k_aug.reshape(1, -1)])

        if (k + 1) % 10 == 0:
            print(f"      step {k + 1:4d}/{N_sim}  ({time.time() - t0:.1f} s elapsed)", flush=True)

    elapsed_total = time.time() - t_start
    print(f"      Simulation complete in {elapsed_total:.1f} s")
    if n_fallback > 0:
        print(f"      WARNING: Solver fallback on {n_fallback} steps")

    # ------------------------------------------------------------------
    # 7.  Extract trajectories
    # ------------------------------------------------------------------
    time_out = np.arange(N_sim + 1) * dt
    time_in  = np.arange(N_sim) * dt

    X_act   = states[:, 0]
    Y_act   = states[:, 1]
    psi_act = states[:, 2]
    v_act   = states[:, 3]

    X_r   = x_ref[: N_sim + 1]
    Y_r   = y_ref_arr[: N_sim + 1]
    psi_r = psi_ref[: N_sim + 1]
    v_r   = v_ref[: N_sim + 1]

    delta_act = inputs[:, 0]
    accel_act = inputs[:, 1]

    # ------------------------------------------------------------------
    # 8.  Save plots
    # ------------------------------------------------------------------
    time_out = np.linspace(0, (k + 1) * dt, k + 2)
    time_ref = np.linspace(0, (k + 1) * dt, k + 2)

    plot_xy_trajectory(
        np.column_stack([x_ref[:k+2], y_ref_arr[:k+2]]),
        np.column_stack([states[:k+2, 0], states[:k+2, 1]]),
        "results/trajectory_xy.png"
    )
    plot_yaw(
        time_out, psi_ref[:k+2], states[:k+2, 2],
        "results/yaw_vs_time.png"
    )
    plot_velocity(time_out, v_ref[:k+2], states[:k+2, 3], "results/velocity_vs_time.png")
    plot_steering_input(time_out[:-1], inputs[:k+1, 0], "results/steering_vs_time.png")
    plot_acceleration_input(time_out[:-1], inputs[:k+1, 1],
                            "results/acceleration_vs_time.png")

    # Errors
    X_r, Y_r = x_ref[:k+1], y_ref_arr[:k+1]
    X_act, Y_act = states[:k+1, 0], states[:k+1, 1]
    
    x_err   = X_act - X_r
    y_err   = Y_act - Y_r
    psi_err = _wrap_angle(states[:k+1, 2] - psi_ref[:k+1])
    v_err   = states[:k+1, 3] - v_ref[:k+1]

    plot_output_error(time_out[:-1], x_err,
                      "X Position Error vs Time",
                      "results/x_error_vs_time.png")
    plot_output_error(time_out[:-1], y_err,
                      "Y Position Error vs Time",
                      "results/y_error_vs_time.png")
    plot_output_error(time_out[:-1], np.rad2deg(psi_err),
                      "Yaw Error (deg) vs Time",
                      "results/yaw_error_vs_time.png")
    plot_output_error(time_out[:-1], v_err,
                      "Velocity Error vs Time",
                      "results/velocity_error_vs_time.png")

    print("      All 8 plots saved.")

    # ------------------------------------------------------------------
    # 9.  Tracking metrics
    # ------------------------------------------------------------------
    stats = compute_output_statistics(
        np.column_stack([X_r, Y_r, np.zeros_like(X_r)]),
        np.column_stack([X_act, Y_act, np.rad2deg(psi_err)]),
        channel_names=["X", "Y", "Yaw (deg)"],
    )

    print("\n" + "=" * 60)
    print("  TRACKING PERFORMANCE METRICS")
    print("=" * 60)
    for ch_name, ch_stats in stats.items():
        print(f"\n  {ch_name}:")
        for metric_name, value in ch_stats.items():
            print(f"      {metric_name:>12s} : {value:.6f}")
    print("\n" + "=" * 60)
    print("  Experiment finished. All results saved to results/")
    print("=" * 60)


# ===========================================================================
if __name__ == "__main__":
    run_vanilla_figure8_experiment()
