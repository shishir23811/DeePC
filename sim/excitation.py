"""Generate persistently exciting (PE) input signals for offline data collection.

The default strategy uses a multi-sine signal — a sum of sinusoids at
distinct, randomly chosen frequencies — which provides rich spectral
content and satisfies the PE condition for a wide range of Hankel depths.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def generate_pe_input(
    N: int,
    dt: float,
    seed: int = 0,
    n_harmonics: int = 20,
    delta_bounds: tuple[float, float] = (-0.4, 0.4),
    accel_bounds: tuple[float, float] = (-1.0, 1.0),
) -> NDArray:
    """Return a ``(N, 2)`` array of persistently exciting ``[delta, a]`` inputs.

    Parameters
    ----------
    N : int
        Number of time steps.
    dt : float
        Sampling period (seconds).
    seed : int
        Random seed for reproducibility.
    n_harmonics : int
        Number of sinusoidal harmonics summed per channel.
    delta_bounds : tuple
        Clipping bounds for the steering angle (rad).
    accel_bounds : tuple
        Clipping bounds for the acceleration (m/s²).

    Returns
    -------
    U : NDArray, shape (N, 2)
        Persistently exciting input sequence.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(N) * dt

    def _multi_sine(
        rng: np.random.Generator,
        t: NDArray,
        n_harm: int,
        freq_range: tuple[float, float] = (0.05, 3.0),
        amp_range: tuple[float, float] = (0.03, 0.15),
    ) -> NDArray:
        """Sum of sinusoids with random frequencies, amplitudes, and phases."""
        signal = np.zeros_like(t)
        freqs = rng.uniform(*freq_range, size=n_harm)
        amps = rng.uniform(*amp_range, size=n_harm)
        phases = rng.uniform(0, 2.0 * np.pi, size=n_harm)
        for f, a, p in zip(freqs, amps, phases):
            signal += a * np.sin(2.0 * np.pi * f * t + p)
        return signal

    # Steering channel
    delta = _multi_sine(rng, t, n_harmonics)
    delta = np.clip(delta, *delta_bounds)

    # Acceleration channel
    accel = _multi_sine(rng, t, n_harmonics, amp_range=(0.05, 0.25))
    accel = np.clip(accel, *accel_bounds)

    return np.column_stack([delta, accel])
