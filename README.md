# DeePC Project – Data-Enabled Predictive Control

A clean, extensible implementation of **Vanilla DeePC** (Data-Enabled Predictive Control) applied to a kinematic bicycle model tracking a figure-eight trajectory.

Based on:
> J. Coulson, J. Lygeros, F. Dörfler, *"Data-Enabled Predictive Control: In the Shallows of the DeePC,"* European Control Conference, 2019.

## Quick Start

```bash
# Install dependencies
pip install numpy scipy cvxpy matplotlib osqp

# Run the experiment
cd deepc_project
python experiments/exp_vanilla_figure8.py
```

All plots are saved to `results/` and metrics are printed to the console.

## Project Structure

```
deepc_project/
├── sim/                        # Simulation & data collection
│   ├── bicycle.py              # Kinematic bicycle simulator
│   ├── references.py           # Figure-eight reference generator
│   ├── excitation.py           # Persistently exciting input signals
│   ├── collect_data.py         # Open-loop data collection
│   └── check_pe.py             # Hankel matrices & PE rank check
├── controllers/                # DeePC controllers
│   ├── deepc_base.py           # Abstract base class
│   └── deepc_vanilla.py        # Vanilla (regularised) DeePC
├── analysis/                   # Post-processing
│   ├── metrics.py              # RMSE, mean/max/min error
│   └── plots.py                # Publication-quality plotting
├── experiments/
│   └── exp_vanilla_figure8.py  # Main experiment script
├── data/                       # Saved offline data  (auto-created)
├── results/                    # Saved plots          (auto-created)
└── README.md
```

## System Description

| Component | Details |
|-----------|---------|
| **State** | `x = [X, Y, ψ, v]` |
| **Input** | `u = [δ, a]` (steering, acceleration) |
| **Output** | `y = [X, Y, ψ]` |
| **Model** | Discrete-time kinematic bicycle (Euler integration) |
| **Controller** | Vanilla DeePC with ℓ₂ regularisation on *g* |
| **Solver** | CVXPY (OSQP primary, SCS fallback) |

## Extending

New DeePC variants (robust, online, reduced-order) can be added by subclassing `BaseDeePC` in `controllers/deepc_base.py` and implementing the `solve()` method.
