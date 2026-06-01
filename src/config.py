"""Configuration for Avellaneda-Stoikov (2006) finite-horizon experiment.

All defaults are the paper's parameters (Section 3 / numerical experiment):
    S_0=100, T=1, dt=0.005 -> 200 steps, sigma=2, q_0=0, X_0=0,
    A=140, k=1.5, gamma in {0.01, 0.1, 0.5}, N=1000 Monte Carlo paths.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Tuple, Dict, Any


@dataclass(frozen=True)
class ASParams:
    """Avellaneda-Stoikov finite-horizon model parameters."""

    S0: float = 100.0          # initial mid-price
    T: float = 1.0             # horizon
    dt: float = 0.005          # time step -> 200 intervals
    sigma: float = 2.0         # volatility (price units per sqrt(time))
    q0: int = 0                # initial inventory
    X0: float = 0.0            # initial cash
    A: float = 140.0           # arrival-rate scale
    k: float = 1.5             # arrival-rate decay
    n_paths: int = 1000        # Monte Carlo paths
    gammas: Tuple[float, ...] = (0.01, 0.1, 0.5)
    seed: int = 20240601       # reproducibility seed

    @property
    def n_steps(self) -> int:
        """Number of discrete trading intervals in [0, T]."""
        n = int(round(self.T / self.dt))
        assert abs(n * self.dt - self.T) < 1e-12, "T must be an integer multiple of dt"
        return n

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


DEFAULT_PARAMS = ASParams()
