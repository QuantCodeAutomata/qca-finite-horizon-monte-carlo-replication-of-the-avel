"""Avellaneda-Stoikov (2006) finite-horizon market-making simulator.

Custom — Context7 confirms no library covers this bespoke stochastic-control
simulation; numpy primitives suffice (paper Sections 2-3).

Two strategies are implemented sharing a common spread:
    spread_t = gamma * sigma^2 * (T - t) + (2 / gamma) * ln(1 + gamma / k)

Inventory strategy (paper Eqs. 22-23):
    r_t = S_t - q_t * gamma * sigma^2 * (T - t)
    p^a_t = r_t + spread_t / 2
    p^b_t = r_t - spread_t / 2

Symmetric benchmark:
    p^a_t = S_t + spread_t / 2
    p^b_t = S_t - spread_t / 2

Mid-price discretization (paper-faithful binomial):
    S_{t+dt} = S_t + xi_t * sigma * sqrt(dt),   xi_t in {+1,-1} eq. prob.

Fills: independent Bernoulli draws each side with probability lambda * dt,
where lambda^a = A * exp(-k * delta^a), lambda^b = A * exp(-k * delta^b),
and delta^a = p^a - S, delta^b = S - p^b.
"""
from __future__ import annotations

import logging
import math
from typing import Dict, Tuple

import numpy as np

from .config import ASParams

logger = logging.getLogger(__name__)

STRATEGY_INVENTORY = "inventory"
STRATEGY_SYMMETRIC = "symmetric"
VALID_STRATEGIES = (STRATEGY_INVENTORY, STRATEGY_SYMMETRIC)


def _validate_strategy(name: str) -> None:
    if name not in VALID_STRATEGIES:
        raise ValueError(
            f"Unknown strategy '{name}'. Expected one of {VALID_STRATEGIES}."
        )


def reservation_price(S: float, q: int, gamma: float, sigma: float, tau: float) -> float:
    """Inventory-adjusted reservation price r_t = S_t - q * gamma * sigma^2 * (T - t)."""
    return S - q * gamma * sigma * sigma * tau


def spread(gamma: float, sigma: float, k: float, tau: float) -> float:
    """Optimal bid-ask spread: gamma*sigma^2*tau + (2/gamma)*ln(1 + gamma/k)."""
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    return gamma * sigma * sigma * tau + (2.0 / gamma) * math.log1p(gamma / k)


def quotes(
    strategy: str,
    S: float,
    q: int,
    gamma: float,
    sigma: float,
    k: float,
    tau: float,
) -> Tuple[float, float, float]:
    """Return (p_ask, p_bid, r) according to the requested strategy.

    For the symmetric benchmark, the returned ``r`` equals ``S`` (no skew).
    """
    _validate_strategy(strategy)
    sp = spread(gamma, sigma, k, tau)
    if strategy == STRATEGY_INVENTORY:
        r = reservation_price(S, q, gamma, sigma, tau)
    else:
        r = S
    p_ask = r + 0.5 * sp
    p_bid = r - 0.5 * sp
    return p_ask, p_bid, r


def simulate_path(
    strategy_name: str,
    gamma: float,
    params: ASParams,
    rng: np.random.Generator,
    *,
    record_history: bool = False,
    common_random_numbers: Dict[str, np.ndarray] | None = None,
) -> Dict[str, object]:
    """Simulate a single Monte Carlo path for one strategy.

    Parameters
    ----------
    strategy_name : 'inventory' or 'symmetric'.
    gamma         : risk aversion parameter.
    params        : :class:`ASParams` model parameters.
    rng           : NumPy generator (used only if ``common_random_numbers`` is None).
    record_history: if True, return full path-level arrays.
    common_random_numbers: optional dict with keys
        ``xi`` (shape (n_steps,), values in {+1,-1}),
        ``u_ask`` (shape (n_steps,), Uniform[0,1)),
        ``u_bid`` (shape (n_steps,), Uniform[0,1)).
        When supplied, the inventory and symmetric runs of a given path share streams.

    Returns
    -------
    dict with keys 'X_T', 'q_T', 'PnL_T', 'S_T', and (if record_history) arrays.
    """
    _validate_strategy(strategy_name)
    if gamma <= 0:
        raise ValueError("gamma must be positive")

    n = params.n_steps
    dt = params.dt
    sigma = params.sigma
    k = params.k
    A = params.A
    sqrt_dt = math.sqrt(dt)

    # Random streams
    if common_random_numbers is None:
        xi = rng.choice(np.array([-1.0, 1.0]), size=n)
        u_ask = rng.random(size=n)
        u_bid = rng.random(size=n)
    else:
        xi = common_random_numbers["xi"]
        u_ask = common_random_numbers["u_ask"]
        u_bid = common_random_numbers["u_bid"]
        if not (len(xi) == len(u_ask) == len(u_bid) == n):
            raise ValueError("CRN arrays must have length n_steps")

    S = float(params.S0)
    q = int(params.q0)
    X = float(params.X0)

    if record_history:
        S_hist = np.empty(n + 1, dtype=np.float64)
        q_hist = np.empty(n + 1, dtype=np.int64)
        X_hist = np.empty(n + 1, dtype=np.float64)
        r_hist = np.empty(n + 1, dtype=np.float64)
        pa_hist = np.empty(n + 1, dtype=np.float64)
        pb_hist = np.empty(n + 1, dtype=np.float64)
        lam_a_hist = np.empty(n + 1, dtype=np.float64)
        lam_b_hist = np.empty(n + 1, dtype=np.float64)
        S_hist[0] = S
        q_hist[0] = q
        X_hist[0] = X

    max_p_fill_seen = 0.0

    for i in range(n):
        t = i * dt
        tau = params.T - t  # time-to-horizon at start of interval

        p_ask, p_bid, r = quotes(strategy_name, S, q, gamma, sigma, k, tau)
        delta_a = p_ask - S
        delta_b = S - p_bid

        lam_a = A * math.exp(-k * delta_a)
        lam_b = A * math.exp(-k * delta_b)

        p_ask_fill = lam_a * dt
        p_bid_fill = lam_b * dt
        if p_ask_fill > max_p_fill_seen:
            max_p_fill_seen = p_ask_fill
        if p_bid_fill > max_p_fill_seen:
            max_p_fill_seen = p_bid_fill

        if record_history:
            r_hist[i] = r
            pa_hist[i] = p_ask
            pb_hist[i] = p_bid
            lam_a_hist[i] = lam_a
            lam_b_hist[i] = lam_b

        # Independent Bernoulli fills (paper-faithful baseline; documented choice).
        if u_ask[i] < p_ask_fill:
            q -= 1
            X += p_ask
        if u_bid[i] < p_bid_fill:
            q += 1
            X -= p_bid

        # Mid-price update last (per the recommended state-update order).
        S = S + xi[i] * sigma * sqrt_dt

        if record_history:
            S_hist[i + 1] = S
            q_hist[i + 1] = q
            X_hist[i + 1] = X

    if max_p_fill_seen > 1.0 + 1e-9:
        logger.warning(
            "Bernoulli fill probability exceeded 1.0 (max=%.4f); "
            "Poisson approximation breaks down.",
            max_p_fill_seen,
        )

    PnL_T = X + q * S
    out: Dict[str, object] = {
        "X_T": X,
        "q_T": q,
        "S_T": S,
        "PnL_T": PnL_T,
        "max_p_fill": max_p_fill_seen,
    }
    if record_history:
        # Terminal-step diagnostics (no quoting after final mid update).
        r_hist[n] = (
            reservation_price(S, q, gamma, sigma, 0.0)
            if strategy_name == STRATEGY_INVENTORY
            else S
        )
        pa_hist[n] = np.nan
        pb_hist[n] = np.nan
        lam_a_hist[n] = np.nan
        lam_b_hist[n] = np.nan
        out.update(
            {
                "S": S_hist,
                "q": q_hist,
                "X": X_hist,
                "r": r_hist,
                "p_ask": pa_hist,
                "p_bid": pb_hist,
                "lambda_a": lam_a_hist,
                "lambda_b": lam_b_hist,
            }
        )
    return out


def draw_common_random_numbers(
    n_steps: int, rng: np.random.Generator
) -> Dict[str, np.ndarray]:
    """Draw shared random streams so both strategies see identical environment."""
    return {
        "xi": rng.choice(np.array([-1.0, 1.0]), size=n_steps),
        "u_ask": rng.random(size=n_steps),
        "u_bid": rng.random(size=n_steps),
    }
