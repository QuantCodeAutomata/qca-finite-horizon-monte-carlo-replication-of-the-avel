"""Experiment runner for the Avellaneda-Stoikov replication.

Runs N Monte Carlo paths for each gamma and both strategies using
common random numbers across strategies (per the methodology spec).
"""
from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
import pandas as pd

from .config import ASParams
from .simulator import (
    STRATEGY_INVENTORY,
    STRATEGY_SYMMETRIC,
    draw_common_random_numbers,
    simulate_path,
)


def run_experiment(
    gamma: float,
    n_paths: int,
    params: ASParams,
    seed: int,
) -> pd.DataFrame:
    """Run ``n_paths`` Monte Carlo paths for both strategies under CRN.

    Returns a long-format DataFrame with columns:
        path, strategy, gamma, X_T, q_T, S_T, PnL_T, max_p_fill.
    """
    if n_paths <= 0:
        raise ValueError("n_paths must be positive")

    master_rng = np.random.default_rng(seed)
    # Use a SeedSequence so each path gets an independent reproducible substream.
    ss = np.random.SeedSequence(seed)
    child_seeds = ss.spawn(n_paths)

    rows = []
    for i, child in enumerate(child_seeds):
        rng_path = np.random.default_rng(child)
        crn = draw_common_random_numbers(params.n_steps, rng_path)
        for strategy in (STRATEGY_INVENTORY, STRATEGY_SYMMETRIC):
            res = simulate_path(
                strategy,
                gamma=gamma,
                params=params,
                rng=master_rng,  # unused when CRN supplied
                record_history=False,
                common_random_numbers=crn,
            )
            rows.append(
                {
                    "path": i,
                    "strategy": strategy,
                    "gamma": gamma,
                    "X_T": res["X_T"],
                    "q_T": res["q_T"],
                    "S_T": res["S_T"],
                    "PnL_T": res["PnL_T"],
                    "max_p_fill": res["max_p_fill"],
                }
            )
    return pd.DataFrame(rows)


def run_full_experiment(
    params: ASParams,
    gammas: Iterable[float] | None = None,
) -> pd.DataFrame:
    """Run the full experiment across all gammas. Returns concatenated DataFrame."""
    if gammas is None:
        gammas = params.gammas
    pieces = []
    for g in gammas:
        # Mix gamma into the seed so different gamma values explore different paths
        # while remaining reproducible.
        seed = params.seed + int(round(g * 10_000))
        pieces.append(run_experiment(g, params.n_paths, params, seed=seed))
    return pd.concat(pieces, ignore_index=True)


def summarize_results(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate mean/std of terminal P&L and inventory per (gamma, strategy)."""
    agg = (
        df.groupby(["gamma", "strategy"])
        .agg(
            mean_PnL=("PnL_T", "mean"),
            std_PnL=("PnL_T", "std"),
            mean_qT=("q_T", "mean"),
            std_qT=("q_T", "std"),
            n=("PnL_T", "size"),
        )
        .reset_index()
        .sort_values(["gamma", "strategy"])
    )
    return agg


def summarize_to_dict(summary: pd.DataFrame) -> Dict:
    """Convert summary DataFrame to a plain dict for serialization."""
    return summary.to_dict(orient="records")
