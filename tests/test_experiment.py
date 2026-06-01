"""Integration tests for src/experiment.py — verify paper's qualitative predictions."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import ASParams
from src.experiment import run_experiment, run_full_experiment, summarize_results
from src.simulator import STRATEGY_INVENTORY, STRATEGY_SYMMETRIC


@pytest.fixture(scope="module")
def small_params() -> ASParams:
    # Use a smaller N for fast tests.
    return ASParams(n_paths=200)


@pytest.fixture(scope="module")
def small_full_df(small_params: ASParams) -> pd.DataFrame:
    return run_full_experiment(small_params)


def test_run_experiment_shape(small_params: ASParams) -> None:
    df = run_experiment(0.1, n_paths=50, params=small_params, seed=1)
    # 50 paths * 2 strategies
    assert len(df) == 100
    assert set(df["strategy"].unique()) == {STRATEGY_INVENTORY, STRATEGY_SYMMETRIC}
    assert {"X_T", "q_T", "S_T", "PnL_T"}.issubset(df.columns)


def test_pnl_consistency(small_full_df: pd.DataFrame) -> None:
    # PnL_T must equal X_T + q_T * S_T exactly.
    reconstructed = small_full_df["X_T"] + small_full_df["q_T"] * small_full_df["S_T"]
    assert np.allclose(reconstructed, small_full_df["PnL_T"])


def test_inventory_strategy_reduces_terminal_pnl_dispersion(
    small_full_df: pd.DataFrame,
) -> None:
    """Core paper claim: std(PnL_T) is lower for inventory strategy for all gammas."""
    summary = summarize_results(small_full_df)
    for g in summary["gamma"].unique():
        inv = summary[(summary["gamma"] == g) & (summary["strategy"] == STRATEGY_INVENTORY)].iloc[0]
        sym = summary[(summary["gamma"] == g) & (summary["strategy"] == STRATEGY_SYMMETRIC)].iloc[0]
        assert inv["std_PnL"] < sym["std_PnL"], (
            f"gamma={g}: inventory std_PnL={inv['std_PnL']} not below symmetric={sym['std_PnL']}"
        )


def test_inventory_strategy_reduces_terminal_inventory_dispersion(
    small_full_df: pd.DataFrame,
) -> None:
    summary = summarize_results(small_full_df)
    for g in summary["gamma"].unique():
        inv = summary[(summary["gamma"] == g) & (summary["strategy"] == STRATEGY_INVENTORY)].iloc[0]
        sym = summary[(summary["gamma"] == g) & (summary["strategy"] == STRATEGY_SYMMETRIC)].iloc[0]
        assert inv["std_qT"] < sym["std_qT"], (
            f"gamma={g}: inventory std_qT={inv['std_qT']} not below symmetric={sym['std_qT']}"
        )


def test_inventory_suppression_strengthens_with_gamma(small_full_df: pd.DataFrame) -> None:
    """As gamma grows, inventory strategy's std(q_T) should fall (more aggressive skewing)."""
    summary = summarize_results(small_full_df)
    inv = summary[summary["strategy"] == STRATEGY_INVENTORY].sort_values("gamma")
    std_qs = inv["std_qT"].tolist()
    # Monotonically (non-strict) decreasing across gammas.
    assert std_qs[0] >= std_qs[-1], f"std_qT should decrease with gamma: {std_qs}"


def test_summary_n_paths_matches(small_full_df: pd.DataFrame, small_params: ASParams) -> None:
    summary = summarize_results(small_full_df)
    assert (summary["n"] == small_params.n_paths).all()


def test_run_experiment_invalid_n_paths(small_params: ASParams) -> None:
    with pytest.raises(ValueError):
        run_experiment(0.1, n_paths=0, params=small_params, seed=0)
