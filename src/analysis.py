"""Plotting and reporting utilities for the AS replication."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import ASParams
from .simulator import (
    STRATEGY_INVENTORY,
    STRATEGY_SYMMETRIC,
    draw_common_random_numbers,
    simulate_path,
)


def plot_sample_path(
    gamma: float,
    params: ASParams,
    out_path: Path,
    seed: int = 12345,
) -> Path:
    """Render a single-path diagnostic plot for both strategies (CRN)."""
    rng = np.random.default_rng(seed)
    crn = draw_common_random_numbers(params.n_steps, rng)
    inv = simulate_path(
        STRATEGY_INVENTORY,
        gamma,
        params,
        rng,
        record_history=True,
        common_random_numbers=crn,
    )
    sym = simulate_path(
        STRATEGY_SYMMETRIC,
        gamma,
        params,
        rng,
        record_history=True,
        common_random_numbers=crn,
    )
    t = np.arange(params.n_steps + 1) * params.dt

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    ax = axes[0]
    ax.plot(t, inv["S"], label="Mid-price $S_t$", color="black", lw=1.2)
    ax.plot(t, inv["r"], label="Reservation $r_t$ (inventory)", color="tab:blue", lw=1.0)
    # Plot quotes only for first n_steps points (no quotes at terminal node).
    ax.plot(t[:-1], inv["p_ask"][:-1], label="$p^a_t$ inventory", color="tab:red", lw=0.7, alpha=0.7)
    ax.plot(t[:-1], inv["p_bid"][:-1], label="$p^b_t$ inventory", color="tab:green", lw=0.7, alpha=0.7)
    ax.set_ylabel("Price")
    ax.set_title(f"Sample path diagnostics — gamma={gamma}")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)

    ax2 = axes[1]
    ax2.plot(t, inv["q"], label="Inventory $q_t$ (inventory strategy)", color="tab:blue")
    ax2.plot(t, sym["q"], label="Inventory $q_t$ (symmetric strategy)", color="tab:orange")
    ax2.axhline(0.0, color="grey", lw=0.5)
    ax2.set_xlabel("Time")
    ax2.set_ylabel("Shares")
    ax2.legend(loc="best", fontsize=8)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def plot_pnl_histograms(
    df: pd.DataFrame, gamma: float, out_path: Path, bins: int = 40
) -> Path:
    """Overlay histograms of terminal P&L for both strategies at a given gamma."""
    sub = df[df["gamma"] == gamma]
    inv_pnl = sub.loc[sub["strategy"] == STRATEGY_INVENTORY, "PnL_T"].to_numpy()
    sym_pnl = sub.loc[sub["strategy"] == STRATEGY_SYMMETRIC, "PnL_T"].to_numpy()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(sym_pnl, bins=bins, alpha=0.55, label="Symmetric", color="tab:orange")
    ax.hist(inv_pnl, bins=bins, alpha=0.55, label="Inventory", color="tab:blue")
    ax.axvline(inv_pnl.mean(), color="tab:blue", lw=1.0, ls="--")
    ax.axvline(sym_pnl.mean(), color="tab:orange", lw=1.0, ls="--")
    ax.set_xlabel(r"Terminal P&L $\Pi_T$")
    ax.set_ylabel("Frequency")
    ax.set_title(f"Terminal P&L distribution — gamma={gamma}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def plot_qT_histograms(
    df: pd.DataFrame, gamma: float, out_path: Path, bins: int = 40
) -> Path:
    """Overlay histograms of terminal inventory q_T for both strategies."""
    sub = df[df["gamma"] == gamma]
    inv_q = sub.loc[sub["strategy"] == STRATEGY_INVENTORY, "q_T"].to_numpy()
    sym_q = sub.loc[sub["strategy"] == STRATEGY_SYMMETRIC, "q_T"].to_numpy()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(sym_q, bins=bins, alpha=0.55, label="Symmetric", color="tab:orange")
    ax.hist(inv_q, bins=bins, alpha=0.55, label="Inventory", color="tab:blue")
    ax.set_xlabel(r"Terminal inventory $q_T$")
    ax.set_ylabel("Frequency")
    ax.set_title(f"Terminal inventory distribution — gamma={gamma}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def write_results_markdown(
    summary: pd.DataFrame,
    plot_paths: Dict[str, Path],
    params: ASParams,
    out_path: Path,
) -> Path:
    """Compose a RESULTS.md summarizing the experiment."""
    lines = []
    lines.append("# Results — Avellaneda-Stoikov (2006) Finite-Horizon Replication\n")
    lines.append("## Parameters\n")
    for k, v in params.to_dict().items():
        lines.append(f"- **{k}** = {v}")
    lines.append("")
    lines.append("## Summary statistics across Monte Carlo paths\n")
    lines.append(
        "Terminal P&L $\\Pi_T = X_T + q_T S_T$ and terminal inventory $q_T$. "
        "Common random numbers are used across strategies within each path.\n"
    )
    pretty = summary.copy()
    for col in ("mean_PnL", "std_PnL", "mean_qT", "std_qT"):
        pretty[col] = pretty[col].round(4)
    lines.append(pretty.to_markdown(index=False))
    lines.append("")

    # Key qualitative checks (mirrors research_objectives item 7).
    lines.append("## Qualitative checks (paper expectations)\n")
    grouped = summary.set_index(["gamma", "strategy"])
    for g in sorted(summary["gamma"].unique()):
        inv = grouped.loc[(g, STRATEGY_INVENTORY)]
        sym = grouped.loc[(g, STRATEGY_SYMMETRIC)]
        lines.append(f"### gamma = {g}")
        lines.append(
            f"- std(PnL_T): inventory={inv['std_PnL']:.4f} vs symmetric={sym['std_PnL']:.4f} "
            f"-> inventory is {'lower ✔' if inv['std_PnL'] < sym['std_PnL'] else 'NOT lower ✘'}"
        )
        lines.append(
            f"- std(q_T):  inventory={inv['std_qT']:.4f} vs symmetric={sym['std_qT']:.4f} "
            f"-> inventory is {'lower ✔' if inv['std_qT'] < sym['std_qT'] else 'NOT lower ✘'}"
        )
        lines.append(
            f"- mean(PnL_T): inventory={inv['mean_PnL']:.4f} vs symmetric={sym['mean_PnL']:.4f}"
        )
        lines.append("")

    lines.append("## Figures\n")
    for label, p in plot_paths.items():
        lines.append(f"![{label}]({p.name})")
        lines.append("")
    out_path.write_text("\n".join(lines))
    return out_path
