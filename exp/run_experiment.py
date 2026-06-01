"""Top-level experiment script.

Runs the Avellaneda-Stoikov (2006) finite-horizon replication for all
gammas, writes:
    - results/summary.csv         (per-gamma per-strategy aggregates)
    - results/paths.csv           (per-path terminal outputs)
    - results/sample_path_gamma_*.png
    - results/pnl_hist_gamma_*.png
    - results/qT_hist_gamma_*.png
    - results/RESULTS.md
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

# Allow running as a plain script: ``python exp/run_experiment.py``
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis import (  # noqa: E402
    plot_pnl_histograms,
    plot_qT_histograms,
    plot_sample_path,
    write_results_markdown,
)
from src.config import DEFAULT_PARAMS  # noqa: E402
from src.experiment import run_full_experiment, summarize_results  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("exp")


def main() -> None:
    params = DEFAULT_PARAMS
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    log.info("Running full experiment: gammas=%s, N=%d", params.gammas, params.n_paths)
    df = run_full_experiment(params)
    df.to_csv(results_dir / "paths.csv", index=False)
    log.info("Stored per-path outputs: %d rows", len(df))

    summary = summarize_results(df)
    summary.to_csv(results_dir / "summary.csv", index=False)
    log.info("Summary:\n%s", summary.to_string(index=False))

    plot_paths = {}
    for g in params.gammas:
        sp = results_dir / f"sample_path_gamma_{g}.png"
        ph = results_dir / f"pnl_hist_gamma_{g}.png"
        qh = results_dir / f"qT_hist_gamma_{g}.png"
        plot_sample_path(g, params, sp)
        plot_pnl_histograms(df, g, ph)
        plot_qT_histograms(df, g, qh)
        plot_paths[f"sample-path gamma={g}"] = sp
        plot_paths[f"PnL histogram gamma={g}"] = ph
        plot_paths[f"qT histogram gamma={g}"] = qh

    write_results_markdown(summary, plot_paths, params, results_dir / "RESULTS.md")
    log.info("Wrote results to %s", results_dir)


if __name__ == "__main__":
    main()
