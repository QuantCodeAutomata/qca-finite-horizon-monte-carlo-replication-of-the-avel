# Repo Notes (persistent memory)

## Project
Avellaneda-Stoikov (2006) finite-horizon market-making Monte Carlo replication.

## Key design choices
- **Fills:** independent Bernoulli draws on each side (paper-faithful baseline).
- **CRN:** `xi`, `u_ask`, `u_bid` are drawn once per path index and shared
  between inventory and symmetric strategies for clean apples-to-apples
  comparison.
- **State update order:** quotes -> fills -> mid-price update (per the spec).
- **Mid-price:** binomial `S ± sigma*sqrt(dt)`, NOT Gaussian.
- **No special quant lib** (skfolio/vectorbt/etc.) — this is a bespoke
  stochastic-control simulation, custom numpy is the right tool.

## Files
- `src/config.py`     dataclass with all paper parameters.
- `src/simulator.py`  reservation_price, spread, quotes, simulate_path.
- `src/experiment.py` run_experiment, run_full_experiment, summarize_results.
- `src/analysis.py`   matplotlib plots and RESULTS.md writer.

## Known caveat (Bernoulli approximation)
At gamma=0.5 the inventory strategy occasionally produces lambda*dt > 1
when inventory drift pushes quote distances negative.  Per the methodology
spec we **log a warning** and keep going (the Bernoulli draw still gives
a fill since `u < clip_to_1` is always true).  Test
`test_fill_probability_logs_warning_when_breaks_down` covers this case.
For gamma in {0.01, 0.1} the approximation holds strictly.

## How to run
```bash
pip install -r requirements.txt
pytest -q tests/                  # 26 passing
python exp/run_experiment.py      # writes results/RESULTS.md + figures
```
- `exp/run_experiment.py` top-level driver.
- `tests/`            unit + integration tests verifying paper formulas
                       and the two qualitative claims (lower std PnL & std q).

## Run
```
python exp/run_experiment.py
pytest -q
```
