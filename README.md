# Avellaneda-Stoikov (2006) Finite-Horizon Market-Making Replication

Monte-Carlo replication of the inventory-based market-making strategy from
*High-frequency trading in a limit order book* (Avellaneda & Stoikov, 2006),
compared against a symmetric quoting benchmark that uses the same optimal
spread but centers quotes on the mid-price rather than on the reservation
price.

## Methodology

For each gamma ∈ {0.01, 0.1, 0.5} we simulate `N = 1000` Monte Carlo paths.
A path is 200 time steps with `dt = 0.005` and `T = 1`. The mid-price
evolves as the paper-faithful binomial discretization

    S_{t+dt} = S_t ± sigma * sqrt(dt),   sigma = 2

with equal probability. The optimal spread is

    spread_t = gamma * sigma^2 * (T - t) + (2 / gamma) * ln(1 + gamma / k)

and quotes are placed using `A = 140`, `k = 1.5`:

* **Inventory strategy:** centered on `r_t = S_t - q_t * gamma * sigma^2 * (T - t)`.
* **Symmetric benchmark:** centered on `S_t`.

Fills follow independent Bernoulli draws with probability `lambda * dt`,
where `lambda^a = A * exp(-k * delta^a)` and `lambda^b = A * exp(-k * delta^b)`.
Common random numbers are used across strategies within each path so that the
two strategies see identical mid-price moves and identical fill uniforms.

The terminal marked-to-market profit is `Pi_T = X_T + q_T * S_T`.

## Repository layout

```
data/    - optional Massive download script (the experiment is synthetic)
src/     - core model: config, simulator, experiment runner, analysis
exp/     - top-level experiment script
tests/   - pytest unit & integration tests
results/ - generated artifacts and RESULTS.md
```

## Running

```bash
pip install -r requirements.txt
python exp/run_experiment.py
pytest -q
```

Outputs are written to `results/` and summarized in `results/RESULTS.md`.

## References

Avellaneda, M., & Stoikov, S. (2006). *High-frequency trading in a limit order
book.* Quantitative Finance, 8(3), 217-224.
