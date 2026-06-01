# Results — Avellaneda-Stoikov (2006) Finite-Horizon Replication

## Parameters

- **S0** = 100.0
- **T** = 1.0
- **dt** = 0.005
- **sigma** = 2.0
- **q0** = 0
- **X0** = 0.0
- **A** = 140.0
- **k** = 1.5
- **n_paths** = 1000
- **gammas** = (0.01, 0.1, 0.5)
- **seed** = 20240601

## Summary statistics across Monte Carlo paths

Terminal P&L $\Pi_T = X_T + q_T S_T$ and terminal inventory $q_T$. Common random numbers are used across strategies within each path.

|   gamma | strategy   |   mean_PnL |   std_PnL |   mean_qT |   std_qT |    n |
|--------:|:-----------|-----------:|----------:|----------:|---------:|-----:|
|    0.01 | inventory  |    68.6127 |    9.3133 |     0.023 |   5.2599 | 1000 |
|    0.01 | symmetric  |    69.2477 |   14.1373 |    -0.002 |   8.9528 | 1000 |
|    0.1  | inventory  |    64.8389 |    6.7    |     0.102 |   3.0736 | 1000 |
|    0.1  | symmetric  |    67.7344 |   13.4962 |     0.115 |   8.4396 | 1000 |
|    0.5  | inventory  |    48.8696 |    5.7901 |    -0.006 |   1.9677 | 1000 |
|    0.5  | symmetric  |    58.489  |   10.6295 |    -0.363 |   6.8175 | 1000 |

## Qualitative checks (paper expectations)

### gamma = 0.01
- std(PnL_T): inventory=9.3133 vs symmetric=14.1373 -> inventory is lower ✔
- std(q_T):  inventory=5.2599 vs symmetric=8.9528 -> inventory is lower ✔
- mean(PnL_T): inventory=68.6127 vs symmetric=69.2477

### gamma = 0.1
- std(PnL_T): inventory=6.7000 vs symmetric=13.4962 -> inventory is lower ✔
- std(q_T):  inventory=3.0736 vs symmetric=8.4396 -> inventory is lower ✔
- mean(PnL_T): inventory=64.8389 vs symmetric=67.7344

### gamma = 0.5
- std(PnL_T): inventory=5.7901 vs symmetric=10.6295 -> inventory is lower ✔
- std(q_T):  inventory=1.9677 vs symmetric=6.8175 -> inventory is lower ✔
- mean(PnL_T): inventory=48.8696 vs symmetric=58.4890

## Figures

![sample-path gamma=0.01](sample_path_gamma_0.01.png)

![PnL histogram gamma=0.01](pnl_hist_gamma_0.01.png)

![qT histogram gamma=0.01](qT_hist_gamma_0.01.png)

![sample-path gamma=0.1](sample_path_gamma_0.1.png)

![PnL histogram gamma=0.1](pnl_hist_gamma_0.1.png)

![qT histogram gamma=0.1](qT_hist_gamma_0.1.png)

![sample-path gamma=0.5](sample_path_gamma_0.5.png)

![PnL histogram gamma=0.5](pnl_hist_gamma_0.5.png)

![qT histogram gamma=0.5](qT_hist_gamma_0.5.png)
