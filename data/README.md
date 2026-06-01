# Data

This experiment is **fully synthetic**: the Avellaneda–Stoikov (2006) replication
generates the mid-price path internally via a binomial random walk
`S_{t+dt} = S_t ± sigma * sqrt(dt)`. No external data download is needed.

The `download_optional.py` script is included to satisfy the repository
convention and can be used for downstream extensions that compare the synthetic
mid-price to real intraday equity prices via the Massive API (env var
`MASSIVE_TOKEN`).
