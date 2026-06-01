"""Optional: download intraday bars via the Massive API for extension work.

The core Avellaneda-Stoikov replication does not require external data.
This script is provided for completeness so the data/ directory is functional.

Usage
-----
    export MASSIVE_TOKEN=...   # API key
    python data/download_optional.py AAPL 2023-01-01 2023-01-31
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List

import pandas as pd


def download_bars(
    ticker: str, start: str, end: str, multiplier: int = 1, timespan: str = "minute"
) -> pd.DataFrame:
    """Pull aggregate bars from Massive REST API."""
    try:
        from massive import RESTClient
    except ImportError as exc:  # pragma: no cover - exercised only when missing
        raise RuntimeError(
            "massive package is required: pip install massive"
        ) from exc

    api_key = os.getenv("MASSIVE_TOKEN")
    if not api_key:
        raise RuntimeError("Set MASSIVE_TOKEN environment variable to download data.")

    client = RESTClient(api_key=api_key)
    rows: List[dict] = []
    for a in client.list_aggs(
        ticker=ticker,
        multiplier=multiplier,
        timespan=timespan,
        from_=start,
        to=end,
        limit=50000,
    ):
        rows.append(
            {
                "timestamp": a.timestamp,
                "open": a.open,
                "high": a.high,
                "low": a.low,
                "close": a.close,
                "volume": a.volume,
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("ticker")
    p.add_argument("start")
    p.add_argument("end")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    df = download_bars(args.ticker, args.start, args.end)
    out = Path(args.out) if args.out else Path(__file__).parent / f"{args.ticker}.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows -> {out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
