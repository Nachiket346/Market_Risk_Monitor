"""Load config, download prices, convert to base currency, clean.

If live prices cannot be loaded in a usable form, callers can fall back to a
saved snapshot (prices_snapshot.csv in the project root).
"""
import time
from pathlib import Path

import pandas as pd
import yaml
import yfinance as yf

SNAPSHOT = Path(__file__).resolve().parent.parent / "prices_snapshot.csv"
MIN_ROWS = 120      # minimum usable days of prices
RETRIES = 3
RETRY_SLEEP = 2     # seconds, multiplied by the attempt number


class DataUnavailable(Exception):
    """Live prices could not be loaded in a usable form."""


def load_config(path="config.yaml"):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    total = sum(p["weight"] for p in cfg["portfolio"])
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Weights sum to {total:.4f}, expected 1.0")
    return cfg


def _download(tickers, start):
    """Closing prices from Yahoo Finance, retrying when it returns nothing.

    yfinance can log a rate-limit error and return an empty table without
    raising, so emptiness is checked explicitly. Returns an empty frame if
    every attempt fails.
    """
    for attempt in range(1, RETRIES + 1):
        try:
            raw = yf.download(tickers, start=start, auto_adjust=True, progress=False)["Close"]
        except Exception:
            raw = pd.DataFrame()
        if isinstance(raw, pd.Series):
            raw = raw.to_frame(name=tickers[0])
        if not raw.empty:
            return raw
        if attempt < RETRIES:
            time.sleep(RETRY_SLEEP * attempt)
    return pd.DataFrame()


def _missing(frame, names):
    """Names with no column, or a column with no data at all."""
    return [n for n in names if n not in frame.columns or frame[n].dropna().empty]


def clean_prices(prices, max_ffill=3):
    """Sort, drop non-positive prices, fill short gaps, drop remaining gaps.

    US and India have different holidays. Short gaps (up to max_ffill days)
    are forward-filled, which gives a 0% return on the closed market's
    holiday. Dates that are still missing after that are dropped.
    """
    prices = prices.sort_index()
    prices = prices.where(prices > 0)
    prices = prices.ffill(limit=max_ffill)
    return prices.dropna()


def get_live_prices(cfg):
    """Prices for every position in the base currency.

    Raises DataUnavailable, naming the tickers that failed, if the download
    is incomplete or leaves too little history.
    """
    base = cfg["base_currency"]
    start = (pd.Timestamp.today() - pd.DateOffset(years=cfg["lookback_years"])).strftime("%Y-%m-%d")
    tickers = [p["ticker"] for p in cfg["portfolio"]]

    prices = _download(tickers, start)
    missing = _missing(prices, tickers)
    if missing:
        raise DataUnavailable("no price data returned for " + ", ".join(missing))

    fx_pairs = {
        p["currency"]: f"{p['currency']}{base}=X"
        for p in cfg["portfolio"] if p["currency"] != base
    }
    if fx_pairs:
        fx = _download(list(fx_pairs.values()), start)
        bad = _missing(fx, list(fx_pairs.values()))
        if bad:
            raise DataUnavailable("no exchange rate data returned for " + ", ".join(bad))
        for ccy, pair in fx_pairs.items():
            cols = [p["ticker"] for p in cfg["portfolio"] if p["currency"] == ccy]
            fx_rate = fx[pair].reindex(prices.index).ffill(limit=3)
            prices[cols] = prices[cols].mul(fx_rate, axis=0)

    clean = clean_prices(prices[tickers])
    if len(clean) < MIN_ROWS:
        raise DataUnavailable(f"only {len(clean)} usable days of prices after cleaning (need {MIN_ROWS})")
    return clean


get_prices = get_live_prices   # name used by run_phase1.py


def save_snapshot(prices, path=None):
    """Save base-currency prices for use as a fallback. Failure to save is ignored."""
    try:
        prices.to_csv(path or SNAPSHOT)
    except OSError:
        pass


def load_snapshot(cfg, path=None):
    """Saved prices, or None if missing, unreadable, or not matching the portfolio."""
    path = Path(path or SNAPSHOT)
    if not path.exists():
        return None
    try:
        prices = pd.read_csv(path, index_col=0, parse_dates=True)
    except Exception:
        return None
    tickers = [p["ticker"] for p in cfg["portfolio"]]
    if set(prices.columns) != set(tickers) or len(prices) < MIN_ROWS:
        return None
    return prices[tickers].sort_index()


def simple_returns(prices):
    return prices.pct_change().dropna()


def find_outliers(returns, threshold=0.25):
    """Daily moves larger than threshold: check these are real, not bad data."""
    s = returns.stack()
    return s[s.abs() > threshold]
