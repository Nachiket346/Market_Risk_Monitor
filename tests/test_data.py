import numpy as np
import pandas as pd
import pytest

import risk.data as data

CFG = {
    "base_currency": "INR", "lookback_years": 1,
    "portfolio": [{"ticker": "A", "weight": 0.5, "currency": "INR"},
                  {"ticker": "B", "weight": 0.5, "currency": "INR"}],
}


def _prices(n=200, cols=("A", "B")):
    idx = pd.bdate_range("2025-01-01", periods=n)
    rng = np.random.default_rng(0)
    return pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.01, (n, len(cols))), axis=0),
                        index=idx, columns=list(cols))


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(data, "RETRY_SLEEP", 0)


def test_live_prices_success(monkeypatch):
    monkeypatch.setattr(data, "_download", lambda t, s: _prices())
    out = data.get_live_prices(CFG)
    assert list(out.columns) == ["A", "B"] and len(out) == 200


def test_names_the_ticker_with_no_data(monkeypatch):
    p = _prices()
    p["B"] = np.nan
    monkeypatch.setattr(data, "_download", lambda t, s: p)
    with pytest.raises(data.DataUnavailable, match="B"):
        data.get_live_prices(CFG)


def test_empty_download_raises(monkeypatch):
    monkeypatch.setattr(data, "_download", lambda t, s: pd.DataFrame())
    with pytest.raises(data.DataUnavailable):
        data.get_live_prices(CFG)


def test_too_little_history_raises(monkeypatch):
    monkeypatch.setattr(data, "_download", lambda t, s: _prices(n=50))
    with pytest.raises(data.DataUnavailable, match="only 50"):
        data.get_live_prices(CFG)


def test_download_retries_when_yahoo_returns_nothing(monkeypatch):
    calls = {"n": 0}
    good = pd.concat({"Close": _prices()}, axis=1)

    def fake_download(*a, **k):
        calls["n"] += 1
        return pd.DataFrame() if calls["n"] < 3 else good

    monkeypatch.setattr(data.yf, "download", fake_download)
    out = data._download(["A", "B"], "2025-01-01")
    assert calls["n"] == 3 and not out.empty


def test_download_gives_up_with_empty_frame(monkeypatch):
    monkeypatch.setattr(data.yf, "download", lambda *a, **k: pd.DataFrame())
    assert data._download(["A"], "2025-01-01").empty


def test_snapshot_roundtrip(tmp_path):
    path = tmp_path / "snap.csv"
    p = _prices()
    data.save_snapshot(p, path)
    out = data.load_snapshot(CFG, path)
    assert out is not None and out.shape == p.shape
    assert out.iloc[-1].tolist() == pytest.approx(p.iloc[-1].tolist())


def test_snapshot_missing_returns_none(tmp_path):
    assert data.load_snapshot(CFG, tmp_path / "nope.csv") is None


def test_snapshot_ignored_if_portfolio_changed(tmp_path):
    path = tmp_path / "snap.csv"
    data.save_snapshot(_prices(cols=("A", "Z")), path)
    assert data.load_snapshot(CFG, path) is None
