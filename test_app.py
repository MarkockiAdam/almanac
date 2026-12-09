"""Run: .venv/bin/python test_app.py"""
import pandas as pd

from app import cite, indicators, vwap

n = 300
rise = pd.Series(range(1, n + 1), dtype=float)
df = pd.DataFrame({"open": rise, "high": rise + 1, "low": rise - 1, "close": rise, "volume": 1000.0})
ind = indicators(df)

assert len(ind) == n
assert ind["sma50"].iloc[-1] == sum(range(251, 301)) / 50  # 275.5
assert pd.isna(ind["sma200"].iloc[198]) and not pd.isna(ind["sma200"].iloc[199])  # warm-up gap
assert ind["rsi"].iloc[-1] == 100  # only gains
assert ind["adx"].iloc[-1] > 25 and ind["dmp"].iloc[-1] > ind["dmn"].iloc[-1]  # strong uptrend
assert ind["bbl"].iloc[-1] < ind["bbm"].iloc[-1] < ind["bbu"].iloc[-1]

flat = pd.DataFrame({"open": 10.0, "high": 10.0, "low": 10.0, "close": [10.0] * 60, "volume": 500.0})
f = indicators(flat)
assert abs(f["macd"].iloc[-1]) < 1e-9 and f["bbu"].iloc[-1] == f["bbl"].iloc[-1] == 10
assert (vwap(flat) == 10).all()
assert vwap(flat.assign(volume=0.0)).isna().all()  # indexes have no volume -> no VWAP, not a crash

src = [{"id": "e7", "n": 1}, {"id": "e12", "n": 2}]
assert cite("Revenue grew 8% [e7, e12].", src) == "Revenue grew 8% [1, 2]."
assert cite("x [e7–e12]", src) == "x [1, 2]"
assert cite("P/E 31 [e99]", src) == "P/E 31"  # unknown id dropped, not shown as [e99]

print("app checks OK")
