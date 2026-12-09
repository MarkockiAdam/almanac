import re
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pandas_ta as ta
import yfinance as yf
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from openbb import obb

app = FastAPI()
P = "yfinance"
KINDS = {"EQUITY", "ETF", "INDEX", "CRYPTOCURRENCY", "MUTUALFUND"}  # no futures/options


def rows(call):
    try:
        df = call().to_df().reset_index()
    except Exception as e:  # provider errors -> one readable message for the UI
        raise HTTPException(502, f"No data: {e}") from e
    return df.astype(object).where(df.notna(), None).to_dict("records")  # NaN breaks JSON


def quote(syms: list[str]) -> list[dict]:
    out = rows(lambda: obb.equity.price.quote(",".join(syms), provider=P))
    for q in out:
        if q.get("last_price") is None:  # OpenBB leaves crypto/index prices empty; Yahoo has them here
            try:
                q["last_price"] = yf.Ticker(q["symbol"]).fast_info.last_price
            except Exception:
                pass
    return out


def col(df: pd.DataFrame, prefix: str) -> pd.Series:
    return df[next(c for c in df if c.startswith(prefix))]


def indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Lines for 8 of the 10 indicators (VWAP needs the visible range, Fibonacci is client-side)."""
    c, h, l = df["close"], df["high"], df["low"]
    bb, macd, st, adx = ta.bbands(c, 20, 2), ta.macd(c, 12, 26, 9), ta.stoch(h, l, c, 14, 3, 3), ta.adx(h, l, c, 14)
    out = pd.DataFrame({
        "sma50": ta.sma(c, 50), "sma200": ta.sma(c, 200), "ema20": ta.ema(c, 20),
        "bbu": col(bb, "BBU"), "bbm": col(bb, "BBM"), "bbl": col(bb, "BBL"),
        "rsi": ta.rsi(c, 14),
        "macd": col(macd, "MACD_"), "macds": col(macd, "MACDs"), "macdh": col(macd, "MACDh"),
        "stk": col(st, "STOCHk"), "std": col(st, "STOCHd"),
        "adx": col(adx, "ADX_"), "dmp": col(adx, "DMP"), "dmn": col(adx, "DMN"),
    }, index=df.index)
    return out


def vwap(df: pd.DataFrame) -> pd.Series:
    """Anchored at the first row (start of the visible range)."""
    v = df["volume"].fillna(0)
    return ((df["high"] + df["low"] + df["close"]) / 3 * v).cumsum() / v.cumsum().replace(0, float("nan"))


def sym(s: str) -> str:
    s = s.strip().upper()
    if not re.fullmatch(r"[A-Z0-9.\-^=]{1,15}", s):
        raise HTTPException(400, "Bad ticker")
    return s


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "index.html")


@app.get("/api/search")
def search(q: str):
    # OpenBB's equity.search is US-only; yfinance (same source as our quotes) is global
    if not 0 < len(q.strip()) <= 50:
        return []
    try:
        res = yf.Search(q.strip(), max_results=10, news_count=0).quotes
    except Exception as e:
        raise HTTPException(502, f"Search failed: {e}") from e
    return [
        {"s": r["symbol"], "n": r.get("longname") or r.get("shortname") or r["symbol"], "t": r["quoteType"], "x": r.get("exchDisp", "")}
        for r in res
        if r.get("quoteType") in KINDS
    ][:7]


@app.get("/api/quotes")
def quotes(symbols: str):
    syms = [sym(s) for s in symbols.split(",") if s.strip()][:30]
    if not syms:
        return []
    return [
        {k: q.get(k) for k in ("symbol", "name", "last_price", "prev_close", "currency")}
        for q in quote(syms)
    ]


@app.get("/api/{symbol}")
def ticker(symbol: str, start: str | None = None):
    s = sym(symbol)
    start = start or str(date.today() - timedelta(days=365))
    warm = str(date.fromisoformat(start) - timedelta(days=420))  # SMA 200 needs ~290 calendar days of history first
    df = pd.DataFrame(rows(lambda: obb.equity.price.historical(s, start_date=warm, provider=P)))
    df["d"] = df["date"].astype(str).str[:10]
    ind = indicators(df)
    keep = df["d"] >= start
    df, ind = df[keep].reset_index(drop=True), ind[keep].reset_index(drop=True)
    ind["vwap"] = vwap(df)
    clean = lambda x: None if pd.isna(x) else round(float(x), 4)
    return {
        "quote": quote([s])[0],
        "prices": [
            {"d": p["d"], "o": p["open"], "h": p["high"], "l": p["low"], "c": p["close"], "v": clean(p.get("volume"))}
            for p in df.to_dict("records")
        ],
        "ind": {k: [clean(x) for x in ind[k]] for k in ind},  # Fibonacci is drawn client-side from the visible range
        "news": [
            {"t": n["title"], "u": n["url"], "s": n.get("source"), "d": str(n["date"])[:10]}
            # provider ignores limit and returns oldest first
            for n in sorted(rows(lambda: obb.news.company(s, limit=20, provider=P)), key=lambda n: str(n["date"]), reverse=True)[:6]
        ],
    }
