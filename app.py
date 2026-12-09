import re
from pathlib import Path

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
    prices = rows(lambda: obb.equity.price.historical(s, start_date=start, provider=P))
    return {
        "quote": quote([s])[0],
        "prices": [
            {"d": str(p["date"])[:10], "o": p["open"], "h": p["high"], "l": p["low"], "c": p["close"], "v": p.get("volume")}
            for p in prices
        ],
        "news": [
            {"t": n["title"], "u": n["url"], "s": n.get("source"), "d": str(n["date"])[:10]}
            # provider ignores limit and returns oldest first
            for n in sorted(rows(lambda: obb.news.company(s, limit=20, provider=P)), key=lambda n: str(n["date"]), reverse=True)[:6]
        ],
    }
