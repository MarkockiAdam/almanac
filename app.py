import re
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from openbb import obb

app = FastAPI()
P = "yfinance"


def rows(call):
    try:
        df = call().to_df().reset_index()
    except Exception as e:  # provider errors -> one readable message for the UI
        raise HTTPException(502, f"No data: {e}") from e
    return df.astype(object).where(df.notna(), None).to_dict("records")  # NaN breaks JSON


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "index.html")


@app.get("/api/{symbol}")
def ticker(symbol: str, start: str | None = None):
    s = symbol.strip().upper()
    if not re.fullmatch(r"[A-Z0-9.\-^=]{1,15}", s):
        raise HTTPException(400, "Bad ticker")
    prices = rows(lambda: obb.equity.price.historical(s, start_date=start, provider=P))
    return {
        "quote": rows(lambda: obb.equity.price.quote(s, provider=P))[0],
        "prices": [
            {"d": str(p["date"])[:10], "o": p["open"], "h": p["high"], "l": p["low"], "c": p["close"], "v": p.get("volume")}
            for p in prices
        ],
        "news": [
            {"t": n["title"], "u": n["url"], "s": n.get("source"), "d": str(n["date"])[:10]}
            for n in rows(lambda: obb.news.company(s, limit=6, provider=P))[:6]  # provider ignores limit
        ],
    }
