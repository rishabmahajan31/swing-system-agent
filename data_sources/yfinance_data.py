import yfinance as yf
import pandas as pd
import logging

logger = logging.getLogger("yfinance_data")

def fetch_daily_bars(ticker: str, days: int = 120,
                     market: str = "NASDAQ") -> pd.DataFrame | None:
    """
    Fetches OHLCV daily bars.
    For TSX, appends .TO suffix automatically.
    """
    try:
        yf_symbol = f"{ticker}.TO" if market.upper() == "TSX" else ticker

        df = yf.download(
            yf_symbol,
            period=f"{days}d",
            interval="1d",
            progress=False,
            auto_adjust=False,
            multi_level_index=False
        )

        if df is None or df.empty:
            logger.warning("No data for %s", yf_symbol)
            return None

        df = df.reset_index()
        df.columns = [str(c).lower().strip() for c in df.columns]

        if "adj close" in df.columns:
            df = df.drop(columns=["adj close"])

        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()

        required = ["date", "open", "high", "low", "close", "volume"]
        missing  = [c for c in required if c not in df.columns]
        if missing:
            logger.warning("Missing columns for %s: %s", yf_symbol, missing)
            return None

        return df[required].dropna().sort_values("date").reset_index(drop=True)

    except Exception as e:
        logger.error("yfinance error %s: %s", ticker, e)
        return None
