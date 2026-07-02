import logging
import pandas as pd
import numpy as np
import requests 
from pathlib import Path
import yfinance as yf

from config import (NASDAQ100_CSV,TSX_CSV, CANDIDATES_FILE_NASDAQ, CANDIDATES_FILE_TSX, META_MODEL_FILE,
                    PRICE_MIN, PRICE_MAX, LOOKBACK_DAYS,
                    HOLDING_PERIOD, MIN_TRADES_BT, MIN_WINRATE_BT,
                    META_SCORE_THRESHOLD, DATA_SOURCE, GOOGLE_SHEET_ID)
from swing_rules import swing_bullish_signal
from indicators import calc_support_resistance
from backtest import walk_forward_backtest


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger("Scanner")


# def fetch_daily_bars(ticker: str, days: int = 120):
#     from data_sources.yfinance_data import fetch_daily_bars as _f
#     return _f(ticker, days)

def fetch_daily_bars(ticker: str, days: int = 120, market: str = "NASDAQ") -> pd.DataFrame | None:
    symbol = f"{ticker}.TO" if market.upper() == "TSX" else ticker
    try:
        df = yf.download(symbol, period=f"{days}d", interval="1d",
                         auto_adjust=True, progress=False)
        if df is None or df.empty:
            logger.warning("No data for %s", ticker)
            return None

        # ✅ Flatten MultiIndex columns (yfinance v0.2+ returns MultiIndex)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # ✅ Lowercase all column names for consistency
        df.columns = [c.lower() for c in df.columns]
        df = df.reset_index()
        df.rename(columns={"index": "date", "Date": "date"}, inplace=True)

        return df

    except Exception as e:
        logger.error("Error fetching %s: %s", ticker, e)
        return None


def load_meta_model():
    p = Path(META_MODEL_FILE)
    if not p.exists():
        logger.warning("No meta-model found — all signals pass through")
        return None
    from xgboost import XGBClassifier
    m = XGBClassifier()
    m.load_model(str(p))
    logger.info("Meta-model loaded")
    return m

def _load_csv_fallback(csv_path: str) -> list:
    """Reads a Symbol column from a CSV file as fallback."""
    p = Path(csv_path)
    if not p.exists():
        logger.error("Fallback CSV not found: %s", csv_path)
        return []
    df = pd.read_csv(p)
    col = next((c for c in df.columns if c.lower() == "symbol"), None)
    if col is None:
        logger.error("No 'Symbol' column in %s", csv_path)
        return []
    return df[col].dropna().astype(str).str.strip().str.upper().tolist()

def load_tickers_tsx() -> list:
    """
    Fetches TSX-listed stocks from TMX public API.
    Falls back to tsx_tickers.csv if API is unavailable.
    Returns symbols WITHOUT .TO suffix (added later in yfinance fetch).
    """
    url = "https://app-money.tmx.com/graphql"
    payload = {
        "operationName": "getQuotesByIndex",
        "variables": {"index": "tsx", "locale": "en"},
        "query": """
          query getQuotesByIndex($index: String!, $locale: String!) {
            getQuotesByIndex(index: $index, locale: $locale) {
              symbol
              lastPrice
              volume
            }
          }
        """
    }
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0"
    }

    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=15)
        resp.raise_for_status()
        data = resp.json()["data"]["getQuotesByIndex"]
        df = pd.DataFrame(data)
        df["lastPrice"] = pd.to_numeric(df["lastPrice"], errors="coerce")
        df["volume"]    = pd.to_numeric(df["volume"],    errors="coerce").fillna(0)

        df = df[(df["lastPrice"] >= PRICE_MIN) & (df["lastPrice"] <= PRICE_MAX)]
        df = df.sort_values("volume", ascending=False)

        syms = (
            df["symbol"].dropna()
            .astype(str).str.strip().str.upper()
            .str.replace(r"\.TO$", "", regex=True)
            .pipe(lambda s: s[s.str.len() <= 5])
            .pipe(lambda s: s[~s.str.match(r".*[0-9].*")])
            .tolist()
        )
        logger.info("TMX API: %d TSX tickers loaded", len(syms))
        return syms[:300]

    except Exception as e:
        logger.warning("TMX API failed (%s) — falling back to %s", e, TSX_CSV)
        return _load_csv_fallback(TSX_CSV)

def _load_csv(path: str) -> list:
    p = Path(path)
    if not p.exists():
        logger.error("File not found: %s", path)
        return []

    df = pd.read_csv(p)

    col = next((c for c in df.columns
                if c.lower() in ["symbol", "ticker"]), df.columns[0])

    if "Last Sale" in df.columns:
        df["Last Sale"] = (
            df["Last Sale"].astype(str)
            .str.replace("$", "", regex=False)
            .str.replace(",", "", regex=False)
            .pipe(pd.to_numeric, errors="coerce")
        )
        before = len(df)
        df = df[(df["Last Sale"] >= PRICE_MIN) &
                (df["Last Sale"] <= PRICE_MAX)]
        logger.info("Price filter: %d → %d tickers", before, len(df))

    if "Volume" in df.columns:
        df["Volume"] = pd.to_numeric(
            df["Volume"], errors="coerce").fillna(0)
        df = df.sort_values("Volume", ascending=False)

    tickers = (
        df[col].dropna()
        .astype(str).str.strip().str.upper()
        .pipe(lambda s: s[s.str.len() <= 6])
        .pipe(lambda s: s[~s.str.contains(r'[\s,\$\^]', regex=True)])
        .tolist()
    )

    logger.info("Loaded %d tickers from %s", len(tickers), path)
    return tickers

def log_to_sheets(candidates: list, market: str):
    import json, gspread
    from google.oauth2.service_account import Credentials
    from config import GOOGLE_SHEET_ID, GOOGLE_CREDS_JSON

    if not GOOGLE_CREDS_JSON:
        logger.warning("GOOGLE_CREDS_JSON not set — skipping Sheets log")
        return
    try:
        creds_dict = json.loads(GOOGLE_CREDS_JSON)
        scopes = [
            "https://spreadsheets.google.com/feeds",
            "https://www.googleapis.com/auth/drive"
        ]
        creds = Credentials.from_service_account_info(creds_dict, scopes=scopes)
        gc    = gspread.authorize(creds)

        ws = gc.open_by_key(GOOGLE_SHEET_ID).worksheet(market)
        today = pd.Timestamp.today().strftime("%Y-%m-%d")
        rows = [
            [today, market, c["ticker"], round(c["meta_score"], 3),
             round(c["close"], 2), round(c["atr14"], 4),
             round(c["recent_win_rate"], 3), c["recent_trades"]]
            for c in candidates
        ]
        ws.append_rows(rows, value_input_option="USER_ENTERED")
        logger.info("Logged %d rows to Google Sheets (%s)", len(rows), market)
    except Exception as e:
        logger.error("Sheets log failed: %s", e)



def _load_nasdaq_tickers() -> list:
    """Loads NASDAQ tickers from tickers_swing.txt."""
    # p = Path(NASDAQ100_CSV)
    # if not p.exists():
    #     logger.error("Tickers file not found: %s", NASDAQ100_CSV)
    #     return []
    # tickers = [l.strip().upper() for l in p.read_text().splitlines() if l.strip()]
    # logger.info("Loaded %d NASDAQ tickers from %s", len(tickers), NASDAQ100_CSV)
    return _load_csv(NASDAQ100_CSV)

def refresh_nasdaq_csv():
    """
    Downloads fresh Nasdaq-listed stocks from Nasdaq screener API.
    Runs automatically, replaces your static CSV.
    """
    import requests

    url = (
        "https://api.nasdaq.com/api/screener/stocks"
        "?tableonly=true&limit=5000&exchange=nasdaq"
    )
    headers = {"User-Agent": "Mozilla/5.0"}

    try:
        resp = requests.get(url, headers=headers, timeout=15)
        data = resp.json()
        rows = data["data"]["table"]["rows"]
        df   = pd.DataFrame(rows)[["symbol", "lastsale", "volume"]]
        df.columns = ["Symbol", "Last Sale", "Volume"]
        df.to_csv(NASDAQ100_CSV, index=False)
        logger.info("Refreshed Nasdaq CSV: %d tickers", len(df))
    except Exception as e:
        logger.warning("Could not refresh Nasdaq CSV: %s — using existing", e)


def load_tickers(market: str = "NASDAQ") -> list:
    """Routes to the correct ticker source based on market."""
    if market.upper() == "TSX":
        return load_tickers_tsx()
    else:
        return _load_nasdaq_tickers()


# def mini_backtest(df: pd.DataFrame):
#     trades = []
#     hold_days = []

#     for i in range(len(df) - HOLDING_PERIOD):
#         if df.iloc[i]["entry_signal"] != 1:
#             continue
#         entry = df.iloc[i]["close"]
#         atr   = df.iloc[i]["atr14"]
#         sl    = entry - 1.0 * atr
#         tp    = entry + 2.0 * atr
#         window = df.iloc[i+1 : i+1+HOLDING_PERIOD]

#         R = 0.02 * entry
#         best_R = max(window["close"].max() - entry, entry - window["close"].min()) / R
#         trades.append(best_R >= 1.0)

#         # Track days to hit TP
#         for j, (_, bar) in enumerate(window.iterrows()):
#             if bar["high"] >= tp:
#                 hold_days.append(j + 1)  # days taken
#                 break
#         else:
#             hold_days.append(HOLDING_PERIOD)  # didn't hit TP, used full period

#     if not trades:
#         return 0.0, 0, HOLDING_PERIOD

#     avg_hold = round(sum(hold_days) / len(hold_days))
#     return sum(trades) / len(trades), len(trades), max(2, min(avg_hold, 20))


def score_candidate(model, row, df) -> float:
    if model is None:
        return 1.0
    feat = pd.DataFrame([{
        "williams_r"         : row["williams_r"],
        "ema_20"             : row["ema_20"],
        "ema_200"            : row["ema_200"],
        "ret_5d"             : df["close"].pct_change(5).iloc[-1],
        "vol_20d"            : df["close"].pct_change().rolling(20).std().iloc[-1],
        "news_count_1d"      : 0,
        "news_count_3d"      : 0,
        "avg_sentiment_1d"   : 0,
        "avg_sentiment_3d"   : 0,
        "is_earnings_window" : 0,
        "has_guidance_news"  : 0,
        "has_ma_news"        : 0,
        "social_sentiment_1d": 0,
        "tweet_volume_z"     : 0,
        "sector_alt_trend"   : 0,
    }])
    return float(model.predict_proba(feat)[:, 1][0])

def get_last_trading_day() -> pd.Timestamp:

    now_et = pd.Timestamp.now(tz="America/New_York")
    today  = now_et.normalize().tz_localize(None)

    # At 7AM market hasn't opened — always use previous session
    if now_et.hour < 16:
        today = today - pd.Timedelta(days=1)

    # Roll back over weekends
    while today.weekday() >= 5:
        today = today - pd.Timedelta(days=1)

    logger.info("Last valid trading day: %s", today.date())
    return today.normalize()



# import pandas_market_calendars as mcal   # pip install pandas-market-calendars
def run_scanner(market: str = "NASDAQ"):
    logger.info("=== Scanner starting: %s ===", market)

    tickers = load_tickers(market)
    logger.info("Tickers loaded: %d", len(tickers))

    model = load_meta_model()
    candidates = []
    last_trading_day = get_last_trading_day()
    logger.info("Target trading day: %s", last_trading_day.date())

    drops = {
        "no_data": 0, "price_range": 0, "no_signal": 0,
        "backtest": 0, "stale_bar": 0
    }

    for ticker in tickers:
        df = fetch_daily_bars(ticker, LOOKBACK_DAYS, market=market)
        if df is None or len(df) < 30:
            drops["no_data"] += 1
            continue

        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df = df[df["date"] <= last_trading_day.normalize()]
        if df.empty:                                          # ✅ guard after date filter
            drops["no_data"] += 1
            continue

        last_close = df["close"].iloc[-1]
        if not (PRICE_MIN <= last_close <= PRICE_MAX):
            drops["price_range"] += 1
            continue

        df = swing_bullish_signal(df)
        if df is None or df.empty:                           # ✅ FIX: guard after indicator calc
            drops["no_data"] += 1
            continue

        last = df.iloc[-1]                                   # ✅ FIX: moved to AFTER swing_bullish_signal

        # Stale bar check — skip only if bar is more than 5 calendar days old
        bar_date = pd.Timestamp(last["date"]).normalize()
        if bar_date < last_trading_day - pd.Timedelta(days=5):
            logger.debug("%s stale bar %s", ticker, bar_date.date())
            drops["stale_bar"] += 1
            continue

        if last["entry_signal"] != 1:
            drops["no_signal"] += 1
            continue

        bt = walk_forward_backtest(df)
        if not bt["passed"]:
            drops["backtest"] += 1
            continue

        meta_score = score_candidate(model, last, df)
        if meta_score < META_SCORE_THRESHOLD:
            drops["meta_score"] += 1
            continue

        support, resistance = calc_support_resistance(df, lookback=30)
        candidates.append({
            "date":             last["date"],
            "ticker":           ticker,
            "open":             last["open"],
            "high":             last["high"],
            "low":              last["low"],
            "close":            last["close"],
            "volume":           last["volume"],
            "atr14":            last["atr14"],
            "williams_r":       last["williams_r"],
            "ema_20":           last["ema_20"],
            "ema_200":          last["ema_200"],
            "rsi":              last["rsi"],
            "macd_hist":        last["macd_hist"],
            "adx":              last["adx"],
            "tmf":              last["tmf"],
            "meta_score":       meta_score,
            "recent_win_rate":  bt["win_rate"],       # ✅ from walk_forward
            "recent_trades":    bt["n_trades"],       # ✅
            "sharpe":           bt["sharpe"],         # ✅ NEW — richer data
            "max_drawdown":     bt["max_drawdown"],   # ✅ NEW
            "avg_return":       bt["avg_return"],     # ✅ NEW
            "hold_days":        bt["avg_hold_days"],  # ✅ dynamic hold period
            "support":          support,
            "resistance":       resistance,
        })
        logger.info("✅ CANDIDATE: %s  score=%.2f  close=%.2f",
                    ticker, meta_score, last["close"])

    # ── Summary ──────────────────────────────────────────────
    logger.info("Drop summary → %s", drops)
    logger.info("Total candidates: %d", len(candidates))

    # ── Always write the CSV (even if empty) ─────────────────
    output_file = CANDIDATES_FILE_TSX if market.upper() == "TSX" else CANDIDATES_FILE_NASDAQ
    out = pd.DataFrame(candidates)
    if not out.empty:
        out = out.sort_values("recent_win_rate", ascending=False)

    # --- existing line ---
    out.to_csv(output_file, index=False)
    logger.info("Saved %d candidates → %s", len(out), output_file)

    # ✅ Log to Google Sheets via sheets_logger (dedup, full columns, SL/TP)
    try:
        from sheets_logger import log_candidates
        from config import ATR_MULT_STOP, ATR_MULT_TP
        log_candidates(out, market=market,
                       atr_mult_stop=ATR_MULT_STOP,
                       atr_mult_tp=ATR_MULT_TP)
    except Exception as e:
        logger.warning("Google Sheets logging failed (non-fatal): %s", e)


if __name__ == "__main__":
    import sys
    mkt = sys.argv[1].upper() if len(sys.argv) > 1 else "NASDAQ"
    run_scanner(market=mkt)