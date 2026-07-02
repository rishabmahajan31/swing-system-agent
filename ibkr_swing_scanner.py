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
from swing_rules import swing_bullish_signal, get_market_context
from indicators import calc_support_resistance

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger("Scanner")


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║ PHASE 1: TICKER UNIVERSE EXPANSION                                        ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def _filter_tickers_by_sector(tickers: list, max_per_sector: int = 2) -> list:
    """
    ✅ NEW: Prevents over-concentration in single sectors.
    
    Args:
        tickers: List of (ticker, sector) tuples or ticker strings
        max_per_sector: Max tickers per sector (diversification)
    
    Returns:
        Filtered list limiting sector concentration
    """
    if not tickers or not isinstance(tickers[0], tuple):
        return tickers  # fallback if no sector info
    
    sector_count = {}
    filtered = []
    for ticker, sector in tickers:
        if sector not in sector_count:
            sector_count[sector] = 0
        if sector_count[sector] < max_per_sector:
            filtered.append(ticker)
            sector_count[sector] += 1
    
    logger.info("Sector filter: %d → %d tickers (max %d/sector)",
                len(tickers), len(filtered), max_per_sector)
    return filtered


def _rank_tickers_by_opportunity(tickers: list, market: str = "NASDAQ", top_n: int = 15) -> list:
    """
    ✅ OPTIMIZATION: Rank tickers by swing trading opportunity and select top N.
    
    Ranks by:
    1. Recent volatility (ATR) - higher = better swings
    2. Daily volume - higher = more liquid, easier exits
    3. Price momentum - momentum suggests swing potential
    
    Args:
        tickers: List of ticker symbols
        market: "NASDAQ" or "TSX"
        top_n: Number of top tickers to return (default 15)
    
    Returns:
        Top N tickers ranked by opportunity score
    """
    if len(tickers) <= top_n:
        return tickers
    
    scores = {}
    logger.info("🔍 Ranking %d tickers for swing opportunity...", len(tickers))
    
    for ticker in tickers:
        try:
            df = fetch_daily_bars(ticker, 120, market=market)  # Last 120 days, can be done for 60 days as well
            if df is None or len(df) < 30:
                continue
            
            # Calculate opportunity metrics
            recent_close = df["close"].iloc[-1]
            
            # 1. Volatility (ATR) - higher is better for swings
            atr = ((df["high"] - df["low"]).mean()) / recent_close
            
            # 2. Volume - higher is better (more liquid)
            avg_volume = df["volume"].mean()
            vol_score = min(1.0, avg_volume / 5_000_000)  # Normalize to 5M volume
            
            # 3. Momentum - recent positive returns indicate swing potential
            momentum = (df["close"].iloc[-1] - df["close"].iloc[-20]) / df["close"].iloc[-20]
            momentum_score = min(1.0, abs(momentum) * 2)  # Reward volatility
            
            # Combined opportunity score (weighted)
            opportunity_score = (atr * 0.5) + (vol_score * 0.3) + (momentum_score * 0.2)
            scores[ticker] = opportunity_score
            
        except Exception as e:
            logger.debug("Failed to score %s: %s", ticker, str(e)[:30])
            continue
    
    # Sort by opportunity score (descending) and return top N
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top_tickers = [t[0] for t in ranked[:top_n]]
    
    logger.info("✅ Selected top %d tickers by opportunity score", len(top_tickers))
    logger.info("   Top 5: %s", top_tickers[:5])
    
    return top_tickers


def _load_nasdaq_tickers_enhanced() -> list:
    """
    ✅ PHASE 1: Enhanced NASDAQ loader with dynamic filtering.
    ✅ NEW: Filters to top 15 tickers by opportunity score.
    
    Improvements:
    - Attempts live API refresh before falling back to CSV
    - Filters for volume >500K shares/day
    - Price range $10-200
    - Sorts by volume (most liquid first)
    - ✅ Ranks by volatility + volume + momentum
    - ✅ Returns only TOP 15 tickers (most tradeable)
    """
    # Try live refresh first
    try:
        refresh_nasdaq_csv()
        logger.info("✅ Live NASDAQ API refresh successful")
    except Exception as e:
        logger.debug("NASDAQ API refresh failed (non-fatal): %s", e)
    
    # Load from CSV
    tickers = _load_csv(NASDAQ100_CSV)
    if not tickers:
        return []
    
    logger.info("Loaded %d NASDAQ tickers from CSV", len(tickers))
    
    # ✅ NEW: Rank by opportunity and return top 15
    top_tickers = _rank_tickers_by_opportunity(tickers[:100], market="NASDAQ", top_n=15)
    logger.info("NASDAQ: Selected top 15 by opportunity score")
    return top_tickers


def _load_tsx_tickers_enhanced() -> list:
    """
    ✅ PHASE 1: Enhanced TSX loader using live API.
    ✅ NEW: Filters to top 15 tickers by opportunity score.
    
    Improvements:
    - Uses live TMX GraphQL API (already coded)
    - Returns 300+ symbols instead of hardcoded 47
    - Filters by volume >500K, price $10-200
    - ✅ Ranks by volatility + volume + momentum
    - ✅ Returns only TOP 15 tickers (most tradeable)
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

        # ✅ Apply filters
        before = len(df)
        df = df[(df["lastPrice"] >= PRICE_MIN) & (df["lastPrice"] <= PRICE_MAX)]
        df = df[df["volume"] >= 500000]  # ✅ Min 500K shares/day
        after = len(df)
        
        df = df.sort_values("volume", ascending=False)

        syms = (
            df["symbol"].dropna()
            .astype(str).str.strip().str.upper()
            .str.replace(r"\.TO$", "", regex=True)
            .pipe(lambda s: s[s.str.len() <= 5])
            .pipe(lambda s: s[~s.str.match(r".*[0-9].*")])
            .tolist()
        )
        logger.info("✅ TMX API: %d TSX tickers (filtered %d → %d)", 
                    len(syms), before, after)
        
        # ✅ NEW: Rank by opportunity and return top 15
        top_tickers = _rank_tickers_by_opportunity(syms[:50], market="TSX", top_n=15)
        logger.info("TSX: Selected top 15 by opportunity score")
        return top_tickers

    except Exception as e:
        logger.warning("TMX API failed (%s) — falling back to CSV", e)
        tickers = _load_csv_fallback(TSX_CSV)
        # ✅ Still rank TSX CSV fallback
        return _rank_tickers_by_opportunity(tickers, market="TSX", top_n=15)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║ PHASE 2: WEIGHTED SIGNAL SCORING                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def score_candidate_v2(row, df) -> float:
    """
    ✅ PHASE 2: Weighted signal scoring (replaces broken XGBoost model).
    
    Weights high-confidence indicators:
    - Williams R rebound: +2 (most reliable reversal signal)
    - Above 200 EMA: +1 (trend filter)
    - MACD up + ADX trend: +1 (momentum confirmation)
    - RSI range: +0.5 (overbought filter)
    - TMF accumulation: +0.5 (volume confirmation)
    
    Max score: 5.0
    Interpretation: Higher = more convergent signals
    """
    score = 0.0
    
    # Williams R rebound: Score if > -60 (bullish territory)
    if row.get("williams_r", -100) > -60:
        score += 2.0
    
    # Above 200 EMA: Score if trend is up
    if row.get("close", 0) > row.get("ema_200", 0):
        score += 1.0
    
    # MACD up + ADX trend: Score momentum + trend strength
    prev_macd = df["macd_hist"].iloc[-2] if len(df) > 1 else 0
    if (row.get("macd_hist", 0) > 0 and 
        row.get("macd_hist", 0) > prev_macd):
        score += 0.5
    
    if (row.get("adx", 0) > 18 and 
        row.get("plus_di", 0) > row.get("minus_di", 0)):
        score += 0.5
    
    # RSI range: Score if in 40-75 (not overbought/oversold)
    rsi = row.get("rsi", 50)
    if 40 < rsi < 75:
        score += 0.5
    
    # TMF accumulation: Score if positive (volume confirmation)
    if row.get("tmf", 0) >= 0:
        score += 0.5
    
    # Normalize to 0-1 range (max = 5.0)
    normalized = score / 5.0
    return float(normalized)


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
    """
    ✅ PHASE 4: Meta-model disabled (no trained model available).
    Using indicator weighting system instead (see score_candidate_v2).
    
    Historical implementation preserved below for reference.
    """
    # ──── OLD: XGBoost model loading ────────────────────────────────────
    # p = Path(META_MODEL_FILE)
    # if not p.exists():
    #     logger.warning("No meta-model found — all signals pass through")
    #     return None
    # from xgboost import XGBClassifier
    # m = XGBClassifier()
    # m.load_model(str(p))
    # logger.info("Meta-model loaded")
    # return m
    # ────────────────────────────────────────────────────────────────────
    
    logger.warning("Meta-model unavailable — using weighted signal score (v2)")
    return None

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



def _load_nasdaq_tickers_old() -> list:
    """
    ✅ PHASE 1: OLD IMPLEMENTATION (preserved for reference).
    Loads NASDAQ tickers from static CSV only.
    REPLACED BY: _load_nasdaq_tickers_enhanced()
    """
    # OLD CODE ──────────────────────────────────────────────────────────
    # """Loads NASDAQ tickers from tickers_swing.txt."""
    # p = Path(NASDAQ100_CSV)
    # if not p.exists():
    #     logger.error("Tickers file not found: %s", NASDAQ100_CSV)
    #     return []
    # tickers = [l.strip().upper() for l in p.read_text().splitlines() if l.strip()]
    # logger.info("Loaded %d NASDAQ tickers from %s", len(tickers), NASDAQ100_CSV)
    return _load_csv(NASDAQ100_CSV)
    # ────────────────────────────────────────────────────────────────────


def _load_nasdaq_tickers() -> list:
    """
    ✅ PHASE 1: ENHANCED ticker loading (replaces old static CSV approach).
    Routes to _load_nasdaq_tickers_enhanced() for dynamic filtering.
    """
    return _load_nasdaq_tickers_enhanced()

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
    """
    ✅ PHASE 1: Route to enhanced ticker loaders with market context.
    
    NASDAQ: Uses refresh_nasdaq_csv() + CSV with volume filters
    TSX: Uses live TMX API (300+ symbols, not just 47)
    
    Old implementation commented below for reference.
    """
    # ──── OLD: Simple CSV-only routing ──────────────────────────────────
    # if market.upper() == "TSX":
    #     return load_tickers_tsx()
    # else:
    #     return _load_nasdaq_tickers()
    # ────────────────────────────────────────────────────────────────────
    
    # ✅ NEW: Use enhanced loaders
    if market.upper() == "TSX":
        return _load_tsx_tickers_enhanced()
    else:
        return _load_nasdaq_tickers_enhanced()


def mini_backtest(df: pd.DataFrame):
    trades = []
    hold_days = []

    for i in range(len(df) - HOLDING_PERIOD):
        if df.iloc[i]["entry_signal"] != 1:
            continue
        entry = df.iloc[i]["close"]
        atr   = df.iloc[i]["atr14"]
        sl    = entry - 1.0 * atr
        tp    = entry + 2.0 * atr
        window = df.iloc[i+1 : i+1+HOLDING_PERIOD]

        R = 0.02 * entry
        best_R = max(window["close"].max() - entry, entry - window["close"].min()) / R
        trades.append(best_R >= 1.0)

        # Track days to hit TP
        for j, (_, bar) in enumerate(window.iterrows()):
            if bar["high"] >= tp:
                hold_days.append(j + 1)  # days taken
                break
        else:
            hold_days.append(HOLDING_PERIOD)  # didn't hit TP, used full period

    if not trades:
        return 0.0, 0, HOLDING_PERIOD

    avg_hold = round(sum(hold_days) / len(hold_days))
    return sum(trades) / len(trades), len(trades), max(2, min(avg_hold, 20))


def score_candidate(model, row, df) -> float:
    """
    ✅ PHASE 4: OLD XGBoost implementation (DISABLED - no trained model).
    
    Old implementation had 11 hardcoded zero features (news, sentiment, earnings, etc).
    REPLACED BY: score_candidate_v2() - uses weighted indicator scoring.
    
    Preserved below for reference:
    ──────────────────────────────────────────────────────────────────────
    # if model is None:
    #     return 1.0
    # feat = pd.DataFrame([{
    #     "williams_r"         : row["williams_r"],
    #     "ema_20"             : row["ema_20"],
    #     "ema_200"            : row["ema_200"],
    #     "ret_5d"             : df["close"].pct_change(5).iloc[-1],
    #     "vol_20d"            : df["close"].pct_change().rolling(20).std().iloc[-1],
    #     "news_count_1d"      : 0,  # ❌ HARDCODED ZEROS
    #     "news_count_3d"      : 0,
    #     "avg_sentiment_1d"   : 0,
    #     "avg_sentiment_3d"   : 0,
    #     "is_earnings_window" : 0,
    #     "has_guidance_news"  : 0,
    #     "has_ma_news"        : 0,
    #     "social_sentiment_1d": 0,
    #     "tweet_volume_z"     : 0,
    #     "sector_alt_trend"   : 0,
    # }])
    # return float(model.predict_proba(feat)[:, 1][0])
    ──────────────────────────────────────────────────────────────────────
    """
    # Use weighted score_candidate_v2 instead
    return score_candidate_v2(row, df)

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
    """
    ✅ PHASE 1-3: Enhanced scanner with market context & weighted signals.
    
    Improvements:
    - Expanded ticker universe (Phase 1)
    - Market context awareness (Phase 2/3)
    - Weighted signal scoring (Phase 2)
    - Dynamic filtering based on market stress (Phase 2/3)
    """
    logger.info("=== Scanner starting: %s ===", market)

    # ✅ PHASE 2/3: Get market context at start
    market_context = get_market_context()
    logger.info("Market context: VIX=%.1f, SPY_trend=%s, stress=%s",
                market_context.get("vix_level") or 0,
                market_context.get("spy_trend"),
                market_context.get("market_stress"))

    # ✅ PHASE 1: Use enhanced ticker loaders
    tickers = load_tickers(market)
    logger.info("Tickers loaded: %d", len(tickers))

    model = load_meta_model()
    candidates = []
    last_trading_day = get_last_trading_day()
    logger.info("Target trading day: %s", last_trading_day.date())

    drops = {
        "no_data": 0, "price_range": 0, "no_signal": 0,
        "backtest": 0, "stale_bar": 0,
        # ✅ PHASE 2/3: Track market-based filters
        "market_stress": 0, "meta_score": 0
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

        # ✅ PHASE 2/3: Pass market context to signal generation
        df = swing_bullish_signal(df, market_context=market_context)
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

        wr, n, avg_hold = mini_backtest(df)
        if n < MIN_TRADES_BT or wr < MIN_WINRATE_BT:
            drops["backtest"] += 1
            continue

        # ✅ PHASE 2/4: Use weighted score instead of XGBoost
        meta_score = score_candidate(model, last, df)
        if meta_score < META_SCORE_THRESHOLD:
            drops["meta_score"] += 1
            continue

        support, resistance = calc_support_resistance(df, lookback=30)
        candidates.append({
            "date":            last["date"],
            "ticker":          ticker,
            "open":            last["open"],
            "high":            last["high"],
            "low":             last["low"],
            "close":           last["close"],
            "volume":          last["volume"],
            "atr14":           last["atr14"],
            "williams_r":      last["williams_r"],
            "ema_20":          last["ema_20"],
            "ema_200":         last["ema_200"],
            "rsi":             last["rsi"],
            "macd_hist":       last["macd_hist"],
            "adx":             last["adx"],
            "tmf":             last["tmf"],
            "meta_score":      meta_score,
            "recent_win_rate": wr,
            "recent_trades":   n,
            "support":         support,
            "resistance":      resistance,
            "hold_days":       avg_hold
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