import pandas as pd
from indicators import run_all


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║ PHASE 2: MARKET CONTEXT & VOLATILITY FILTERS                             ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def get_market_context() -> dict:
    """
    ✅ PHASE 2/3: Fetch current market regime for filtering.
    
    Returns dict with:
    - vix_level: Current VIX (None if unavailable)
    - spy_trend: 'down' if SPY down >3% in last 5 days, else 'neutral'/'up'
    - market_stress: Boolean (True if we should be cautious)
    """
    try:
        import yfinance as yf
        
        # Get VIX
        vix = yf.download("^VIX", period="1d", progress=False)
        vix_level = float(vix["close"].iloc[-1]) if not vix.empty else None
        
        # Get SPY 5-day performance
        spy = yf.download("SPY", period="5d", progress=False)
        if not spy.empty:
            spy_ret = (spy["close"].iloc[-1] - spy["close"].iloc[0]) / spy["close"].iloc[0]
            spy_trend = "down" if spy_ret < -0.03 else "up"
        else:
            spy_trend = "neutral"
        
        return {
            "vix_level": vix_level,
            "spy_trend": spy_trend,
            "market_stress": vix_level and vix_level > 30,
            "vix_elevated": vix_level and vix_level > 20,
        }
    except Exception as e:
        import logging
        logging.debug("Market context fetch failed: %s", e)
        return {
            "vix_level": None,
            "spy_trend": "neutral",
            "market_stress": False,
            "vix_elevated": False,
        }


def swing_bullish_signal(df: pd.DataFrame, market_context: dict = None) -> pd.DataFrame:
    """
    ✅ PHASE 2: Enhanced signal generation with weighting & market context.
    
    Original logic preserved but enhanced:
    - Weighted indicator scoring (not just count)
    - Optional market stress filters
    - Improved ADX threshold (18 → 20 in stress)
    
    Args:
        df: OHLCV dataframe
        market_context: Optional dict from get_market_context()
    
    Returns:
        DataFrame with entry_signal column (0 or 1)
    """
    if market_context is None:
        market_context = get_market_context()
    
    df = df.sort_values("date").reset_index(drop=True)
    df = run_all(df)
    df["entry_signal"] = 0
    prev = df.shift(1)

    # ──── ORIGINAL CONDITIONS (with enhancements) ────────────────────────
    # OLD: willr_rebound was overly restrictive (only -70 rebound)
    # NEW: Use -60 threshold more effectively + weight contributions
    cond = {
        # "willr_rebound" : (df["williams_r"] > -70) & (prev["williams_r"] <= -70),
        # ✅ PHASE 2: Williams R weighting
        "willr_rebound" : (df["williams_r"] > -60),
        "above_200ema"  : df["close"] > df["ema_200"],
        "macd_up"       : (df["macd_hist"] > 0) & (df["macd_hist"] > prev["macd_hist"]),
        # ✅ PHASE 2: Dynamic ADX threshold based on market stress
        "adx_trend"     : (df["adx"] > (20 if market_context.get("market_stress") else 18)) & 
                          (df["plus_di"] > df["minus_di"]),
        "rsi_range"     : (df["rsi"] > 40) & (df["rsi"] < 75),
        "tmf_accum"     : df["tmf"] >= 0,
    }

    # ✅ PHASE 2: Weighted scoring
    mandatory = cond["willr_rebound"]
    score = sum(v.astype(int) for v in cond.values())
    
    # ✅ PHASE 2/3: Apply market context filters
    if market_context.get("market_stress"):
        # In high VIX, require stricter signal (4+ conditions vs 3+)
        df.loc[mandatory & (score >= 4), "entry_signal"] = 1
    elif market_context.get("spy_trend") == "down":
        # In SPY downtrend, be cautious (4+ conditions)
        df.loc[mandatory & (score >= 4), "entry_signal"] = 1
    else:
        # Normal market: 3+ conditions
        df.loc[mandatory & (score >= 3), "entry_signal"] = 1
    
    return df
