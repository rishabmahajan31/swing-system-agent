# backtest.py
import numpy as np
import pandas as pd
from config import HOLDING_PERIOD, ATR_MULT_STOP, ATR_MULT_TP, MIN_TRADES_BT, MIN_WINRATE_BT

# ── Thresholds ────────────────────────────────────────────────
MIN_SHARPE      = 0.5    # reject if risk-adjusted return too low
MAX_DRAWDOWN    = -0.20  # reject if strategy lost >20% at any point


def walk_forward_backtest(df: pd.DataFrame) -> dict:
    """
    Walk-forward backtest:
      - IN-SAMPLE  : first 60 bars  → used to confirm signal logic existed
      - OUT-OF-SAMPLE: last 60 bars → the only bars that count for metrics

    Returns a dict with:
        win_rate, n_trades, sharpe, max_drawdown, avg_return, passed
    """
    df = df.reset_index(drop=True)
    n = len(df)

    if n < 60:
        return _empty_result()

    split = n // 2                     # 50/50 split
    oos_df = df.iloc[split:].reset_index(drop=True)   # out-of-sample only

    trades = _simulate_trades(oos_df)

    if len(trades) < MIN_TRADES_BT:
        return _empty_result()

    returns   = np.array([t["pct_return"] for t in trades])
    win_rate  = float(np.mean([t["win"] for t in trades]))
    avg_ret   = float(np.mean(returns))
    sharpe    = _calc_sharpe(returns)
    mdd       = _calc_max_drawdown(returns)

    # ✅ NEW — average days held across all trades
    avg_hold  = int(round(np.mean([t["days_held"] for t in trades])))
    avg_hold  = max(2, min(avg_hold, 20))  # clamp 2–20 days

    passed = (
        win_rate    >= MIN_WINRATE_BT and
        sharpe      >= MIN_SHARPE     and
        mdd         >= MAX_DRAWDOWN   and
        len(trades) >= MIN_TRADES_BT
    )

    return {
        "win_rate":     round(win_rate, 3),
        "n_trades":     len(trades),
        "sharpe":       round(sharpe, 3),
        "max_drawdown": round(mdd, 3),
        "avg_return":   round(avg_ret, 4),
        "avg_hold_days": avg_hold,           # ✅ NEW — used for dynamic hold period
        "passed":       passed,
    }


def _simulate_trades(df: pd.DataFrame) -> list:
    """
    Simulates trades on a DataFrame slice using ATR-based SL/TP.
    Uses actual stop-loss and take-profit exits — not just direction.
    """
    trades = []

    for i in range(len(df) - HOLDING_PERIOD):
        if df.iloc[i].get("entry_signal", 0) != 1:
            continue

        entry = float(df.iloc[i]["close"])
        atr   = float(df.iloc[i].get("atr14", entry * 0.02))
        sl    = entry - ATR_MULT_STOP * atr
        tp    = entry + ATR_MULT_TP   * atr

        outcome    = "timeout"
        exit_price = float(df.iloc[i + HOLDING_PERIOD]["close"])
        days_held  = HOLDING_PERIOD  # ← NEW: default to full period

        for j in range(i + 1, min(i + 1 + HOLDING_PERIOD, len(df))):
            bar_low  = float(df.iloc[j]["low"])
            bar_high = float(df.iloc[j]["high"])

            if bar_low <= sl:
                exit_price = sl
                outcome    = "stop"
                days_held  = j - i   # ← how many days until stopped out
                break
            if bar_high >= tp:
                exit_price = tp
                outcome    = "target"
                days_held  = j - i   # ← how many days until TP hit
                break

        pct_return = (exit_price - entry) / entry
        trades.append({
            "win":        outcome == "target",  # ✅ fixed win definition
            "pct_return": pct_return,
            "outcome":    outcome,
            "days_held":  days_held,            # ← NEW
        })

        return trades


def _calc_sharpe(returns: np.ndarray, risk_free: float = 0.0) -> float:
    """
    Annualised Sharpe Ratio.
    Assumes each trade holds HOLDING_PERIOD days → ~252/HOLDING_PERIOD trades/year.
    """
    if len(returns) < 2 or returns.std() == 0:
        return 0.0
    trades_per_year = 252 / HOLDING_PERIOD
    excess = returns - risk_free / trades_per_year
    return float((excess.mean() / excess.std()) * np.sqrt(trades_per_year))


def _calc_max_drawdown(returns: np.ndarray) -> float:
    """
    Max Drawdown on cumulative equity curve.
    Returns a negative number e.g. -0.15 = -15% drawdown.
    """
    equity = np.cumprod(1 + returns)
    peak   = np.maximum.accumulate(equity)
    dd     = (equity - peak) / peak
    return float(dd.min()) if len(dd) > 0 else 0.0


def _empty_result() -> dict:
    return {
        "win_rate": 0.0,  "n_trades": 0,
        "sharpe":   0.0,  "max_drawdown": 0.0,
        "avg_return": 0.0, "avg_hold_days": HOLDING_PERIOD,  # ✅ NEW
        "passed": False,
    }