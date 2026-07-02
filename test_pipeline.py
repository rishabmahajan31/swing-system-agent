"""
Full pipeline test — no Discord, no GitHub Actions needed.
Run: python test_pipeline.py NASDAQ
     python test_pipeline.py TSX
"""
import sys
import pandas as pd
from ibkr_swing_scanner import (
    load_tickers, fetch_daily_bars, load_meta_model,
    mini_backtest, score_candidate, get_last_trading_day
)
from swing_rules import swing_bullish_signal
from indicators import calc_support_resistance
from config import PRICE_MIN, PRICE_MAX, LOOKBACK_DAYS, MIN_TRADES_BT, MIN_WINRATE_BT, META_SCORE_THRESHOLD

MARKET = sys.argv[1].upper() if len(sys.argv) > 1 else "NASDAQ"
MAX_TEST = 100   # only scan first 20 tickers to keep it fast

print(f"\n{'='*50}")
print(f"  DRY RUN — {MARKET} scanner")
print(f"{'='*50}\n")

tickers = load_tickers(MARKET)[:MAX_TEST]
model   = load_meta_model()
last_td = get_last_trading_day()
found   = 0

for ticker in tickers:
    df = fetch_daily_bars(ticker, LOOKBACK_DAYS)
    if df is None or len(df) < 30:
        print(f"  {ticker:6s} — skip (no data)")
        continue

    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df[df["date"] <= last_td]

    if not (PRICE_MIN <= df["close"].iloc[-1] <= PRICE_MAX):
        print(f"  {ticker:6s} — skip (price filter)")
        continue

    df   = swing_bullish_signal(df)
    wr, n = mini_backtest(df)
    last  = df.iloc[-1]

    signal = last["entry_signal"] == 1
    meta   = score_candidate(model, last, df)

    # Print every ticker with its values so you can debug
    print(f"  {ticker:6s} | signal={int(signal)} | willr={last['williams_r']:6.1f} | "
          f"rsi={last['rsi']:5.1f} | adx={last['adx']:5.1f} | "
          f"bt_trades={n} bt_wr={wr:.0%} | meta={meta:.2f}")

    if signal and n >= MIN_TRADES_BT and wr >= MIN_WINRATE_BT and meta >= META_SCORE_THRESHOLD:
        support, resistance = calc_support_resistance(df)
        print(f"  {'':6s}   ✅ CANDIDATE — close={last['close']:.2f} "
              f"support={support:.2f} resistance={resistance:.2f}")
        found += 1

print(f"\nDone. {found} candidate(s) from first {MAX_TEST} tickers.\n")