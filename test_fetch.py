# test_fetch.py — run this first, needs no IBKR connection
from data_sources.yfinance_data import fetch_daily_bars

# Test NASDAQ
df = fetch_daily_bars("AAPL", days=30, market="NASDAQ")
if df is not None:
    print("✅ NASDAQ fetch OK")
    print(df.tail(3))
else:
    print("❌ NASDAQ fetch failed")

print()

# Test TSX
df = fetch_daily_bars("SHOP", days=30, market="TSX")
if df is not None:
    print("✅ TSX fetch OK (SHOP.TO)")
    print(df.tail(3))
else:
    print("❌ TSX fetch failed")
