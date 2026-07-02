import os

DATA_SOURCE = os.environ.get("DATA_SOURCE", "YFINANCE")

DISCORD_BOT_TOKEN  = os.environ.get("DISCORD_BOT_TOKEN", "")
DISCORD_CHANNEL_ID_NASDAQ = int(os.environ.get("DISCORD_CHANNEL_ID_NASDAQ", "0"))
DISCORD_CHANNEL_ID_TSX    = int(os.environ.get("DISCORD_CHANNEL_ID_TSX", "0"))
DISCORD_CHANNEL_TEST      = int(os.environ.get("DISCORD_CHANNEL_TEST") or "0")
GOOGLE_SHEET_ID_NASDAQ = os.environ.get("GOOGLE_SHEET_ID_NASDAQ", "")
GOOGLE_SHEET_ID_TSX    = os.environ.get("GOOGLE_SHEET_ID_TSX", "")
GOOGLE_SHEET_ID = os.environ.get("GOOGLE_SHEET_ID", "")
GOOGLE_CREDS_JSON = os.environ.get("GOOGLE_CREDS_JSON", "")


NASDAQ100_CSV   = "nasdaq100.csv"
TSX_CSV = "tsx_tickers.csv"
# CANDIDATES_FILE = "candidates_today.csv"
CANDIDATES_FILE_NASDAQ = "candidates_nasdaq.csv"
CANDIDATES_FILE_TSX    = "candidates_tsx.csv"
META_MODEL_FILE = "models/meta_model_xgb.json"

PRICE_MIN = 10.0
PRICE_MAX = 200.0

LOOKBACK_DAYS  = 120
HOLDING_PERIOD = 5
MIN_TRADES_BT  = 3
MIN_WINRATE_BT = 0.55

META_SCORE_THRESHOLD = 0.55
MAX_ALERTS_PER_RUN   = 15

ATR_MULT_STOP = 1.0
ATR_MULT_TP   = 2.0


# Stability thresholds
MIN_TRADE_COUNT  = 10
MIN_SHARPE       = 0.6
MAX_DRAWDOWN     = 0.20

# OOS-specific (more lenient — recent window is noisier)
OOS_MIN_SHARPE   = 0.3
OOS_MAX_DRAWDOWN = 0.25
OOS_MAX_DECAY    = 1.2   # max acceptable Sharpe drop from IS → OOS