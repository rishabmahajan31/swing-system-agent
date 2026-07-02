import json
import logging
import os

import gspread
import pandas as pd
from google.oauth2.service_account import Credentials

logger = logging.getLogger("SheetsLogger")

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
]

SHEET_NAME = "GS-AlgoTrader-History"
NASDAQ_TAB = "NASDAQ"
TSX_TAB    = "TSX"

HEADER = [
    "signal_date", "market", "ticker",
    "entry_price", "stop_loss", "take_profit", "rr_ratio",
    "atr14", "williams_r", "rsi", "adx", "macd_hist", "tmf",
    "ema_20", "ema_200", "meta_score", "recent_win_rate", "recent_trades",
    "support", "resistance",
    "exit_date", "exit_price", "pnl_pct", "outcome",
]

def _get_client() -> gspread.Client:
    creds_json = os.environ.get("GOOGLE_CREDS_JSON")
    if not creds_json:
        raise EnvironmentError("GOOGLE_CREDS_JSON secret not set")
    info = json.loads(creds_json)
    creds = Credentials.from_service_account_info(info, scopes=SCOPES)
    return gspread.authorize(creds)

def _get_or_create_worksheet(sh, title: str) -> gspread.Worksheet:
    """Gets a worksheet by name, creates it with a header row if missing."""
    try:
        ws = sh.worksheet(title)
        # Check if first row is the header
        first_row = ws.row_values(1)
        if first_row != HEADER:
            # Header is missing — insert it at the top without disturbing existing data
            ws.insert_row(HEADER, index=1)
            logger.info("Inserted missing header into existing worksheet: %s", title)
    except gspread.WorksheetNotFound:
        ws = sh.add_worksheet(title=title, rows=5000, cols=len(HEADER))
        ws.append_row(HEADER)
        logger.info("Created new worksheet with header: %s", title)
    return ws

def log_candidates(candidates_df: pd.DataFrame, market: str,
                   atr_mult_stop: float = 1.0, atr_mult_tp: float = 2.0):
    if candidates_df.empty:
        logger.info("No candidates to log for %s", market)
        return

    gc = _get_client()
    sh = gc.open(SHEET_NAME)
    tab = NASDAQ_TAB if market.upper() == "NASDAQ" else TSX_TAB
    ws = _get_or_create_worksheet(sh, tab)  # ✅ always uses correct tab + header

    # Fetch existing keys to avoid duplicates
    existing = ws.get_all_values()
    existing_keys = set()
    if len(existing) > 1:
        date_col   = HEADER.index("signal_date")
        ticker_col = HEADER.index("ticker")
        for row in existing[1:]:
            if len(row) > ticker_col:
                existing_keys.add((row[date_col], row[ticker_col]))

    new_rows = []
    for _, row in candidates_df.iterrows():
        entry    = float(row["close"])
        atr      = float(row["atr14"])
        sl       = round(entry - atr_mult_stop * atr, 4)
        tp       = round(entry + atr_mult_tp  * atr, 4)
        rr       = round((tp - entry) / max(entry - sl, 1e-9), 2)
        sig_date = str(row["date"])[:10]

        key = (sig_date, str(row["ticker"]))
        if key in existing_keys:
            logger.debug("Duplicate skip: %s %s", sig_date, row["ticker"])
            continue

        new_rows.append([
            sig_date,
            market.upper(),
            str(row["ticker"]),
            entry, sl, tp, rr,
            round(atr, 4),
            round(float(row.get("williams_r",    0)), 2),
            round(float(row.get("rsi",           0)), 2),
            round(float(row.get("adx",           0)), 2),
            round(float(row.get("macd_hist",     0)), 4),
            round(float(row.get("tmf",           0)), 4),
            round(float(row.get("ema_20",        0)), 4),
            round(float(row.get("ema_200",       0)), 4),
            round(float(row.get("meta_score",    0)), 4),
            round(float(row.get("recent_win_rate",0)),4),
            int(row.get("recent_trades", 0)),
            round(float(row.get("support",       0)), 4),
            round(float(row.get("resistance",    0)), 4),
            "", "", "", "",  # outcome columns — blank at signal time
        ])
        existing_keys.add(key)

    if new_rows:
        # ✅ Batch write — avoids 429 quota error
        ws.append_rows(new_rows, value_input_option="USER_ENTERED")
        logger.info("Logged %d new candidates to Sheets [%s/%s]",
                    len(new_rows), SHEET_NAME, tab)
    else:
        logger.info("No new candidates to log for %s (all duplicates)", market)