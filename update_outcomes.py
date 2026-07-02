# update_outcomes.py
"""
Fetches actual exit prices for past candidates and writes outcomes
back to the Google Sheet. Run this weekly or on demand.
Usage: python update_outcomes.py
"""
import json, logging, os
from datetime import timedelta

import gspread
import pandas as pd
import yfinance as yf
from google.oauth2.service_account import Credentials

from config import HOLDING_PERIOD, ATR_MULT_STOP, ATR_MULT_TP
from sheets_logger import (SHEET_NAME, NASDAQ_TAB, TSX_TAB,
                            HEADER, _get_client)

logger = logging.getLogger("OutcomeUpdater")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")


def update_sheet_outcomes(tab: str, market_suffix: str = ""):
    gc = _get_client()
    sh = gc.open(SHEET_NAME)
    ws = sh.worksheet(tab)

    data = ws.get_all_records()
    if not data:
        return

    df = pd.DataFrame(data)
    df["signal_date"] = pd.to_datetime(df["signal_date"])

    cutoff = pd.Timestamp.today() - timedelta(days=HOLDING_PERIOD)
    needs_update = df[
        (df["outcome"] == "") &
        (df["signal_date"] <= cutoff)
    ]

    logger.info("%d rows to update in %s", len(needs_update), tab)

    for idx, row in needs_update.iterrows():
        ticker = row["ticker"]
        symbol = f"{ticker}.TO" if market_suffix == ".TO" else ticker
        entry  = float(row["entry_price"])
        sl     = float(row["stop_loss"])
        tp     = float(row["take_profit"])

        try:
            hist = yf.download(symbol,
                               start=row["signal_date"] + timedelta(days=1),
                               end=row["signal_date"] + timedelta(days=HOLDING_PERIOD + 5),
                               interval="1d", auto_adjust=True, progress=False)
            if hist.empty:
                continue

            # Determine outcome: hit TP, hit SL, or timed out
            exit_price = None
            outcome    = "TIMEOUT"
            for _, bar in hist.iterrows():
                if bar["Low"] <= sl:
                    exit_price = sl
                    outcome    = "STOP_HIT"
                    break
                if bar["High"] >= tp:
                    exit_price = tp
                    outcome    = "TP_HIT"
                    break

            if exit_price is None:
                # Timed out — use close at end of holding period
                exit_price = float(hist["Close"].iloc[min(HOLDING_PERIOD - 1,
                                                          len(hist) - 1)])

            pnl_pct = round((exit_price - entry) / entry * 100, 2)
            exit_date = hist.index[min(HOLDING_PERIOD - 1, len(hist) - 1)].strftime("%Y-%m-%d")

            # Sheet row = idx + 2 (1-indexed + header row)
            sheet_row = idx + 2
            exit_col  = HEADER.index("exit_date")  + 1
            ws.update_cell(sheet_row, exit_col,     exit_date)
            ws.update_cell(sheet_row, exit_col + 1, round(exit_price, 4))
            ws.update_cell(sheet_row, exit_col + 2, pnl_pct)
            ws.update_cell(sheet_row, exit_col + 3, outcome)
            logger.info("✅ %s | %s | %s | %.2f%%", tab, ticker, outcome, pnl_pct)

        except Exception as e:
            logger.warning("Error updating %s: %s", ticker, e)


if __name__ == "__main__":
    update_sheet_outcomes(NASDAQ_TAB, market_suffix="")
    update_sheet_outcomes(TSX_TAB,    market_suffix=".TO")