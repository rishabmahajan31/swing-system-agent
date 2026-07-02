"""
test_discord_alerts_local.py
────────────────────────────────────────────────────────────────────────────
Local test harness for swing_discord_alert_bot.py logic.

Runs the SAME build_reasoning() and build_alert_embed() logic but prints
formatted output to the terminal instead of posting to Discord.

Usage:
    python test_discord_alerts_local.py                  # uses NASDAQ
    python test_discord_alerts_local.py TSX              # uses TSX
    python test_discord_alerts_local.py NASDAQ --mock    # skip real CSV, use mock data
    python test_discord_alerts_local.py TSX   --mock

Requirements:
    pip install pandas numpy rich
    (discord.py NOT required for this test file)
"""

import sys
import argparse
from pathlib import Path
from datetime import date

import numpy as np
import pandas as pd

# ── Try to import project config, fall back to sensible defaults ──────────────
try:
    from config import (
        CANDIDATES_FILE_NASDAQ,
        CANDIDATES_FILE_TSX,
        ATR_MULT_STOP,
        ATR_MULT_TP,
        MAX_ALERTS_PER_RUN,
        META_SCORE_THRESHOLD,
    )
except ImportError:
    # Fallback defaults if config names differ
# Replace the fallback defaults block (~line 35) with:
    try:
        from config import (
            ATRMULTSTOP as ATR_MULT_STOP,
            ATRMULTTP as ATR_MULT_TP,
            MAXALERTSPERRUN as MAX_ALERTS_PER_RUN,
            METASCORETHRESHOLD as META_SCORE_THRESHOLD,
        )
    except ImportError:
        ATR_MULT_STOP        = 1.0
        ATR_MULT_TP          = 2.0
        MAX_ALERTS_PER_RUN   = 10
        META_SCORE_THRESHOLD = 0.55

    # Always build date-stamped filenames to match what the scanner writes
    today = date.today()
    CANDIDATES_FILE_NASDAQ = f"candidates_nasdaq_{today}.csv"
    CANDIDATES_FILE_TSX    = f"candidates_tsx_{today}.csv"

# ── Try rich for pretty output, fall back to plain print ─────────────────────
try:
    from rich.console import Console
    from rich.panel   import Panel
    from rich.table   import Table
    from rich         import box
    console = Console()
    USE_RICH = True
except ImportError:
    USE_RICH = False
    console  = None


# ─────────────────────────────────────────────────────────────────────────────
# EXACT COPY of build_reasoning() from swing_discord_alert_bot.py
# Edit this whenever you change the real function, then verify here first.
# ─────────────────────────────────────────────────────────────────────────────
def build_reasoning(row: pd.Series) -> str:
    lines = []
    lines.append(f"Meta-score {row['meta_score']:.2f} — strong historical edge in similar setups.")

    if row["williams_r"] < -70:
        lines.append(
            f"Williams %R {row['williams_r']:.1f} — bouncing out of oversold zone, buyers stepping in."
        )
    if row["close"] > row["ema200"]:
        pct = (row["close"] / row["ema200"] - 1) * 100
        lines.append(
            f"{pct:.1f}% above 200 EMA — macro uptrend intact, buying the dip with trend."
        )
    if not np.isnan(row.get("rsi", np.nan)) and 40 < row["rsi"] < 75:
        lines.append(
            f"RSI {row['rsi']:.1f} — momentum recovering, not yet overbought."
        )
    if not np.isnan(row.get("macd_hist", np.nan)) and row["macd_hist"] > 0:
        lines.append("MACD histogram positive — short-term momentum turning bullish.")
    if not np.isnan(row.get("adx", np.nan)) and row["adx"] > 18:
        lines.append(f"ADX {row['adx']:.1f} — trend has real strength.")

    wr = row.get("recent_win_rate", np.nan)
    n  = row.get("recent_trades",   0)
    if not np.isnan(wr):
        lines.append(
            f"{wr:.0%} win rate over {int(n)} trades in last 120 days — edge verified on recent data."
        )
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# EXACT COPY of build_alert_embed() — but returns a dict instead of
# discord.Embed so it works without discord.py installed.
# ─────────────────────────────────────────────────────────────────────────────
def build_alert_dict(row: pd.Series) -> dict:
    entry      = float(row["close"])
    atr        = float(row["atr14"])
    sl         = round(entry - ATR_MULT_STOP * atr, 2)
    tp         = round(entry + ATR_MULT_TP   * atr, 2)
    rr         = round((tp - entry) / (entry - sl), 2) if entry != sl else 0
    support    = round(float(row["support"]),    2)
    resistance = round(float(row["resistance"]), 2)

    return {
        "title":  f"{'🇨🇦' if row.get('market') == 'TSX' else '🇺🇸'} SWING BUY ALERT — {row['ticker']}",
        "Trade Levels": (
            f"  Entry:     ${entry:.2f}\n"
            f"  Stop Loss: ${sl:.2f}  (-{(entry-sl)/entry*100:.2f}%)\n"
            f"  Take Profit: ${tp:.2f}  (+{(tp-entry)/entry*100:.2f}%)\n"
            f"  R/R Ratio: 1:{rr:.2f}"
        ),
        "Support / Resistance": (
            f"  Support:    ${support:.2f}\n"
            f"  Resistance: ${resistance:.2f}"
        ),
        "Key Indicators": (
            f"  Price:      ${entry:.2f}\n"
            f"  200 EMA:    ${row['ema200']:.2f}\n"
            f"  ATR(14):    {atr:.2f}\n"
            f"  Williams%R: {row['williams_r']:.1f}\n"
            f"  RSI:        {row.get('rsi', 0):.1f}\n"
            f"  ADX:        {row.get('adx', 0):.1f}"
        ),
        "Why This Trade": build_reasoning(row),
        "footer": f"Meta Score: {row['meta_score']:.2f}  |  GS-AlgoTrader Swing 1:2 R/R  |  Not financial advice.",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Pretty-print helpers
# ─────────────────────────────────────────────────────────────────────────────
def print_alert_rich(alert: dict, idx: int, total: int) -> None:
    body = ""
    for section in ["Trade Levels", "Support / Resistance", "Key Indicators", "Why This Trade"]:
        body += f"[bold cyan]{section}[/bold cyan]\n{alert[section]}\n\n"
    body += f"[dim]{alert['footer']}[/dim]"
    console.print(
        Panel(body, title=f"[bold green]{alert['title']}[/bold green]",
              subtitle=f"Alert {idx}/{total}", border_style="green")
    )


def print_alert_plain(alert: dict, idx: int, total: int) -> None:
    sep = "─" * 60
    print(f"\n{sep}")
    print(f"  Alert {idx}/{total}: {alert['title']}")
    print(sep)
    for section in ["Trade Levels", "Support / Resistance", "Key Indicators", "Why This Trade"]:
        print(f"\n[{section}]")
        print(alert[section])
    print(f"\n{alert['footer']}")
    print(sep)


def print_summary_rich(df: pd.DataFrame, market: str) -> None:
    t = Table(title=f"{market} Candidates Summary", box=box.SIMPLE_HEAVY, show_lines=True)
    for col in ["ticker", "close", "meta_score", "williams_r", "rsi", "adx", "recent_win_rate", "recent_trades"]:
        if col in df.columns:
            t.add_column(col, justify="right" if col not in ("ticker",) else "left")
    for _, row in df.iterrows():
        vals = []
        for col in ["ticker", "close", "meta_score", "williams_r", "rsi", "adx", "recent_win_rate", "recent_trades"]:
            if col not in df.columns:
                continue
            v = row[col]
            if isinstance(v, float):
                vals.append(f"{v:.2f}")
            else:
                vals.append(str(v))
        t.add_row(*vals)
    console.print(t)


# ─────────────────────────────────────────────────────────────────────────────
# Mock data — used with --mock flag so you can test without a real CSV
# ─────────────────────────────────────────────────────────────────────────────
MOCK_ROWS = [
    dict(ticker="AAPL",  close=172.50, atr14=3.20, williams_r=-75.0, ema200=160.0,
         rsi=52.0, macd_hist=0.30, adx=22.0, meta_score=0.78, support=168.0,
         resistance=178.0, recent_win_rate=0.65, recent_trades=14, market="NASDAQ"),
    dict(ticker="SHOP",  close=88.40,  atr14=2.10, williams_r=-80.0, ema200=82.0,
         rsi=47.0, macd_hist=0.10, adx=20.5, meta_score=0.71, support=85.0,
         resistance=94.0, recent_win_rate=0.60, recent_trades=10, market="TSX"),
    dict(ticker="TD",    close=74.10,  atr14=1.50, williams_r=-65.0, ema200=70.0,
         rsi=55.0, macd_hist=0.05, adx=19.0, meta_score=0.63, support=72.0,
         resistance=77.5, recent_win_rate=0.58, recent_trades=8, market="TSX"),
]


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Local test for Discord alert logic")
    parser.add_argument("market",  nargs="?", default="NASDAQ",
                        choices=["NASDAQ", "TSX"], help="Market to test")
    parser.add_argument("--mock",  action="store_true",
                        help="Use mock data instead of real candidates CSV")
    parser.add_argument("--file",  type=str, default=None,
                        help="Explicit path to a candidates CSV to load")
    args = parser.parse_args()

    MARKET = args.market.upper()
    flag   = "🇨🇦" if MARKET == "TSX" else "🇺🇸"

    print(f"\n{'='*60}")
    print(f"  LOCAL ALERT TEST  |  Market: {flag} {MARKET}")
    print(f"  Meta threshold: {META_SCORE_THRESHOLD}  |  Max alerts: {MAX_ALERTS_PER_RUN}")
    print(f"  ATR stop: ×{ATR_MULT_STOP}  |  ATR target: ×{ATR_MULT_TP}")
    print(f"{'='*60}\n")

    # ── Load data ────────────────────────────────────────────────────────────
    if args.mock:
        print("⚡  Using MOCK data (--mock flag)\n")
        mock_data = [r for r in MOCK_ROWS if r["market"] == MARKET]
        if not mock_data:
            mock_data = MOCK_ROWS  # show all if market has none
        df = pd.DataFrame(mock_data)
    else:
        csv_path = args.file or (
            CANDIDATES_FILE_TSX if MARKET == "TSX" else CANDIDATES_FILE_NASDAQ
        )
        p = Path(csv_path)
        if not p.exists():
            print(f"❌  Candidates file not found: {csv_path}")
            print(f"    Run the scanner first, or use --mock to test with synthetic data.\n")
            print(f"    Example: python test_discord_alerts_local.py {MARKET} --mock")
            sys.exit(1)
        df = pd.read_csv(p)
        print(f"✅  Loaded: {csv_path}  ({len(df)} rows)\n")

    # ── Filter (same logic as send_alerts) ───────────────────────────────────
    df = df[df["meta_score"] >= META_SCORE_THRESHOLD]
    if "ema200" in df.columns:
        df = df[df["close"] >= df["ema200"]]
    df = df.sort_values("meta_score", ascending=False).head(MAX_ALERTS_PER_RUN)

    if USE_RICH:
        print_summary_rich(df, MARKET)
    else:
        print(df[["ticker", "close", "meta_score", "williams_r"]].to_string(index=False))

    if df.empty:
        print(f"\n💤  No high-conviction {MARKET} swing trades today after filtering.\n")
        sys.exit(0)

    print(f"\n📤  Simulating {len(df)} alert(s) that would be sent to Discord...\n")

    for i, (_, row) in enumerate(df.iterrows(), start=1):
        row = row.copy()
        if "market" not in row:
            row["market"] = MARKET
        alert = build_alert_dict(row)
        if USE_RICH:
            print_alert_rich(alert, i, len(df))
        else:
            print_alert_plain(alert, i, len(df))

    print(f"\n✅  Done. {len(df)} alert(s) previewed — nothing was sent to Discord.\n")


if __name__ == "__main__":
    main()
