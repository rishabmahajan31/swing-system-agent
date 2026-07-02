
import asyncio
import logging
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import discord
import sys
import os
from config import (
    DISCORD_BOT_TOKEN,
    DISCORD_CHANNEL_ID_NASDAQ,
    DISCORD_CHANNEL_ID_TSX,
    DISCORD_CHANNEL_TEST,
    CANDIDATES_FILE_NASDAQ,
    CANDIDATES_FILE_TSX,
    ATR_MULT_STOP,
    ATR_MULT_TP,
    MAX_ALERTS_PER_RUN,
    META_SCORE_THRESHOLD,
    HOLDING_PERIOD
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger("DiscordBot")

MARKET    = sys.argv[1].upper() if len(sys.argv) > 1 else "NASDAQ"
TEST_MODE = sys.argv[2].lower() == "true" if len(sys.argv) > 2 else False

def get_channel_id() -> int:
    if TEST_MODE:
        ch = os.environ.get("DISCORD_CHANNEL_TEST", "")
        logger.info("TEST MODE — routing to test channel")
    elif MARKET == "TSX":
        ch = os.environ.get("DISCORD_CHANNEL_ID_TSX", "")
    else:
        ch = os.environ.get("DISCORD_CHANNEL_ID_NASDAQ", "")
    if not ch:
        raise ValueError(f"Channel ID env var not set for market={MARKET}, test={TEST_MODE}")
    return int(ch)

def get_candidates_file(market: str) -> str:
    return CANDIDATES_FILE_TSX if market.upper() == "TSX" else CANDIDATES_FILE_NASDAQ

def get_exit_date(trading_days: int) -> str:
    """Estimate calendar exit date skipping weekends."""
    dt = datetime.today()
    days_added = 0
    while days_added < trading_days:
        dt += timedelta(days=1)
        if dt.weekday() < 5:  # Mon–Fri only
            days_added += 1
    return dt.strftime("%b %d, %Y")

def build_reasoning(row: pd.Series) -> str:
    lines = []
    # lines.append(f"📊 **Meta-score {row['meta_score']:.2f}** — strong historical edge in similar setups.")
    if row["williams_r"] > -70:
        lines.append(f"📈 **Williams %R ({row['williams_r']:.1f})** — bouncing out of oversold zone, buyers stepping in.")
    if row["close"] > row["ema_200"]:
        pct = ((row["close"] / row["ema_200"]) - 1) * 100
        lines.append(f"🟢 **{pct:.1f}% above 200 EMA** — macro uptrend intact, buying the dip with trend.")
    if not np.isnan(row.get("rsi", np.nan)) and 40 < row["rsi"] < 75:
        lines.append(f"⚖️ **RSI {row['rsi']:.1f}** — momentum recovering, not yet overbought.")
    if not np.isnan(row.get("macd_hist", np.nan)) and row["macd_hist"] > 0:
        lines.append("📉 **MACD histogram positive** — short-term momentum turning bullish.")
    if not np.isnan(row.get("adx", np.nan)) and row["adx"] > 18:
        lines.append(f"💪 **ADX {row['adx']:.1f}** — trend has real strength.")
    wr = row.get("recent_win_rate", np.nan)
    n  = row.get("recent_trades", 0)
    if not np.isnan(wr):
        lines.append(f"✅ **{wr:.0%} win rate** over {int(n)} trades in last 120 days — edge verified on recent data.")
    return "\n".join(lines)

def build_alert_embed(row: pd.Series) -> discord.Embed:
    entry      = float(row["close"])
    atr        = float(row["atr14"])
    sl         = round(entry - ATR_MULT_STOP * atr, 2)
    tp         = round(entry + ATR_MULT_TP   * atr, 2)
    rr         = round((tp - entry) / (entry - sl), 2) if entry != sl else 0
    support    = round(float(row["support"]),    2)
    resistance = round(float(row["resistance"]), 2)
    hold = int(row.get("hold_days", HOLDING_PERIOD))
    exit_date = get_exit_date(hold)




    embed = discord.Embed(title=f"🟢 SWING BUY ALERT — {row['ticker']}", color=discord.Color.green())
    embed.add_field(name="📍 Trade Levels", 
        value=(
        f"```\nEntry      : ${entry:.2f}\n"
        f"Stop Loss  : ${sl:.2f} (-{((entry-sl)/entry*100):.2f}%)\n"
        f"Take Profit: ${tp:.2f} (+{((tp-entry)/entry*100):.2f}%)\n"
        f"R:R Ratio  : 1:{rr:.2f}\n"
        f"Hold Period  : ~{hold} trading days (by {exit_date})\n```"
    ), inline=False)

    embed.add_field(name="📊 Support & Resistance", value=(
        f"```\nSupport    : ${support:.2f}\nResistance : ${resistance:.2f}\n```"
    ), inline=False)

    embed.add_field(name="📈 Key Indicators", value=(
        f"```\nPrice      : ${entry:.2f}\n"
        f"200 EMA    : ${row['ema_200']:.2f}\n"
        f"ATR(14)    : ${atr:.2f}\n"
        f"Williams%R : {row['williams_r']:.1f}\n"
        f"RSI        : {row.get('rsi', 0):.1f}\n"
        f"ADX        : {row.get('adx', 0):.1f}\n```"
    ), inline=False)
    embed.add_field(name="🧠 Why This Trade", value=build_reasoning(row), inline=False)
    embed.set_footer(text="GS-AlgoTrader | Swing | 1:2 R:R | yfinance data | Not financial advice.")
    return embed

intents = discord.Intents.default()
client  = discord.Client(intents=intents)

async def send_alerts():
    await client.wait_until_ready()
    channel_id = get_channel_id()  # ✅ no argument — uses global MARKET & TEST_MODE
    channel = client.get_channel(channel_id)
    if channel is None:
        logger.error("Channel not found: %d (market=%s)", channel_id, MARKET)
        await client.close()
        return

    candidates_file = get_candidates_file(MARKET)
    p = Path(candidates_file)
    if not p.exists():
        await channel.send(f"⚠️ No candidates file found for {MARKET} (`{candidates_file}`).")
        await client.close()
        return

    df = pd.read_csv(p)

    # ✅ Only sort + cap — scanner already applied all filters.
    # Removes double-filtering that caused Sheets (64) vs Discord (11) mismatch.
    df = df.sort_values("recent_win_rate", ascending=False).head(MAX_ALERTS_PER_RUN)

    flag = "🍁" if MARKET == "TSX" else "🇺🇸"

    if df.empty:
        await channel.send(f"📭 No high-conviction {flag} {MARKET} swing trades today.")
        await client.close()
        return

    await channel.send(
        f"**📢 GS-AlgoTrader | {flag} {MARKET} Swing Alerts | {pd.Timestamp.today().date()}**\n"
        f"Found **{len(df)} bullish setup(s)** passing all filters.\n"
        f"{'─'*50}"
    )

    for _, row in df.iterrows():
        embed = build_alert_embed(row)
        await channel.send(embed=embed)
        await asyncio.sleep(1)

    await client.close()

@client.event
async def on_ready():
    logger.info("Discord bot logged in as %s | market=%s", client.user, MARKET)
    asyncio.ensure_future(send_alerts())

if __name__ == "__main__":
    client.run(DISCORD_BOT_TOKEN)