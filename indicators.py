import pandas as pd


def calc_ema(df, periods):
    for p in periods:
        df[f"ema_{p}"] = df["close"].ewm(span=p, adjust=False).mean()
    return df


def calc_williams_r(df, period=14):
    hh = df["high"].rolling(period).max()
    ll = df["low"].rolling(period).min()
    df["williams_r"] = -100 * ((hh - df["close"]) / (hh - ll + 1e-9))
    return df


def calc_atr(df, period=14):
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift()).abs(),
        (df["low"]  - df["close"].shift()).abs()
    ], axis=1).max(axis=1)
    df["atr14"] = tr.ewm(span=period, adjust=False).mean()
    return df


def calc_rsi(df, period=14):
    delta = df["close"].diff()
    gain  = delta.clip(lower=0).ewm(span=period, adjust=False).mean()
    loss  = (-delta.clip(upper=0)).ewm(span=period, adjust=False).mean()
    df["rsi"] = 100 - (100 / (1 + gain / loss))
    return df


def calc_macd(df, fast=12, slow=26, sig=9):
    ema_f = df["close"].ewm(span=fast, adjust=False).mean()
    ema_s = df["close"].ewm(span=slow, adjust=False).mean()
    df["macd"]        = ema_f - ema_s
    df["macd_signal"] = df["macd"].ewm(span=sig, adjust=False).mean()
    df["macd_hist"]   = df["macd"] - df["macd_signal"]
    return df


def calc_adx(df, period=14):
    high, low, close = df["high"], df["low"], df["close"]
    plus_dm  = high.diff().clip(lower=0)
    minus_dm = (-low.diff()).clip(lower=0)
    plus_dm[plus_dm   < minus_dm] = 0
    minus_dm[minus_dm < plus_dm]  = 0
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs()
    ], axis=1).max(axis=1)
    atr      = tr.ewm(span=period, adjust=False).mean()
    plus_di  = 100 * (plus_dm.ewm(span=period, adjust=False).mean() / atr)
    minus_di = 100 * (minus_dm.ewm(span=period, adjust=False).mean() / atr)
    dx = (abs(plus_di - minus_di) / (plus_di + minus_di + 1e-9)) * 100
    df["adx"]      = dx.ewm(span=period, adjust=False).mean()
    df["plus_di"]  = plus_di
    df["minus_di"] = minus_di
    return df


def calc_twiggs_mf(df, period=21):
    df["trh"] = df[["high", "close"]].shift(1).max(axis=1)
    df["trl"] = df[["low",  "close"]].shift(1).min(axis=1)
    df["ad"]  = ((2 * df["close"] - df["trh"] - df["trl"]) /
                  (df["trh"] - df["trl"] + 1e-9)) * df["volume"]
    df["tmf"] = (df["ad"].ewm(span=period, adjust=False).mean() /
                  df["volume"].ewm(span=period, adjust=False).mean())
    return df


def calc_support_resistance(df, lookback=30):
    recent = df.tail(lookback).copy()
    recent["pivot_low"]  = (
        recent["low"]  == recent["low"].rolling(3, center=True).min())
    recent["pivot_high"] = (
        recent["high"] == recent["high"].rolling(3, center=True).max())
    supports    = recent.loc[recent["pivot_low"],  "low"]
    resistances = recent.loc[recent["pivot_high"], "high"]
    support    = float(supports.min()    if not supports.empty
                       else recent["low"].min())
    resistance = float(resistances.max() if not resistances.empty
                       else recent["high"].max())
    return support, resistance


def run_all(df: pd.DataFrame) -> pd.DataFrame:
    df = calc_ema(df, [20, 50, 200])
    df = calc_williams_r(df)
    df = calc_atr(df)
    df = calc_rsi(df)
    df = calc_macd(df)
    df = calc_adx(df)
    df = calc_twiggs_mf(df)
    df = df.dropna().reset_index(drop=True)
    return df
