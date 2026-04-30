"""
MATIS Indicators — Technical indicator computations using pandas-ta.

All functions accept a DataFrame with OHLCV columns and return the DataFrame
with indicator columns appended.
"""

import pandas as pd
import pandas_ta as ta
from loguru import logger

log = logger.bind(name="indicators")


def compute_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    Compute Relative Strength Index.

    Adds column: RSI_{period}
    """
    df[f"RSI_{period}"] = ta.rsi(df["close"], length=period)
    return df


def compute_macd(
    df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9
) -> pd.DataFrame:
    """
    Compute MACD (Moving Average Convergence Divergence).

    Adds columns: MACD, MACD_signal, MACD_histogram
    """
    macd = ta.macd(df["close"], fast=fast, slow=slow, signal=signal)
    if macd is not None and not macd.empty:
        df["MACD"] = macd.iloc[:, 0]           # MACD line
        df["MACD_signal"] = macd.iloc[:, 1]    # Signal line
        df["MACD_histogram"] = macd.iloc[:, 2]  # Histogram
    return df


def compute_ema(
    df: pd.DataFrame, periods: list = None
) -> pd.DataFrame:
    """
    Compute Exponential Moving Averages for multiple periods.

    Adds columns: EMA_{period} for each period
    """
    if periods is None:
        periods = [9, 21, 50, 200]

    for period in periods:
        if len(df) >= period:
            df[f"EMA_{period}"] = ta.ema(df["close"], length=period)
        else:
            df[f"EMA_{period}"] = None
    return df


def compute_sma(
    df: pd.DataFrame, periods: list = None
) -> pd.DataFrame:
    """
    Compute Simple Moving Averages.

    Adds columns: SMA_{period}
    """
    if periods is None:
        periods = [20, 50, 200]

    for period in periods:
        if len(df) >= period:
            df[f"SMA_{period}"] = ta.sma(df["close"], length=period)
        else:
            df[f"SMA_{period}"] = None
    return df


def compute_vwap(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Volume Weighted Average Price.

    Uses manual calculation to avoid pandas-ta's DatetimeIndex requirement.
    Adds column: VWAP
    """
    typical_price = (df["high"] + df["low"] + df["close"]) / 3
    cumulative_tp_volume = (typical_price * df["volume"]).cumsum()
    cumulative_volume = df["volume"].cumsum()
    df["VWAP"] = cumulative_tp_volume / cumulative_volume.replace(0, 1)
    return df


def compute_bollinger_bands(
    df: pd.DataFrame, period: int = 20, std: float = 2.0
) -> pd.DataFrame:
    """
    Compute Bollinger Bands.

    Adds columns: BB_upper, BB_middle, BB_lower, BB_bandwidth, BB_pct
    """
    bbands = ta.bbands(df["close"], length=period, std=std)
    if bbands is not None and not bbands.empty:
        df["BB_lower"] = bbands.iloc[:, 0]
        df["BB_middle"] = bbands.iloc[:, 1]
        df["BB_upper"] = bbands.iloc[:, 2]
        df["BB_bandwidth"] = bbands.iloc[:, 3]
        df["BB_pct"] = bbands.iloc[:, 4]
    return df


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    Compute Average True Range (for stop-loss sizing).

    Adds column: ATR_{period}
    """
    atr = ta.atr(df["high"], df["low"], df["close"], length=period)
    if atr is not None:
        df[f"ATR_{period}"] = atr
    return df


def compute_stochastic(
    df: pd.DataFrame, k_period: int = 14, d_period: int = 3
) -> pd.DataFrame:
    """
    Compute Stochastic Oscillator.

    Adds columns: STOCH_K, STOCH_D
    """
    stoch = ta.stoch(df["high"], df["low"], df["close"], k=k_period, d=d_period)
    if stoch is not None and not stoch.empty:
        df["STOCH_K"] = stoch.iloc[:, 0]
        df["STOCH_D"] = stoch.iloc[:, 1]
    return df


def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    Compute Average Directional Index (ADX) with DI+ and DI-.

    Adds columns: ADX, DI_plus, DI_minus
    """
    adx_df = ta.adx(df["high"], df["low"], df["close"], length=period)
    if adx_df is not None and not adx_df.empty:
        df["ADX"] = adx_df.iloc[:, 0]
        df["DI_plus"] = adx_df.iloc[:, 1]
        df["DI_minus"] = adx_df.iloc[:, 2]
    return df


def compute_ichimoku(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Ichimoku Cloud components.

    Adds columns: ICH_tenkan, ICH_kijun, ICH_senkou_a, ICH_senkou_b
    """
    # Tenkan-sen (Conversion Line) — 9-period high+low / 2
    nine_high = df["high"].rolling(window=9).max()
    nine_low = df["low"].rolling(window=9).min()
    df["ICH_tenkan"] = (nine_high + nine_low) / 2

    # Kijun-sen (Base Line) — 26-period high+low / 2
    twenty_six_high = df["high"].rolling(window=26).max()
    twenty_six_low = df["low"].rolling(window=26).min()
    df["ICH_kijun"] = (twenty_six_high + twenty_six_low) / 2

    # Senkou Span A (Leading Span A) — (Tenkan + Kijun) / 2
    df["ICH_senkou_a"] = (df["ICH_tenkan"] + df["ICH_kijun"]) / 2

    # Senkou Span B (Leading Span B) — 52-period high+low / 2
    fifty_two_high = df["high"].rolling(window=52).max()
    fifty_two_low = df["low"].rolling(window=52).min()
    df["ICH_senkou_b"] = (fifty_two_high + fifty_two_low) / 2

    return df


def compute_volume_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute volume analysis metrics.

    Adds columns: VOL_SMA_20, VOL_ratio
    """
    df["VOL_SMA_20"] = df["volume"].rolling(window=20).mean()
    vol_sma = df["VOL_SMA_20"].replace(0, 1)
    df["VOL_ratio"] = df["volume"] / vol_sma
    return df


def compute_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all indicators at once.

    This is the main function called by the Market Data Agent.
    Returns the DataFrame with all indicator columns appended.
    """
    if df is None or df.empty:
        log.warning("Empty DataFrame passed to compute_all_indicators")
        return df

    df = df.copy()

    try:
        df = compute_ema(df, periods=[9, 21, 50, 200])
        df = compute_sma(df, periods=[20, 50, 200])
        df = compute_rsi(df, period=14)
        df = compute_macd(df)
        df = compute_vwap(df)
        df = compute_bollinger_bands(df)
        df = compute_atr(df, period=14)
        df = compute_stochastic(df)
        df = compute_adx(df)
        df = compute_ichimoku(df)
        df = compute_volume_metrics(df)
    except Exception as e:
        log.error("Error computing indicators: {}", e)

    return df


def get_latest_indicators(df: pd.DataFrame) -> dict:
    """
    Extract the latest indicator values as a flat dictionary.

    Useful for quick signal evaluation.
    """
    if df is None or df.empty:
        return {}

    latest = df.iloc[-1]
    indicators = {}

    # Core price
    indicators["price"] = latest.get("close", 0)
    indicators["volume"] = latest.get("volume", 0)

    # EMAs
    for period in [9, 21, 50, 200]:
        key = f"EMA_{period}"
        if key in latest and pd.notna(latest[key]):
            indicators[key] = latest[key]

    # RSI
    if "RSI_14" in latest and pd.notna(latest["RSI_14"]):
        indicators["RSI"] = latest["RSI_14"]

    # MACD
    for key in ["MACD", "MACD_signal", "MACD_histogram"]:
        if key in latest and pd.notna(latest[key]):
            indicators[key] = latest[key]

    # VWAP
    if "VWAP" in latest and pd.notna(latest["VWAP"]):
        indicators["VWAP"] = latest["VWAP"]

    # Bollinger Bands
    for key in ["BB_upper", "BB_middle", "BB_lower", "BB_pct"]:
        if key in latest and pd.notna(latest[key]):
            indicators[key] = latest[key]

    # ATR
    if "ATR_14" in latest and pd.notna(latest["ATR_14"]):
        indicators["ATR"] = latest["ATR_14"]

    # Stochastic
    for key in ["STOCH_K", "STOCH_D"]:
        if key in latest and pd.notna(latest[key]):
            indicators[key] = latest[key]

    # ADX / DMI
    for key in ["ADX", "DI_plus", "DI_minus"]:
        if key in latest and pd.notna(latest[key]):
            indicators[key] = latest[key]

    # Ichimoku
    for key in ["ICH_tenkan", "ICH_kijun", "ICH_senkou_a", "ICH_senkou_b"]:
        if key in latest and pd.notna(latest[key]):
            indicators[key] = latest[key]

    # Volume metrics
    for key in ["VOL_SMA_20", "VOL_ratio"]:
        if key in latest and pd.notna(latest[key]):
            indicators[key] = latest[key]

    return indicators
