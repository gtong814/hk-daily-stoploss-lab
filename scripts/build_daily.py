import json
import os
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

HKT = timezone(timedelta(hours=8))

WATCHLIST = [
    ("01177", "中國生物製藥"),
    ("00697", "首程控股"),
    ("02318", "中國平安"),
    ("06693", "赤峰黃金"),
    ("00700", "騰訊控股"),
    ("09880", "優必選"),
    ("02276", "康耐特光學"),
    ("02800", "盈富基金"),
    ("03033", "南方恒生科技"),
]


def to_hk_ticker(code: str) -> str:
    digits = "".join(ch for ch in str(code) if ch.isdigit())
    return f"{int(digits):04d}.HK"


def normalize_df(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)
    needed = {"open", "high", "low", "close", "volume"}
    if not needed.issubset(set(df.columns)):
        return pd.DataFrame()
    df = df.dropna(subset=["open", "high", "low", "close"]).copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df.sort_index()


def safe_round(val, digits=3):
    if val is None or pd.isna(val) or not np.isfinite(val):
        return None
    return round(float(val), digits)


def compute_indicators_and_stops(df: pd.DataFrame) -> dict:
    df = df.copy()

    # 均線與扣底
    df["sma20"] = df["close"].rolling(20).mean()
    df["sma50"] = df["close"].rolling(50).mean()
    df["sma200"] = df["close"].rolling(200).mean()
    df["deduct_50"] = df["close"].shift(50)

    # 20 日 ATR
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr20"] = tr.rolling(20).mean()

    # 5D / 20D / 50D 回報
    for n in (5, 20, 50):
        df[f"ret_{n}d"] = df["close"].pct_change(n) * 100.0

    last = df.iloc[-1]
    close = float(last["close"])
    low_today = float(last["low"])
    atr20 = float(last["atr20"]) if pd.notna(last["atr20"]) else None

    # 經典止損位參考（以最新收市為假設基準價）
    low_3d = float(df["low"].tail(3).min())
    low_10d = float(df["low"].tail(10).min())
    low_20d = float(df["low"].tail(20).min())

    stops = {
        "kullamagi_lod": safe_round(low_today),                                    # 當日低點
        "brandt_3d": safe_round(low_3d),                                           # 三天追蹤低點
        "raschke_10d_swing": safe_round(low_10d),                                  # 近期回調低點 (10日)
        "darvas_20d_box": safe_round(low_20d),                                     # 箱體下沿 (20日)
        "oneil_7pct": safe_round(close * 0.93),                                    # O'Neil 7% 固定止損
        "dennis_2atr": safe_round(close - 2.0 * atr20) if atr20 else None,         # Dennis 2×ATR
        "minervini_5pct": safe_round(close * 0.95),                                # Minervini 偏緊止損 (5%)
    }

    # 保留最近 120 根 K 線供前端繪製綠升紅跌圖
    tail_df = df.tail(120)
    klines = []
    for dt, row in tail_df.iterrows():
        klines.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "open": safe_round(row["open"]),
                "high": safe_round(row["high"]),
                "low": safe_round(row["low"]),
                "close": safe_round(row["close"]),
                "volume": int(row["volume"]) if pd.notna(row["volume"]) else 0,
                "sma20": safe_round(row["sma20"]),
                "sma50": safe_round(row["sma50"]),
            }
        )

    return {
        "date": df.index[-1].strftime("%Y-%m-%d"),
        "close": safe_round(close),
        "ret_1d": safe_round(df["close"].pct_change(1).iloc[-1] * 100.0, 2),
        "ret_5d": safe_round(last["ret_5d"], 2),
        "ret_20d": safe_round(last["ret_20d"], 2),
        "ret_50d": safe_round(last["ret_50d"], 2),
        "volume": int(last["volume"]) if pd.notna(last["volume"]) else 0,
        "sma20": safe_round(last["sma20"]),
        "sma50": safe_round(last["sma50"]),
        "sma200": safe_round(last["sma200"]),
        "deduct_50": safe_round(last["deduct_50"]),
        "atr20": safe_round(atr20),
        "above_sma50": bool(close > last["sma50"]) if pd.notna(last["sma50"]) else None,
        "stops": stops,
        "klines": klines,
    }


def main():
    os.makedirs("data", exist_ok=True)
    items = []

    for code5, name in WATCHLIST:
        ticker = to_hk_ticker(code5)
        try:
            raw = yf.download(
                ticker,
                period="1y",
                interval="1d",
                auto_adjust=False,
                progress=False,
            )
            df = normalize_df(raw)
            if len(df) < 25:
                print(f"[SKIP] {code5} ({ticker}): insufficient rows ({len(df)})")
                continue

            metrics = compute_indicators_and_stops(df)
            items.append(
                {
                    "code": code5,
                    "ticker": ticker,
                    "name": name,
                    **metrics,
                }
            )
            print(f"[OK] {code5} {name} close={metrics['close']} date={metrics['date']}")
        except Exception as e:
            print(f"[ERR] {code5} ({ticker}): {e}")

    payload = {
        "updated_at_hkt": datetime.now(HKT).strftime("%Y-%m-%d %H:%M:%S HKT"),
        "count": len(items),
        "stocks": items,
    }

    with open("data/latest.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"Saved data/latest.json with {len(items)} stocks.")


if __name__ == "__main__":
    main()
