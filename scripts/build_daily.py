import csv
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

HKT = timezone(timedelta(hours=8))

CORE_WATCHLIST = [
    ("01177", "中國生物製藥"),
    ("00697", "首程控股"),
    ("02318", "中國平安"),
    ("06693", "赤峰黃金"),
    ("00700", "騰訊控股"),
    ("09880", "優必選"),
    ("02276", "康耐特光學"),
    ("02800", "盈富基金"),
    ("03033", "南方恒生科技"),
    ("01508", "中國再保險"),
    ("01339", "中國人民保險集團"),
    ("01651", "津上機床中國"),
]

# 機械人 / AI 生態股 (已移除 02563，避免與華昊中天醫藥-B 混淆)
ROBOTICS_WATCHLIST = [
    ("03952", "來福諧波", "核心零部件"),
    ("02590", "極智嘉-W", "機械人本體"),
    ("02432", "越疆", "機械人本體"),
    ("09880", "優必選", "機械人本體"),
    ("00179", "德昌電機控股", "核心零部件"),
    ("01651", "津上機床中國", "工業自動化"),
    ("02050", "三花智控", "核心零部件"),
    ("02692", "兆威機電", "核心零部件"),
    ("00558", "力勁科技", "核心零部件"),
    ("01286", "鷹普精密", "核心零部件"),
    ("02525", "禾賽-W", "感測器與視覺"),
    ("00992", "聯想集團", "跨界生態與巨頭"),
    ("00068", "群核科技", "AI晶片與算法"),
    ("02018", "瑞聲科技", "感測器與視覺"),
    ("06600", "臥安機械人", "機械人本體"),
    ("01478", "丘鈦科技", "感測器與視覺"),
    ("06810", "商米科技-W", "AI晶片與算法"),
    ("01316", "耐世特", "核心零部件"),
    ("01415", "高偉電子", "感測器與視覺"),
    ("00425", "敏實集團", "核心零部件"),
    ("02382", "舜宇光學科技", "感測器與視覺"),
    ("06088", "鴻騰精密", "感測器與視覺"),
    ("09660", "地平線機器人-W", "AI晶片與算法"),
    ("01810", "小米集團-W", "跨界生態與巨頭"),
    ("02533", "黑芝麻智能", "AI晶片與算法"),
    ("02498", "速騰聚創", "感測器與視覺"),
    ("00285", "比亞迪電子", "工業自動化"),
    ("06682", "第四範式", "AI晶片與算法"),
    ("00175", "吉利汽車", "跨界生態與巨頭"),
    ("02015", "理想汽車-W", "跨界生態與巨頭"),
    ("00697", "首程控股", "跨界生態與巨頭"),
    ("01211", "比亞迪股份", "跨界生態與巨頭"),
    ("01157", "中聯重科", "工業自動化"),
    ("00020", "商湯-W", "AI晶片與算法"),
    ("01882", "海天國際", "工業自動化"),
    ("09868", "小鵬汽車-W", "跨界生態與巨頭"),
    ("02252", "微創機器人-B", "機械人本體"),
    ("02121", "創新奇智", "AI晶片與算法"),
    ("02675", "精鋒醫療-B", "機械人本體"),
    ("03275", "微億智造", "機械人本體"),
    ("00631", "三一國際", "工業自動化"),
    ("01392", "海清智元", "AI晶片與算法"),
]

# 保險板塊 (22 隻，含 81299 / 82318 人民幣櫃台)
INSURANCE_WATCHLIST = [
    ("00376", "雲鋒金融", "保險"),
    ("06060", "眾安在綫", "保險"),
    ("02672", "白鴿在線", "保險"),
    ("06963", "陽光保險", "保險"),
    ("01828", "富衛集團", "保險"),
    ("01339", "中國人民保險集團", "保險"),
    ("00966", "中國太平", "保險"),
    ("02328", "中國財險", "保險"),
    ("02378", "保誠", "保險"),
    ("02318", "中國平安", "保險"),
    ("02628", "中國人壽", "保險"),
    ("00662", "亞洲金融", "保險"),
    ("01471", "眾淼控股", "保險"),
    ("02601", "中國太保", "保險"),
    ("01299", "友邦保險", "保險"),
    ("81299", "友邦保險-R", "保險"),
    ("82318", "中國平安-R", "保險"),
    ("02621", "手回集團", "保險"),
    ("01336", "新華保險", "保險"),
    ("01508", "中國再保險", "保險"),
    ("00945", "宏利金融-S", "保險"),
    ("00222", "閩信集團", "保險"),
]

# 補充歸入 HSBio 的標的
HSBIO_EXTRA_WATCHLIST = [
    ("02563", "華昊中天醫藥-B", "醫療保健業"),
]

CSV_FILENAME = "hsbio_constituents_20261130.csv"


def norm_code5(code: object) -> str:
    digits = "".join(ch for ch in str(code or "") if ch.isdigit())
    return f"{int(digits):05d}" if digits else ""


def to_hk_ticker(code: str) -> str:
    digits = "".join(ch for ch in str(code) if ch.isdigit())
    return f"{int(digits):04d}.HK"


def cell_to_str(val: object) -> str:
    if val is None:
        return ""
    if isinstance(val, list):
        return ",".join(str(x).strip() for x in val if x is not None)
    return str(val).strip()


def find_csv_candidates() -> list[Path]:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    cwd = Path.cwd()

    dirs = [repo_root, cwd, script_dir, repo_root / "data", cwd / "data"]
    found: list[Path] = []
    seen: set[Path] = set()

    for d in dirs:
        if not d.is_dir():
            continue
        exact = (d / CSV_FILENAME).resolve()
        if exact.is_file() and exact not in seen:
            found.append(exact)
            seen.add(exact)
        for p in d.iterdir():
            if p.is_file() and p.suffix.lower() in {".csv", ".json"} and "hsbio" in p.name.lower():
                rp = p.resolve()
                if rp not in seen:
                    found.append(rp)
                    seen.add(rp)
    return found


def load_universe() -> list[dict]:
    universe: dict[str, dict] = {}

    # 1. 核心觀察股
    for code, name in CORE_WATCHLIST:
        c5 = norm_code5(code)
        universe[c5] = {
            "code": c5,
            "name": name,
            "groups": ["core"],
            "sector": None,
            "hsbio_weight_pct": None,
        }

    # 2. 機械人 / AI 板塊股
    for code, name, sector in ROBOTICS_WATCHLIST:
        c5 = norm_code5(code)
        if c5 in universe:
            if "robotics" not in universe[c5]["groups"]:
                universe[c5]["groups"].append("robotics")
            if not universe[c5]["sector"]:
                universe[c5]["sector"] = sector
        else:
            universe[c5] = {
                "code": c5,
                "name": name,
                "groups": ["robotics"],
                "sector": sector,
                "hsbio_weight_pct": None,
            }

    # 3. 保險板塊股
    for code, name, sector in INSURANCE_WATCHLIST:
        c5 = norm_code5(code)
        if c5 in universe:
            if "insurance" not in universe[c5]["groups"]:
                universe[c5]["groups"].append("insurance")
            if not universe[c5]["sector"]:
                universe[c5]["sector"] = sector
        else:
            universe[c5] = {
                "code": c5,
                "name": name,
                "groups": ["insurance"],
                "sector": sector,
                "hsbio_weight_pct": None,
            }

    # 4. HSBio 成份股 (優先讀 data/hsbio_constituents_20261130.json，再回退候選檔)
    candidates = find_csv_candidates()
    json_path = Path("data/hsbio_constituents_20261130.json")
    src_path = json_path if json_path.is_file() else (candidates[0] if candidates else None)
    loaded_rows = 0

    if src_path is not None:
        raw_text = src_path.read_text(encoding="utf-8-sig").strip()
        rows: list[dict] = []

        if raw_text.startswith("{"):
            payload = json.loads(raw_text)
            rows = payload.get("constituents") or []
        else:
            with src_path.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames:
                    reader.fieldnames = [cell_to_str(h) for h in reader.fieldnames]
                rows = list(reader)

        for row in rows:
            clean_row = {cell_to_str(k): cell_to_str(v) for k, v in (row or {}).items()}
            raw_code = (
                clean_row.get("code_5")
                or clean_row.get("code_4")
                or clean_row.get("yf_ticker")
                or ""
            )
            c5 = norm_code5(raw_code)
            if not c5:
                continue

            loaded_rows += 1
            name = clean_row.get("name") or c5
            weight_raw = clean_row.get("weight_pct", "")
            try:
                weight_val = float(weight_raw) if weight_raw not in ("", "None", "null") else None
            except ValueError:
                weight_val = None

            sector = clean_row.get("sector") or "醫療保健業"

            if c5 in universe:
                if "hsbio" not in universe[c5]["groups"]:
                    universe[c5]["groups"].append("hsbio")
                universe[c5]["hsbio_weight_pct"] = weight_val
                if not universe[c5]["sector"]:
                    universe[c5]["sector"] = sector
                if name:
                    universe[c5]["name"] = name
            else:
                universe[c5] = {
                    "code": c5,
                    "name": name,
                    "groups": ["hsbio"],
                    "sector": sector,
                    "hsbio_weight_pct": weight_val,
                }

    # 5. 補充 HSBio 標的並移除誤掛 robotics 標籤
    for code, name, sector in HSBIO_EXTRA_WATCHLIST:
        c5 = norm_code5(code)
        if c5 in universe:
            if "hsbio" not in universe[c5]["groups"]:
                universe[c5]["groups"].append("hsbio")
            if "robotics" in universe[c5]["groups"]:
                universe[c5]["groups"].remove("robotics")
            universe[c5]["sector"] = sector
            if name:
                universe[c5]["name"] = name
        else:
            universe[c5] = {
                "code": c5,
                "name": name,
                "groups": ["hsbio"],
                "sector": sector,
                "hsbio_weight_pct": None,
            }

    print(f"[HSBIO] candidates={[str(p) for p in candidates]}")
    print(f"[HSBIO] used={src_path} loaded_rows={loaded_rows} total_universe={len(universe)}")
    return list(universe.values())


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


def safe_round(val: object, digits: int = 3) -> float | None:
    if val is None or pd.isna(val) or not np.isfinite(float(val)):
        return None
    return round(float(val), digits)


def build_trader_comments(
    close: float,
    sma20: float | None,
    sma50: float | None,
    dist_52w_pct: float | None,
    vcp_ratio: float | None,
    vol_dry_up: bool | None,
    stage2: bool,
    ret_5d: float | None,
    ret_20d: float | None,
    low_today: float,
    low_3d: float,
    low_10d: float,
    low_20d: float,
    atr20: float | None,
) -> tuple[str, list[dict]]:
    comments = []
    buy_score = 0
    sell_score = 0

    if stage2 and vcp_ratio is not None and vcp_ratio <= 0.65 and vol_dry_up:
        comments.append({"trader": "Minervini", "status": "買入觀察", "note": "Stage 2 + VCP收縮 + 量縮，可等突破樞紐位分批試單"})
        buy_score += 2
    elif sma50 is not None and close < sma50:
        comments.append({"trader": "Minervini", "status": "賣出/觀望", "note": "跌破 SMA50 失去強勢結構，不宜戀戰"})
        sell_score += 2
    else:
        comments.append({"trader": "Minervini", "status": "持有防守", "note": "結構尚可但未出現理想收縮，設緊硬性止損"})

    if dist_52w_pct is not None and dist_52w_pct <= 15.0 and stage2:
        comments.append({"trader": "O'Neil", "status": "偏買入", "note": f"距52W高點僅 {dist_52w_pct:.1f}%，強者恆強，虧損嚴守7%"})
        buy_score += 1
    elif ret_20d is not None and ret_20d <= -7.0:
        comments.append({"trader": "O'Neil", "status": "賣出警示", "note": f"近20日回撤 {ret_20d:.1f}% 已觸及固定比例風控警戒"})
        sell_score += 2
    else:
        comments.append({"trader": "O'Neil", "status": "中性觀察", "note": "等待接近新高區或放量突破再作決定"})

    if sma20 is not None and close > sma20 and ret_5d is not None and ret_5d > 0:
        comments.append({"trader": "Kullamägi", "status": "持有/短炒", "note": f"企穩20日線且短線動能向上，以當日低點 {low_today:.3f} 作防守"})
        buy_score += 1
    else:
        comments.append({"trader": "Kullamägi", "status": "觀望/離場", "note": f"短線動能未啟動，若跌破當日低點 {low_today:.3f} 應快速止損"})
        sell_score += 1

    if close > low_3d and (sma20 is None or close >= sma20):
        comments.append({"trader": "Brandt", "status": "持有防守", "note": f"守住3日低點 {low_3d:.3f}，可續抱並隨低點上移追蹤"})
    else:
        comments.append({"trader": "Brandt", "status": "偏賣出", "note": f"貼近或失守3日低點 {low_3d:.3f}，注意短線轉弱"})
        sell_score += 1

    if close > low_10d and (sma20 is not None and close > sma20):
        comments.append({"trader": "Raschke", "status": "持有/低吸", "note": f"波段結構完整，回調不破10日低點 {low_10d:.3f} 仍偏多"})
    else:
        comments.append({"trader": "Raschke", "status": "謹慎/賣出", "note": f"若有效跌破10日回調低點 {low_10d:.3f} 代表波段轉弱"})
        sell_score += 1

    if dist_52w_pct is not None and dist_52w_pct <= 10.0:
        comments.append({"trader": "Darvas", "status": "偏買入", "note": f"貼近高位箱頂，以20日箱底 {low_20d:.3f} 作防守"})
        buy_score += 1
    elif close <= low_20d * 1.01:
        comments.append({"trader": "Darvas", "status": "賣出警示", "note": f"迫近或跌破20日箱體下沿 {low_20d:.3f}，箱體突破失敗"})
        sell_score += 1
    else:
        comments.append({"trader": "Darvas", "status": "箱體觀察", "note": f"處於20日箱體內震盪，防守位 {low_20d:.3f}"})

    if atr20:
        atr_stop = close - 2.0 * atr20
        atr_pct = (atr20 / close) * 100.0
        comments.append({"trader": "Dennis", "status": "風控計算", "note": f"ATR20 佔股價 {atr_pct:.1f}%，2倍ATR止損約 {atr_stop:.3f}"})
    else:
        comments.append({"trader": "Dennis", "status": "資料不足", "note": "ATR 計算樣本不足"})

    if ret_20d is not None and -3.0 <= ret_20d <= 3.0 and (not vol_dry_up):
        comments.append({"trader": "Jones", "status": "時間警戒", "note": "近20日原地踏步且未見收縮，留意資金機會成本"})
    elif ret_20d is not None and ret_20d > 5.0:
        comments.append({"trader": "Jones", "status": "持有", "note": "近20日有明確推動力，符合趨勢資金效率"})
    else:
        comments.append({"trader": "Jones", "status": "觀察", "note": "若短期內未見動能突破，考慮換股"})

    if sma50 is not None and close > sma50:
        comments.append({"trader": "Kovner", "status": "偏多防守", "note": f"守於關鍵技術位 SMA50 ({sma50:.3f}) 之上"})
    else:
        comments.append({"trader": "Kovner", "status": "偏空/離場", "note": "關鍵均線技術位失守，等待重上再議"})
        sell_score += 1

    if dist_52w_pct is not None and dist_52w_pct <= 5.0 and vol_dry_up is False:
        comments.append({"trader": "Livermore", "status": "突破試單", "note": "逼近關鍵高點且成交活躍，確認放量突破後順勢跟進"})
        buy_score += 1
    else:
        comments.append({"trader": "Livermore", "status": "耐心等待", "note": "未到關鍵樞紐確認點，不輕易提前重倉"})

    if buy_score >= 4 and sell_score <= 1:
        overall = "偏買入"
    elif sell_score >= 4:
        overall = "偏賣出"
    elif buy_score >= 2 and sell_score <= 2:
        overall = "持有觀察"
    else:
        overall = "觀望"

    return overall, comments


def compute_indicators_and_stops(df: pd.DataFrame) -> dict:
    df = df.copy()

    df["sma20"] = df["close"].rolling(20).mean()
    df["sma50"] = df["close"].rolling(50).mean()
    df["sma200"] = df["close"].rolling(200).mean()
    df["deduct_50"] = df["close"].shift(50)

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

    for n in (5, 20, 50):
        df[f"ret_{n}d"] = df["close"].pct_change(n) * 100.0

    last = df.iloc[-1]
    close = float(last["close"])
    low_today = float(last["low"])
    atr20 = float(last["atr20"]) if pd.notna(last["atr20"]) else None

    high_52w = float(df["high"].tail(252).max())
    dist_52w_pct = (high_52w - close) / high_52w * 100.0 if high_52w > 0 else None

    short_df = df.tail(10)
    base_df = df.iloc[-60:-10] if len(df) >= 60 else df.iloc[:-10]

    vcp_ratio = None
    if len(short_df) >= 5 and len(base_df) >= 15:
        short_low = float(short_df["low"].min())
        base_low = float(base_df["low"].min())
        if short_low > 0 and base_low > 0:
            short_range = (float(short_df["high"].max()) - short_low) / short_low
            base_range = (float(base_df["high"].max()) - base_low) / base_low
            if base_range > 0:
                vcp_ratio = short_range / base_range

    vol_last = float(df["volume"].iloc[-1]) if len(df) >= 1 and pd.notna(df["volume"].iloc[-1]) else None
    vol_5 = float(df["volume"].tail(5).mean()) if len(df) >= 5 else None
    vol_50 = float(df["volume"].tail(50).mean()) if len(df) >= 50 else None
    vol_dry_up = (vol_5 < vol_50) if (vol_5 is not None and vol_50 is not None and vol_50 > 0) else None
    vol_ratio = (vol_last / vol_50) if (vol_last is not None and vol_50 is not None and vol_50 > 0) else None
    turnover_m = (close * vol_last / 1_000_000.0) if vol_last is not None else None

    sma20_val = float(last["sma20"]) if pd.notna(last["sma20"]) else None
    sma50_val = float(last["sma50"]) if pd.notna(last["sma50"]) else None
    sma200_val = float(last["sma200"]) if pd.notna(last["sma200"]) else None
    sma200_prev5 = float(df["sma200"].iloc[-6]) if len(df) >= 205 and pd.notna(df["sma200"].iloc[-6]) else None
    stage2 = (
        sma50_val is not None
        and sma200_val is not None
        and close > sma50_val > sma200_val
        and (sma200_prev5 is None or sma200_val >= sma200_prev5)
    )

    vcp_pass = (
        dist_52w_pct is not None and dist_52w_pct <= 20.0
        and vcp_ratio is not None and vcp_ratio <= 0.65
        and bool(vol_dry_up)
    )

    low_3d = float(df["low"].tail(3).min())
    low_10d = float(df["low"].tail(10).min())
    low_20d = float(df["low"].tail(20).min())

    ret_5d_val = float(last["ret_5d"]) if pd.notna(last["ret_5d"]) else None
    ret_20d_val = float(last["ret_20d"]) if pd.notna(last["ret_20d"]) else None

    overall_signal, trader_comments = build_trader_comments(
        close=close,
        sma20=sma20_val,
        sma50=sma50_val,
        dist_52w_pct=dist_52w_pct,
        vcp_ratio=vcp_ratio,
        vol_dry_up=vol_dry_up,
        stage2=stage2,
        ret_5d=ret_5d_val,
        ret_20d=ret_20d_val,
        low_today=low_today,
        low_3d=low_3d,
        low_10d=low_10d,
        low_20d=low_20d,
        atr20=atr20,
    )

    stops = {
        "kullamagi_lod": safe_round(low_today),
        "brandt_3d": safe_round(low_3d),
        "raschke_10d_swing": safe_round(low_10d),
        "darvas_20d_box": safe_round(low_20d),
        "oneil_7pct": safe_round(close * 0.93),
        "dennis_2atr": safe_round(close - 2.0 * atr20) if atr20 else None,
        "minervini_5pct": safe_round(close * 0.95),
    }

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
        "vol_ratio": safe_round(vol_ratio, 2),
        "turnover_m": safe_round(turnover_m, 1),
        "sma20": safe_round(sma20_val),
        "sma50": safe_round(sma50_val),
        "sma200": safe_round(sma200_val),
        "deduct_50": safe_round(last["deduct_50"]),
        "atr20": safe_round(atr20),
        "above_sma50": bool(close > sma50_val) if sma50_val is not None else None,
        "high_52w": safe_round(high_52w),
        "dist_52w_pct": safe_round(dist_52w_pct, 2),
        "vcp_ratio": safe_round(vcp_ratio, 2),
        "vol_dry_up": vol_dry_up,
        "stage2": stage2,
        "vcp_pass": vcp_pass,
        "overall_signal": overall_signal,
        "trader_comments": trader_comments,
        "stops": stops,
        "klines": klines,
    }


def main() -> None:
    os.makedirs("data", exist_ok=True)
    universe = load_universe()
    items = []
    skipped = []

    for item in universe:
        code5 = item["code"]
        name = item["name"]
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
                msg = f"insufficient rows ({len(df)})"
                print(f"[SKIP] {code5} ({ticker}): {msg}")
                skipped.append({"code": code5, "ticker": ticker, "name": name, "reason": msg})
                continue

            metrics = compute_indicators_and_stops(df)
            items.append(
                {
                    "code": code5,
                    "ticker": ticker,
                    "name": name,
                    "groups": item["groups"],
                    "sector": item.get("sector"),
                    "hsbio_weight_pct": item["hsbio_weight_pct"],
                    **metrics,
                }
            )
            print(f"[OK] {code5} {name} close={metrics['close']} signal={metrics['overall_signal']}")
        except Exception as e:
            print(f"[ERR] {code5} ({ticker}): {e}")
            skipped.append({"code": code5, "ticker": ticker, "name": name, "reason": str(e)})

    bench_item = next((x for x in items if x["code"] == "02800"), None)
    bench_ret_50d = bench_item.get("ret_50d") if bench_item else None

    excess_list = []
    for x in items:
        r50 = x.get("ret_50d")
        if r50 is not None and bench_ret_50d is not None:
            ex = round(float(r50) - float(bench_ret_50d), 2)
        else:
            ex = None
        x["rs_50d_pct"] = ex
        if ex is not None:
            excess_list.append((x["code"], ex))

    n_valid = len(excess_list)
    if n_valid > 0:
        sorted_ex = sorted(excess_list, key=lambda t: t[1])
        rank_map = {}
        i = 0
        while i < n_valid:
            j = i
            while j + 1 < n_valid and sorted_ex[j + 1][1] == sorted_ex[i][1]:
                j += 1
            avg_rank = (i + j) / 2.0
            rating = int(round((avg_rank / max(n_valid - 1, 1)) * 98 + 1))
            rating = max(1, min(99, rating))
            for k in range(i, j + 1):
                rank_map[sorted_ex[k][0]] = rating
            i = j + 1
        for x in items:
            x["rs_rating"] = rank_map.get(x["code"])
    else:
        for x in items:
            x["rs_rating"] = None

    payload = {
        "updated_at_hkt": datetime.now(HKT).strftime("%Y-%m-%d %H:%M:%S HKT"),
        "count": len(items),
        "skipped_count": len(skipped),
        "skipped": skipped,
        "stocks": items,
    }

    with open("data/latest.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"Saved data/latest.json with {len(items)} stocks (skipped={len(skipped)}).")


if __name__ == "__main__":
    main()
