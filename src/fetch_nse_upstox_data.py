import gzip
import io
import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List

import pandas as pd
import requests

NSE_INSTRUMENTS_JSON_URL = (
    "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
)
COMPLETE_INSTRUMENTS_CSV_URL = (
    "https://assets.upstox.com/market-quote/instruments/exchange/complete.csv.gz"
)
UPSTOX_V3_HIST_URL = (
    "https://api.upstox.com/v3/historical-candle/{instrument_key}/days/1/{to_date}/{from_date}"
)


def _decode_json_response(resp: requests.Response):
    """Parse JSON safely, including gzipped payloads if not auto-decompressed."""
    raw = resp.content
    if not raw:
        raise ValueError("Empty response body")
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    text = raw.decode("utf-8", errors="replace").strip()
    if not text:
        raise ValueError("Decoded response text is empty")
    return json.loads(text)


def fetch_nse_equities() -> pd.DataFrame:
    """Download Upstox NSE instrument master (JSON first, CSV fallback) and filter for NSE_EQ."""
    headers = {"Accept": "application/json", "User-Agent": "Mozilla/5.0"}

    # 1. Try NSE JSON instruments file
    try:
        resp = requests.get(NSE_INSTRUMENTS_JSON_URL, headers=headers, timeout=60)
        resp.raise_for_status()
        payload = _decode_json_response(resp)
        records = payload.get("data", payload) if isinstance(payload, dict) else payload
        df = pd.DataFrame(records)

        if not df.empty and {"segment", "instrument_key"}.issubset(df.columns):
            eq = df[
                (df["segment"] == "NSE_EQ")
                & (df.get("instrument_type", "EQ") == "EQ")
            ].copy()
            symbol_col = (
                "trading_symbol"
                if "trading_symbol" in eq.columns
                else ("symbol" if "symbol" in eq.columns else "name")
            )
            eq["symbol"] = eq[symbol_col].astype(str).str.strip()
            eq["isin"] = eq.get("isin", "").astype(str).str.strip()
            eq["instrument_key"] = eq["instrument_key"].astype(str).str.strip()
            eq = eq[eq["instrument_key"] != ""].drop_duplicates(subset=["instrument_key"]).reset_index(drop=True)
            if not eq.empty:
                return eq[["symbol", "isin", "instrument_key"]]
    except Exception as exc:
        print(f"Warning: NSE JSON instruments fetch failed ({exc}). Trying complete CSV fallback...")

    # 2. Fallback to complete.csv.gz
    resp_csv = requests.get(COMPLETE_INSTRUMENTS_CSV_URL, headers=headers, timeout=90)
    resp_csv.raise_for_status()
    csv_raw = resp_csv.content
    if csv_raw[:2] == b"\x1f\x8b":
        csv_raw = gzip.decompress(csv_raw)
    if not csv_raw.strip():
        raise RuntimeError(
            f"Upstox instrument files returned empty content. Status={resp_csv.status_code}"
        )

    df_csv = pd.read_csv(io.BytesIO(csv_raw), low_memory=False)
    if not {"segment", "instrument_key"}.issubset(df_csv.columns):
        raise RuntimeError(f"Unexpected CSV columns: {list(df_csv.columns)}")

    eq_csv = df_csv[
        (df_csv["segment"] == "NSE_EQ")
        & (df_csv.get("instrument_type", "EQ") == "EQ")
    ].copy()
    symbol_col = (
        "tradingsymbol"
        if "tradingsymbol" in eq_csv.columns
        else ("trading_symbol" if "trading_symbol" in eq_csv.columns else "name")
    )
    eq_csv["symbol"] = eq_csv[symbol_col].astype(str).str.strip()
    eq_csv["isin"] = eq_csv.get("isin", "").astype(str).str.strip()
    eq_csv["instrument_key"] = eq_csv["instrument_key"].astype(str).str.strip()
    eq_csv = (
        eq_csv[eq_csv["instrument_key"] != ""]
        .drop_duplicates(subset=["instrument_key"])
        .reset_index(drop=True)
    )
    if eq_csv.empty:
        raise RuntimeError("Filtered NSE_EQ instrument list is empty.")
    return eq_csv[["symbol", "isin", "instrument_key"]]


def fetch_candles_range(
    instrument_key: str,
    start_date: str,
    end_date: str,
    headers: Dict[str, str],
    chunk_days: int = 365,
) -> pd.DataFrame:
    """Fetch daily candles in chunks to stay reliable across multi-year ranges."""
    start_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
    end_dt = datetime.strptime(end_date, "%Y-%m-%d").date()
    encoded_key = requests.utils.quote(instrument_key, safe="")

    all_rows: List[list] = []
    cur_start = start_dt
    while cur_start <= end_dt:
        cur_end = min(cur_start + timedelta(days=chunk_days), end_dt)
        url = UPSTOX_V3_HIST_URL.format(
            instrument_key=encoded_key,
            to_date=cur_end.isoformat(),
            from_date=cur_start.isoformat(),
        )
        for attempt in range(3):
            r = requests.get(url, headers=headers, timeout=30)
            if r.status_code == 429:
                time.sleep(2.0 * (attempt + 1))
                continue
            if r.status_code == 200:
                try:
                    candles = r.json().get("data", {}).get("candles", [])
                    all_rows.extend(candles)
                except ValueError:
                    pass
                break
            time.sleep(0.5)
        cur_start = cur_end + timedelta(days=1)

    if not all_rows:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

    rows = []
    for c in all_rows:
        dt_str = str(c[0])[:10]
        rows.append(
            {
                "date": pd.to_datetime(dt_str),
                "open": float(c[1]),
                "high": float(c[2]),
                "low": float(c[3]),
                "close": float(c[4]),
                "volume": float(c[5]),
            }
        )

    out = (
        pd.DataFrame(rows)
        .drop_duplicates(subset=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )
    return out


def sync_all_nse_candles(
    access_token: str,
    lookback_years: int = 6,
    cache_dir: str = "cache/daily",
    max_sleep_per_req: float = 0.03,
) -> pd.DataFrame:
    """Fetch/update daily candles for all NSE EQ instruments."""
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    equities = fetch_nse_equities()
    equities.to_csv(out_dir.parent / "nse_equities_master.csv", index=False)

    end_date = datetime.now().date().isoformat()
    start_date = (datetime.now().date() - timedelta(days=365 * lookback_years + 30)).isoformat()

    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {access_token}",
    }

    for _, row in equities.iterrows():
        key = row["instrument_key"]
        safe_name = key.replace("|", "_") + ".parquet"
        file_path = out_dir / safe_name

        if file_path.exists():
            existing = pd.read_parquet(file_path)
            if not existing.empty:
                last_dt = pd.to_datetime(existing["date"]).max().date()
                inc_start = (last_dt - timedelta(days=7)).isoformat()
                inc_df = fetch_candles_range(key, inc_start, end_date, headers)
                if not inc_df.empty:
                    merged = (
                        pd.concat([existing, inc_df], ignore_index=True)
                        .drop_duplicates(subset=["date"])
                        .sort_values("date")
                        .reset_index(drop=True)
                    )
                    merged.to_parquet(file_path, index=False)
                time.sleep(max_sleep_per_req)
                continue

        df_candles = fetch_candles_range(key, start_date, end_date, headers)
        if not df_candles.empty:
            df_candles.to_parquet(file_path, index=False)
        time.sleep(max_sleep_per_req)

    return equities


if __name__ == "__main__":
    token = os.environ.get("UPSTOX_ACCESS_TOKEN", "").strip()
    if not token:
        raise RuntimeError("UPSTOX_ACCESS_TOKEN environment variable is required.")
    universe = sync_all_nse_candles(access_token=token)
    print(f"Synced {len(universe)} NSE EQ instruments.")
