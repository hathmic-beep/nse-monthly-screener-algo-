import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from backtest_monthly_nse import get_fundamentals_as_of, load_candles_map, passes_all_13_filters


def generate_monthly_allocation(
    capital_inr: float = 30_000_000.0,
    max_weight_per_stock: float = 0.15,
    cache_dir: str = "cache/daily",
    fund_csv: str = "data/fundamentals_snapshot.csv",
    results_dir: str = "results",
) -> dict:
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    c_dir = Path(cache_dir)

    master_df = pd.read_csv(c_dir.parent / "nse_equities_master.csv")
    candles_map = load_candles_map(c_dir, master_df)

    fund_path = Path(fund_csv)
    fund_df = pd.read_csv(fund_path) if fund_path.exists() else pd.DataFrame()
    if not fund_df.empty:
        fund_df["effective_date"] = pd.to_datetime(fund_df["effective_date"])
        fund_df["isin"] = fund_df["isin"].astype(str).str.strip()

    as_of = pd.Timestamp.now().normalize()
    snap = get_fundamentals_as_of(fund_df, as_of, strict_point_in_time=False)
    snap_map = {r["isin"]: r for _, r in snap.iterrows()} if not snap.empty else {}

    picks = []
    for isin, cdf in candles_map.items():
        frow = snap_map.get(isin)
        if frow is None or cdf.empty:
            continue
        latest = cdf.iloc[-1]
        merged = {
            "close": latest["close"],
            "dma_50": latest["dma_50"],
            "dma_200": latest["dma_200"],
            "vol_1m_avg": latest["vol_1m_avg"],
            "market_cap_cr": frow["market_cap_cr"],
            "roe_3y_avg": frow["roe_3y_avg"],
            "roce": frow["roce"],
            "debt_to_equity": frow["debt_to_equity"],
            "yoy_qtr_sales_growth": frow["yoy_qtr_sales_growth"],
            "yoy_qtr_profit_growth": frow["yoy_qtr_profit_growth"],
            "promoter_holding": frow["promoter_holding"],
            "pledged_pct": frow["pledged_pct"],
        }
        if passes_all_13_filters(pd.Series(merged)):
            picks.append(
                {
                    "symbol": latest["symbol"],
                    "isin": isin,
                    "close": round(float(latest["close"]), 2),
                    "dma_50": round(float(latest["dma_50"]), 2),
                    "dma_200": round(float(latest["dma_200"]), 2),
                    "vol_1m_avg": int(latest["vol_1m_avg"]),
                    "market_cap_cr": float(frow["market_cap_cr"]),
                }
            )

    allocations = []
    if picks:
        per_stock_inr = min(
            capital_inr / len(picks),
            capital_inr * max_weight_per_stock,
        )
        for p in picks:
            qty = int(per_stock_inr // p["close"]) if p["close"] > 0 else 0
            allocations.append(
                {
                    **p,
                    "target_amount_inr": round(per_stock_inr, 2),
                    "target_qty": qty,
                }
            )

    payload = {
        "run_timestamp_ist": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "capital_inr": capital_inr,
        "qualified_stocks_count": len(picks),
        "allocations": allocations,
    }

    state_file = out_dir / "current_portfolio_state.json"
    state_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = generate_monthly_allocation()
    print(f"Qualified stocks: {res['qualified_stocks_count']}")
