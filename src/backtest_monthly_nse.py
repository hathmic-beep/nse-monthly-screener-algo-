import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import pandas as pd


def passes_all_13_filters(row: pd.Series) -> bool:
    """Evaluate all 13 screener rules on a single stock-date row."""
    required = [
        "market_cap_cr",
        "roe_3y_avg",
        "roce",
        "debt_to_equity",
        "yoy_qtr_sales_growth",
        "yoy_qtr_profit_growth",
        "promoter_holding",
        "pledged_pct",
        "close",
        "dma_50",
        "dma_200",
        "vol_1m_avg",
    ]
    if any(pd.isna(row.get(col)) for col in required):
        return False

    return bool(
        (row["market_cap_cr"] > 5000)
        and (row["market_cap_cr"] < 250000)
        and (row["roe_3y_avg"] > 15)
        and (row["roce"] > 15)
        and (row["debt_to_equity"] < 0.75)
        and (row["yoy_qtr_sales_growth"] > 12)
        and (row["yoy_qtr_profit_growth"] > 15)
        and (row["promoter_holding"] > 35)
        and (row["pledged_pct"] < 5)
        and (row["close"] > row["dma_50"])
        and (row["close"] > row["dma_200"])
        and (row["dma_50"] > row["dma_200"])
        and (row["vol_1m_avg"] > 300000)
    )


def load_candles_map(cache_dir: Path, master_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Load cached daily candles and precompute DMA 50, DMA 200, and 21-day avg volume."""
    candles_by_isin: Dict[str, pd.DataFrame] = {}
    for _, r in master_df.iterrows():
        isin = str(r["isin"]).strip()
        fpath = cache_dir / f"{str(r['instrument_key']).replace('|', '_')}.parquet"
        if not fpath.exists():
            continue
        df = pd.read_parquet(fpath)
        if df.empty or len(df) < 205:
            continue
        df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df["dma_50"] = df["close"].rolling(50).mean()
        df["dma_200"] = df["close"].rolling(200).mean()
        df["vol_1m_avg"] = df["volume"].rolling(21).mean()
        df["symbol"] = str(r["symbol"]).strip()
        df["isin"] = isin
        candles_by_isin[isin] = df
    return candles_by_isin


def get_fundamentals_as_of(
    fund_df: pd.DataFrame, as_of_date: pd.Timestamp, strict_point_in_time: bool = True
) -> pd.DataFrame:
    """Return latest fundamental snapshot known on or before as_of_date."""
    if fund_df.empty:
        return pd.DataFrame()
    eligible = fund_df[fund_df["effective_date"] <= as_of_date]
    if eligible.empty and not strict_point_in_time:
        eligible = fund_df
    if eligible.empty:
        return pd.DataFrame()
    return (
        eligible.sort_values("effective_date")
        .groupby("isin", as_index=False)
        .last()
    )


def run_5y_daily_nav_backtest(
    initial_capital: float = 30_000_000.0,  # Rs 3 Crore
    lookback_years: int = 5,
    max_weight_per_stock: float = 0.15,
    cost_rate: float = 0.0012,
    strict_point_in_time: bool = True,
    cache_dir: str = "cache/daily",
    fund_csv: str = "data/fundamentals_snapshot.csv",
    docs_dir: str = "docs",
) -> dict:
    out_docs = Path(docs_dir)
    out_docs.mkdir(parents=True, exist_ok=True)
    c_dir = Path(cache_dir)

    master_path = c_dir.parent / "nse_equities_master.csv"
    if not master_path.exists():
        raise RuntimeError("Missing cache/nse_equities_master.csv. Run fetch_nse_upstox_data.py first.")

    master_df = pd.read_csv(master_path)
    candles_map = load_candles_map(c_dir, master_df)

    fund_path = Path(fund_csv)
    if fund_path.exists():
        fund_df = pd.read_csv(fund_path)
        fund_df["effective_date"] = pd.to_datetime(fund_df["effective_date"]).dt.normalize()
        fund_df["isin"] = fund_df["isin"].astype(str).str.strip()
    else:
        fund_df = pd.DataFrame()

    # Build master sorted list of all NSE trading days in window
    all_dates_set = set()
    for cdf in candles_map.values():
        all_dates_set.update(cdf["date"].tolist())
    all_trading_dates = sorted(all_dates_set)
    if not all_trading_dates:
        raise RuntimeError("No cached candle dates found.")

    end_dt = all_trading_dates[-1]
    start_dt = end_dt - pd.DateOffset(years=lookback_years)
    trading_days = [d for d in all_trading_dates if d >= start_dt]

    # Pre-index close/indicator rows by date for fast daily valuation
    daily_panel: Dict[pd.Timestamp, Dict[str, dict]] = {d: {} for d in trading_days}
    for isin, cdf in candles_map.items():
        sub = cdf[cdf["date"] >= start_dt]
        for _, r in sub.iterrows():
            daily_panel[r["date"]][isin] = {
                "symbol": r["symbol"],
                "close": float(r["close"]),
                "dma_50": r["dma_50"],
                "dma_200": r["dma_200"],
                "vol_1m_avg": r["vol_1m_avg"],
            }

    # Holdings state: isin -> {"shares": float, "symbol": str, "last_price": float, "avg_cost": float}
    holdings: Dict[str, dict] = {}
    cash = initial_capital
    last_rebalance_ym = None
    peak_nav = initial_capital

    daily_nav_series = []
    monthly_activities = []

    for dt in trading_days:
        day_quotes = daily_panel.get(dt, {})
        ym = (dt.year, dt.month)
        is_rebalance_day = ym != last_rebalance_ym

        if is_rebalance_day:
            last_rebalance_ym = ym
            snap = get_fundamentals_as_of(fund_df, dt, strict_point_in_time=strict_point_in_time)
            snap_map = {r["isin"]: r for _, r in snap.iterrows()} if not snap.empty else {}

            qualified_isins: List[str] = []
            for isin, q in day_quotes.items():
                frow = snap_map.get(isin)
                if frow is None:
                    continue
                merged = {
                    "close": q["close"],
                    "dma_50": q["dma_50"],
                    "dma_200": q["dma_200"],
                    "vol_1m_avg": q["vol_1m_avg"],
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
                    qualified_isins.append(isin)

            month_trades = []
            target_set = set(qualified_isins)

            # 1. Sell stocks that dropped out of the screen
            for isin in list(holdings.keys()):
                if isin not in target_set and isin in day_quotes:
                    px = day_quotes[isin]["close"]
                    shares = holdings[isin]["shares"]
                    gross_val = shares * px
                    charges = gross_val * cost_rate
                    net_proceeds = gross_val - charges
                    realized_pnl = net_proceeds - (shares * holdings[isin]["avg_cost"])
                    cash += net_proceeds
                    month_trades.append(
                        {
                            "action": "SELL",
                            "symbol": holdings[isin]["symbol"],
                            "isin": isin,
                            "qty": round(shares, 2),
                            "price": round(px, 2),
                            "amount_inr": round(net_proceeds, 2),
                            "charges_inr": round(charges, 2),
                            "realized_pnl_inr": round(realized_pnl, 2),
                        }
                    )
                    del holdings[isin]

            # 2. Compute portfolio NAV before buying
            holdings_val = sum(
                pos["shares"] * (day_quotes[isin]["close"] if isin in day_quotes else pos["last_price"])
                for isin, pos in holdings.items()
            )
            port_nav = cash + holdings_val

            # 3. Buy / top-up qualifying stocks equally up to max_weight_per_stock
            if qualified_isins:
                per_stock_target = min(
                    port_nav / len(qualified_isins),
                    port_nav * max_weight_per_stock,
                )
                for isin in qualified_isins:
                    px = day_quotes[isin]["close"]
                    if px <= 0:
                        continue
                    curr_val = holdings[isin]["shares"] * px if isin in holdings else 0.0
                    if curr_val < per_stock_target:
                        alloc_budget = min(per_stock_target - curr_val, cash / (1.0 + cost_rate))
                        if alloc_budget > 1000:
                            shares_to_buy = alloc_budget / px
                            gross_cost = shares_to_buy * px
                            charges = gross_cost * cost_rate
                            total_debit = gross_cost + charges
                            cash -= total_debit

                            if isin in holdings:
                                old_sh = holdings[isin]["shares"]
                                old_cost = holdings[isin]["avg_cost"]
                                new_sh = old_sh + shares_to_buy
                                holdings[isin]["avg_cost"] = ((old_sh * old_cost) + total_debit) / new_sh
                                holdings[isin]["shares"] = new_sh
                            else:
                                holdings[isin] = {
                                    "shares": shares_to_buy,
                                    "symbol": day_quotes[isin]["symbol"],
                                    "last_price": px,
                                    "avg_cost": total_debit / shares_to_buy,
                                }

                            month_trades.append(
                                {
                                    "action": "BUY",
                                    "symbol": day_quotes[isin]["symbol"],
                                    "isin": isin,
                                    "qty": round(shares_to_buy, 2),
                                    "price": round(px, 2),
                                    "amount_inr": round(total_debit, 2),
                                    "charges_inr": round(charges, 2),
                                    "realized_pnl_inr": None,
                                }
                            )

            # Snapshot active holdings after rebalance
            active_list = []
            for isin, pos in holdings.items():
                px = day_quotes[isin]["close"] if isin in day_quotes else pos["last_price"]
                active_list.append(
                    {
                        "symbol": pos["symbol"],
                        "isin": isin,
                        "qty": round(pos["shares"], 2),
                        "price": round(px, 2),
                        "value_inr": round(pos["shares"] * px, 2),
                    }
                )

            post_holdings_val = sum(x["value_inr"] for x in active_list)
            post_nav = cash + post_holdings_val
            monthly_activities.append(
                {
                    "month": dt.strftime("%Y-%m"),
                    "rebalance_date": dt.strftime("%Y-%m-%d"),
                    "qualified_count": len(qualified_isins),
                    "active_positions_count": len(active_list),
                    "buys_count": sum(1 for t in month_trades if t["action"] == "BUY"),
                    "sells_count": sum(1 for t in month_trades if t["action"] == "SELL"),
                    "nav_inr": round(post_nav, 2),
                    "nav_index": round((post_nav / initial_capital) * 100.0, 4),
                    "cash_inr": round(cash, 2),
                    "invested_inr": round(post_holdings_val, 2),
                    "trades": month_trades,
                    "holdings": sorted(active_list, key=lambda x: x["value_inr"], reverse=True),
                }
            )

        # Daily Mark-to-Market NAV & NAV Index calculation
        mtm_holdings_val = 0.0
        for isin, pos in holdings.items():
            if isin in day_quotes:
                pos["last_price"] = day_quotes[isin]["close"]
            mtm_holdings_val += pos["shares"] * pos["last_price"]

        nav_today = cash + mtm_holdings_val
        nav_index = (nav_today / initial_capital) * 100.0
        peak_nav = max(peak_nav, nav_today)
        drawdown_pct = ((nav_today - peak_nav) / peak_nav) * 100.0

        prev_nav = daily_nav_series[-1]["nav_inr"] if daily_nav_series else initial_capital
        day_change_pct = ((nav_today - prev_nav) / prev_nav) * 100.0 if prev_nav > 0 else 0.0

        daily_nav_series.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "nav_inr": round(nav_today, 2),
                "nav_index": round(nav_index, 4),
                "day_change_pct": round(day_change_pct, 3),
                "drawdown_pct": round(drawdown_pct, 3),
                "cash_inr": round(cash, 2),
                "invested_inr": round(mtm_holdings_val, 2),
                "positions_count": len(holdings),
                "is_rebalance_day": is_rebalance_day,
            }
        )

    final_nav = daily_nav_series[-1]["nav_inr"]
    final_index = daily_nav_series[-1]["nav_index"]
    total_return_pct = ((final_nav / initial_capital) - 1.0) * 100.0
    cagr_pct = (((final_nav / initial_capital) ** (1.0 / lookback_years)) - 1.0) * 100.0
    max_dd_pct = min(d["drawdown_pct"] for d in daily_nav_series)

    dashboard_payload = {
        "generated_at_ist": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "strategy_rules": [
            "Market Cap: ₹5,000 Cr – ₹2,50,000 Cr",
            "3Y Avg ROE > 15% & ROCE > 15%",
            "Debt/Equity < 0.75",
            "YoY Qtr Sales Growth > 12% & Profit Growth > 15%",
            "Promoter Holding > 35% & Pledged < 5%",
            "Price > 50-DMA > 200-DMA",
            "1M Avg Volume > 3,00,000",
        ],
        "summary": {
            "initial_capital_inr": initial_capital,
            "final_nav_inr": round(final_nav, 2),
            "base_index": 100.0,
            "current_nav_index": round(final_index, 2),
            "total_return_pct": round(total_return_pct, 2),
            "cagr_5y_pct": round(cagr_pct, 2),
            "max_drawdown_pct": round(max_dd_pct, 2),
            "total_trading_days": len(daily_nav_series),
            "total_months": len(monthly_activities),
            "active_positions": len(holdings),
        },
        "daily_nav": daily_nav_series,
        "monthly_activities": list(reversed(monthly_activities)),  # Latest month first
    }

    out_file = out_docs / "dashboard_data.json"
    out_file.write_text(json.dumps(dashboard_payload, indent=2), encoding="utf-8")
    print(f"Saved {out_file} | Final NAV: ₹{final_nav:,.2f} | NAV Index: {final_index:.2f}")
    return dashboard_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--capital", type=float, default=30_000_000.0)
    parser.add_argument("--years", type=int, default=5)
    parser.add_argument("--max-weight", type=float, default=0.15)
    parser.add_argument("--allow-future-fundamentals", action="store_true")
    args = parser.parse_args()

    run_5y_daily_nav_backtest(
        initial_capital=args.capital,
        lookback_years=args.years,
        max_weight_per_stock=args.max_weight,
        strict_point_in_time=not args.allow_future_fundamentals,
    )
