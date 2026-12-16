import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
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
        isin = r["isin"]
        fpath = cache_dir / f"{r['instrument_key'].replace('|', '_')}.parquet"
        if not fpath.exists():
            continue
        df = pd.read_parquet(fpath)
        if df.empty or len(df) < 205:
            continue
        df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
        df["dma_50"] = df["close"].rolling(50).mean()
        df["dma_200"] = df["close"].rolling(200).mean()
        df["vol_1m_avg"] = df["volume"].rolling(21).mean()
        df["symbol"] = r["symbol"]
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


def run_5y_monthly_backtest(
    initial_capital: float = 30_000_000.0,  # Rs 3 Crore
    lookback_years: int = 5,
    max_weight_per_stock: float = 0.15,
    cost_rate: float = 0.0012,  # ~0.12% per side realistic NSE delivery cost + slippage
    strict_point_in_time: bool = True,
    cache_dir: str = "cache/daily",
    fund_csv: str = "data/fundamentals_snapshot.csv",
    results_dir: str = "results",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    c_dir = Path(cache_dir)

    master_path = c_dir.parent / "nse_equities_master.csv"
    if not master_path.exists():
        raise RuntimeError("Missing cache/nse_equities_master.csv. Run fetch_nse_upstox_data.py first.")

    master_df = pd.read_csv(master_path)
    candles_map = load_candles_map(c_dir, master_df)

    fund_path = Path(fund_csv)
    if fund_path.exists():
        fund_df = pd.read_csv(fund_path)
        fund_df["effective_date"] = pd.to_datetime(fund_df["effective_date"])
        fund_df["isin"] = fund_df["isin"].astype(str).str.strip()
    else:
        fund_df = pd.DataFrame()

    # Build monthly rebalance dates over the last `lookback_years`
    end_dt = pd.Timestamp.now().normalize()
    start_dt = end_dt - pd.DateOffset(years=lookback_years)
    rebalance_dates = pd.date_range(start=start_dt, end=end_dt, freq="MS")

    # Holdings: isin -> {"shares": float, "symbol": str}
    holdings: Dict[str, Dict[str, float]] = {}
    cash = initial_capital
    equity_curve = []
    trade_log = []

    for dt in rebalance_dates:
        # Find latest available trading day on or before dt across loaded candles
        price_lookup: Dict[str, pd.Series] = {}
        for isin, cdf in candles_map.items():
            sub = cdf[cdf["date"] <= dt]
            if not sub.empty:
                price_lookup[isin] = sub.iloc[-1]

        if not price_lookup:
            continue

        snap = get_fundamentals_as_of(fund_df, dt, strict_point_in_time=strict_point_in_time)
        snap_map = {r["isin"]: r for _, r in snap.iterrows()} if not snap.empty else {}

        qualified_isins: List[str] = []
        for isin, prow in price_lookup.items():
            frow = snap_map.get(isin)
            if frow is None:
                continue
            merged = {
                "close": prow["close"],
                "dma_50": prow["dma_50"],
                "dma_200": prow["dma_200"],
                "vol_1m_avg": prow["vol_1m_avg"],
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

        # Mark current portfolio value at dt
        holdings_val = 0.0
        for isin, pos in holdings.items():
            px = price_lookup[isin]["close"] if isin in price_lookup else pos["last_price"]
            pos["last_price"] = px
            holdings_val += pos["shares"] * px
        total_portfolio_val = cash + holdings_val

        # Sell positions no longer qualifying
        target_set = set(qualified_isins)
        for isin in list(holdings.keys()):
            if isin not in target_set and isin in price_lookup:
                px = price_lookup[isin]["close"]
                shares = holdings[isin]["shares"]
                gross_proceeds = shares * px
                net_proceeds = gross_proceeds * (1.0 - cost_rate)
                cash += net_proceeds
                trade_log.append(
                    {
                        "date": dt.strftime("%Y-%m-%d"),
                        "side": "SELL",
                        "symbol": price_lookup[isin]["symbol"],
                        "isin": isin,
                        "shares": round(shares, 4),
                        "price": round(px, 2),
                        "value_inr": round(net_proceeds, 2),
                    }
                )
                del holdings[isin]

        # Recompute total portfolio value and allocate evenly up to cap
        holdings_val = sum(
            pos["shares"] * (price_lookup[isin]["close"] if isin in price_lookup else pos["last_price"])
            for isin, pos in holdings.items()
        )
        total_portfolio_val = cash + holdings_val

        if qualified_isins:
            per_stock_budget = min(
                total_portfolio_val / len(qualified_isins),
                total_portfolio_val * max_weight_per_stock,
            )
            for isin in qualified_isins:
                px = price_lookup[isin]["close"]
                if pd.isna(px) or px <= 0:
                    continue
                curr_val = holdings[isin]["shares"] * px if isin in holdings else 0.0
                if curr_val < per_stock_budget:
                    buy_budget = min(per_stock_budget - curr_val, cash / (1.0 + cost_rate))
                    if buy_budget > 1000:
                        shares_to_buy = buy_budget / px
                        gross_cost = shares_to_buy * px
                        total_debit = gross_cost * (1.0 + cost_rate)
                        cash -= total_debit
                        if isin in holdings:
                            holdings[isin]["shares"] += shares_to_buy
                        else:
                            holdings[isin] = {
                                "shares": shares_to_buy,
                                "symbol": price_lookup[isin]["symbol"],
                                "last_price": px,
                            }
                        trade_log.append(
                            {
                                "date": dt.strftime("%Y-%m-%d"),
                                "side": "BUY",
                                "symbol": price_lookup[isin]["symbol"],
                                "isin": isin,
                                "shares": round(shares_to_buy, 4),
                                "price": round(px, 2),
                                "value_inr": round(total_debit, 2),
                            }
                        )

        final_holdings_val = sum(
            pos["shares"] * (price_lookup[isin]["close"] if isin in price_lookup else pos["last_price"])
            for isin, pos in holdings.items()
        )
        nav = cash + final_holdings_val
        equity_curve.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "qualified_count": len(qualified_isins),
                "cash_inr": round(cash, 2),
                "holdings_inr": round(final_holdings_val, 2),
                "nav_inr": round(nav, 2),
            }
        )

    eq_df = pd.DataFrame(equity_curve)
    tr_df = pd.DataFrame(trade_log)
    eq_df.to_csv(out_dir / "monthly_equity_curve_5y.csv", index=False)
    tr_df.to_csv(out_dir / "monthly_trades_5y.csv", index=False)

    if not eq_df.empty:
        final_nav = eq_df["nav_inr"].iloc[-1]
        total_ret_pct = ((final_nav / initial_capital) - 1.0) * 100.0
        cagr_pct = (((final_nav / initial_capital) ** (1.0 / lookback_years)) - 1.0) * 100.0
        running_max = eq_df["nav_inr"].cummax()
        max_dd_pct = (((eq_df["nav_inr"] - running_max) / running_max).min()) * 100.0
        print(f"Initial Capital : ₹{initial_capital:,.2f}")
        print(f"Final NAV       : ₹{final_nav:,.2f}")
        print(f"Total Return    : {total_ret_pct:.2f}%")
        print(f"5Y CAGR         : {cagr_pct:.2f}%")
        print(f"Max Drawdown    : {max_dd_pct:.2f}%")
        print(f"Total Trades    : {len(tr_df)}")

    return eq_df, tr_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--capital", type=float, default=30_000_000.0)
    parser.add_argument("--years", type=int, default=5)
    parser.add_argument("--max-weight", type=float, default=0.15)
    parser.add_argument("--allow-future-fundamentals", action="store_true")
    args = parser.parse_args()

    run_5y_monthly_backtest(
        initial_capital=args.capital,
        lookback_years=args.years,
        max_weight_per_stock=args.max_weight,
        strict_point_in_time=not args.allow_future_fundamentals,
    )
