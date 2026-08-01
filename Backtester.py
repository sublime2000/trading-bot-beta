#!/usr/bin/env python3
"""
Backtester.py
-------------
A simple multi-symbol swing-trading backtester.

Strategy logic
==============
For every trading day, a composite "score" (0-5) is computed from five
independent bullish signals:

    1. RSI(14) below the oversold threshold        -> momentum reversal
    2. Short SMA above long SMA                     -> established uptrend
    3. MACD line above its signal line               -> bullish momentum
    4. Close price above the short SMA                -> price confirms trend
    5. Volume above its own N-day average              -> conviction/liquidity

A BUY signal fires when the score >= --min-score. Once in a trade the
position is closed on whichever comes first:

    * unrealized gain reaches --exit-gain percent   (profit target), or
    * --hold-weeks have elapsed                     (time-based exit)

This is a historical backtest only. It does not place real orders and is
not connected to any broker. Nothing here is investment advice.

Usage
=====
    python Backtester.py --config config.yml --symbol AAPL,MSFT \\
        --min-score 3 --hold-weeks 2 --exit-gain 5

Requirements
============
    pip install pandas pandas_ta yfinance pyyaml
"""

import argparse
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

try:
    import pandas_ta as ta
except ImportError:
    print("Missing dependency: pandas_ta. Install with:\n"
          "    pip install pandas_ta", file=sys.stderr)
    sys.exit(1)

try:
    import yfinance as yf
except ImportError:
    print("Missing dependency: yfinance. Install with:\n"
          "    pip install yfinance", file=sys.stderr)
    sys.exit(1)

try:
    import yaml
except ImportError:
    print("Missing dependency: pyyaml. Install with:\n"
          "    pip install pyyaml", file=sys.stderr)
    sys.exit(1)


# --------------------------------------------------------------------------
# Config handling
# --------------------------------------------------------------------------

DEFAULT_CONFIG = {
    "start_date": None,          # None => use lookback_days from today
    "lookback_days": 730,        # ~2 years of history if start_date is None
    "end_date": None,            # None => today
    "capital": 10000.0,          # starting capital (per symbol, simplified)
    "position_size_pct": 100.0,  # % of capital allocated per trade
    "rsi_period": 14,
    "rsi_oversold": 35,
    "sma_short": 20,
    "sma_long": 50,
    "macd_fast": 12,
    "macd_slow": 26,
    "macd_signal": 9,
    "volume_avg_period": 20,
    "commission_pct": 0.0,       # flat % commission per trade side, optional
}


def load_config(path: str) -> dict:
    cfg = dict(DEFAULT_CONFIG)
    config_path = Path(path)
    if config_path.exists():
        with open(config_path, "r") as f:
            user_cfg = yaml.safe_load(f) or {}
        cfg.update(user_cfg)
    else:
        print(f"[warn] Config file '{path}' not found. Using built-in defaults.")
    return cfg


# --------------------------------------------------------------------------
# Data + indicators
# --------------------------------------------------------------------------

def fetch_data(symbol: str, cfg: dict) -> pd.DataFrame:
    end = cfg["end_date"] or datetime.today().strftime("%Y-%m-%d")
    if cfg["start_date"]:
        start = cfg["start_date"]
    else:
        start = (datetime.today() - timedelta(days=cfg["lookback_days"])).strftime("%Y-%m-%d")

    df = yf.download(symbol, start=start, end=end, progress=False, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No data returned for symbol '{symbol}'. Check the ticker or date range.")

    # yfinance sometimes returns MultiIndex columns for single tickers; flatten.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.rename(columns=str.title)  # Open, High, Low, Close, Volume
    return df


def compute_indicators(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    df = df.copy()

    df["RSI"] = ta.rsi(df["Close"], length=cfg["rsi_period"])

    df["SMA_SHORT"] = ta.sma(df["Close"], length=cfg["sma_short"])
    df["SMA_LONG"] = ta.sma(df["Close"], length=cfg["sma_long"])

    macd = ta.macd(df["Close"], fast=cfg["macd_fast"], slow=cfg["macd_slow"], signal=cfg["macd_signal"])
    macd_col = f"MACD_{cfg['macd_fast']}_{cfg['macd_slow']}_{cfg['macd_signal']}"
    macd_signal_col = f"MACDs_{cfg['macd_fast']}_{cfg['macd_slow']}_{cfg['macd_signal']}"
    df["MACD"] = macd[macd_col]
    df["MACD_SIGNAL"] = macd[macd_signal_col]

    df["VOL_AVG"] = df["Volume"].rolling(cfg["volume_avg_period"]).mean()

    return df


def compute_score(row: pd.Series, cfg: dict) -> int:
    """Return a 0-5 composite bullish score for a single day's indicator row."""
    score = 0
    if pd.notna(row["RSI"]) and row["RSI"] < cfg["rsi_oversold"]:
        score += 1
    if pd.notna(row["SMA_SHORT"]) and pd.notna(row["SMA_LONG"]) and row["SMA_SHORT"] > row["SMA_LONG"]:
        score += 1
    if pd.notna(row["MACD"]) and pd.notna(row["MACD_SIGNAL"]) and row["MACD"] > row["MACD_SIGNAL"]:
        score += 1
    if pd.notna(row["SMA_SHORT"]) and row["Close"] > row["SMA_SHORT"]:
        score += 1
    if pd.notna(row["VOL_AVG"]) and row["Volume"] > row["VOL_AVG"]:
        score += 1
    return score


# --------------------------------------------------------------------------
# Backtest engine
# --------------------------------------------------------------------------

@dataclass
class Trade:
    symbol: str
    entry_date: str
    entry_price: float
    exit_date: str = ""
    exit_price: float = 0.0
    exit_reason: str = ""
    score_at_entry: int = 0
    shares: float = 0.0
    pnl_pct: float = 0.0
    pnl_dollars: float = 0.0


def run_backtest(df: pd.DataFrame, symbol: str, cfg: dict,
                  min_score: int, hold_weeks: float, exit_gain_pct: float) -> list:
    trades: list[Trade] = []
    hold_days = int(round(hold_weeks * 5))  # trading days, ~5/week
    commission = cfg.get("commission_pct", 0.0) / 100.0

    in_position = False
    current_trade = None
    entry_idx = None

    df = df.reset_index()  # bring Date into a column for positional indexing
    date_col = "Date" if "Date" in df.columns else df.columns[0]

    for i in range(len(df)):
        row = df.iloc[i]

        if not in_position:
            score = compute_score(row, cfg)
            if score >= min_score and pd.notna(row["Close"]):
                entry_price = float(row["Close"]) * (1 + commission)
                position_value = cfg["capital"] * (cfg["position_size_pct"] / 100.0)
                shares = position_value / entry_price
                current_trade = Trade(
                    symbol=symbol,
                    entry_date=str(row[date_col].date()) if hasattr(row[date_col], "date") else str(row[date_col]),
                    entry_price=entry_price,
                    score_at_entry=score,
                    shares=shares,
                )
                in_position = True
                entry_idx = i
        else:
            days_held = i - entry_idx
            current_price = float(row["Close"])
            gain_pct = (current_price - current_trade.entry_price) / current_trade.entry_price * 100.0

            hit_profit_target = gain_pct >= exit_gain_pct
            hit_time_limit = days_held >= hold_days
            last_bar = i == len(df) - 1

            if hit_profit_target or hit_time_limit or last_bar:
                exit_price = current_price * (1 - commission)
                exit_gain = (exit_price - current_trade.entry_price) / current_trade.entry_price * 100.0

                current_trade.exit_date = str(row[date_col].date()) if hasattr(row[date_col], "date") else str(row[date_col])
                current_trade.exit_price = exit_price
                current_trade.pnl_pct = exit_gain
                current_trade.pnl_dollars = current_trade.shares * (exit_price - current_trade.entry_price)
                current_trade.exit_reason = (
                    "profit_target" if hit_profit_target else
                    "time_limit" if hit_time_limit else
                    "end_of_data"
                )

                trades.append(current_trade)
                in_position = False
                current_trade = None
                entry_idx = None

    return trades


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def summarize(all_trades: list) -> pd.DataFrame:
    if not all_trades:
        print("No trades were generated. Try lowering --min-score or widening the date range.")
        return pd.DataFrame()

    rows = [t.__dict__ for t in all_trades]
    trades_df = pd.DataFrame(rows)

    print("\n" + "=" * 72)
    print("TRADE LOG")
    print("=" * 72)
    display_cols = ["symbol", "entry_date", "entry_price", "exit_date",
                     "exit_price", "pnl_pct", "exit_reason", "score_at_entry"]
    with pd.option_context("display.float_format", "{:.2f}".format):
        print(trades_df[display_cols].to_string(index=False))

    print("\n" + "=" * 72)
    print("SUMMARY BY SYMBOL")
    print("=" * 72)
    summary = trades_df.groupby("symbol").agg(
        trades=("pnl_pct", "count"),
        win_rate_pct=("pnl_pct", lambda s: round((s > 0).mean() * 100, 1)),
        avg_gain_pct=("pnl_pct", lambda s: round(s.mean(), 2)),
        total_pnl_dollars=("pnl_dollars", lambda s: round(s.sum(), 2)),
    )
    print(summary.to_string())

    print("\n" + "=" * 72)
    print("OVERALL")
    print("=" * 72)
    total_trades = len(trades_df)
    win_rate = round((trades_df["pnl_pct"] > 0).mean() * 100, 1)
    avg_gain = round(trades_df["pnl_pct"].mean(), 2)
    total_pnl = round(trades_df["pnl_dollars"].sum(), 2)
    print(f"Total trades:   {total_trades}")
    print(f"Win rate:       {win_rate}%")
    print(f"Avg gain/trade: {avg_gain}%")
    print(f"Total P&L:      ${total_pnl}")
    print("=" * 72 + "\n")

    return trades_df


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Multi-symbol swing-trading backtester.")
    p.add_argument("--config", default="config.yml", help="Path to YAML config file.")
    p.add_argument("--symbol", required=True, help="Comma-separated list of tickers, e.g. AAPL,MSFT")
    p.add_argument("--min-score", type=int, default=3, help="Minimum composite score (0-5) to enter a trade.")
    p.add_argument("--hold-weeks", type=float, default=2.0, help="Max holding period in weeks.")
    p.add_argument("--exit-gain", type=float, default=5.0, help="Take-profit exit threshold in percent.")
    p.add_argument("--out", default="trades.csv", help="Path to write the trade log CSV.")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    symbols = [s.strip().upper() for s in args.symbol.split(",") if s.strip()]

    all_trades = []
    for symbol in symbols:
        print(f"[info] Fetching data for {symbol}...")
        try:
            df = fetch_data(symbol, cfg)
            df = compute_indicators(df, cfg)
            trades = run_backtest(df, symbol, cfg, args.min_score, args.hold_weeks, args.exit_gain)
            print(f"[info] {symbol}: {len(trades)} trade(s) generated.")
            all_trades.extend(trades)
        except Exception as e:
            print(f"[error] Skipping {symbol}: {e}", file=sys.stderr)

    trades_df = summarize(all_trades)
    if not trades_df.empty:
        trades_df.to_csv(args.out, index=False)
        print(f"[info] Trade log written to {args.out}")


if __name__ == "__main__":
    main()
