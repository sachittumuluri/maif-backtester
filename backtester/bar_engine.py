
"""Refactored bar-based backtesting engine using shared portfolio + metrics."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from strategy.base import Fill, Signal, Strategy, StrategyState, Trade

from backtester.feeds import normalize_ohlcv
from backtester.metrics import compute_metrics
from backtester.models import BacktestConfig, BacktestResult
from backtester.portfolio import MultiAssetPortfolio, Portfolio
from backtester.tracking import MultiAssetTradeTracker, TradeTracker


class BarBacktester:
    """
    Runs a Strategy against OHLCV data and produces a BacktestResult.

    Execution model:
    - Strategy sees bar t after close[t]
    - Orders generated at close[t] are filled at open[t+1]
    - Slippage is applied as basis points on the fill price
    - Commission = flat per-order fee + percentage of notional
    """

    MIN_BARS_WARNING = 200

    def __init__(self, config: Optional[BacktestConfig] = None):
        self.config = config or BacktestConfig()

    def run(self, strategy: Strategy, df: pd.DataFrame | Mapping[str, pd.DataFrame]) -> BacktestResult:
        if isinstance(df, Mapping):
            return self._run_multi_asset_target_mode(strategy, df)

        df = normalize_ohlcv(df)
        if len(df) < self.MIN_BARS_WARNING:
            print(
                f"WARNING: Only {len(df)} bars. Backtests with "
                f"<{self.MIN_BARS_WARNING} bars (~1 year) are unreliable."
            )

        if strategy.mode == "signal":
            return self._run_signal_mode(strategy, df)
        if strategy.mode == "target_positions":
            symbol = df.attrs.get("symbol", "ASSET")
            return self._run_multi_asset_target_mode(strategy, {symbol: df})
        return self._run_target_mode(strategy, df)

    def _run_signal_mode(self, strategy: Strategy, df: pd.DataFrame) -> BacktestResult:
        raw_signals = strategy.generate_signals(df)
        portfolio = Portfolio(self.config.initial_capital)

        pending_signal: Optional[Signal] = None
        trades: List[Trade] = []
        all_fills: List[Fill] = []
        equity: List[float] = []
        in_position: List[bool] = []

        entry_date = None
        entry_price = 0.0
        entry_shares = 0
        bars_held = 0
        total_notional = 0.0
        active_sl: Optional[float] = None
        active_tp: Optional[float] = None

        has_sl_tp = hasattr(strategy, "get_sl_tp")

        for i, (dt, row) in enumerate(df.iterrows()):
            if pending_signal is not None and i > 0:
                open_price = row["Open"]

                if pending_signal == Signal.BUY and portfolio.position == 0:
                    shares = int(
                        portfolio.cash
                        // (open_price * (1 + self.config.slippage_bps / 10_000))
                    )
                    if shares > 0:
                        fill = self._make_fill(dt, "BUY", shares, open_price, "enter_long")
                        portfolio.apply_fill(fill)
                        all_fills.append(fill)
                        total_notional += fill.notional
                        entry_date = dt
                        entry_price = fill.price
                        entry_shares = shares
                        bars_held = 0

                        if has_sl_tp:
                            sl, tp = strategy.get_sl_tp(fill.price, "LONG")
                            active_sl = sl
                            active_tp = tp

                elif pending_signal == Signal.SELL and portfolio.position > 0:
                    exit_price = open_price
                    self._close_signal_trade(
                        dt,
                        exit_price,
                        portfolio,
                        entry_date,
                        entry_price,
                        entry_shares,
                        bars_held,
                        trades,
                        all_fills,
                        "exit",
                    )
                    total_notional += all_fills[-1].notional
                    bars_held = 0
                    active_sl = None
                    active_tp = None

                pending_signal = None

            if portfolio.position > 0 and (active_sl is not None or active_tp is not None):
                if active_sl is not None and row["Low"] <= active_sl:
                    exit_price = active_sl
                    self._close_signal_trade(
                        dt,
                        exit_price,
                        portfolio,
                        entry_date,
                        entry_price,
                        entry_shares,
                        bars_held,
                        trades,
                        all_fills,
                        "stop_loss",
                    )
                    total_notional += all_fills[-1].notional
                    bars_held = 0
                    active_sl = None
                    active_tp = None
                    pending_signal = None
                elif active_tp is not None and row["High"] >= active_tp:
                    exit_price = active_tp
                    self._close_signal_trade(
                        dt,
                        exit_price,
                        portfolio,
                        entry_date,
                        entry_price,
                        entry_shares,
                        bars_held,
                        trades,
                        all_fills,
                        "take_profit",
                    )
                    total_notional += all_fills[-1].notional
                    bars_held = 0
                    active_sl = None
                    active_tp = None
                    pending_signal = None

            if portfolio.position != 0:
                bars_held += 1
            in_position.append(portfolio.position != 0)
            equity.append(portfolio.equity(row["Close"]))

            signal = raw_signals.iloc[i]
            if signal in (Signal.BUY, Signal.SELL):
                pending_signal = signal

        equity_curve = pd.Series(equity, index=df.index, name="Equity")
        benchmark = self.config.initial_capital * (df["Close"] / df["Close"].iloc[0])

        return BacktestResult(
            strategy_name=strategy.name,
            trades=trades,
            fills=all_fills,
            equity_curve=equity_curve,
            signals=raw_signals,
            benchmark_curve=benchmark,
            engine_mode="bar",
            **compute_metrics(
                equity_curve,
                benchmark,
                trades,
                all_fills,
                in_position,
                total_notional,
                self.config.bars_per_year,
            ),
        )

    def _run_target_mode(self, strategy: Strategy, df: pd.DataFrame) -> BacktestResult:
        prepared = normalize_ohlcv(strategy.prepare(df), keep_extra=True)
        portfolio = Portfolio(self.config.initial_capital)
        tracker = TradeTracker()

        pending_delta: Optional[int] = None
        pending_reason: str = ""
        signals_data: List[int] = []
        all_fills: List[Fill] = []
        equity: List[float] = []
        in_position: List[bool] = []
        total_notional = 0.0

        for i, (dt, row) in enumerate(prepared.iterrows()):
            if pending_delta is not None and pending_delta != 0 and i > 0:
                open_price = row["Open"]
                side = "BUY" if pending_delta > 0 else "SELL"
                qty = abs(int(pending_delta))

                fill = self._make_fill(dt, side, qty, open_price, pending_reason)
                prev_position = portfolio.position
                portfolio.apply_fill(fill)
                tracker.on_fill(prev_position, portfolio.position, portfolio.avg_price, fill)
                all_fills.append(fill)
                total_notional += fill.notional
                pending_delta = None

            tracker.on_bar(portfolio.position != 0)
            in_position.append(portfolio.position != 0)
            close_price = row["Close"]
            equity.append(portfolio.equity(close_price))

            if i < len(prepared) - 1:
                state = StrategyState(
                    current_position=portfolio.position,
                    bars_held=tracker.bars_held,
                    cash=portfolio.cash,
                    equity=portfolio.equity(close_price),
                    avg_price=portfolio.avg_price,
                )
                target = int(strategy.target_position(row, state))
                delta = target - portfolio.position
                signals_data.append(target)

                if delta != 0:
                    if target == 0:
                        reason = "exit"
                    elif portfolio.position == 0 and target > 0:
                        reason = "enter_long"
                    elif portfolio.position == 0 and target < 0:
                        reason = "enter_short"
                    elif np.sign(target) != np.sign(portfolio.position):
                        reason = "reverse"
                    else:
                        reason = "rebalance"
                    pending_delta = delta
                    pending_reason = reason
            else:
                signals_data.append(portfolio.position)

        equity_curve = pd.Series(equity, index=prepared.index, name="Equity")
        benchmark = self.config.initial_capital * (
            prepared["Close"] / prepared["Close"].iloc[0]
        )
        signal_series = pd.Series(signals_data, index=prepared.index, name="TargetPosition")

        return BacktestResult(
            strategy_name=strategy.name,
            trades=tracker.trades,
            fills=all_fills,
            equity_curve=equity_curve,
            signals=signal_series,
            benchmark_curve=benchmark,
            engine_mode="bar",
            **compute_metrics(
                equity_curve,
                benchmark,
                tracker.trades,
                all_fills,
                in_position,
                total_notional,
                self.config.bars_per_year,
            ),
        )

    def _run_multi_asset_target_mode(
        self,
        strategy: Strategy,
        data: Mapping[str, pd.DataFrame],
    ) -> BacktestResult:
        if strategy.mode != "target_positions":
            raise ValueError("Multi-asset bar backtests require target_positions().")

        prepared = self._prepare_multi_asset_frames(strategy, data)
        symbols = list(prepared.keys())
        timestamps = self._combined_timestamps(prepared)

        portfolio = MultiAssetPortfolio(self.config.initial_capital)
        tracker = MultiAssetTradeTracker()

        pending: Dict[str, tuple[int, str, pd.Timestamp]] = {}
        latest_prices: Dict[str, float] = {}
        signals_data: List[Any] = []
        all_fills: List[Fill] = []
        equity: List[float] = []
        equity_index: List[pd.Timestamp] = []
        in_position: List[bool] = []
        total_notional = 0.0

        for timestamp in timestamps:
            rows: Dict[str, pd.Series] = {}

            for symbol, frame in prepared.items():
                if timestamp not in frame.index:
                    continue

                row = frame.loc[timestamp]
                rows[symbol] = row

                if symbol in pending:
                    delta, reason, active_from = pending[symbol]
                    if active_from <= timestamp and delta != 0:
                        side = "BUY" if delta > 0 else "SELL"
                        fill = self._make_fill(
                            timestamp,
                            side,
                            abs(int(delta)),
                            float(row["Open"]),
                            reason,
                            symbol=symbol,
                        )
                        prev_position = portfolio.get_position(symbol)
                        portfolio.apply_fill(fill)
                        tracker.on_fill(
                            prev_position,
                            portfolio.get_position(symbol),
                            portfolio.get_avg_price(symbol),
                            fill,
                        )
                        all_fills.append(fill)
                        total_notional += fill.notional
                        del pending[symbol]

                latest_prices[symbol] = float(row["Close"])

            if not rows:
                continue

            positions = {s: portfolio.get_position(s) for s in symbols}
            tracker.on_bar(positions)
            equity_value = portfolio.equity(latest_prices)
            in_position.append(portfolio.has_position())
            equity.append(equity_value)
            equity_index.append(timestamp)

            state = StrategyState(
                current_position=0,
                bars_held=tracker.bars_held,
                cash=portfolio.cash,
                equity=equity_value,
                avg_price=0.0,
                positions=positions,
                avg_prices={s: portfolio.get_avg_price(s) for s in symbols},
                bars_held_by_symbol=dict(tracker.bars_held_by_symbol),
                current_symbol="",
            )

            targets = strategy.target_positions(rows, state)
            signals_data.append(dict(targets))
            for symbol, raw_target in targets.items():
                if symbol not in prepared:
                    raise ValueError(f"Target references unknown symbol '{symbol}'")
                if symbol not in rows:
                    continue
                target = int(raw_target)
                current = int(positions.get(symbol, 0))
                delta = target - current
                if delta == 0:
                    continue
                next_ts = self._next_timestamp_for_symbol(prepared[symbol], timestamp)
                if next_ts is None:
                    continue
                pending[symbol] = (delta, self._target_reason(current, target), next_ts)

        if self.config.liquidate_on_finish:
            final_ts = timestamps[-1]
            for symbol, position in list(portfolio.position_snapshot().items()):
                if position == 0:
                    continue
                side = "SELL" if position > 0 else "BUY"
                price = latest_prices.get(symbol, float(prepared[symbol]["Close"].iloc[-1]))
                fill = self._make_fill(
                    final_ts,
                    side,
                    abs(position),
                    price,
                    "final_liquidation",
                    symbol=symbol,
                )
                prev_position = portfolio.get_position(symbol)
                portfolio.apply_fill(fill)
                tracker.on_fill(
                    prev_position,
                    portfolio.get_position(symbol),
                    portfolio.get_avg_price(symbol),
                    fill,
                )
                all_fills.append(fill)
                total_notional += fill.notional
            if equity:
                equity[-1] = portfolio.equity(latest_prices)

        equity_curve = pd.Series(equity, index=pd.DatetimeIndex(equity_index), name="Equity")
        benchmark = self._benchmark_curve(prepared, equity_curve.index)
        signal_series = pd.Series(signals_data, index=equity_curve.index, name="Targets")

        return BacktestResult(
            strategy_name=strategy.name,
            trades=tracker.trades,
            fills=all_fills,
            equity_curve=equity_curve,
            signals=signal_series,
            benchmark_curve=benchmark,
            engine_mode="bar",
            metadata={
                "symbols": symbols,
                "benchmark_symbol": benchmark.attrs.get("symbol", ""),
                "multi_asset": True,
            },
            **compute_metrics(
                equity_curve,
                benchmark,
                tracker.trades,
                all_fills,
                in_position,
                total_notional,
                self.config.bars_per_year,
            ),
        )

    def _prepare_multi_asset_frames(
        self,
        strategy: Strategy,
        data: Mapping[str, pd.DataFrame],
    ) -> Dict[str, pd.DataFrame]:
        if not data:
            raise ValueError("multi-asset data must contain at least one symbol")
        base = {
            str(symbol): normalize_ohlcv(frame, keep_extra=True)
            for symbol, frame in data.items()
        }
        prepared = strategy.prepare_multi_asset({s: f.copy() for s, f in base.items()})
        missing = set(base) - set(prepared)
        if missing:
            raise ValueError(f"prepare_multi_asset omitted symbols: {sorted(missing)}")
        return {
            str(symbol): normalize_ohlcv(frame, keep_extra=True)
            for symbol, frame in prepared.items()
        }

    @staticmethod
    def _combined_timestamps(frames: Mapping[str, pd.DataFrame]) -> pd.DatetimeIndex:
        timestamps = sorted(set().union(*(frame.index for frame in frames.values())))
        if not timestamps:
            raise ValueError("multi-asset data contains no bars")
        return pd.DatetimeIndex(timestamps)

    @staticmethod
    def _next_timestamp_for_symbol(frame: pd.DataFrame, timestamp: pd.Timestamp) -> Optional[pd.Timestamp]:
        i = frame.index.searchsorted(pd.Timestamp(timestamp), side="right")
        if i < len(frame.index):
            return pd.Timestamp(frame.index[i])
        return None

    def _benchmark_curve(
        self,
        frames: Mapping[str, pd.DataFrame],
        index: pd.Index,
    ) -> pd.Series:
        selected = "SPY" if "SPY" in frames else next(iter(frames))
        close = frames[selected]["Close"].reindex(index).ffill().bfill()
        benchmark = self.config.initial_capital * (close / close.iloc[0])
        benchmark = benchmark.rename("Benchmark")
        benchmark.attrs["symbol"] = selected
        return benchmark

    @staticmethod
    def _target_reason(current_position: int, target: int) -> str:
        if target == 0:
            return "exit"
        if current_position == 0 and target > 0:
            return "enter_long"
        if current_position == 0 and target < 0:
            return "enter_short"
        if np.sign(target) != np.sign(current_position):
            return "reverse"
        return "rebalance"

    def _close_signal_trade(
        self,
        dt,
        exit_price,
        portfolio,
        entry_date,
        entry_price,
        entry_shares,
        bars_held,
        trades,
        all_fills,
        reason,
    ) -> None:
        shares = portfolio.position
        fill = self._make_fill(dt, "SELL", shares, exit_price, reason)
        portfolio.apply_fill(fill)
        all_fills.append(fill)

        gross = (fill.price - entry_price) * shares
        entry_fill = all_fills[-2] if len(all_fills) >= 2 else fill
        total_fees = (
            entry_fill.commission
            + entry_fill.slippage_total
            + fill.commission
            + fill.slippage_total
        )
        trades.append(
            Trade(
                entry_date=entry_date,
                entry_price=entry_price,
                exit_date=dt,
                exit_price=fill.price,
                quantity=shares,
                direction="LONG",
                gross_pnl=gross,
                fees=total_fees,
                net_pnl=gross - total_fees,
                return_pct=(fill.price / entry_price - 1) * 100,
                holding_bars=bars_held,
                entry_reason="enter_long",
                exit_reason=reason,
            )
        )

    def _make_fill(
        self,
        dt,
        side: str,
        qty: int,
        open_price: float,
        reason: str,
        symbol: str = "",
    ) -> Fill:
        half_spread = open_price * (self.config.spread_bps / 20_000)
        slip = open_price * (self.config.slippage_bps / 10_000)
        per_share = half_spread + slip
        fill_price = open_price + per_share if side == "BUY" else open_price - per_share
        notional = qty * fill_price
        commission = self.config.commission_per_order + notional * (
            self.config.commission_pct / 100
        )

        return Fill(
            timestamp=pd.Timestamp(dt).to_pydatetime(),
            side=side,
            quantity=qty,
            price=fill_price,
            notional=notional,
            commission=commission,
            slippage_per_share=per_share,
            slippage_total=qty * per_share,
            reason=reason,
            symbol=symbol,
        )


# Backward-compatible name.
Backtester = BarBacktester
