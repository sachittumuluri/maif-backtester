"""Abstract base class that all strategies must implement."""

from abc import ABC, abstractmethod
from enum import Enum
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd


class Signal(Enum):
    """Trading signal emitted by a strategy on each bar."""
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


@dataclass
class Trade:
    """Record of a completed round-trip trade."""
    entry_date: datetime
    entry_price: float
    exit_date: datetime
    exit_price: float
    quantity: int
    direction: str               # "LONG" or "SHORT"
    gross_pnl: float
    fees: float
    net_pnl: float
    return_pct: float
    holding_bars: int
    entry_reason: str = ""
    exit_reason: str = ""
    symbol: str = ""


@dataclass
class Order:
    """Represents a pending order with optional price conditions."""
    side: str                    # "BUY" or "SELL"
    size: Optional[int] = None   # None = use all available equity
    limit: Optional[float] = None  # limit price (fill at this or better)
    stop: Optional[float] = None   # stop trigger price
    sl: Optional[float] = None     # stop-loss price for the resulting trade
    tp: Optional[float] = None     # take-profit price for the resulting trade
    tag: str = ""
    symbol: Optional[str] = None


@dataclass
class Fill:
    """Record of a single order execution."""
    timestamp: datetime
    side: str                    # "BUY" or "SELL"
    quantity: int
    price: float
    notional: float
    commission: float
    slippage_per_share: float
    slippage_total: float
    reason: str = ""
    symbol: str = ""


@dataclass
class StrategyState:
    """Snapshot of portfolio state passed to target_position strategies."""
    current_position: int
    bars_held: int
    cash: float
    equity: float
    avg_price: float
    positions: Dict[str, int] = field(default_factory=dict)
    avg_prices: Dict[str, float] = field(default_factory=dict)
    bars_held_by_symbol: Dict[str, int] = field(default_factory=dict)
    current_symbol: str = ""


class Strategy(ABC):
    """
    Base interface for trading strategies.

    Strategies can work in two modes:

    1. **Signal mode** (simple): implement generate_signals() to return
       BUY/SELL/HOLD for each bar. Good for basic strategies.

    2. **Target position mode** (advanced): implement prepare() and
       target_position() to specify the exact position you want on each bar.
       Supports long, short, and partial positions.

    The backtester auto-detects which mode you're using.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name of this strategy."""

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """
        Signal mode: return a Signal for each bar.

        Override this for simple BUY/SELL/HOLD strategies.
        """
        raise NotImplementedError

    def prepare(self, bars: pd.DataFrame) -> pd.DataFrame:
        """
        Target position mode: add any indicators/columns needed.
        Called once before the backtest loop. Default: no-op.
        """
        return bars.copy()

    def prepare_multi_asset(self, bars: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """
        Multi-asset target mode: add indicators/columns for each symbol.

        Override this when indicators require cross-asset inputs. The default
        applies prepare() independently to each symbol frame.
        """
        return {symbol: self.prepare(frame) for symbol, frame in bars.items()}

    def target_position(self, row: pd.Series, state: StrategyState) -> int:
        """
        Target position mode: return desired position size.

        Positive = long, negative = short, 0 = flat.
        Called on each bar with current portfolio state.
        """
        raise NotImplementedError

    def target_positions(
        self,
        rows: Dict[str, pd.Series],
        state: StrategyState,
    ) -> Dict[str, int]:
        """
        Multi-asset target mode: return desired position by symbol.

        Positive = long, negative = short, 0 = flat. Only symbols included in
        the returned dict are adjusted; omitted symbols keep their current
        position.
        """
        raise NotImplementedError

    @property
    def mode(self) -> str:
        """Auto-detect which mode this strategy uses."""
        has_signals = type(self).generate_signals is not Strategy.generate_signals
        has_target = type(self).target_position is not Strategy.target_position
        has_targets = type(self).target_positions is not Strategy.target_positions
        if has_targets:
            return "target_positions"
        if has_target:
            return "target_position"
        if has_signals:
            return "signal"
        raise NotImplementedError(
            f"{type(self).__name__} must implement either "
            "generate_signals() or target_position()."
        )
