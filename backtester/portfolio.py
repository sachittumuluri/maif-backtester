
"""Shared portfolio accounting primitives."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional

import numpy as np

from strategy.base import Fill


class Portfolio:
    """Tracks cash, position, average price, and realized P&L."""

    def __init__(self, initial_cash: float):
        self.cash = float(initial_cash)
        self.position = 0
        self.avg_price = 0.0
        self.realized_pnl = 0.0

    def equity(self, mark_price: float) -> float:
        return self.cash + self.position * float(mark_price)

    def unrealized_pnl(self, mark_price: float) -> float:
        if self.position == 0:
            return 0.0
        if self.position > 0:
            return (float(mark_price) - self.avg_price) * self.position
        return (self.avg_price - float(mark_price)) * abs(self.position)

    def apply_fill(self, fill: Fill) -> float:
        """Apply a fill and return realized P&L (excluding commissions)."""
        signed_qty = fill.quantity if fill.side == "BUY" else -fill.quantity

        # Buying spends cash, selling receives it.
        self.cash -= fill.price * signed_qty
        self.cash -= fill.commission

        if self.position == 0:
            self.position = signed_qty
            self.avg_price = fill.price
            return 0.0

        # Adding to same side -> weighted average cost.
        if np.sign(self.position) == np.sign(signed_qty):
            new_pos = self.position + signed_qty
            self.avg_price = (
                abs(self.position) * self.avg_price + abs(signed_qty) * fill.price
            ) / abs(new_pos)
            self.position = new_pos
            return 0.0

        # Closing / reversing.
        closing_qty = min(abs(self.position), abs(signed_qty))
        if self.position > 0:
            realized = (fill.price - self.avg_price) * closing_qty
        else:
            realized = (self.avg_price - fill.price) * closing_qty

        self.realized_pnl += realized
        new_pos = self.position + signed_qty

        if new_pos == 0:
            self.position = 0
            self.avg_price = 0.0
        elif np.sign(new_pos) == np.sign(self.position):
            self.position = new_pos
        else:
            self.position = new_pos
            self.avg_price = fill.price

        return realized


@dataclass
class AssetPosition:
    """Position state for one tradable symbol."""

    quantity: int = 0
    avg_price: float = 0.0


@dataclass
class MultiAssetPortfolio:
    """Cash and mark-to-market accounting for multiple symbols."""

    initial_cash: float
    cash: float = field(init=False)
    positions: Dict[str, AssetPosition] = field(default_factory=dict)
    realized_pnl: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.cash = float(self.initial_cash)

    def get_position(self, symbol: str) -> int:
        pos = self.positions.get(symbol)
        return 0 if pos is None else int(pos.quantity)

    def get_avg_price(self, symbol: str) -> float:
        pos = self.positions.get(symbol)
        return 0.0 if pos is None else float(pos.avg_price)

    def position_snapshot(self, include_flat: bool = False) -> Dict[str, int]:
        return {
            symbol: int(pos.quantity)
            for symbol, pos in self.positions.items()
            if include_flat or pos.quantity != 0
        }

    def avg_price_snapshot(self, include_flat: bool = False) -> Dict[str, float]:
        return {
            symbol: float(pos.avg_price)
            for symbol, pos in self.positions.items()
            if include_flat or pos.quantity != 0
        }

    def has_position(self) -> bool:
        return any(pos.quantity != 0 for pos in self.positions.values())

    def equity(self, marks: Mapping[str, float]) -> float:
        total = self.cash
        for symbol, pos in self.positions.items():
            if pos.quantity == 0:
                continue
            mark = float(marks.get(symbol, pos.avg_price))
            total += pos.quantity * mark
        return float(total)

    def unrealized_pnl(self, marks: Mapping[str, float], symbol: Optional[str] = None) -> float:
        symbols = [symbol] if symbol is not None else list(self.positions.keys())
        total = 0.0
        for sym in symbols:
            pos = self.positions.get(sym)
            if pos is None or pos.quantity == 0:
                continue
            mark = float(marks.get(sym, pos.avg_price))
            if pos.quantity > 0:
                total += (mark - pos.avg_price) * pos.quantity
            else:
                total += (pos.avg_price - mark) * abs(pos.quantity)
        return float(total)

    def apply_fill(self, fill: Fill) -> float:
        """Apply a symbol-specific fill and return realized P&L excluding commissions."""
        symbol = fill.symbol or "ASSET"
        signed_qty = fill.quantity if fill.side == "BUY" else -fill.quantity

        self.cash -= fill.price * signed_qty
        self.cash -= fill.commission

        pos = self.positions.setdefault(symbol, AssetPosition())

        if pos.quantity == 0:
            pos.quantity = signed_qty
            pos.avg_price = fill.price
            return 0.0

        if np.sign(pos.quantity) == np.sign(signed_qty):
            new_qty = pos.quantity + signed_qty
            pos.avg_price = (
                abs(pos.quantity) * pos.avg_price + abs(signed_qty) * fill.price
            ) / abs(new_qty)
            pos.quantity = new_qty
            return 0.0

        closing_qty = min(abs(pos.quantity), abs(signed_qty))
        if pos.quantity > 0:
            realized = (fill.price - pos.avg_price) * closing_qty
        else:
            realized = (pos.avg_price - fill.price) * closing_qty

        self.realized_pnl[symbol] = self.realized_pnl.get(symbol, 0.0) + float(realized)
        new_qty = pos.quantity + signed_qty

        if new_qty == 0:
            pos.quantity = 0
            pos.avg_price = 0.0
        elif np.sign(new_qty) == np.sign(pos.quantity):
            pos.quantity = new_qty
        else:
            pos.quantity = new_qty
            pos.avg_price = fill.price

        return float(realized)
