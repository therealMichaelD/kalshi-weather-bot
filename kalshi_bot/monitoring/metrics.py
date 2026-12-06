from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal


@dataclass(slots=True)
class RunMetrics:
    orders_created: int = 0
    orders_amended: int = 0
    orders_cancelled: int = 0
    fills: int = 0
    reconciliations: int = 0
    reconciliation_failures: int = 0
    heartbeat_reports: int = 0
    alerts_emitted: int = 0
    kill_switch_checks: int = 0
    kill_switch_trips: int = 0
    gross_pnl: Decimal = Decimal("0")
    net_pnl: Decimal = Decimal("0")
    max_drawdown: Decimal = Decimal("0")
    peak_equity: Decimal = Decimal("0")
    current_equity: Decimal = Decimal("0")
    trade_reasons: Counter[str] = field(default_factory=Counter)

    def update_equity(self, equity: Decimal) -> None:
        self.current_equity = equity
        if equity > self.peak_equity:
            self.peak_equity = equity
        drawdown = self.peak_equity - equity
        if drawdown > self.max_drawdown:
            self.max_drawdown = drawdown

    def as_summary(self) -> dict[str, str | int]:
        return {
            "orders_created": self.orders_created,
            "orders_amended": self.orders_amended,
            "orders_cancelled": self.orders_cancelled,
            "fills": self.fills,
            "reconciliations": self.reconciliations,
            "reconciliation_failures": self.reconciliation_failures,
            "heartbeat_reports": self.heartbeat_reports,
            "alerts_emitted": self.alerts_emitted,
            "kill_switch_checks": self.kill_switch_checks,
            "kill_switch_trips": self.kill_switch_trips,
            "gross_pnl": str(self.gross_pnl),
            "net_pnl": str(self.net_pnl),
            "max_drawdown": str(self.max_drawdown),
            "trade_reasons": dict(self.trade_reasons),
        }
