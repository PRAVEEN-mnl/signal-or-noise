"""Vectorised backtest of a funding-rate capture strategy.

Position at time t is decided using information available up to t-1 only
(no look-ahead). PnL per period = position * funding_rate - costs on changes.
This first version ignores basis (spot-perp price) risk; add it as a later step.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Costs:
    fee_bps: float = 4.0       # per side, in basis points
    slippage_bps: float = 2.0  # per side

    @property
    def per_change(self) -> float:
        # entering or exiting a delta-neutral pair trades two legs
        return 2 * (self.fee_bps + self.slippage_bps) / 1e4


def signal_threshold(funding: pd.Series, threshold: float) -> pd.Series:
    """1 when the *previous* funding rate exceeds the threshold, else 0."""
    return (funding.shift(1) > threshold).astype(float).fillna(0.0)


def run(funding: pd.Series, position: pd.Series, costs: Costs = Costs()) -> pd.DataFrame:
    gross = position * funding
    turnover = position.diff().abs().fillna(position.abs())
    cost = turnover * costs.per_change
    net = gross - cost
    out = pd.DataFrame({"position": position, "gross": gross, "cost": cost, "net": net})
    out["equity"] = (1 + out["net"]).cumprod()
    return out


def sharpe(returns: pd.Series, periods_per_year: float = 3 * 365) -> float:
    """Annualised Sharpe ratio (8h periods by default)."""
    r = returns.dropna()
    if r.std(ddof=1) == 0:
        return 0.0
    return float(r.mean() / r.std(ddof=1) * np.sqrt(periods_per_year))


def max_drawdown(equity: pd.Series) -> float:
    return float((equity / equity.cummax() - 1).min())


def walk_forward(funding: pd.Series, thresholds: list[float], train: int, test: int,
                 costs: Costs = Costs()) -> pd.DataFrame:
    """Pick the best threshold on each training window, apply it to the next test window."""
    pieces = []
    for start in range(0, len(funding) - train - test + 1, test):
        tr = funding.iloc[start:start + train]
        te = funding.iloc[start + train - 1:start + train + test]  # 1 extra row for the lag
        best = max(thresholds, key=lambda th: sharpe(run(tr, signal_threshold(tr, th), costs)["net"]))
        res = run(te, signal_threshold(te, best), costs).iloc[1:]
        res["threshold"] = best
        pieces.append(res)
    out = pd.concat(pieces)
    out["equity"] = (1 + out["net"]).cumprod()
    return out
