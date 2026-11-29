"""Vectorised backtest of a funding-rate capture strategy.

The position held during period t is decided using information available up to t-1 only
(no look-ahead). Return on capital per period = (position * funding - trading costs) / capital.

LIMITATION: basis (spot-perp price) risk is not modelled, so volatility and drawdowns are
understated and Sharpe ratios overstated. See DECISIONS.md.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Settings fixed in DECISIONS.md. Record any change there.
PERIODS_PER_YEAR = 3 * 365                 # 8h periods
CAPITAL = 2.0                              # per unit notional: 1 spot + 1 perp margin
THRESHOLDS = [0.0, 0.00005, 0.0001, 0.00015, 0.0002, 0.0003]
TRAIN, TEST = 1095, 270                    # 365 and 90 days of 8h periods


@dataclass(frozen=True)
class Costs:
    spot_fee_bps: float = 10.0   # per trade of the spot leg, in basis points of notional
    perp_fee_bps: float = 5.0    # per trade of the perpetual leg
    slippage_bps: float = 2.0    # per trade, applied to each leg

    @property
    def per_change(self) -> float:
        """Cost of one entry or one exit (both legs trade), as a fraction of notional."""
        return (self.spot_fee_bps + self.perp_fee_bps + 2 * self.slippage_bps) / 1e4


SCENARIOS = {
    "zero": Costs(0, 0, 0),
    "legacy": Costs(4, 4, 2),
    "discounted": Costs(7.5, 4.5, 0.5),
    "base": Costs(),
    "stress": Costs(10, 5, 5),
}


def signal_threshold(funding: pd.Series, threshold: float) -> pd.Series:
    """1 when the *previous* funding rate exceeds the threshold, else 0."""
    return (funding.shift(1) > threshold).astype(float)


def run(funding: pd.Series, position: pd.Series, costs: Costs = Costs(),
        capital: float = CAPITAL) -> pd.DataFrame:
    """Returns on capital for a position series that starts flat and is closed at the end."""
    turnover = position.diff().abs()
    turnover.iloc[0] = abs(position.iloc[0])       # entry from flat
    turnover.iloc[-1] += abs(position.iloc[-1])    # final exit
    gross = position * funding / capital
    cost = turnover * costs.per_change / capital
    net = gross - cost
    out = pd.DataFrame({"position": position, "turnover": turnover,
                        "gross": gross, "cost": cost, "net": net})
    out["equity"] = (1 + out["net"]).cumprod()
    return out


def sharpe(returns: pd.Series, periods_per_year: float = PERIODS_PER_YEAR) -> float:
    """Annualised Sharpe ratio against a zero hurdle. Constant returns score 0."""
    r = returns.dropna()
    if r.max() == r.min():
        return 0.0
    return float(r.mean() / r.std(ddof=1) * np.sqrt(periods_per_year))


def max_drawdown(equity: pd.Series) -> float:
    return float(drawdown(equity).min())


def drawdown(equity: pd.Series) -> pd.Series:
    """Fall from the running peak. The starting capital (1.0) counts as the first peak."""
    return equity / equity.cummax().clip(lower=1.0) - 1


def summary(out: pd.DataFrame) -> dict:
    """Headline numbers for the output of run() or walk_forward(), on capital."""
    years = len(out) / PERIODS_PER_YEAR
    return {"ann_return": float(out["net"].mean() * PERIODS_PER_YEAR),
            "ann_gross": float(out["gross"].mean() * PERIODS_PER_YEAR),
            "ann_cost": float(out["cost"].mean() * PERIODS_PER_YEAR),
            "total_return": float(out["equity"].iloc[-1] - 1),
            "sharpe": sharpe(out["net"]),
            "max_drawdown": max_drawdown(out["equity"]),
            "time_in_market": float(out["position"].mean()),
            "round_trips": float(out["turnover"].sum() / 2),
            "round_trips_per_year": float(out["turnover"].sum() / 2 / years)}


def walk_forward(funding: pd.Series, thresholds: list[float] = THRESHOLDS, train: int = TRAIN,
                 test: int = TEST, costs: Costs = Costs(),
                 capital: float = CAPITAL) -> pd.DataFrame:
    """Pick the best threshold on each training window, apply it to the next test window.

    The chosen positions are stitched into ONE series before costs are applied, so a trade
    is charged only when the position really changes, including across window boundaries.
    The last test window may be shorter than `test`.
    """
    if len(funding) <= train:
        raise ValueError("series must be longer than the training window")
    signals = {th: signal_threshold(funding, th) for th in sorted(thresholds)}
    position = pd.Series(0.0, index=funding.index)
    chosen = pd.Series(np.nan, index=funding.index)
    for start in range(train, len(funding), test):
        past, ahead = slice(start - train, start), slice(start, start + test)
        # max() returns the first best, i.e. the lowest threshold on a tie
        best = max(signals, key=lambda th: sharpe(
            run(funding.iloc[past], signals[th].iloc[past], costs, capital)["net"]))
        position.iloc[ahead] = signals[best].iloc[ahead]
        chosen.iloc[ahead] = best
    out = run(funding.iloc[train:], position.iloc[train:], costs, capital)
    out["threshold"] = chosen.iloc[train:]
    return out
