# Signal or Noise? A statistically rigorous backtest

Most backtests show a strategy that "made money". This project asks the harder question:
**is the edge real, or just luck and overfitting?**

The approach borrows from gravitational-wave data analysis, where the job is to separate faint
real signals from noise and to know exactly how often you are fooled.

## Question
Does a simple funding-rate capture strategy on crypto perpetual futures have a real,
statistically significant edge after realistic costs?

## Method
1. **Data**: public Binance BTCUSDT perpetual funding rates and prices, 2021-01-01 to 2026-10-31
   (no account needed). See [data notes](docs/data_notes.md).
2. **Strategy**: hold a delta-neutral position (long spot, short perpetual) only when the
   previous funding rate is above a threshold. Signals use only past data (no look-ahead).
3. **Costs**: trading fees and slippage on both legs at every position change. Returns are on
   capital (spot purchase plus futures margin).
4. **Validation**:
   - walk-forward (out-of-sample) evaluation
   - bootstrap confidence intervals on returns and Sharpe ratio
   - deflated Sharpe ratio to correct for testing many parameter choices
   - Bayesian estimate of the mean return, using the effective sample size
   - stress periods and drawdowns

Costs, thresholds, the train/test split and the tests were fixed in [DECISIONS.md](DECISIONS.md)
before any strategy result was computed. That file also says what had already been seen.

**Main limitation:** basis (spot-perpetual price) risk is not modelled. Volatility and drawdowns
are understated and Sharpe ratios are overstated, possibly by a large factor.

## Principles
- **Decisions before results.** Costs, thresholds, tests and the train/test split were fixed in
  [DECISIONS.md](DECISIONS.md) before any strategy result was seen. Later changes are logged
  there with a date and a reason.
- **No look-ahead.** A signal at time t uses only information available before t, including
  timestamp checks (a candle's close is not known at its open time).
- **Realistic costs.** Fees and slippage are charged on both legs at every position change.
- **Honest reporting.** Nothing was tuned to improve the result. Unfavourable results,
  data problems and limitations are reported as they are.
- **Tested code.** Core functions are covered by unit tests (`pytest`).

## Results

**Verdict: no edge. The threshold strategy loses money out of sample after costs, and all three
success criteria fixed in advance fail.**

Walk-forward (out of sample, 2022-01 to 2026-10, threshold re-chosen every 270 periods):

| | value |
|---|---|
| Annual return after costs | **-2.82%** |
| Annual return before costs | +0.72% |
| Annual cost (fees and slippage) | 3.54% |
| Maximum drawdown | -12.8% |
| Time in market | 11% |
| Round trips | 90 (about 19 per year) |

| Pre-registered test | result | passed |
|---|---|---|
| 95% bootstrap interval for the annual return is above zero | -4.71% to -0.90% | no |
| Bayesian probability that the mean return is above zero is at least 0.95 | 0.006 | no |
| Deflated Sharpe ratio (6 trials) is at least 0.95 | 0.000 | no |

What the checks show:
- **Costs decide everything.** With zero costs the strategy earns +3.32% a year
  (95% interval 2.52% to 4.35%). At every realistic cost level tested (12 to 25 bps per
  position change) it loses money, and the interval stays below zero.
- **The result is robust.** The bootstrap interval stays below zero for every block length
  tested (3 to 344 periods), and the Bayesian result barely changes with the prior.
- **Autocorrelation matters.** Returns are strongly autocorrelated, so the 5,295 periods are
  worth only about 281 independent observations. Treating them as independent would give
  intervals about four times too narrow.
- **No fixed threshold works either.** Every threshold from 0.000% to 0.030% loses money
  after costs.
- **Holding the position all the time** returned +3.24% a year with one trade. This is the
  ordinary funding premium, not a timing signal. It was not one of the pre-registered tests,
  and because basis risk and the interest cash would earn are not modelled, it should not be
  read as a profitable strategy.

![Walk-forward intervals](results/fig3_walkforward_intervals.png)

## Repository layout
```
src/signal_or_noise/
    data.py       download and cache public market data
    backtest.py   vectorised backtest with costs, walk-forward, no look-ahead
    stats.py      block bootstrap, deflated Sharpe, effective sample size, Bayesian mean
notebooks/        analysis and figures
tests/            unit tests (run with: pytest)
data/raw/         cached downloads (not committed)
results/          figures
docs/             data notes
DECISIONS.md      analysis settings, fixed in advance
```

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m signal_or_noise.data --symbol BTCUSDT --start 2021-01-01   # ends 2026-10-31
pytest
cd notebooks && jupyter nbconvert --to notebook --execute --inplace 0*.ipynb
```

## Disclaimer
Research and education only. Not investment advice.