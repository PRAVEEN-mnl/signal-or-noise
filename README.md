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

## Results
<!-- VERDICT PLACEHOLDER: to be written by the author. -->
_Verdict to be added by the author._ It will be reported honestly, including if the edge
disappears after costs.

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
