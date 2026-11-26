# Signal or Noise? A statistically rigorous backtest

Most backtests show a strategy that "made money". This project asks the harder question:
**is the edge real, or just luck and overfitting?**

The approach borrows from gravitational-wave data analysis, where the job is to separate faint
real signals from noise and to know exactly how often you are fooled.

## Question
Does a simple funding-rate capture strategy on crypto perpetual futures have a real,
statistically significant edge after realistic costs?

## Method
1. **Data**: public Binance perpetual-futures funding rates and prices (no account needed).
2. **Strategy**: hold a delta-neutral position (long spot, short perpetual) only when the
   previous funding rate is above a threshold. Signals use only past data (no look-ahead).
3. **Costs**: trading fees and slippage on every position change.
4. **Validation**:
   - walk-forward (out-of-sample) evaluation
   - bootstrap confidence intervals on returns and Sharpe ratio
   - deflated Sharpe ratio to correct for testing many parameter choices
   - Bayesian estimate of the true mean return, with uncertainty
   - stress periods and drawdowns

## Results
_To be added._ The conclusion will be reported honestly, including if the edge
disappears after costs.

## Repository layout
```
src/signal_or_noise/
    data.py       download and cache public market data
    backtest.py   vectorised backtest with fees, no look-ahead
    stats.py      bootstrap, deflated Sharpe, Bayesian mean estimate
notebooks/        analysis and figures
tests/            unit tests (run with: pytest)
data/raw/         cached downloads (not committed)
results/          figures and tables
```

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m signal_or_noise.data --symbol BTCUSDT --start 2021-01-01
pytest
```

## Disclaimer
Research and education only. Not investment advice.
