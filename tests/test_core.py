import numpy as np
import pandas as pd

from signal_or_noise import backtest as bt
from signal_or_noise import stats as st


def _synthetic(n=3000, mean=1e-4, sd=1e-4, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-01", periods=n, freq="8h", tz="UTC")
    return pd.Series(rng.normal(mean, sd, n), index=idx, name="funding_rate")


def test_no_lookahead():
    f = _synthetic()
    pos = bt.signal_threshold(f, 0.0)
    # changing a future value must not change today's position
    f2 = f.copy(); f2.iloc[-1] = 1.0
    pos2 = bt.signal_threshold(f2, 0.0)
    assert (pos.iloc[:-1] == pos2.iloc[:-1]).all()


def test_costs_reduce_returns():
    f = _synthetic()
    pos = bt.signal_threshold(f, 0.0)
    free = bt.run(f, pos, bt.Costs(0, 0))["net"].sum()
    paid = bt.run(f, pos, bt.Costs())["net"].sum()
    assert paid < free


def test_pure_noise_is_not_significant():
    noise = np.random.default_rng(2).normal(0, 1e-3, 2000)
    noise -= noise.mean()  # exactly zero edge
    lo, hi = st.bootstrap_ci(noise, n_boot=500)
    assert lo < 0 < hi
    post = st.bayesian_mean(noise)
    assert 0.05 < post["p_positive"] < 0.95


def test_deflated_below_probabilistic():
    r = np.random.default_rng(3).normal(3e-5, 1e-3, 2000)
    psr = st.probabilistic_sharpe(r)
    dsr = st.deflated_sharpe(r, n_trials=50, sr_variance=0.01 ** 2)
    assert dsr < psr


def test_walk_forward_runs():
    f = _synthetic()
    out = bt.walk_forward(f, [0.0, 5e-5, 1e-4], train=600, test=200)
    assert len(out) > 0 and out["equity"].iloc[-1] > 0
