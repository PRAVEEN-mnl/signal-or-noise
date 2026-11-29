import numpy as np
import pandas as pd
import pytest

from signal_or_noise import backtest as bt
from signal_or_noise import stats as st


def _synthetic(n=3000, mean=1e-4, sd=1e-4, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-01", periods=n, freq="8h", tz="UTC")
    return pd.Series(rng.normal(mean, sd, n), index=idx, name="funding_rate")


def assert_no_lookahead(signal, funding, times=(1, 2, 10, 500, 1500, 2999)):
    """Positions up to and including t must not depend on funding at time t or later.

    From each t onwards the funding rate is replaced by a huge positive and then a huge
    negative value, so any dependence flips the position one way or the other.
    """
    base = signal(funding)
    for t in times:
        for shock in (1.0, -1.0):
            changed = funding.copy()
            changed.iloc[t:] = shock
            pos = signal(changed)
            pd.testing.assert_series_equal(pos.iloc[:t + 1], base.iloc[:t + 1])


def test_no_lookahead():
    assert_no_lookahead(lambda f: bt.signal_threshold(f, 1e-4), _synthetic())


@pytest.mark.parametrize("leaky", [
    lambda f: (f > 1e-4).astype(float),             # uses f[t]
    lambda f: (f.shift(-1) > 1e-4).astype(float),   # uses f[t+1]
    lambda f: (f.rolling(3, min_periods=1).mean() > 1e-4).astype(float),  # window includes f[t]
], ids=["same_period", "next_period", "rolling_includes_t"])
def test_lookahead_check_catches_leaky_signals(leaky):
    """The check itself must fail on signals that peek."""
    with pytest.raises(AssertionError):
        assert_no_lookahead(leaky, _synthetic())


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
