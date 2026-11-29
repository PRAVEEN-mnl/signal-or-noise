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


# --- costs, capital and walk-forward accounting ---------------------------------------

def _series(values):
    idx = pd.date_range("2021-01-01", periods=len(values), freq="8h", tz="UTC")
    return pd.Series(values, index=idx, dtype=float)


def test_costs_and_capital_by_hand():
    funding = _series([0.001] * 4)
    out = bt.run(funding, _series([0, 1, 1, 1]), bt.Costs(10, 5, 2), capital=2.0)
    assert bt.Costs(10, 5, 2).per_change == pytest.approx(0.0019)
    assert list(out["turnover"]) == [0, 1, 0, 1]            # entry, then final exit
    assert out["gross"].sum() == pytest.approx(3 * 0.001 / 2)
    assert out["cost"].sum() == pytest.approx(2 * 0.0019 / 2)


def test_entry_on_last_period_pays_both_ways():
    out = bt.run(_series([0.0, 0.0]), _series([0, 1]), bt.Costs())
    assert list(out["turnover"]) == [0, 2]


def test_capital_scales_returns_not_sharpe():
    f = _synthetic()
    pos = bt.signal_threshold(f, 1e-4)
    one, two = bt.run(f, pos, capital=1.0)["net"], bt.run(f, pos, capital=2.0)["net"]
    np.testing.assert_allclose(two, one / 2)
    assert bt.sharpe(two) == pytest.approx(bt.sharpe(one))


def test_drawdown_includes_a_loss_in_the_first_period():
    assert bt.max_drawdown(_series([0.99, 0.995])) == pytest.approx(-0.01)


def test_walk_forward_does_not_reset_costs_between_windows():
    # always profitable to hold: after the first entry nothing should trade until the end
    f = _series(np.full(1000, 0.001) + np.random.default_rng(0).normal(0, 1e-5, 1000))
    out = bt.walk_forward(f, [0.0], train=300, test=100)
    assert out["position"].eq(1).all()
    assert out["turnover"].sum() == 2                       # one entry, one final exit


def test_walk_forward_matches_a_single_run_for_one_threshold():
    f = _synthetic()
    out = bt.walk_forward(f, [1e-4], train=600, test=200)
    direct = bt.run(f.iloc[600:], bt.signal_threshold(f, 1e-4).iloc[600:])
    pd.testing.assert_frame_equal(out.drop(columns="threshold"), direct)


def test_walk_forward_keeps_the_last_partial_window():
    f = _synthetic(n=1000)
    out = bt.walk_forward(f, [0.0], train=600, test=300)
    assert out.index.equals(f.index[600:])


def test_walk_forward_has_no_lookahead():
    f = _synthetic()
    kwargs = dict(thresholds=[0.0, 1e-4, 2e-4], train=600, test=200)
    base = bt.walk_forward(f, **kwargs)
    for t in (600, 799, 800, 1500):
        for shock in (0.01, -0.01):
            changed = f.copy()
            changed.iloc[t:] = shock
            new = bt.walk_forward(changed, **kwargs)
            cols = ["position", "threshold"]
            pd.testing.assert_frame_equal(new.loc[:f.index[t], cols], base.loc[:f.index[t], cols])


def test_summary_by_hand():
    out = bt.run(_series([0.001] * 4), _series([0, 1, 1, 1]), bt.Costs(10, 5, 2), capital=2.0)
    s = bt.summary(out)
    assert s["round_trips"] == 1 and s["time_in_market"] == 0.75
    assert s["ann_return"] == pytest.approx(s["ann_gross"] - s["ann_cost"])
    assert s["total_return"] == pytest.approx(np.prod(1 + out["net"]) - 1)
