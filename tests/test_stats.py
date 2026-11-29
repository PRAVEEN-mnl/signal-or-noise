"""Tests for the statistical tools, mostly against cases with known answers."""
import numpy as np
import pytest

from signal_or_noise import stats as st


def _ar1(phi, n=200_000, seed=0):
    e = np.random.default_rng(seed).normal(size=n)
    x = np.empty(n)
    x[0] = e[0]
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


@pytest.mark.parametrize("phi", [0.0, 0.5, 0.9])
def test_autocorr_time_matches_ar1_theory(phi):
    assert st.integrated_autocorr_time(_ar1(phi)) == pytest.approx((1 + phi) / (1 - phi), rel=0.1)


def test_effective_sample_size_never_exceeds_n():
    x = _ar1(-0.5, n=5000)
    assert st.effective_sample_size(x) == len(x)


def test_block_length_grows_with_autocorrelation():
    lengths = [st.optimal_block_length(_ar1(phi, n=5000)) for phi in (0.0, 0.5, 0.9)]
    assert lengths == sorted(lengths) and lengths[0] < 5 < lengths[2]


def test_constant_series_is_handled():
    zeros = np.zeros(100)
    assert st.optimal_block_length(zeros) == 1
    assert st.effective_sample_size(zeros) == 100
    assert st.per_period_sharpe(zeros) == 0
    assert st.bootstrap_ci(zeros, n_boot=10) == (0.0, 0.0)


def test_deflated_sharpe_with_one_trial_equals_probabilistic():
    r = np.random.default_rng(3).normal(3e-5, 1e-3, 2000)
    dsr = st.deflated_sharpe(r, n_trials=1, sr_variance=np.nan)
    assert dsr == st.probabilistic_sharpe(r)


def test_deflated_sharpe_rejects_zero_trials():
    with pytest.raises(ValueError):
        st.deflated_sharpe(np.arange(10.0), n_trials=0, sr_variance=1.0)


def test_expected_max_sharpe_matches_simulation():
    draws = np.random.default_rng(4).normal(size=(100_000, 24))
    assert st.expected_max_sharpe(24, 1.0) == pytest.approx(draws.max(axis=1).mean(), rel=0.03)


def test_autocorrelation_widens_the_posterior():
    x = _ar1(0.9, n=5000)
    honest, naive = st.bayesian_mean(x, prior_sd=10), st.bayesian_mean(x, prior_sd=10, n_eff=len(x))
    assert honest["sd"] > 3 * naive["sd"]


def test_bayesian_posterior_by_hand():
    r = np.array([1.0, 3.0])          # mean 2, variance 2, so var(mean) = 1 with n_eff = 2
    post = st.bayesian_mean(r, prior_sd=1.0, n_eff=2)
    assert post["mean"] == pytest.approx(1.0) and post["sd"] == pytest.approx(np.sqrt(0.5))
