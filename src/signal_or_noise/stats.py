"""Statistical validation: is the backtest edge real or luck?"""
from __future__ import annotations

import numpy as np
from scipy import stats

EULER_GAMMA = 0.5772156649
PRIOR_SD = 0.10 / (3 * 365)  # 10% per year, per 8h period (DECISIONS.md)


def _autocovariance(x: np.ndarray) -> np.ndarray:
    """Biased sample autocovariance at lags 0..n-1, computed with an FFT."""
    x = np.asarray(x, dtype=float) - np.mean(x)
    n = len(x)
    spectrum = np.fft.rfft(x, 2 * n)
    return np.fft.irfft(spectrum * np.conj(spectrum))[:n] / n


def autocorrelation(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Sample autocorrelation at lags 0..max_lag."""
    acov = _autocovariance(x)
    return acov[:max_lag + 1] / acov[0]


def integrated_autocorr_time(x: np.ndarray) -> float:
    """tau = 1 + 2*sum(rho_k), truncated by Geyer's (1992) initial monotone sequence.

    Adjacent lags are summed in pairs; the sum stops at the first non-positive pair and
    pairs are forced to be non-increasing. tau is never below 1.
    """
    if np.ptp(x) == 0:
        return 1.0
    rho = autocorrelation(x, len(x) - 1)
    pairs = rho[:len(rho) // 2 * 2].reshape(-1, 2).sum(axis=1)
    nonpositive = np.flatnonzero(pairs <= 0)
    if len(nonpositive):
        pairs = pairs[:nonpositive[0]]
    pairs = np.minimum.accumulate(pairs)
    return float(max(1.0, 2 * pairs.sum() - 1))


def effective_sample_size(x: np.ndarray) -> float:
    """Number of independent observations carrying about as much information about the mean."""
    return len(x) / integrated_autocorr_time(x)


def optimal_block_length(x: np.ndarray) -> int:
    """Automatic block length for the moving-block bootstrap of the mean.

    Politis & White (2004) with the correction of Patton, Politis & White (2009),
    using the constant for circular / moving blocks. Rounded up to a whole number.
    """
    n = len(x)
    if np.ptp(x) == 0:
        return 1
    k_n = max(5, int(np.ceil(np.sqrt(np.log10(n)))))
    m_max = int(np.ceil(np.sqrt(n))) + k_n
    b_max = int(np.ceil(min(3 * np.sqrt(n), n / 3)))
    acov = _autocovariance(x)
    significant = np.abs(acov[1:m_max + k_n + 1] / acov[0]) >= 2 * np.sqrt(np.log10(n) / n)
    # m_hat: the first lag after which k_n correlations in a row are insignificant
    m_hat = next((m for m in range(m_max + 1) if not significant[m:m + k_n].any()), None)
    if m_hat is None:
        m_hat = int(np.flatnonzero(significant).max()) + 1
    m = min(2 * max(m_hat, 1), m_max)
    lags = np.arange(-m, m + 1)
    window = np.clip(2 * (1 - np.abs(lags) / m), 0, 1)   # flat-top lag window
    r = acov[np.abs(lags)]
    g_hat = np.sum(window * np.abs(lags) * r)
    d_hat = 4 / 3 * np.sum(window * r) ** 2
    b = (2 * g_hat ** 2 / d_hat) ** (1 / 3) * n ** (1 / 3)
    return int(np.ceil(min(max(b, 1), b_max)))


def bootstrap_ci(returns: np.ndarray, stat=np.mean, n_boot: int = 5000, block: int | None = None,
                 alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Moving-block bootstrap percentile CI (blocks keep short-range autocorrelation).

    If `block` is None it is chosen from the data's autocorrelation.
    """
    r = np.asarray(returns, dtype=float)
    n = len(r)
    block = optimal_block_length(r) if block is None else block
    if not 1 <= block <= n:
        raise ValueError("block must be between 1 and the series length")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    offsets = np.arange(block)
    vals = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n - block + 1, n_blocks)
        vals[i] = stat(r[(starts[:, None] + offsets).ravel()[:n]])
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def per_period_sharpe(returns: np.ndarray) -> float:
    r = np.asarray(returns, dtype=float)
    if np.ptp(r) == 0:
        return 0.0
    return float(r.mean() / r.std(ddof=1))


def probabilistic_sharpe(returns: np.ndarray, sr_benchmark: float = 0.0,
                         n_obs: float | None = None) -> float:
    """Probabilistic Sharpe ratio: confidence that the true per-period Sharpe exceeds the
    benchmark, allowing for skew and fat tails. It assumes independent observations; pass
    an effective sample size as `n_obs` to allow roughly for autocorrelation.
    """
    r = np.asarray(returns, dtype=float)
    sr, n = per_period_sharpe(r), len(r) if n_obs is None else n_obs
    skew, kurt = stats.skew(r), stats.kurtosis(r, fisher=False)
    denom = np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    return float(stats.norm.cdf((sr - sr_benchmark) * np.sqrt(n - 1) / denom))


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """Approximate expected best Sharpe among `n_trials` variants that all have no skill."""
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1")
    if n_trials == 1:
        return 0.0  # nothing was selected, so there is no selection bias to remove
    return float(np.sqrt(sr_variance) * (
        (1 - EULER_GAMMA) * stats.norm.ppf(1 - 1 / n_trials)
        + EULER_GAMMA * stats.norm.ppf(1 - 1 / (n_trials * np.e))))


def deflated_sharpe(returns: np.ndarray, n_trials: int, sr_variance: float,
                    n_obs: float | None = None) -> float:
    """Deflated Sharpe ratio (Bailey & Lopez de Prado, 2014).

    n_trials: how many strategy variants were tried. With 1 trial this equals the
        probabilistic Sharpe ratio against zero.
    sr_variance: variance of the per-period Sharpe ratios across those trials.
    """
    return probabilistic_sharpe(returns, expected_max_sharpe(n_trials, sr_variance), n_obs)


def bayesian_mean(returns: np.ndarray, prior_mean: float = 0.0, prior_sd: float = PRIOR_SD,
                  n_eff: float | None = None) -> dict:
    """Normal-normal posterior for the true mean return (known-variance approximation).

    The data count as `n_eff` independent observations (estimated from the autocorrelation
    if not given). A prior centred on zero edge shrinks the estimate towards zero.
    """
    r = np.asarray(returns, dtype=float)
    n_eff = effective_sample_size(r) if n_eff is None else n_eff
    sampling_var = r.var(ddof=1) / n_eff   # variance of the sample mean
    post_var = 1 / (1 / prior_sd ** 2 + 1 / sampling_var)
    post_mean = post_var * (prior_mean / prior_sd ** 2 + r.mean() / sampling_var)
    sd = np.sqrt(post_var)
    return {"mean": float(post_mean), "sd": float(sd), "n_eff": float(n_eff),
            "ci95": (float(post_mean - 1.96 * sd), float(post_mean + 1.96 * sd)),
            "p_positive": float(stats.norm.sf(0, post_mean, sd))}
