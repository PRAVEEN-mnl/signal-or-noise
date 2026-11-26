"""Statistical validation: is the backtest edge real or luck?"""
from __future__ import annotations

import numpy as np
from scipy import stats

EULER_GAMMA = 0.5772156649


def bootstrap_ci(returns: np.ndarray, stat=np.mean, n_boot: int = 5000, block: int = 21,
                 alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Moving-block bootstrap CI (blocks keep short-range autocorrelation)."""
    r = np.asarray(returns, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(r)
    n_blocks = int(np.ceil(n / block))
    vals = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n - block + 1, n_blocks)
        sample = np.concatenate([r[s:s + block] for s in starts])[:n]
        vals[i] = stat(sample)
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def per_period_sharpe(returns: np.ndarray) -> float:
    r = np.asarray(returns, dtype=float)
    return float(r.mean() / r.std(ddof=1))


def probabilistic_sharpe(returns: np.ndarray, sr_benchmark: float = 0.0) -> float:
    """P(true per-period Sharpe > benchmark), allowing for skew and fat tails."""
    r = np.asarray(returns, dtype=float)
    sr, n = per_period_sharpe(r), len(r)
    skew, kurt = stats.skew(r), stats.kurtosis(r, fisher=False)
    denom = np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    return float(stats.norm.cdf((sr - sr_benchmark) * np.sqrt(n - 1) / denom))


def deflated_sharpe(returns: np.ndarray, n_trials: int, sr_variance: float) -> float:
    """Deflated Sharpe ratio (Bailey & Lopez de Prado, 2014).

    n_trials: how many strategy variants were tried.
    sr_variance: variance of the per-period Sharpe ratios across those trials.
    """
    e = np.e
    sr0 = np.sqrt(sr_variance) * ((1 - EULER_GAMMA) * stats.norm.ppf(1 - 1 / n_trials)
                                  + EULER_GAMMA * stats.norm.ppf(1 - 1 / (n_trials * e)))
    return probabilistic_sharpe(returns, sr_benchmark=sr0)


def bayesian_mean(returns: np.ndarray, prior_mean: float = 0.0, prior_sd: float = 1e-3) -> dict:
    """Normal-normal posterior for the true mean return (known-variance approximation).

    A sceptical prior centred on zero edge shrinks lucky results towards zero.
    """
    r = np.asarray(returns, dtype=float)
    n, s2 = len(r), r.var(ddof=1)
    post_var = 1 / (1 / prior_sd ** 2 + n / s2)
    post_mean = post_var * (prior_mean / prior_sd ** 2 + r.sum() / s2)
    sd = np.sqrt(post_var)
    return {"mean": float(post_mean), "sd": float(sd),
            "ci95": (float(post_mean - 1.96 * sd), float(post_mean + 1.96 * sd)),
            "p_positive": float(1 - stats.norm.cdf(0, post_mean, sd))}
