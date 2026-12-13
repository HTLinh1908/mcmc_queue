"""Fit theta to one or more datasets and summarise the posterior."""
import numpy as np

from diagnostics import effective_sample_size, split_rhat
from posterior import make_log_posterior
from sampler import metropolis_hastings


def fit(network, datasets, config, rng):
    """datasets: list of (D, 2) snapshot arrays of equal size.

    Returns theta samples (datasets, chains, draws, 2) and acceptance (datasets, chains).
    """
    totals = np.repeat([d.sum(axis=0) for d in datasets], config.chains, axis=0)
    log_posterior = make_log_posterior(network, totals, len(datasets[0]),
                                       config.prior_low, config.prior_high)
    # Spread-out starting points so R-hat is a meaningful check
    start = rng.uniform(np.log(0.1), np.log(5.0), size=(len(totals), 2))
    samples, acceptance = metropolis_hastings(log_posterior, start, config.steps,
                                              config.burn_in, rng)
    shape = (len(datasets), config.chains)
    return np.exp(samples).reshape(*shape, -1, 2), acceptance.reshape(shape)


def summarise(samples, acceptance, true_theta):
    """One row per parameter for a single dataset: samples is (chains, draws, 2)."""
    rows = []
    for i, truth in enumerate(true_theta):
        chains = samples[:, :, i]
        low, high = np.quantile(chains, [0.025, 0.975])
        rows.append({
            "parameter": f"theta{i + 1}",
            "true": truth,
            "mean": chains.mean(),
            "sd": chains.std(ddof=1),
            "ci_low": low,
            "ci_high": high,
            "ci_width": high - low,
            "covers_true": int(low <= truth <= high),
            "rhat": split_rhat(chains),
            "ess": effective_sample_size(chains),
            "acceptance": acceptance.mean(),
        })
    return rows
