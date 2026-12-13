"""Log-posterior of phi = log(theta) with a uniform prior on theta."""
import numpy as np


def make_log_posterior(network, totals, snapshots, low, high):
    """totals: (batch, 2) array holding s_i, the summed queue lengths."""
    def log_posterior(log_theta):
        inside = np.all((log_theta >= np.log(low)) & (log_theta <= np.log(high)), axis=1)
        log_likelihood = (totals * log_theta).sum(axis=1) - snapshots * network.log_g(log_theta)
        # Sampling phi instead of theta needs the Jacobian: + phi1 + phi2
        return np.where(inside, log_likelihood + log_theta.sum(axis=1), -np.inf)

    return log_posterior
