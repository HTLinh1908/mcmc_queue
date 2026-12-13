"""Random-walk Metropolis-Hastings that runs many independent chains at once."""
import numpy as np

TARGET_ACCEPTANCE = 0.35
ADAPT_EVERY = 100


def metropolis_hastings(log_target, start, steps, burn_in, rng):
    """start: (chains, dim). Returns samples (chains, steps - burn_in, dim) and acceptance."""
    chains, dim = start.shape
    current, current_log = start.copy(), log_target(start)
    step_size = np.full(chains, 0.2)
    recent = np.zeros(chains)
    accepted = np.zeros(chains)
    samples = np.empty((chains, steps - burn_in, dim))

    for i in range(steps):
        proposal = current + step_size[:, None] * rng.standard_normal((chains, dim))
        proposal_log = log_target(proposal)
        accept = np.log(rng.random(chains)) < proposal_log - current_log
        current[accept] = proposal[accept]
        current_log[accept] = proposal_log[accept]

        if i < burn_in:  # tune the step size, then keep it fixed
            recent += accept
            if (i + 1) % ADAPT_EVERY == 0:
                step_size *= np.exp(recent / ADAPT_EVERY - TARGET_ACCEPTANCE)
                recent[:] = 0
        else:
            accepted += accept
            samples[:, i - burn_in] = current

    return samples, accepted / (steps - burn_in)
