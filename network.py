"""Closed network: two queues plus a think-time stage, shared by K users (BCMP)."""
import numpy as np


def states(users):
    """All (n1, n2) pairs with n1 + n2 <= users; the rest are thinking."""
    return np.array([(n1, n2) for n1 in range(users + 1)
                     for n2 in range(users + 1 - n1)])


class ClosedNetwork:
    def __init__(self, users, think_time):
        self.users = users
        self.states = states(users)
        thinking = users - self.states.sum(axis=1)
        log_factorial = np.cumsum(np.log(np.maximum(np.arange(users + 1), 1)))
        # theta-free part of each state's weight: Z^n0 / n0!
        self._log_think = thinking * np.log(think_time) - log_factorial[thinking]

    def log_weights(self, log_theta):
        """log(theta1^n1 * theta2^n2 * Z^n0 / n0!), shape (batch, states)."""
        return log_theta @ self.states.T + self._log_think

    def log_g(self, log_theta):
        """log of the normalising constant G(theta), one value per row."""
        weights = self.log_weights(log_theta)
        top = weights.max(axis=1, keepdims=True)
        return top[:, 0] + np.log(np.exp(weights - top).sum(axis=1))

    def probabilities(self, theta):
        log_theta = np.log(np.atleast_2d(theta))
        return np.exp(self.log_weights(log_theta) - self.log_g(log_theta))[0]

    def sample(self, theta, snapshots, rng):
        """Draw independent queue-length snapshots (n1, n2)."""
        index = rng.choice(len(self.states), size=snapshots, p=self.probabilities(theta))
        return self.states[index]
