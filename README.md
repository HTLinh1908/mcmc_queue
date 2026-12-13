# Bayesian Inference for a Closed Queueing Network via Metropolis–Hastings

Estimating the service parameters of a closed BCMP queueing network from
snapshots of its queue lengths, using random-walk Metropolis–Hastings.

MATH305 Stochastic Calculus — final project.

## The model

A closed network holds a fixed population of `K` users circulating between two
single-server queues and a think-time (infinite-server) stage with mean `Z`.
A state is the pair `(n1, n2)` of queue lengths; the remaining
`n0 = K - n1 - n2` users are thinking.

Such a network has a product-form stationary distribution:

```
pi(n1, n2) = theta1^n1 * theta2^n2 * Z^n0 / n0! / G(theta)
```

where `theta_j` is the relative service demand at queue `j` and `G(theta)` is
the normalising constant summing the numerator over all states with
`n1 + n2 <= K`. Because the state space is small, `G(theta)` is computed
exactly by enumeration (in log space, via log-sum-exp), so no simulation of the
queueing dynamics is needed inside the sampler.

## The inference problem

Given `D` independent snapshots of the queue lengths, the likelihood depends on
the data only through the sufficient statistics `s_j = sum_i n_ji`:

```
L(theta) = theta1^s1 * theta2^s2 / G(theta)^D
```

The prior is uniform on `[0.01, 10]^2`. Sampling happens on `phi = log(theta)`
so the chain moves on an unconstrained space; the log-posterior therefore
carries the Jacobian term `phi1 + phi2`.

## The sampler

Random-walk Metropolis–Hastings with a Gaussian proposal, vectorised so that
all chains (and, in the replication experiments, all datasets) advance in
lockstep as a single batched array operation.

- 4 chains, 20,000 steps, 5,000 discarded as burn-in
- Per-chain step size adapted during burn-in only, targeting 35% acceptance,
  then held fixed so the sampled portion is a valid Markov chain
- Over-dispersed starting points, drawn uniformly from `log(0.1)` to `log(5)`,
  so that R-hat is a meaningful convergence check

Convergence is assessed with split R-hat and an autocorrelation-based effective
sample size (Geyer's initial positive sequence, computed by FFT).

## Experiments

| | Question | Setting |
|---|---|---|
| **E1** | Does the posterior recover the true parameters? | `K = 2`, `D = 1000`, single dataset |
| **E2** | How does accuracy scale with the number of snapshots? | `D` in {200, 500, 1000, 5000}, 20 replications each |
| **E3** | How does accuracy scale with the user population? | `K` in {2, 5, 10, 20}, 20 replications each |

E2 and E3 report bias, RMSE, mean 95% credible-interval width, and coverage of
the true value across replications.

True parameters are `theta = (0.5, 1.0)` with `Z = 1.0`. Everything is seeded
(`seed = 2026`), so the committed results reproduce exactly.

## Running it

```bash
pip install -r requirements.txt
python run_experiments.py
```

The script prints a summary table for each experiment and writes all figures
and tables to `results/` (about 3.5 MB, overwriting what is committed).
Expect a few minutes of runtime, dominated by E2 and E3.

## Layout

| File | Contents |
|---|---|
| `config.py` | Every experiment setting, in one frozen dataclass |
| `network.py` | State space, product-form weights, `G(theta)`, snapshot sampling |
| `posterior.py` | Log-posterior of `phi = log(theta)` |
| `sampler.py` | Batched random-walk Metropolis–Hastings with burn-in adaptation |
| `diagnostics.py` | Split R-hat and effective sample size |
| `estimation.py` | Fit one or many datasets, summarise the posterior |
| `plotting.py` | Trace, posterior, and sensitivity figures |
| `run_experiments.py` | Driver for E1–E3 |

## Results

Committed under `results/`:

- `config.json` — the exact settings used for the committed run
- `synthetic_snapshots.csv`, `mcmc_samples.csv` — E1 data and raw draws
- `e1_summary.csv`, `e1_traces.png`, `e1_posterior.png` — E1
- `e2_summary.csv`, `e2_replications.csv`, `e2_D.png` — E2
- `e3_summary.csv`, `e3_replications.csv`, `e3_K.png` — E3

In the committed E1 run the chains mix well (R-hat ≈ 1.001, ESS ≈ 5,400 and
6,300 out of 60,000 draws, acceptance 0.365) and the 95% credible intervals
cover the true `theta1 = 0.5` and `theta2 = 1.0`.

## Requirements

Python 3.10+ (the code uses `tuple[float, float]` annotations), NumPy, and
Matplotlib.
