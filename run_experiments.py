"""Generate data -> build likelihood -> run MH -> evaluate. Writes to results/."""
import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

import plotting
from config import Config
from estimation import fit, summarise
from network import ClosedNetwork

OUT = Path("results")


def write_csv(name, header, rows):
    with open(OUT / name, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def write_records(name, records):
    write_csv(name, records[0].keys(), [r.values() for r in records])


def parameter_recovery(config):
    rng = np.random.default_rng([config.seed, 1])
    network = ClosedNetwork(config.base_users, config.think_time)
    data = network.sample(config.true_theta, config.base_snapshots, rng)
    samples, acceptance = fit(network, [data], config, rng)
    samples = samples[0]
    rows = summarise(samples, acceptance[0], config.true_theta)

    write_csv("synthetic_snapshots.csv", ["snapshot", "n1", "n2", "n_thinking"],
              [[d, n1, n2, config.base_users - n1 - n2] for d, (n1, n2) in enumerate(data, 1)])
    write_csv("mcmc_samples.csv", ["chain", "step", "theta1", "theta2"],
              [[c, step, *theta] for c, chain in enumerate(samples, 1)
               for step, theta in enumerate(chain, config.burn_in + 1)])
    write_records("e1_summary.csv", rows)
    plotting.traces(samples, config.true_theta, config.burn_in, OUT / "e1_traces.png")
    plotting.posteriors(samples, rows, OUT / "e1_posterior.png")
    return rows


def sensitivity(config, experiment, factor, values):
    """Repeat estimation over independent datasets for each value of D or K."""
    replications, summary = [], []
    for value in values:
        setting = {"K": config.base_users, "D": config.base_snapshots, factor: value}
        rng = np.random.default_rng([config.seed, experiment, value])
        network = ClosedNetwork(setting["K"], config.think_time)
        datasets = [network.sample(config.true_theta, setting["D"], rng)
                    for _ in range(config.replications)]
        samples, acceptance = fit(network, datasets, config, rng)

        rows = [{**setting, "replication": r + 1, **row}
                for r in range(config.replications)
                for row in summarise(samples[r], acceptance[r], config.true_theta)]
        replications += rows

        for parameter in ("theta1", "theta2"):
            group = [r for r in rows if r["parameter"] == parameter]
            column = lambda key: np.array([r[key] for r in group])
            error = column("mean") - column("true")
            summary.append({
                **setting, "parameter": parameter,
                "bias": error.mean(),
                "rmse": np.sqrt((error ** 2).mean()),
                "mean_posterior_sd": column("sd").mean(),
                "mean_ci_width": column("ci_width").mean(),
                "coverage": column("covers_true").mean(),
                "max_rhat": column("rhat").max(),
                "min_ess": column("ess").min(),
            })

    write_records(f"e{experiment}_replications.csv", replications)
    write_records(f"e{experiment}_summary.csv", summary)
    xlabel = {"D": "Number of snapshots D", "K": "Number of users K"}[factor]
    plotting.sensitivity(summary, factor, xlabel, OUT / f"e{experiment}_{factor}.png")
    return summary


def show(title, records, keys):
    print(f"\n{title}\n" + "".join(f"{k:>14}" for k in keys))
    for record in records:
        print("".join(f"{v:>14.4f}" if isinstance(v := record[k], float) else f"{v:>14}"
                      for k in keys))


def main():
    config = Config()
    OUT.mkdir(exist_ok=True)
    (OUT / "config.json").write_text(json.dumps(asdict(config), indent=2))

    show("E1 parameter recovery", parameter_recovery(config),
         ["parameter", "true", "mean", "ci_low", "ci_high", "rhat", "ess", "acceptance"])
    keys = ["parameter", "bias", "rmse", "mean_ci_width", "coverage", "max_rhat", "min_ess"]
    show("E2 sample size", sensitivity(config, 2, "D", config.e2_snapshots), ["D", *keys])
    show("E3 population", sensitivity(config, 3, "K", config.e3_users), ["K", *keys])


if __name__ == "__main__":
    main()
