"""Figures for the three experiments."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
NAMES = [r"$\theta_1$", r"$\theta_2$"]

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False,
                     "savefig.dpi": 160})


def save(figure, path):
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def traces(samples, true_theta, burn_in, path):
    figure, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for i, axis in enumerate(axes):
        for c, chain in enumerate(samples[:, :, i]):
            axis.plot(range(burn_in, burn_in + len(chain)), chain, lw=0.4,
                      alpha=0.7, color=COLORS[c], label=f"chain {c + 1}")
        axis.axhline(true_theta[i], color="black", ls="--", lw=1.2, label="true value")
        axis.set_ylabel(NAMES[i])
    axes[0].legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    axes[1].set_xlabel("MH step (after burn-in)")
    save(figure, path)


def posteriors(samples, rows, path):
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for i, (axis, row) in enumerate(zip(axes, rows)):
        axis.hist(samples[:, :, i].ravel(), bins=60, density=True, color=COLORS[0])
        axis.axvline(row["true"], color="black", ls="--", label="true value")
        axis.axvline(row["mean"], color=COLORS[1], lw=2, label="posterior mean")
        axis.axvspan(row["ci_low"], row["ci_high"], color="gray", alpha=0.15,
                     label="95% credible interval")
        axis.set_xlabel(NAMES[i])
        axis.set_yticks([])
    figure.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="upper center")
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    figure.savefig(path)
    plt.close(figure)


def sensitivity(rows, factor, xlabel, path):
    """RMSE and mean credible-interval width against D or K."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for axis, metric, title in zip(axes, ["rmse", "mean_ci_width"],
                                   ["RMSE", "Mean 95% CI width"]):
        for i, name in enumerate(NAMES):
            points = [r for r in rows if r["parameter"] == f"theta{i + 1}"]
            axis.plot([r[factor] for r in points], [r[metric] for r in points],
                      marker="os"[i], ms=7, lw=2, color=COLORS[i], label=name)
        ticks = sorted({r[factor] for r in rows})
        if factor == "D":
            axis.set_xscale("log")
        axis.set_xticks(ticks, [str(t) for t in ticks])
        axis.minorticks_off()
        axis.set_ylim(bottom=0)
        axis.set_title(title)
        axis.set_xlabel(xlabel)
        axis.legend()
    save(figure, path)
