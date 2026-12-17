import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_experiment(output, runs):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    styles = dict(zip(dict.fromkeys(run["seed"] for run in runs), ("-", "--", "-.", ":")))
    for run in runs:
        name = run["run"]
        color = "tab:blue" if name.startswith("baseline") else "tab:orange"
        with (output / name / "history.csv").open() as stream:
            history = list(csv.DictReader(stream))
        validation = json.loads((output / name / "validation.json").read_text())
        series = [
            (history, "g_loss", "Generator BCE"),
            (history, "d_loss", "Discriminator BCE"),
            (history, "d_fake", "D(fake) before D update"),
            (history, "d_real", "D(real) before D update"),
            (validation, "feature_distance", "MobileNet feature distance ↓"),
            (validation, "effective_classes", "Effective predicted classes"),
        ]
        for axis, (rows, key, title) in zip(axes.flat, series):
            axis.plot([int(row["epoch"]) for row in rows], [float(row[key]) for row in rows],
                      marker="." if rows is validation else None, color=color, linestyle=styles.get(run["seed"], "-"), alpha=0.8, label=name)
            axis.set_title(title)
            axis.set_xlabel("Epoch")
            axis.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=7)
    for axis in (axes[0, 2], axes[1, 0]):
        axis.set_ylim(0, 1)
    fig.savefig(output / "comparison.png", dpi=150)
    plt.close(fig)


def plot_samples(output, runs):
    seed = runs[0]["seed"]
    pair = [run["run"] for run in runs if run["seed"] == seed]
    test = output / "figures" / "test"
    validation = output / "figures" / "validation"

    fig, axes = plt.subplots(1, len(pair) + 1, figsize=(5 * (len(pair) + 1), 5),
                             constrained_layout=True)
    for axis, name in zip(axes, ["real", *pair]):
        axis.imshow(plt.imread(test / f"{name}.png"))
        axis.set_title(name)
        axis.axis("off")
    fig.savefig(output / "test_samples.png", dpi=125)
    plt.close(fig)

    snapshots = {
        name: {int(path.stem.rsplit("_", 1)[-1]): path
               for path in (validation / name).glob("fixed_*.png")}
        for name in pair
    }
    epochs = sorted(snapshots[pair[0]])
    if len(epochs) > 8:
        epochs = [epochs[0], *(epochs[1 + round(i * (len(epochs) - 2) / 6)]
                               for i in range(7))]
    fig, axes = plt.subplots(len(pair), len(epochs), squeeze=False,
                             figsize=(2.6 * len(epochs), 2.8 * len(pair)),
                             constrained_layout=True)
    for row, name in zip(axes, pair):
        for axis, step in zip(row, epochs):
            grid = plt.imread(snapshots[name][step])
            axis.imshow(grid[:grid.shape[0] // 2 + 1])
            axis.set_title(f"{name}, epoch {step}")
            axis.axis("off")
    fig.savefig(output / "fixed_samples.png", dpi=125)
    plt.close(fig)
