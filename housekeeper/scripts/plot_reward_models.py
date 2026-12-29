"""Figures of the trained reward models, from the report_<profile>.json files (numpy + matplotlib, no torch).

    python -m housekeeper.scripts.plot_reward_models models/rlhf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.edgecolor": GRID, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.axisbelow": True, "axes.titlesize": 11, "axes.titlelocation": "left"})


def _title(fig, report, text):
    note = "\nSIMULATED VOTES, NOT RLHF" if report["synthetic"] else \
        ("\npreliminary: few votes" if report["status"] == "preliminary" else "")
    fig.suptitle(f"{report['profile'].capitalize()}: {text}{note}", x=0.01, ha="left", fontsize=12, weight="bold")


def metrics(report, path):
    """Accuracy per split with its 95 % interval: learned models against the hand-written profile."""
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    series = [("Linear", report["models"]["linear"], BLUE), ("MLP", report["models"]["mlp"], ORANGE),
              ("Manual profile", report["manual_profile"], AQUA)]
    for k, (name, scores, color) in enumerate(series):
        for i, split in enumerate(("train", "val", "test")):
            s = scores[split]
            if not s.get("decisive"):
                continue
            x, y, (low, high) = i + (k - 1) * 0.2, 100 * s["accuracy"], s["accuracy_ci95"]
            ax.plot([x, x], [100 * low, 100 * high], color=color, lw=2, zorder=2)
            ax.scatter([x], [y], s=70, color=color, edgecolor="white", lw=2, zorder=3, label=name if i == 0 else None)
            ax.annotate(f"{y:.0f}", (x, y), xytext=(8, 0), textcoords="offset points", va="center")
    ax.axhline(50, color=SOFT, lw=1, ls="--")
    ax.annotate("guessing", (-0.45, 50), xytext=(4, 4), textcoords="offset points", ha="left", color=SOFT)
    labels = [f"{s}\n{report['models']['linear'][s].get('decisive', 0)} votes" for s in ("train", "val", "test")]
    ax.set(xticks=range(3), xticklabels=labels, ylim=(0, 104), xlim=(-0.45, 2.55), ylabel="Votes predicted (%)")
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, loc="lower left", ncols=3)
    _title(fig, report, "votes predicted correctly (bars: 95 % interval)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def weights(report, path):
    items = sorted(((k, v) for k, v in report["linear_weights"].items() if abs(v) > 1e-6), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(items) + 1.2), layout="constrained")
    ax.barh([k for k, _ in items], [v for _, v in items], color=[BLUE if v > 0 else ORANGE for _, v in items], height=0.6)
    ax.axvline(0, color=SOFT, lw=1)
    ax.set_xlabel("Weight per standard deviation (right: people like it, left: they dislike it)")
    ax.grid(axis="x", color=GRID)
    ax.tick_params(length=0)
    _title(fig, report, "what the linear model learned")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def curves(report, path):
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for i, curve in enumerate(report["models"]["mlp"]["curves"]):
        epochs = range(1, len(curve) + 1)
        ax.plot(epochs, [c[0] for c in curve], color=BLUE, lw=1.5, alpha=0.7, label="train" if i == 0 else None)
        ax.plot(epochs, [c[1] for c in curve], color=ORANGE, lw=1.5, alpha=0.7, label="validation" if i == 0 else None)
    ax.axhline(report["guessing_log_loss"], color=SOFT, lw=1, ls="--", label="guessing")
    ax.set(xlabel="Epoch", ylabel="Log-loss per vote")
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False)
    _title(fig, report, "MLP training, one line per seed")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def pairs(report, path):
    fig, ax = plt.subplots(figsize=(6, 5.4), layout="constrained")
    ax.plot([0, 100], [0, 100], color=SOFT, lw=1, ls="--")
    for split, color, marker in (("train", BLUE, "o"), ("val", ORANGE, "s"), ("test", AQUA, "^")):
        rows = [p for p in report["pairs"] if p["split"] == split]
        ax.scatter([100 * p["predicted_a"] for p in rows], [100 * p["share_a"] for p in rows], s=60, color=color,
                   marker=marker, edgecolor="white", lw=1, label=f"{split} ({len(rows)} pairs)")
    ax.set(xlabel="Model: probability of preferring clip A (%)", ylabel="Votes for clip A, ties count half (%)",
           xlim=(-4, 104), ylim=(-4, 104))
    ax.grid(color=GRID)
    ax.legend(frameon=False, loc="upper left")
    _title(fig, report, "model against votes")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="the --out folder of train_reward_models")
    folder = parser.parse_args().folder
    reports = sorted(folder.glob("report_*.json"))
    if not reports:
        parser.error(f"no report_*.json in {folder}")
    (folder / "figures").mkdir(exist_ok=True)
    for file in reports:
        report = json.loads(file.read_text(encoding="utf-8"))
        for draw in (metrics, weights, curves, pairs):
            draw(report, folder / "figures" / f"{report['profile']}_{draw.__name__}.png")
    print(f"{4 * len(reports)} figures in {folder / 'figures'}")


if __name__ == "__main__":
    main()
