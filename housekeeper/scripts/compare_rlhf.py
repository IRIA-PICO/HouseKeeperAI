"""Compare fine-tuned RLHF policies with the base PPO on the PbRL validation seeds (51000-51199), without shield.

    python -m housekeeper.scripts.compare_rlhf --tag prelim --model base=models/ppo_curriculum/ppo01/checkpoints/step_301056.zip
        --model companion=models/rlhf_ppo/<run>/latest.zip

The first --model is the reference. Every model runs the same episodes with the same frozen navigation, so the
differences are paired: 95 % intervals come from resampling whole episodes. They cover the variation between episodes,
NOT the variation between training seeds. All metrics are facts (assist_evaluation), not the reward used in training.

Output: results/pbrl/comparison/<tag>/ with <model>_{summary,episodes}.json, comparison.json and comparison.md
evaluate_assist refuses every seed above 40000; this script accepts only the validation seeds and nothing else.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from housekeeper.pbrl.seeds import PBRL_VALIDATION, assert_not_final_test
from housekeeper.rl.assist_evaluation import (evaluate_parallel, format_summary, make_pool, save_results, sha256,
                                              summarize)
from housekeeper.scripts.pbrl_check_reward import NAV

# name: (label, numerator keys, denominator keys or None = per episode)
METRICS = {
    "help_rate": ("Requests attended (%)", ("help_delivered",), ("help_delivered", "help_ignored", "help_pending")),
    "fall_rate": ("Falls alerted (%)", ("falls_alerted",), ("falls_alerted", "falls_ignored", "falls_pending")),
    "distance": ("Mean distance to person (m)", ("mean_distance_to_person",), None),
    "accompanying": ("Time accompanying (s/ep)", ("time_accompanying",), None),
    "interruptions": ("Interruptions (/ep)", ("interruptions",), None),
    "initiative": ("Initiative decisions (/ep)", ("initiative",), None),
    "personal_space": ("Time closer than 0.8 m (s/ep)", ("time_in_personal_space",), None),
    "unwanted_offers": ("Unwanted offers (/ep)", ("unwanted_offers",), None),
    "false_alarms": ("False alarms (/ep)", ("false_alarms",), None),
    "collisions": ("Collisions (/ep)", ("collisions",), None),
    "person_collisions": ("Decisions touching the person (/ep)", ("person_collision_steps",), None),
}


def metric(episodes: list[dict], name: str, samples: np.ndarray) -> np.ndarray:
    """Value of the metric for each row of episode indices."""
    label, top, bottom = METRICS[name]
    num = np.array([sum(e[k] for k in top) for e in episodes], float)[samples].sum(axis=1)
    den = (np.array([sum(e[k] for k in bottom) for e in episodes], float)[samples].sum(axis=1) if bottom
           else samples.shape[1])
    return num / den * (100 if label.endswith("(%)") else 1)


def compare(results: dict[str, list[dict]], resamples: int = 5000) -> dict:
    names = list(results)
    n = len(results[names[0]])
    if any([e["seed"] for e in r] != [e["seed"] for e in results[names[0]]] for r in results.values()):
        raise ValueError("the models were not evaluated on the same episodes")
    everything = np.arange(n)[None, :]
    samples = np.random.default_rng(0).integers(0, n, (resamples, n))
    table = {}
    for m in METRICS:
        reference = metric(results[names[0]], m, samples)
        point = {k: float(metric(r, m, everything)[0]) for k, r in results.items()}
        table[m] = {"value": point, "difference": {}}
        for k in names[1:]:
            low, high = np.nanpercentile(metric(results[k], m, samples) - reference, [2.5, 97.5])
            table[m]["difference"][k] = [point[k] - point[names[0]], float(low), float(high)]
    return table


def to_markdown(table: dict, names: list[str], episodes: int) -> str:
    lines = [f"{episodes} paired episodes. In brackets: difference with {names[0]} and its 95 % interval; "
             "* = the interval excludes 0.", "",
             "| Metric | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for m, row in table.items():
        cells = [f"{row['value'][names[0]]:.2f}"]
        for k in names[1:]:
            d, low, high = row["difference"][k]
            cells.append(f"{row['value'][k]:.2f} ({d:+.2f} [{low:+.2f}, {high:+.2f}]{'*' if low > 0 or high < 0 else ''})")
        lines.append(f"| {METRICS[m][0]} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", required=True)
    parser.add_argument("--model", action="append", required=True, metavar="LABEL=ZIP")
    parser.add_argument("--first-seed", type=int, default=PBRL_VALIDATION.start)
    parser.add_argument("--episodes", type=int, default=len(PBRL_VALIDATION))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    seeds = range(args.first_seed, args.first_seed + args.episodes)
    assert_not_final_test(seeds)
    if args.episodes < 1 or seeds[0] not in PBRL_VALIDATION or seeds[-1] not in PBRL_VALIDATION:
        parser.error(f"only the validation seeds {PBRL_VALIDATION.start}-{PBRL_VALIDATION.stop - 1} are accepted")
    models = dict(item.partition("=")[::2] for item in args.model)
    if len(models) != len(args.model) or not all(Path(p).is_file() for p in models.values()):
        parser.error("every --model must be LABEL=ZIP, with different labels and existing files")
    folder = Path("results/pbrl/comparison") / args.tag
    if folder.exists():
        parser.error(f"{folder} already exists: choose another --tag")

    results, t0 = {}, time.time()
    with make_pool(args.workers) as pool:
        for label, path in models.items():
            results[label], info = evaluate_parallel(path, NAV, seeds, pool)
            summary = summarize(results[label])
            save_results(folder, label, results[label], summary,
                         {"model_path": path, "model_sha256": sha256(path), "nav_path": NAV, "nav_sha256": sha256(NAV),
                          "controller": info, "first_seed": args.first_seed, "episodes": args.episodes})
            print(format_summary(label, summary), f"\n  ({time.time() - t0:.0f} s)", flush=True)
    table = compare(results)
    (folder / "comparison.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    text = to_markdown(table, list(models), args.episodes)
    (folder / "comparison.md").write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
