r"""Teach the robot what to do first (Double DQN on the fast simulator of fetch/tasks.py). About 10 minutes per seed.

    python -m housekeeper.scripts.train_scheduler --seed 0
    python -m housekeeper.scripts.train_scheduler --seed 0 --person B     # somebody with other habits

It does not touch the navigation or the assistive PPO: this network is new and only orders the tasks.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from housekeeper.fetch.dqn import train
from housekeeper.fetch.tasks import TaskConfig, make_houses

# Houses (seeds of the obstacles) of each phase, never shared. 40000+ stays reserved for the final test.
TRAIN_HOUSES, VALIDATION_HOUSES, TEST_HOUSES = (range(9_000_000, 9_000_060), range(9_100_000, 9_100_020),
                                                range(9_200_000, 9_200_040))


def model_path(person: str, seed: int, ahead: bool = False) -> Path:
    return Path("models/scheduler") / ("ahead" if ahead else "") / f"dqn_{person}_s{seed}.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--person", choices=("A", "B"), default="A")
    parser.add_argument("--decisions", type=int, default=500_000)
    parser.add_argument("--ahead", action="store_true", help="experiment: it may fetch one thing before it is asked for")
    args = parser.parse_args()
    torch.set_num_threads(1)
    policy, curve = train(make_houses(TRAIN_HOUSES), args.seed, args.decisions, TaskConfig(person=args.person, get_ahead=args.ahead),
                          make_houses(VALIDATION_HOUSES), log=lambda text: print(text, flush=True))
    path = model_path(args.person, args.seed, args.ahead)
    policy.save(path)
    out = Path("results/fetch/scheduler") / ("ahead" if args.ahead else "") / f"curve_{args.person}_s{args.seed}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(curve[0]))
        writer.writeheader()
        writer.writerows(curve)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
