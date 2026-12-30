r"""Is it worth learning what to do first? The trained DQN against rules written by hand.

    python -m housekeeper.scripts.evaluate_scheduler fast                       # 500 episodes per policy, ~1 min
    python -m housekeeper.scripts.evaluate_scheduler house --policies dqn priority --seeds 0 30 --out FILE.csv
    python -m housekeeper.scripts.evaluate_scheduler summary FILES.csv          # the MuJoCo results

fast    the simulator of times and distances, in houses never used for training
house   the MuJoCo house with the trained navigation: the policy is used as it is, without more training
Every policy meets the same people asking for the same things, so the differences are paired.

cost_per_min  weighted seconds of waiting per minute (help counts 3, water 1.5, the rest 1), plus the time near a
              person who asked for nothing (0.25) and 1 for each thing touched without being asked. The smaller, the better.
"""

from __future__ import annotations

import argparse
import csv
import glob
from pathlib import Path

import numpy as np
import torch

from housekeeper.envs.person import PersonConfig
from housekeeper.fetch.brain import BrainSim
from housekeeper.fetch.dqn import LearnedPolicy
from housekeeper.fetch.sim import NAV_MODEL, FetchConfig
from housekeeper.fetch.tasks import AHEAD_RULES, RULES, TaskConfig, evaluate, make_houses
from housekeeper.scripts.train_scheduler import TEST_HOUSES, model_path

OUT = Path("results/fetch/scheduler")
SEED_BASE = 8_600_000
KINDS = ("water", "remote", "book", "help", "company")
NEAR = 2.0          # m
PERSON = PersonConfig(fall_rate_walking=0.0, fall_rate_standing=0.0, help_rate_while_walking=0.0,
                      p_help_after_rest=0.0, p_help_after_activity=0.0, resting_duration=(50.0, 130.0),
                      activity_duration=(50.0, 130.0), help_duration=(900.0, 901.0))


def get_policy(name: str, person: str = "A", ahead: bool = False):
    """A rule, "dqn" (seed 0), "dqn_s1"..."""
    if name in RULES | AHEAD_RULES:
        return (RULES | AHEAD_RULES)[name]
    return LearnedPolicy.load(model_path(person, int(name.rpartition("_s")[2]) if "_s" in name else 0, ahead))


def interval(values) -> tuple[float, float]:
    """Mean and half width of its 95 % interval."""
    values = np.asarray(values, float)
    return float(values.mean()), float(1.96 * values.std(ddof=1) / np.sqrt(len(values)))


def table(results: dict[str, list[dict]], reference: str) -> None:
    base = np.array([float(r["cost_per_min"]) for r in results[reference]])
    print(f"{'policy':<20}{'cost/min':>16}{'vs ' + reference:>20}{'served':>8}{'near %':>8}   mean wait (s): "
          + " ".join(f"{k:>7}" for k in KINDS))
    for name, rows in results.items():
        cost = np.array([float(r["cost_per_min"]) for r in rows])
        (mean, half), (gap, gap_half) = interval(cost), interval(cost - base)
        change = "" if name == reference else f"{100 * gap / base.mean():+.0f} % ±{100 * gap_half / base.mean():.0f}"
        waits = " ".join(f"{np.mean([float(r['wait_' + k]) for r in rows]):7.1f}" for k in KINDS)
        print(f"{name:<20}{mean:>9.1f} ±{half:>4.1f}{change:>20}{np.mean([float(r['served']) for r in rows]):>8.1f}"
              f"{np.mean([float(r['near_pct']) for r in rows]):>8.1f}{'':>18}{waits}")


def save(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fast(args) -> None:
    houses = make_houses(TEST_HOUSES)
    for person in ("A", "B"):
        learned = {f"dqn_{q}_s{s}": LearnedPolicy.load(model_path(q, s, args.ahead)) for q in ("A", "B") for s in range(3)
                   if model_path(q, s, args.ahead).exists() and (person == "A" and q == "A" or s == 0)}
        results = {name: evaluate(policy, houses, range(50_000, 50_000 + args.episodes), TaskConfig(person=person, get_ahead=args.ahead))
                   for name, policy in (RULES | (AHEAD_RULES if args.ahead else {}) | learned).items()}
        print(f"\nPerson {person}, {args.episodes} episodes of 10 minutes in {len(houses)} new houses")
        table(results, "priority")
        save(OUT / ("ahead" if args.ahead else "") / f"fast_{person}.csv", [{"policy": n, **r} for n, rows in results.items() for r in rows])


def house_episode(sim: BrainSim, seed: int, seconds: float) -> dict:
    sim.reset(seed)
    weights = np.array(sim.tasks.weights)
    waited, asked, near, before = np.zeros(5), np.zeros(5), 0.0, set()
    served = 0
    while sim.time - sim.start_time < seconds:
        time = sim.time
        sim.tick()
        now, dt = set(sim.open_kinds()), sim.time - time
        for k in now:
            waited[k] += dt
        asked[list(now - before)] += 1
        served += len(before - now)
        near += dt * (not now and sim.world.robot_person_distance() < NEAR)
        before = now
    total = sim.time - sim.start_time
    return {"seed": seed, "cost_per_min": float((weights @ waited + sim.tasks.intrusion * near
                                                + sim.tasks.handling * sim.manager.handled) / total * 60.0),
            "served": served, "near_pct": 100.0 * near / total, "collisions": sim.collisions,
            "metres": round(sim.metres, 1), **{f"wait_{k}": waited[i] / max(asked[i], 1) for i, k in enumerate(KINDS)}}


def house(args) -> None:
    from housekeeper.rl.nav_model import load_nav_controller
    controller, rows = load_nav_controller(args.nav_model), []
    sim = BrainSim(None, controller, FetchConfig(auto_requests=True), PERSON,
                   tasks=TaskConfig(get_ahead=args.ahead))
    for index in range(*args.seeds):
        for name in args.policies:
            sim.policy = get_policy(name, ahead=args.ahead)
            rows.append({"policy": name, **house_episode(sim, SEED_BASE + index, args.seconds)})
        save(args.out, rows)
    sim.close()


def summary(args) -> None:
    results: dict[str, dict] = {}
    for path in sorted(p for pattern in args.files for p in glob.glob(pattern)):
        with open(path, newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                results.setdefault(row["policy"], {})[row["seed"]] = row
    common = sorted(set.intersection(*(set(rows) for rows in results.values())))
    print(f"MuJoCo house, {len(common)} episodes per policy")
    table({name: [rows[s] for s in common] for name, rows in results.items()}, "priority")
    for name, rows in results.items():
        print(f"{name:<20} collisions {sum(int(rows[s]['collisions']) for s in common)}"
              f"   metres per episode {np.mean([float(rows[s]['metres']) for s in common]):.0f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fast").add_argument("--episodes", type=int, default=500)
    run = commands.add_parser("house")
    run.add_argument("--policies", nargs="+", default=["priority", "planner", "planner_wait", "dqn"])
    run.add_argument("--seeds", nargs=2, type=int, default=(0, 30), metavar=("FROM", "TO"))
    run.add_argument("--seconds", type=float, default=300.0)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--nav-model", default=NAV_MODEL)
    commands.add_parser("summary").add_argument("files", nargs="+")
    parser.add_argument("--ahead", action="store_true", help="the experiment in which it may get ahead (before the command)")
    args = parser.parse_args()
    torch.set_num_threads(1)
    {"fast": fast, "house": house, "summary": summary}[args.command](args)


if __name__ == "__main__":
    main()
