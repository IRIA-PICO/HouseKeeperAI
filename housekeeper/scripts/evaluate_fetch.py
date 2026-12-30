r"""Measure the object missions with the trained navigation.

    python -m housekeeper.scripts.evaluate_fetch run --scenario normal --seeds 0 30 --out results/fetch/eval/normal.csv
    python -m housekeeper.scripts.evaluate_fetch summary results/fetch/eval/*.csv

Scenarios (one request per episode, the object changes with the seed, places and obstacles are random):
    normal       the person lives normally: rests, walks, does things, asks for help. No falls
    moved        the same, and the person is sent to the farthest spot while the robot is bringing the object
    fall_sight   the person falls 5 to 40 s after asking; the robot only knows if it sees it (the safety shield rule)
    fall_known   the same falls, but the robot is told at once (as with a fall-detection wristband)
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np

from housekeeper.envs.person import SPOTS, PersonConfig
from housekeeper.fetch.missions import MissionState
from housekeeper.fetch.objects import ObjectId
from housekeeper.fetch.sim import NAV_MODEL, FetchConfig, FetchSim

SEED_BASE = 8_000_000      # not used by any other experiment (40000+ stays reserved for the final test)
SCENARIOS = ("normal", "moved", "fall_sight", "fall_known")
MAX_EPISODE_S = 260.0
NO_FALLS = PersonConfig(fall_rate_walking=0.0, fall_rate_standing=0.0)


def run_episode(sim: FetchSim, scenario: str, index: int) -> dict:
    seed = SEED_BASE + index
    sim.reset(seed)
    object_id = list(ObjectId)[index % len(ObjectId)]
    fall_at = np.random.default_rng([seed, 1]).uniform(5.0, 40.0) if scenario.startswith("fall") else np.inf
    person_hits = 0
    sim.request_object(object_id)
    request = sim.manager.queue[0]
    asked, moved, fallen = sim.time, False, False
    while sim.time - asked < MAX_EPISODE_S:
        manager = sim.manager
        if scenario == "moved" and not moved and manager.state == MissionState.GO_TO_PERSON and manager.state_time > 3:
            x, y = sim.world.person.position
            moved = sim.send_person_to(max(SPOTS, key=lambda s: np.hypot(s.x - x, s.y - y)).name)
        if not fallen and sim.time - asked >= fall_at and request.finished is None:
            sim.make_person_fall()
            fallen = True
        sim.env._events["collision_with_person"] = False
        sim.tick()
        person_hits += sim.env._events["collision_with_person"]
        if request.finished is not None and not sim.world.person.is_fallen:
            break
    fall = sim.falls[0] if sim.falls else {}

    def since_fall(key):
        return round(fall[key] - fall["started"], 1) if fall.get(key) is not None else ""

    return {"scenario": scenario, "seed": seed, "object": object_id.name, "place": sim.layout[object_id].name,
            "status": request.status.value, "failure": request.failure or "",
            "delivery_s": round(request.finished - asked, 1) if request.status.value == "COMPLETED" else "",
            "metres": round(sim.metres, 1), "collisions": sim.collisions, "touching_person_s": round(person_hits * 0.1, 1),
            "person_moved": int(moved), "fell": int(fallen), "fell_in": fall.get("mission_state", ""),
            "detected_s": since_fall("detected"), "reported_s": since_fall("reported"),
            "interruptions": request.interruptions, "interrupted_s": round(request.interrupted_s, 1)}


def summarize(rows: list[dict]) -> dict:
    def numbers(key, group):
        return [float(r[key]) for r in group if r[key] not in ("", None)]

    def mean(values):
        return round(float(np.mean(values)), 1) if values else None

    table = {}
    for scenario in SCENARIOS:
        group = [r for r in rows if r["scenario"] == scenario]
        if not group:
            continue
        times, falls = numbers("delivery_s", group), [r for r in group if int(r["fell"])]
        table[scenario] = {
            "episodes": len(group), "delivered": len(times), "delivered_pct": round(100 * len(times) / len(group), 1),
            "delivery_s_mean": mean(times), "delivery_s_max": max(times, default=None),
            "metres_mean": mean(numbers("metres", group)),
            "collisions": int(sum(numbers("collisions", group))),
            "episodes_with_collision": sum(float(r["collisions"]) > 0 for r in group),
            "touching_person_s": round(sum(numbers("touching_person_s", group)), 1),
        }
        if falls:
            table[scenario] |= {
                "falls": len(falls), "falls_reported": len(numbers("reported_s", falls)),
                "fall_to_alert_s_mean": mean(numbers("reported_s", falls)),
                "missions_interrupted": sum(int(r["interruptions"]) > 0 for r in falls),
                "delivered_after_interruption": sum(int(r["interruptions"]) > 0 and r["status"] == "COMPLETED"
                                                    for r in falls)}
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--scenario", choices=SCENARIOS, required=True)
    run.add_argument("--seeds", nargs=2, type=int, default=(0, 30), metavar=("FROM", "TO"))
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--nav-model", default=NAV_MODEL)
    commands.add_parser("summary").add_argument("files", nargs="+")
    args = parser.parse_args()

    if args.command == "summary":
        rows = []
        for path in sorted(p for pattern in args.files for p in glob.glob(pattern)):
            with open(path, newline="", encoding="utf-8") as file:
                rows += list(csv.DictReader(file))
        print(json.dumps(summarize(rows), indent=1))
        return
    from housekeeper.rl.nav_model import load_nav_controller
    detection = "known" if args.scenario == "fall_known" else "sight"
    sim = FetchSim(load_nav_controller(args.nav_model), FetchConfig(fall_detection=detection), NO_FALLS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as file:
        writer = None
        for index in range(*args.seeds):
            row = run_episode(sim, args.scenario, index)
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            file.flush()
    print(f"{args.out}: {args.seeds[1] - args.seeds[0]} episodes")


if __name__ == "__main__":
    main()
