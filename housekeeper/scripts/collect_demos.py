r"""Record expert (A*) demonstrations in the curriculum levels for Behavioral Cloning.

Usage (from the HouseKeeperAI folder, with the .venv activated):
    python -m housekeeper.scripts.collect_demos                       # 200 trajectories, default mix
    python -m housekeeper.scripts.collect_demos --per-level 20 50 50 40 40 --name demos_200
    python -m housekeeper.scripts.collect_demos --per-level 40 100 100 80 80 --name demos_400

--per-level gives the number of episodes of levels 1 2 3 4 5
(1 open space, 2 one obstacle in the way, 3 slalom/wall/cluster,
 4 house tasks with a blocked line or a doorway, 5 the final NavEnv with the person).

Output: data/demos/<name>_<date>/ transitions.npz, episodes.json, meta.json
"""

from __future__ import annotations

import argparse

from housekeeper.rl import demonstrations


def main() -> None:
    default = demonstrations.DEFAULT_EPISODES_PER_LEVEL
    parser = argparse.ArgumentParser(description="Record expert demonstrations")
    parser.add_argument("--per-level", type=int, nargs=5, metavar="N", default=list(default.values()),
                        help=f"episodes of levels 1-5 (default {list(default.values())})")
    parser.add_argument("--name", default="demos")
    parser.add_argument("--no-person", dest="person", action="store_false",
                        help="no person in level 5 (levels 1-4 never have one)")
    args = parser.parse_args()

    per_level = {level: n for level, n in zip(range(1, 6), args.per_level) if n > 0}
    transitions, episodes, seconds = demonstrations.collect(per_level, include_person=args.person)
    meta = {"episodes_per_level": per_level, "include_person": args.person,
            "first_seed": demonstrations.DEMO_FIRST_SEED, "seconds": seconds,
            "episodes": len(episodes), "transitions": int(len(transitions["obs"])),
            "expert_success_rate": sum(e["success"] for e in episodes) / len(episodes),
            "expert_collision_free_rate": sum(e["collisions"] == 0 for e in episodes) / len(episodes)}
    folder = demonstrations.save(args.name, transitions, episodes, meta)
    print(f"{meta['episodes']} episodes, {meta['transitions']} transitions in {seconds:.0f} s -> {folder}")


if __name__ == "__main__":
    main()
