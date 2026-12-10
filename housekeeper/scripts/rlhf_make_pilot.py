"""Generate the pilot of Teach your robot: scenarios, clips (npz + mp4) and the pairs to compare.

    python -m housekeeper.scripts.rlhf_make_pilot                 # all of it (about 15 min)
    python -m housekeeper.scripts.rlhf_make_pilot --pairs-only    # re-select pairs from existing clips

Real simulator clips only. Nothing here creates human labels.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from housekeeper.rlhf.assistants import default_assistants
from housekeeper.rlhf.contract import save_json
from housekeeper.rlhf.pairs import assign_splits, candidate_pairs, load_meta, select_pairs
from housekeeper.rlhf.rollout import run_clip
from housekeeper.rlhf.scenarios import load_scenarios, pilot_scenarios, save_scenarios

HIGH = "models/ppo_curriculum/ppo01/checkpoints/step_301056.zip"
ADAPTED = "models/ppo_curriculum/ppo01_301k_dagger_r4/checkpoints/step_352256.zip"
NAV = "models/nav/dagger_s2_r4/final_model.zip"


def work(args):
    scenario, behaviour_id, set_dir, high, adapted, nav = args
    assistant = next(a for a in default_assistants(high, adapted) if a.id == behaviour_id)
    meta = run_clip(scenario, assistant, Path(set_dir), nav)
    print(f"{scenario.id:22s}{behaviour_id:18s}{meta.trajectory_id}", flush=True)
    return meta.trajectory_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", type=Path, default=Path("data/rlhf/pilot"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--per-scenario", type=int, default=4)
    parser.add_argument("--pairs-only", action="store_true")
    parser.add_argument("--only", nargs="+", help="generate only these behaviour ids, adding them to an existing set")
    parser.add_argument("--high-model", default=HIGH)
    parser.add_argument("--adapted-high-model", default=ADAPTED)
    parser.add_argument("--nav-model", default=NAV)
    args = parser.parse_args()

    if not args.pairs_only:
        if (args.set / "trajectories").exists() and not args.only:
            raise SystemExit(f"{args.set} already has clips: choose another --set (clips are never overwritten)")
        scenarios = pilot_scenarios()
        if not args.only:
            save_scenarios(scenarios, args.set / "scenarios.json")
        ids = args.only or [a.id for a in default_assistants(args.high_model, args.adapted_high_model)]
        jobs = [(s, b, str(args.set), args.high_model, args.adapted_high_model, args.nav_model)
                for s in scenarios for b in ids]
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(work, jobs))

    metas = load_meta(args.set)
    candidates = candidate_pairs(metas)
    chosen = select_pairs(candidates, args.per_scenario)
    assign_splits(chosen)
    save_json(args.set / "pairs_candidates.json", candidates)
    save_json(args.set / "pairs.json", chosen)
    excluded = {}
    for p in candidates:
        excluded[p.exclusion] = excluded.get(p.exclusion, 0) + 1
    print(f"{len(metas)} clips, {len(candidates)} candidate pairs {excluded}, {len(chosen)} selected")
    for dim in sorted({p.dimension for p in chosen}):
        print(f"  {dim:14s}{sum(p.dimension == dim for p in chosen)}")


if __name__ == "__main__":
    main()
