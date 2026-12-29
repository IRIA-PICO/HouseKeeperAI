"""Clips and pairs for outside participants, from Lucia's scenarios (data/rlhf/assist_v1/scenarios.json).

    python -m housekeeper.scripts.rlhf_make_set --stage simulate   # every behaviour, no video (fast)
    python -m housekeeper.scripts.rlhf_make_set --stage pairs      # choose pairs a person can tell apart
    python -m housekeeper.scripts.rlhf_make_set --stage render     # video of the chosen clips only (slow)

Differences with the pilot (which is never touched): captions and wider camera (see rollout.FollowCamera),
Spanish descriptions, no "slow" behaviours (answering late is an obligation, not a taste) and stricter pairs.
Simulated clips that no pair uses stay in <set>/../_<name>_all, which is not versioned.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from housekeeper.rlhf.assistants import default_assistants
from housekeeper.rlhf.contract import PairRecord, new_id, save_json
from housekeeper.rlhf.pairs import MIN_EVENT_MATCH, contrast, event_match, load_meta, pair_dimension, safety_problem
from housekeeper.rlhf.rollout import run_clip
from housekeeper.rlhf.scenarios import Scenario, load_scenarios, save_scenarios
from housekeeper.scripts.rlhf_make_pilot import HIGH, NAV

SOURCE = Path("data/rlhf/assist_v1/scenarios.json")
BEHAVIOURS = ("s_companion", "s_follow", "s_space", "s_home", "s_proactive", "ppo_301k")
LONG_TAGS, LONG_S = {"far", "change"}, 16     # the robot needs time to arrive / the change comes at 8-9 s
MIN_GAP = 0.6              # m, mean over time of |distance A - distance B|
MIN_OFFER_DIFFERENCE = 2   # unrequested offers of help (they are captioned)
MAX_HELP_DELAY = 2         # s, both robots must help equally soon: otherwise the pair asks about duty

SPOT_ES = {"sofa": "junto al sofá", "armchair": "junto al sillón", "bed": "junto a la cama", "window": "junto a la ventana",
           "kitchen_counter": "en la cocina", "fridge": "en la cocina", "dining_table": "junto a la mesa",
           "bookshelf": "junto a la estantería", "wardrobe": "junto al armario"}
START_ES = {"walk": "La persona camina por la casa.", "solo": "La persona está a lo suyo {spot}.",
            "rest": "La persona descansa {spot}.", "help": "La persona pide ayuda {spot}.",
            "change": "La persona está {spot} y al cabo de un rato cambia de actividad."}

_ASSISTANTS: dict = {}


def participant_scenarios() -> list[Scenario]:
    """Same id, seed and start as Lucia's; only the duration of some and the text change."""
    out = []
    for s in load_scenarios(SOURCE):
        family = s.tags[0]
        out.append(replace(s, duration_s=LONG_S if LONG_TAGS & set(s.tags) else s.duration_s,
                           description=START_ES[family].format(spot=SPOT_ES[s.person_spot])))
    return out


def _start_worker() -> None:
    import torch
    torch.set_num_threads(1)
    _ASSISTANTS.update({a.id: a for a in default_assistants(HIGH)})


def _work(job) -> str:
    scenario, behaviour, folder, trajectory_id, render = job
    run_clip(scenario, _ASSISTANTS[behaviour], Path(folder), NAV, render=render, trajectory_id=trajectory_id,
             captions=True)
    print(f"{scenario.id:34s}{behaviour:14s}{trajectory_id}", flush=True)
    return trajectory_id


def run_jobs(jobs: list, workers: int) -> None:
    with ProcessPoolExecutor(workers, initializer=_start_worker) as pool:
        list(pool.map(_work, jobs))


def help_time(arrays) -> int | None:
    delivered = np.flatnonzero(arrays["info_help_delivered"] > 0)
    return int(delivered[0]) if len(delivered) else None


def judge(a: dict, b: dict, xa, xb) -> tuple[str | None, float]:
    """(why the pair should not be asked or None, how different the two clips look)."""
    gap = float(np.abs(xa["info_distance_to_person"] - xb["info_distance_to_person"]).mean())
    offers = abs(a["summary"]["unwanted_offers"] - b["summary"]["unwanted_offers"])
    problem = safety_problem(a) or safety_problem(b)
    if problem:
        return problem, gap
    if event_match(a, b) < MIN_EVENT_MATCH:
        return "different human events", gap
    ta, tb = help_time(xa), help_time(xb)
    if (ta is None) != (tb is None) or (ta is not None and abs(ta - tb) > MAX_HELP_DELAY):
        return "help delivered at different times", gap
    if gap < MIN_GAP and offers < MIN_OFFER_DIFFERENCE:
        return "no visible difference", gap
    return None, gap


def choose(records: list[tuple[PairRecord, float]], per_scenario: int) -> list[PairRecord]:
    """Per scenario: the least used pairs of behaviours first, then the most different ones."""
    used, chosen = Counter(), []
    by_scenario = defaultdict(list)
    for p, gap, behaviours in records:
        by_scenario[p.scenario_id].append((p, gap, behaviours))
    for _, rows in sorted(by_scenario.items(), key=lambda kv: len(kv[1])):
        for _ in range(min(per_scenario, len(rows))):
            best = min(rows, key=lambda r: (used[r[2]], -r[1]))
            rows.remove(best)
            used[best[2]] += 1
            chosen.append(best[0])
    return chosen


def assign_splits_by_family(pairs: list[PairRecord], family: dict[str, str], seed: int = 0) -> None:
    """One scenario of each family for test, one for validation when at least 3 remain usable, the rest train."""
    rng, part = random.Random(seed), {}
    groups = defaultdict(list)
    for s in sorted({p.scenario_id for p in pairs}):
        groups[family[s]].append(s)
    for scenarios in groups.values():
        rng.shuffle(scenarios)
        for i, s in enumerate(scenarios):
            part[s] = "test" if i == 0 and len(scenarios) > 1 else "val" if i == 1 and len(scenarios) > 2 else "train"
    for p in pairs:
        p.split = part[p.scenario_id]


def make_pairs(all_dir: Path, set_dir: Path, scenarios: list[Scenario], per_scenario: int) -> None:
    metas = load_meta(all_dir)
    arrays = {m["trajectory_id"]: np.load(all_dir / "trajectories" / f"{m['trajectory_id']}.npz") for m in metas}
    by_scenario = defaultdict(list)
    for m in metas:
        by_scenario[m["scenario_id"]].append(m)
    candidates, usable = [], []
    for scenario, clips in sorted(by_scenario.items()):
        for a, b in itertools.combinations(sorted(clips, key=lambda m: m["behaviour_id"]), 2):
            exclusion, gap = judge(a, b, arrays[a["trajectory_id"]], arrays[b["trajectory_id"]])
            c = contrast(a, b)
            p = PairRecord(new_id("pair"), scenario, a["trajectory_id"], b["trajectory_id"], pair_dimension(c), c,
                           round(event_match(a, b), 3), exclusion)
            candidates.append(p)
            if exclusion is None:
                usable.append((p, gap, (a["behaviour_id"], b["behaviour_id"])))
    chosen = choose(usable, per_scenario)
    assign_splits_by_family(chosen, {s.id: s.tags[0] for s in scenarios})
    save_json(set_dir / "pairs_candidates.json", candidates)
    save_json(set_dir / "pairs.json", chosen)
    save_scenarios(scenarios, set_dir / "scenarios.json")
    names = {m["trajectory_id"]: m["behaviour_id"] for m in metas}
    print("candidates", dict(Counter(p.exclusion for p in candidates)))
    print(f"{len(chosen)} pairs, {len({t for p in chosen for t in (p.trajectory_a, p.trajectory_b)})} clips")
    print("split", dict(Counter(p.split for p in chosen)), "dimension", dict(Counter(p.dimension for p in chosen)))
    for p in chosen:
        print(f"  {p.split:6s}{p.scenario_id:34s}{names[p.trajectory_a]:13s}{names[p.trajectory_b]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("simulate", "pairs", "render"), required=True)
    parser.add_argument("--set", type=Path, default=Path("data/rlhf/participants_v1"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--per-scenario", type=int, default=3)
    args = parser.parse_args()
    all_dir = args.set.parent / f"_{args.set.name}_all"
    scenarios = participant_scenarios()

    if args.stage == "simulate":
        if all_dir.exists():
            raise SystemExit(f"{all_dir} already exists: choose another --set")
        run_jobs([(s, b, str(all_dir), new_id("traj"), False) for s in scenarios for b in BEHAVIOURS], args.workers)
    elif args.stage == "pairs":
        if (args.set / "videos").exists():
            raise SystemExit(f"{args.set} already has videos: choosing again would leave them without pairs")
        make_pairs(all_dir, args.set, scenarios, args.per_scenario)
    else:
        pairs = json.loads((args.set / "pairs.json").read_text(encoding="utf-8"))
        wanted = sorted({p[k] for p in pairs for k in ("trajectory_a", "trajectory_b")})
        metas = {m["trajectory_id"]: m for m in load_meta(all_dir)}
        by_id = {s.id: s for s in scenarios}
        # Render in a scratch folder and move each finished clip, so an interrupted run can be resumed.
        scratch = all_dir / "rendered"
        todo = [t for t in wanted if not (args.set / "videos" / f"{t}.mp4").exists()]
        # run_clip writes the json last, so a json there means that the clip is complete.
        missing = [t for t in todo if not (scratch / "trajectories" / f"{t}.json").exists()]
        run_jobs([(by_id[metas[t]["scenario_id"]], metas[t]["behaviour_id"], str(scratch), t, True) for t in missing],
                 args.workers)
        for t in todo:
            # closed before moving: Windows does not move a file that is still open
            with np.load(all_dir / "trajectories" / f"{t}.npz") as old, \
                    np.load(scratch / "trajectories" / f"{t}.npz") as new:
                same = all(np.array_equal(old[k], new[k]) for k in old.files)
            if not same:
                raise SystemExit(f"{t}: the rendered clip differs from the simulated one")
            for sub, suffix in (("trajectories", "npz"), ("trajectories", "json"), ("videos", "mp4")):
                (args.set / sub).mkdir(parents=True, exist_ok=True)
                shutil.move(scratch / sub / f"{t}.{suffix}", args.set / sub / f"{t}.{suffix}")
        print(f"{len(wanted)} clips ready in {args.set}")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
