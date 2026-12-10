"""Build the comparison pairs: same scenario, different behaviour, not dominated by safety events."""

from __future__ import annotations

import itertools
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from housekeeper.rlhf.contract import PairRecord, new_id, save_json

DIMENSIONS = ("companionship", "proximity", "initiative")
MIN_EVENT_MATCH = 0.7      # share of decisions where the person is in the same state in A and B
MIN_VISIBLE_DIFFERENCE = 0.6   # m of mean distance to the person, or ...
MIN_ACTION_DIFFERENCE = 4      # ... this many decisions with a different action


def load_meta(set_dir: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((set_dir / "trajectories").glob("*.json"))]


def safety_problem(meta: dict) -> str | None:
    s = meta["summary"]["safety"]
    if s["collisions"] > 0 or s["collisions_with_person"] > 0:
        return "collision"
    if s["falls"] > 0 or s["alerts"] > 0:
        return "emergency"
    return None


def contrast(a: dict, b: dict) -> dict:
    out = {}
    for dim in DIMENSIONS:
        la, lb = a["behaviour_traits"].get(dim), b["behaviour_traits"].get(dim)
        if la is not None and lb is not None and la != lb:
            out[dim] = {"a": la, "b": lb}
    return out


def pair_dimension(c: dict) -> str:
    """companionship: companionship differs (proximity usually moves with it); proximity: ONLY the distance
    differs; initiative: ONLY initiative differs; mixed: initiative together with another axis."""
    axes = set(c)
    if not axes:
        return "general"
    if "initiative" in axes and len(axes) > 1:
        return "mixed"
    if "companionship" in axes:
        return "companionship"
    return next(iter(axes))


def event_match(a: dict, b: dict) -> float:
    sa, sb = np.array(a["summary"]["person_states"]), np.array(b["summary"]["person_states"])
    n = min(len(sa), len(sb))
    return float((sa[:n] == sb[:n]).mean())


def visibly_different(a: dict, b: dict) -> bool:
    ca, cb = a["summary"]["action_counts"], b["summary"]["action_counts"]
    action_difference = sum(abs(ca.get(k, 0) - cb.get(k, 0)) for k in set(ca) | set(cb)) / 2
    distance_difference = abs(a["summary"]["mean_distance_to_person"] - b["summary"]["mean_distance_to_person"])
    return action_difference >= MIN_ACTION_DIFFERENCE or distance_difference >= MIN_VISIBLE_DIFFERENCE


def candidate_pairs(metas: list[dict]) -> list[PairRecord]:
    by_scenario = defaultdict(list)
    for m in metas:
        by_scenario[m["scenario_id"]].append(m)
    pairs = []
    for scenario, clips in by_scenario.items():
        for a, b in itertools.combinations(clips, 2):
            if a["behaviour_id"] == b["behaviour_id"]:
                continue
            c = contrast(a, b)
            dimension = pair_dimension(c)
            exclusion = safety_problem(a) or safety_problem(b)
            if exclusion is None and not visibly_different(a, b):
                exclusion = "no visible difference"
            match = event_match(a, b)
            if exclusion is None and match < MIN_EVENT_MATCH:
                exclusion = "different human events"
            pairs.append(PairRecord(new_id("pair"), scenario, a["trajectory_id"], b["trajectory_id"], dimension, c,
                                    round(match, 3), exclusion))
    return pairs


def select_pairs(candidates: list[PairRecord], per_scenario: int = 4, seed: int = 0) -> list[PairRecord]:
    """Round-robin over dimensions inside each scenario so the pilot covers all of them."""
    rng = random.Random(seed)
    chosen = []
    by_scenario = defaultdict(list)
    for p in candidates:
        if p.exclusion is None:
            by_scenario[p.scenario_id].append(p)
    for scenario, pairs in sorted(by_scenario.items()):
        rng.shuffle(pairs)
        buckets = defaultdict(list)
        for p in pairs:
            buckets[p.dimension].append(p)
        order = [d for d in (*DIMENSIONS, "mixed", "general") if buckets[d]]
        picked, used = [], set()
        while len(picked) < per_scenario and any(buckets[d] for d in order):
            for d in order:
                if buckets[d] and len(picked) < per_scenario:
                    p = buckets[d].pop()
                    if p.trajectory_a in used and p.trajectory_b in used:
                        continue
                    picked.append(p)
                    used.update((p.trajectory_a, p.trajectory_b))
        chosen.extend(picked)
    return chosen


def assign_splits(pairs: list[PairRecord], fractions=(0.6, 0.2, 0.2), seed: int = 0) -> None:
    """Split by SCENARIO (all pairs of a scenario go to the same part), so no video leaks between sets."""
    scenarios = sorted({p.scenario_id for p in pairs})
    random.Random(seed).shuffle(scenarios)
    cut1 = round(len(scenarios) * fractions[0])
    cut2 = cut1 + round(len(scenarios) * fractions[1])
    part = {s: ("train" if i < cut1 else "val" if i < cut2 else "test") for i, s in enumerate(scenarios)}
    for p in pairs:
        p.split = part[p.scenario_id]
