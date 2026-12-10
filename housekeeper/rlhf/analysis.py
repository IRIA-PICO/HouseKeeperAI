"""Statistics derived ONLY from recorded judgements (nothing invented).

Preference DNA = how often people chose the clip that is higher on an axis (more companionship, closer,
more initiative) in the pairs that contrast ONLY that axis. It is raw vote share with a Wilson interval,
not a reward model. Once a reward model exists, the same axes will be read from its predictions.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from housekeeper.rlhf.pairs import DIMENSIONS

MIN_VOTES = 5   # below this the Studio says "not enough data yet"


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def preference_dna(judgments: list[dict], pairs: dict[str, dict], profile: str | None = None) -> dict:
    out = {}
    for dim in DIMENSIONS:
        higher = lower = ties = unsure = 0
        for j in judgments:
            pair = pairs.get(j["pair_id"])
            if pair is None or pair["dimension"] != dim or (profile and j["profile"] != profile):
                continue
            if j["choice"] == "unsure":
                unsure += 1
            elif j["choice"] == "equal":
                ties += 1
            else:
                levels = pair["contrast"][dim]
                level_of = {pair["trajectory_a"]: levels["a"], pair["trajectory_b"]: levels["b"]}
                if level_of[j["preferred_trajectory"]] > min(levels["a"], levels["b"]):
                    higher += 1
                else:
                    lower += 1
        n = higher + lower
        low, high = wilson(higher, n)
        out[dim] = {"decisive": n, "higher_chosen": higher, "lower_chosen": lower, "ties": ties, "unsure": unsure,
                    "share_higher": higher / n if n else None, "ci95": [low, high] if n else None,
                    "enough_data": n >= MIN_VOTES}
    return out


def learning_stats(judgments: list[dict], n_pairs: int) -> dict:
    by_profile = Counter(j["profile"] for j in judgments)
    choices = Counter(j["choice"] for j in judgments)
    participants = {j["participant"] for j in judgments}
    left = sum(j["choice"] == "left" for j in judgments)
    decisive_side = sum(j["choice"] in ("left", "right") for j in judgments)
    per_pair = Counter(j["pair_id"] for j in judgments)
    timeline = []
    count = 0
    for j in judgments:
        count += 1
        timeline.append({"t": j["answered_at"], "n": count})
    # agreement between participants on the same pair (decisive answers only)
    votes = defaultdict(list)
    for j in judgments:
        if j["choice"] in ("left", "right"):
            votes[(j["pair_id"], j["profile"])].append(j["preferred_trajectory"])
    agreeing = pairs_with_2 = 0
    for items in votes.values():
        if len(items) >= 2:
            pairs_with_2 += 1
            agreeing += max(Counter(items).values()) == len(items)
    return {"judgments": len(judgments), "participants": len(participants), "by_profile": dict(by_profile),
            "choices": dict(choices), "left_share_among_decisive": left / decisive_side if decisive_side else None,
            "pairs_with_feedback": len(per_pair), "pairs_total": n_pairs, "timeline": timeline,
            "pairs_with_2plus_votes": pairs_with_2, "unanimous_pairs": agreeing,
            "median_response_s": _median([j["response_ms"] / 1000 for j in judgments if j["response_ms"]])}


def _median(values: list[float]) -> float | None:
    values = sorted(values)
    return values[len(values) // 2] if values else None
