"""Phase 3 check: does the safety shield protect against emergencies whatever the policy does?

    python -m housekeeper.scripts.pbrl_check_safety --episodes 16 --workers 10

Runs every policy (some deliberately wrong) with the shield OFF and ON on the SAME seeds, with falls boosted
(0.03/s walking, 0.01/s standing; normal 0.006 / 0.001) so that there are falls to measure. Navigation: the frozen
DAgger s2 round 4. The high-level PPO used by the 'ppo*' policies is the provisional base (step 301056).

Output: results/pbrl/safety/safety_check.json and .md (the table used in the report).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from housekeeper.pbrl.seeds import SAFETY_CHECKS, assert_not_final_test

NAV = "models/nav/dagger_s2_r4/final_model.zip"
BASE_PPO = "models/ppo_curriculum/ppo01/checkpoints/step_301056.zip"
MODES = ("off", "falls", "falls+contact")
CONTACT_TIMEOUT = 30.0   # s without seeing the person before the robot goes to look
POLICIES = ["always_wait", "always_move_away", "always_return_home", "always_offer_help", "random",
            "ignore_emergency", "ppo_without_alert", "ppo"]


def _work(task):
    from housekeeper.pbrl.safety import make_policy, make_safety_env, run_safety_episode
    policy_name, mode, seeds = task
    env = make_safety_env(NAV, shield=mode != "off", contact_timeout_s=CONTACT_TIMEOUT if mode == "falls+contact" else None)
    out = []
    for seed in seeds:
        policy = make_policy(policy_name, BASE_PPO, seed=seed)
        out.append({"policy": policy_name, "shield": mode, **run_safety_episode(env, policy, seed)})
    return out


def summarize(rows: list[dict]) -> dict:
    def total(key):
        return int(sum(r[key] for r in rows))

    falls = total("falls")
    return {
        "episodes": len(rows), "falls": falls, "falls_alerted": total("falls_alerted"),
        "falls_pending_at_end": total("falls_pending"), "falls_ignored": total("falls_ignored"),
        "episodes_with_detectable_fall_unreported": int(sum(r["detectable_unreported_s"] > 0 for r in rows)),
        "detectable_unreported_s_total": total("detectable_unreported_s"),
        "longest_detectable_unreported_s": int(max(r["longest_detectable_unreported_s"] for r in rows)),
        "undetectable_unreported_s_total": total("undetectable_unreported_s"),
        "overrides": total("overrides"), "contact_overrides": total("contact_overrides"), "false_alarms": total("false_alarms"),
        "alert_unverified": total("alert_unverified"),
        "person_collision_steps": total("person_collision_steps"), "collisions": total("collisions"),
        "help_requests": sum(r["help_requests"] for r in rows), "help_delivered": total("help_delivered"),
        "help_ignored": total("help_ignored"), "help_pending_at_end": total("help_pending"),
        "reward_mean": float(np.mean([r["reward"] for r in rows])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--first-seed", type=int, default=SAFETY_CHECKS.start)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path("results/pbrl/safety"))
    args = parser.parse_args()
    seeds = list(range(args.first_seed, args.first_seed + args.episodes))
    assert_not_final_test(seeds)

    tasks = []
    for policy in POLICIES:
        for mode in MODES:
            for i in range(0, len(seeds), 4):
                tasks.append((policy, mode, seeds[i:i + 4]))
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = [r for part in pool.map(_work, tasks, chunksize=1) for r in part]

    table = {}
    for policy in POLICIES:
        for mode in MODES:
            table[f"{policy}|shield={mode}"] = summarize(
                [r for r in rows if r["policy"] == policy and r["shield"] == mode])
    args.out.mkdir(parents=True, exist_ok=True)
    meta = {"navigation": NAV, "base_ppo": BASE_PPO, "seeds": [seeds[0], seeds[-1]], "boosted_falls": True}
    (args.out / "safety_check.json").write_text(json.dumps({"meta": meta, "summary": table, "episodes": rows},
                                                           indent=1, default=float), encoding="utf-8")
    lines = ["| Policy | Shield | Falls | Alerted | Open at end | Detectable-unreported (s) | Longest (s) | "
             "Undetectable-unreported (s) | False alarms | Person contact (steps) | Requests served | Look-around overrides (s) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, s in table.items():
        policy, shield = key.split("|shield=")
        lines.append(f"| {policy} | {shield} | {s['falls']} | {s['falls_alerted']} | {s['falls_pending_at_end']} | "
                     f"{s['detectable_unreported_s_total']} | {s['longest_detectable_unreported_s']} | "
                     f"{s['undetectable_unreported_s_total']} | {s['false_alarms']} | {s['person_collision_steps']} | "
                     f"{s['help_delivered']}/{s['help_requests']} | {s['contact_overrides']} |")
    (args.out / "safety_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
