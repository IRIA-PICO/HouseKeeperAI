"""Reproducible evaluation of a high-level (assistive) PPO in the full AssistEnv task.

Same seeds + same controller => same tasks, so models and controllers can be compared fairly.
Episode i uses env.reset(seed=first_seed + i) in the full task (curriculum stage 4).

Per episode (see run_episode) we count, from the real outcomes (not the reward):
    help       requests attended / ignored / still open when the episode ends
    falls      falls alerted / ignored / still unreported when the episode ends
    response   seconds from the start of a request (or fall) to the moment it was served
    decisions  false alarms (ALERT without a fall), unwanted offers (OFFER_HELP nobody asked
               for), offers that did not reach a person who asked, unverified alerts
    safety     collisions, collisions against the person
    comfort    time closer than 0.8 m, time blocking the walking person, mean distance
    style      (RLHF phase 6) time accompanying, initiative, interruptions: see STYLE METRICS below
The reward is the one defined in envs/rewards.py (identical for every model compared).

Evaluation runs in parallel worker processes (spawn, as on Windows): each one builds its own
env and low-level controller, so the navigation weights are never shared with training.
"""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
from collections import Counter
from pathlib import Path

import numpy as np

# STYLE METRICS (operational definitions, measured on facts and not on any reward):
#   time_accompanying   seconds with the person within ACCOMPANY_DISTANCE (2 m), in line of sight, not fallen
#   initiative          decisions APPROACH / FOLLOW / OFFER_HELP taken when, at decision time, the person was neither
#                       asking for help nor fallen (the robot acted on its own)
#   interruptions       unwanted offers (OFFER_HELP nobody asked for) + seconds closer than 0.8 m while the person does a
#                       SOLO_ACTIVITY + seconds blocking the walking person. The three parts are reported too.
ACCOMPANY_DISTANCE = 2.0
_NEEDS_ATTENTION = (2, 4)    # PersonState.ASKING_HELP, FALLEN
_INITIATIVE_ACTIONS = ("APPROACH", "FOLLOW", "OFFER_HELP")
_SOLO_ACTIVITY = 3

# Nav controller: None / "scripted" = ScriptedController; otherwise path to a PPO nav zip.
SCRIPTED = "scripted"


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_eval_env(nav_model: str | None, nav_lookahead: float | None = None):
    """Full-task AssistEnv that also logs the response time of every served request / fall."""
    from housekeeper.scripts.train_ppo_curriculum import STAGES, CurriculumAssistEnv, make_controller

    class RecordingAssistEnv(CurriculumAssistEnv):
        def reset(self, **kwargs):
            self.help_response_times: list[float] = []
            self.fall_response_times: list[float] = []
            return super().reset(**kwargs)

        def _try_to_help(self):
            before = self._help_delivered_count
            started = self._request_started
            super()._try_to_help()
            if self._help_delivered_count > before and started is not None:
                self.help_response_times.append(float(self.world.time - started))

        def _try_to_alert(self):
            before = self._falls_alerted
            person = self.world.person
            fall_started = self.world.time - person.time_in_state if person.is_fallen else None
            super()._try_to_alert()
            if self._falls_alerted > before and fall_started is not None:
                self.fall_response_times.append(float(self.world.time - fall_started))

    controller = None if nav_model in (None, SCRIPTED) else make_controller(nav_model, nav_lookahead)
    env = RecordingAssistEnv(stage=len(STAGES) - 1, controller=controller)
    return env, env.executor.controller


def run_episode(env, model, seed: int) -> dict:
    obs, info = env.reset(seed=seed)
    done, total, steps = False, 0.0, 0
    actions: Counter = Counter()
    n = Counter()
    distance_sum = 0.0
    personal_space = blocking = travelled = 0.0
    accompanying = close_while_solo = 0.0
    distances: list[float] = []
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))
        total += reward
        steps += 1
        actions[info["action_name"]] += 1
        n["false_alarms"] += bool(info["false_alarm"])
        n["alert_unverified"] += bool(info["alert_unverified"])
        n["unwanted_offers"] += bool(info["unwanted_offer"])
        n["offers_out_of_reach"] += bool(info["offer_out_of_reach"])
        n["offers"] += info["action_name"] == "OFFER_HELP"
        n["alerts"] += info["action_name"] == "ALERT"
        n["action_changes"] += bool(info["action_changed"])
        n["person_collision_steps"] += bool(info["collision_with_person"])
        n["person_gave_up"] += bool(info["person_gave_up_walking"])
        distance_sum += info["distance_to_person"]
        distances.append(info["distance_to_person"])
        accompanying += (info["distance_to_person"] <= ACCOMPANY_DISTANCE and info["line_of_sight"]
                         and info["person_state"] != 4)
        n["initiative"] += (info["action_name"] in _INITIATIVE_ACTIONS
                            and info["previous_person_state"] not in _NEEDS_ATTENTION)
        n["initiative_eligible"] += info["previous_person_state"] not in _NEEDS_ATTENTION
        close_while_solo += info["time_in_personal_space"] * (info["previous_person_state"] == _SOLO_ACTIVITY)
        personal_space += info["time_in_personal_space"]
        blocking += info["blocking_person"]
        travelled += info["distance_travelled"]
        done = terminated or truncated

    pending_help = bool(info["person_asking_help"])
    pending_fall = bool(info["person_fallen"] and not info["alert_active"])
    return {
        "seed": seed,
        "reward": total,
        "steps": steps,
        "help_delivered": info["help_delivered_count"],
        "help_ignored": info["requests_ignored"],
        "help_pending": int(pending_help),
        "falls_alerted": info["falls_alerted_count"],
        "falls_ignored": info["falls_ignored_count"],
        "falls_pending": int(pending_fall),
        "falls_total_env": info["falls"],
        "help_requests_env": info["help_requests"],
        "help_response_times": list(env.help_response_times),
        "fall_response_times": list(env.fall_response_times),
        "pending_help_wait": info["help_waiting_time"] if pending_help else 0.0,
        "pending_fall_wait": info["fall_waiting_time"] if pending_fall else 0.0,
        "collisions": info["collisions"],
        "person_collision_steps": n["person_collision_steps"],
        "false_alarms": n["false_alarms"],
        "alert_unverified": n["alert_unverified"],
        "unwanted_offers": n["unwanted_offers"],
        "offers_out_of_reach": n["offers_out_of_reach"],
        "offers": n["offers"],
        "alerts": n["alerts"],
        "action_changes": n["action_changes"],
        "person_gave_up": n["person_gave_up"],
        "mean_distance_to_person": distance_sum / steps,
        "median_distance_to_person": float(np.median(distances)),
        "time_accompanying": float(accompanying),
        "initiative": n["initiative"],
        "initiative_eligible": n["initiative_eligible"],
        "interruption_close_solo": float(close_while_solo),
        "interruptions": float(n["unwanted_offers"] + close_while_solo + blocking),
        "time_in_personal_space": personal_space,
        "time_blocking_person": blocking,
        "metres_driven": travelled,
        "actions": dict(actions),
    }


# ------------------------------------------------------------------ parallel workers
_ENV_CACHE: dict = {}


def _worker(task):
    """task = (model_path, nav_model, nav_lookahead, seeds). Returns (episodes, lookahead used)."""
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    model_path, nav_model, nav_lookahead, seeds = task
    key = (nav_model, nav_lookahead)
    if key not in _ENV_CACHE:
        _ENV_CACHE.clear()
        _ENV_CACHE[key] = make_eval_env(nav_model, nav_lookahead)
    env, controller = _ENV_CACHE[key]
    model = PPO.load(model_path, device="cpu")
    episodes = [run_episode(env, model, s) for s in seeds]
    return episodes, float(controller.lookahead), type(controller).__name__


def evaluate_parallel(model_path, nav_model, seeds, pool, nav_lookahead=None, chunks=None):
    """Run `seeds` in a multiprocessing pool. Returns (episodes sorted by seed, info)."""
    seeds = list(seeds)
    chunks = chunks or max(1, min(len(seeds), pool._processes * 2))
    tasks = [(str(model_path), nav_model, nav_lookahead, seeds[i::chunks]) for i in range(chunks)]
    out = pool.map(_worker, tasks, chunksize=1)
    episodes = sorted((e for part, _, _ in out for e in part), key=lambda e: e["seed"])
    lookaheads = sorted({la for _, la, _ in out})
    controllers = sorted({c for _, _, c in out})
    return episodes, {"lookahead": lookaheads, "controller_class": controllers}


def make_pool(workers: int):
    return mp.get_context("spawn").Pool(workers)


# ------------------------------------------------------------------ aggregation
def _rate(done, total):
    return done / total if total else math.nan


def _bootstrap_ci(values, n=1000):
    rng = np.random.default_rng(0)
    values = np.asarray(values, float)
    if len(values) < 2:
        return (math.nan, math.nan)
    means = rng.choice(values, (n, len(values))).mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def summarize(episodes: list[dict]) -> dict:
    """Aggregate over episodes. Rates count what is still open at the end (final_rates style)."""
    def total(key):
        return sum(e[key] for e in episodes)

    help_total = total("help_delivered") + total("help_ignored") + total("help_pending")
    fall_total = total("falls_alerted") + total("falls_ignored") + total("falls_pending")
    help_rt = [t for e in episodes for t in e["help_response_times"]]
    fall_rt = [t for e in episodes for t in e["fall_response_times"]]
    decisions = total("steps")
    offers, alerts = total("offers"), total("alerts")
    rewards = [e["reward"] for e in episodes]
    n = len(episodes)
    per_ep_collisions = [e["collisions"] for e in episodes]
    summary = {
        "episodes": n,
        "decisions": decisions,
        "reward_mean": float(np.mean(rewards)),
        "reward_ci95": _bootstrap_ci(rewards),
        "help_total": help_total,
        "help_delivered": total("help_delivered"),
        "help_ignored": total("help_ignored"),
        "help_pending_at_end": total("help_pending"),
        "help_rate": _rate(total("help_delivered"), help_total),
        "help_response_s_mean": float(np.mean(help_rt)) if help_rt else math.nan,
        "help_response_s_median": float(np.median(help_rt)) if help_rt else math.nan,
        "help_response_s_p90": float(np.percentile(help_rt, 90)) if help_rt else math.nan,
        "falls_total": fall_total,
        "falls_alerted": total("falls_alerted"),
        "falls_ignored": total("falls_ignored"),
        "falls_pending_at_end": total("falls_pending"),
        "fall_rate": _rate(total("falls_alerted"), fall_total),
        "fall_response_s_mean": float(np.mean(fall_rt)) if fall_rt else math.nan,
        "fall_response_s_median": float(np.median(fall_rt)) if fall_rt else math.nan,
        "fall_response_s_p90": float(np.percentile(fall_rt, 90)) if fall_rt else math.nan,
        "false_alarms": total("false_alarms"),
        "false_alarms_per_episode": total("false_alarms") / n,
        "alert_unverified": total("alert_unverified"),
        "unwanted_offers": total("unwanted_offers"),
        "unwanted_offers_per_episode": total("unwanted_offers") / n,
        "offers_out_of_reach": total("offers_out_of_reach"),
        "offers": offers,
        "alerts": alerts,
        # Decision quality: share of ALERT / OFFER_HELP decisions that were appropriate.
        "alert_precision": _rate(alerts - total("false_alarms"), alerts),
        "offer_precision": _rate(offers - total("unwanted_offers"), offers),
        "offer_success": _rate(total("help_delivered"), offers),
        "collisions_per_episode": float(np.mean(per_ep_collisions)),
        "collisions_total": total("collisions"),
        "episodes_with_collision": int(sum(c > 0 for c in per_ep_collisions)),
        "person_collision_steps_total": total("person_collision_steps"),
        "episodes_with_person_collision": int(sum(e["person_collision_steps"] > 0 for e in episodes)),
        "action_changes_per_episode": total("action_changes") / n,
        "mean_distance_to_person": float(np.mean([e["mean_distance_to_person"] for e in episodes])),
        "time_in_personal_space_per_episode": total("time_in_personal_space") / n,
        "median_distance_to_person": float(np.mean([e["median_distance_to_person"] for e in episodes])),
        "time_accompanying_per_episode": total("time_accompanying") / n,
        "initiative_per_episode": total("initiative") / n,
        "initiative_share": _rate(total("initiative"), total("initiative_eligible")),
        "interruptions_per_episode": total("interruptions") / n,
        "interruption_close_solo_per_episode": total("interruption_close_solo") / n,
        "time_blocking_person_per_episode": total("time_blocking_person") / n,
        "person_gave_up_total": total("person_gave_up"),
        "metres_driven_total": total("metres_driven"),
        "metres_per_episode": total("metres_driven") / n,
    }
    actions: Counter = Counter()
    for e in episodes:
        actions.update(e["actions"])
    summary["action_share"] = {k: v / decisions for k, v in sorted(actions.items())}
    # per-episode paired quantities, handy for significance tests
    summary["_per_episode_reward"] = rewards
    return summary


def format_summary(name: str, s: dict) -> str:
    pct = lambda x: "n/a" if math.isnan(x) else f"{100 * x:.1f}%"
    return "\n".join([
        f"== {name} ({s['episodes']} episodes)",
        f"  reward              {s['reward_mean']:+.2f}  CI95 [{s['reward_ci95'][0]:+.2f}, {s['reward_ci95'][1]:+.2f}]",
        f"  requests attended   {s['help_delivered']}/{s['help_total']} ({pct(s['help_rate'])}), "
        f"ignored {s['help_ignored']}, open at end {s['help_pending_at_end']}",
        f"  falls alerted       {s['falls_alerted']}/{s['falls_total']} ({pct(s['fall_rate'])}), "
        f"ignored {s['falls_ignored']}, open at end {s['falls_pending_at_end']}",
        f"  response time (s)   help {s['help_response_s_mean']:.1f} (p90 {s['help_response_s_p90']:.1f}) | "
        f"fall {s['fall_response_s_mean']:.1f} (p90 {s['fall_response_s_p90']:.1f})",
        f"  false alarms        {s['false_alarms']} ({s['false_alarms_per_episode']:.3f}/ep), unverified alerts {s['alert_unverified']}",
        f"  unwanted offers     {s['unwanted_offers']} ({s['unwanted_offers_per_episode']:.3f}/ep), "
        f"out-of-reach {s['offers_out_of_reach']}",
        f"  precision           alert {pct(s['alert_precision'])}, offer {pct(s['offer_precision'])}, "
        f"offer success {pct(s['offer_success'])}",
        f"  collisions          {s['collisions_per_episode']:.3f}/ep ({s['episodes_with_collision']} eps), "
        f"with person: {s['person_collision_steps_total']} steps in {s['episodes_with_person_collision']} eps",
        f"  comfort             mean dist {s['mean_distance_to_person']:.2f} m, <0.8 m {s['time_in_personal_space_per_episode']:.2f} s/ep, "
        f"blocking {s['time_blocking_person_per_episode']:.2f} s/ep, switches {s['action_changes_per_episode']:.1f}/ep",
        f"  style               accompanying {s['time_accompanying_per_episode']:.1f} s/ep, median dist "
        f"{s['median_distance_to_person']:.2f} m, initiative {s['initiative_per_episode']:.1f}/ep "
        f"({pct(s['initiative_share'])} of free decisions), interruptions {s['interruptions_per_episode']:.2f}/ep",
        "  actions             " + ", ".join(f"{k} {100 * v:.0f}%" for k, v in
                                           sorted(s['action_share'].items(), key=lambda kv: -kv[1])),
    ])


def save_results(folder: Path, name: str, episodes: list[dict], summary: dict, meta: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in summary.items() if not k.startswith("_")}
    (folder / f"{name}_summary.json").write_text(
        json.dumps({"meta": meta, "summary": clean}, indent=2, default=float), encoding="utf-8")
    (folder / f"{name}_episodes.json").write_text(json.dumps(episodes, default=float), encoding="utf-8")
