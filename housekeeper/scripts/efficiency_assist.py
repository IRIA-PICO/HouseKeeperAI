"""Efficiency of a navigation controller inside AssistEnv (read-only measurements, nothing changes).

Question it answers: does a controller drive fewer metres because its trajectories are better, or
because it completes fewer assistive tasks?

    # one run per controller, same seeds, Lucia's frozen assistive PPO decides
    python -m housekeeper.scripts.efficiency_assist run --label scripted
    python -m housekeeper.scripts.efficiency_assist run --label dagger --nav-model models/nav/dagger_s2_r4/final_model.zip
    python -m housekeeper.scripts.efficiency_assist run --label daggerppo --nav-model models/nav/dagger_ppo_s2/final_model.zip
    # compare folders (first = reference for the paired differences)
    python -m housekeeper.scripts.efficiency_assist compare <folder_scripted> <folder_dagger> <folder_daggerppo>

Saved per run: steps.csv (one row per assistive decision, 1 s), segments.csv (one row per
uninterrupted movement with the same action), requests.csv (response times), summary.json.

Measures
    metres / completed task     metres driven divided by (help delivered + falls alerted)
    detour                      metres driven in a movement / length of the A* path planned at its start
                                (only movements that arrived and whose target does not move)
    response time               seconds from the start of a help request / fall until it is attended
                                (resolution 1 s: the assistive step)
    action duration             consecutive assistive steps with the same action
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from housekeeper.envs.actions import Action
from housekeeper.rl.evaluation import new_run_dir
from housekeeper.scripts.diagnose_assist import RecordingController
from housekeeper.scripts.train_ppo_curriculum import STAGES, CurriculumAssistEnv, make_controller

ARRIVED_WITHIN = 0.35                              # m of planned path left to call a movement "arrived"


def remaining_path(env, x: float, y: float) -> float | None:
    path = env.executor._path
    if not path:
        return None
    nodes = np.array([(x, y), *path])
    return float(np.linalg.norm(np.diff(nodes, axis=0), axis=1).sum())


class Recorder:
    """Frame hook (10 Hz): driven distance and the planned-path length of the current movement."""

    def __init__(self, env: CurriculumAssistEnv, controller: RecordingController):
        self.env, self.controller = env, controller
        self.action = ""
        self.previous_calls = 0
        self.pose = None
        self.reset_movement()
        self.segments: list[dict] = []
        self.episode = 0
        env.frame_hook = self.on_tick

    def reset_movement(self) -> None:
        self.start_remaining = None
        self.last_remaining = None
        self.driven = 0.0
        self.driving_ticks = 0
        self.turned = 0.0
        self.speed_sum = 0.0
        self.pose = None

    def start_episode(self, episode: int) -> None:
        self.episode = episode
        self.previous_calls = self.controller.calls
        self.reset_movement()

    def new_action(self, action: str) -> None:
        if action != self.action:
            self.close_segment()
            self.action = action

    def on_tick(self) -> None:
        robot = self.env.world.robot
        x, y, _ = robot.true_pose()
        driving = self.controller.calls > self.previous_calls
        self.previous_calls = self.controller.calls
        if self.pose is not None:
            self.driven += float(np.hypot(x - self.pose[0], y - self.pose[1]))
        self.pose = (x, y)
        if driving:
            remaining = remaining_path(self.env, x, y)
            if remaining is not None:
                if self.start_remaining is None:
                    self.start_remaining = remaining
                self.last_remaining = remaining
            v, w = robot.read_odometry()
            self.driving_ticks += 1
            self.speed_sum += abs(v)
            self.turned += abs(w) * self.env.config.control_dt

    def close_segment(self) -> None:
        if self.driving_ticks > 0 and self.action:
            self.segments.append({
                "episode": self.episode, "action": self.action, "driving_s": self.driving_ticks * 0.1,
                "driven_m": self.driven, "start_path_m": self.start_remaining,
                "end_path_m": self.last_remaining,
                "mean_abs_v": self.speed_sum / self.driving_ticks, "turned_rad": self.turned})
        self.reset_movement()


def run(label: str, nav_model: str | None, high_model: str, episodes: int, first_seed: int) -> Path:
    import torch
    torch.set_num_threads(1)
    high = PPO.load(high_model, device="cpu")
    controller = RecordingController(make_controller(nav_model))
    env = CurriculumAssistEnv(stage=len(STAGES) - 1, controller=controller)
    recorder = Recorder(env, controller)
    steps, requests = [], []

    for episode in range(episodes):
        obs, info = env.reset(seed=first_seed + episode)
        recorder.start_episode(episode)
        done, index = False, 0
        previous_wait = {"help": 0.0, "fall": 0.0}
        while not done:
            action = Action(int(high.predict(obs, deterministic=True)[0]))
            recorder.new_action(action.name)
            obs, _, terminated, truncated, info = env.step(int(action))
            steps.append({"episode": episode, "step": index, "action": action.name,
                          "moved_m": info["distance_travelled"], "collision": info["new_collision"]})
            index += 1
            if info["help_delivered"]:
                requests.append({"episode": episode, "kind": "help", "response_s": previous_wait["help"] + 1.0,
                                 "outcome": "delivered"})
            if info["request_ignored"]:
                requests.append({"episode": episode, "kind": "help", "response_s": previous_wait["help"] + 1.0,
                                 "outcome": "ignored"})
            if info["alert_raised"]:
                requests.append({"episode": episode, "kind": "fall", "response_s": previous_wait["fall"] + 1.0,
                                 "outcome": "alerted"})
            previous_wait = {"help": info["help_waiting_time"], "fall": info["fall_waiting_time"]}
            done = terminated or truncated
        recorder.close_segment()
        requests.extend({"episode": episode, "kind": kind, "response_s": wait, "outcome": "pending_at_end"}
                        for kind, wait in previous_wait.items() if wait > 0)
        steps[-1]["help_delivered"] = info["help_delivered_count"]
        steps[-1]["falls_alerted"] = info["falls_alerted_count"]
        steps[-1]["help_requests"] = info["help_requests"]
        steps[-1]["falls"] = info["falls"]
        steps[-1]["episode_end"] = True
        print(f"[{label}] episode {episode + 1}/{episodes}", flush=True)
    env.close()

    folder = new_run_dir("diagnostics", f"efficiency_{label}")
    write_csv(folder / "steps.csv", steps)
    write_csv(folder / "segments.csv", recorder.segments)
    write_csv(folder / "requests.csv", requests)
    summary = summarize(label, nav_model, episodes, first_seed, steps, recorder.segments, requests)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"saved in {folder}")
    return folder


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def episode_table(steps: list[dict]) -> dict[int, dict]:
    table: dict[int, dict] = defaultdict(lambda: {"metres": 0.0, "steps": 0, "help": 0, "falls_alerted": 0,
                                                  "help_requests": 0, "falls": 0})
    for row in steps:
        e = table[int(row["episode"])]
        e["metres"] += float(row["moved_m"])
        e["steps"] += 1
        if row.get("episode_end") in ("True", True):
            e["help"] = int(row["help_delivered"])
            e["falls_alerted"] = int(row["falls_alerted"])
            e["help_requests"] = int(row["help_requests"])
            e["falls"] = int(row["falls"])
    return dict(table)


def action_runs(steps: list[dict]) -> dict[str, list[int]]:
    """Length (in assistive steps = seconds) of each uninterrupted run of the same action."""
    runs: dict[str, list[int]] = defaultdict(list)
    current, length, episode = None, 0, None
    for row in steps:
        if row["action"] == current and int(row["episode"]) == episode:
            length += 1
            continue
        if current is not None:
            runs[current].append(length)
        current, length, episode = row["action"], 1, int(row["episode"])
    if current is not None:
        runs[current].append(length)
    return runs


def summarize(label, nav_model, episodes, first_seed, steps, segments, requests) -> dict:
    table = episode_table(steps)
    metres = sum(e["metres"] for e in table.values())
    tasks = sum(e["help"] + e["falls_alerted"] for e in table.values())
    segs = [{k: (float(v) if k not in ("action",) and v not in (None, "") else v) for k, v in s.items()}
            for s in segments]
    by_action = {}
    for name in sorted({s["action"] for s in segs}):
        rows = [s for s in segs if s["action"] == name]
        by_action[name] = {"movements": len(rows), "driving_s": round(sum(s["driving_s"] for s in rows), 1),
                           "metres": round(sum(s["driven_m"] for s in rows), 1),
                           "mean_abs_v": round(float(np.mean([s["mean_abs_v"] for s in rows])), 3),
                           "turned_rad_per_m": round(sum(s["turned_rad"] for s in rows)
                                                     / max(sum(s["driven_m"] for s in rows), 1e-9), 2)}
    detours = [s["driven_m"] / s["start_path_m"] for s in segs
               if s["action"] in ("RETURN_HOME", "MOVE_AWAY") and s["start_path_m"] and s["start_path_m"] > 0.5
               and s["end_path_m"] is not None and s["end_path_m"] < ARRIVED_WITHIN]
    runs = action_runs(steps)
    responses = defaultdict(list)
    for r in requests:
        if r["outcome"] in ("delivered", "alerted"):
            responses[r["kind"]].append(float(r["response_s"]))
    return {
        "label": label, "nav_model": nav_model, "episodes": episodes, "first_seed": first_seed,
        "metres": round(metres, 1), "tasks_completed": tasks,
        "help_delivered": sum(e["help"] for e in table.values()),
        "help_requests": sum(e["help_requests"] for e in table.values()),
        "falls_alerted": sum(e["falls_alerted"] for e in table.values()),
        "falls": sum(e["falls"] for e in table.values()),
        "metres_per_completed_task": round(metres / tasks, 2) if tasks else None,
        "metres_per_episode": round(metres / episodes, 2),
        "decisions_per_episode": round(len(steps) / episodes, 1),
        "driving_s_total": round(sum(s["driving_s"] for s in segs), 1),
        "mean_abs_v_driving": round(float(np.mean([s["mean_abs_v"] for s in segs])), 3),
        "by_action": by_action,
        "action_share_of_decisions": {k: round(sum(v) / len(steps), 3) for k, v in sorted(runs.items())},
        "action_run_mean_s": {k: round(float(np.mean(v)), 2) for k, v in sorted(runs.items())},
        "detour_ratio_median": round(float(np.median(detours)), 3) if detours else None,
        "detour_ratio_n": len(detours),
        "response_s_median": {k: round(float(np.median(v)), 1) for k, v in responses.items()},
        "response_s_mean": {k: round(float(np.mean(v)), 2) for k, v in responses.items()},
        "response_n": {k: len(v) for k, v in responses.items()},
        "pending_at_end": sum(r["outcome"] == "pending_at_end" for r in requests),
    }


def bootstrap_ci(values: np.ndarray, n: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    means = [rng.choice(values, len(values)).mean() for _ in range(n)]
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compare(folders: list[Path]) -> None:
    data = []
    for folder in folders:
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        data.append((summary, episode_table(read_csv(folder / "steps.csv")), read_csv(folder / "segments.csv")))
    names = [d[0]["label"] for d in data]
    print("\n== Totals ==")
    for key in ("episodes", "metres", "tasks_completed", "help_delivered", "help_requests", "falls_alerted", "falls",
                "metres_per_completed_task", "metres_per_episode", "decisions_per_episode", "driving_s_total",
                "mean_abs_v_driving", "detour_ratio_median", "detour_ratio_n", "pending_at_end"):
        print(f"{key:28s}" + "".join(f"{d[0][key]!s:>14}" for d in data))
    print("\n" + " " * 28 + "".join(f"{n:>14}" for n in names))
    for key in ("response_s_median", "response_s_mean", "response_n", "action_share_of_decisions", "action_run_mean_s"):
        kinds = sorted({k for d in data for k in d[0][key]})
        for kind in kinds:
            print(f"{key + ' ' + kind:28s}" + "".join(f"{d[0][key].get(kind, '-')!s:>14}" for d in data))
    print("\n== By action (metres | mean |v| | rad/m) ==")
    for action in sorted({a for d in data for a in d[0]["by_action"]}):
        print(f"{action:28s}" + "".join(
            f"{d[0]['by_action'].get(action, {}).get('metres', '-')!s:>7}|{d[0]['by_action'].get(action, {}).get('mean_abs_v', '-')!s:>6}|"
            f"{d[0]['by_action'].get(action, {}).get('turned_rad_per_m', '-')!s:>5}" for d in data))
    print("\n== Paired by seed against", names[0], "(mean difference per episode, 95 % bootstrap CI) ==")
    for (summary, table, _), name in zip(data[1:], names[1:]):
        common = sorted(set(data[0][1]) & set(table))
        for key in ("metres", "help", "falls_alerted"):
            diff = np.array([table[e][key] - data[0][1][e][key] for e in common], dtype=float)
            mean, low, high = bootstrap_ci(diff)
            print(f"{name:14s}{key:16s}{mean:+8.2f}  [{low:+.2f}, {high:+.2f}]")
        # same workload: episodes where both completed the same number of tasks
        same = [e for e in common if table[e]["help"] + table[e]["falls_alerted"]
                == data[0][1][e]["help"] + data[0][1][e]["falls_alerted"]]
        diff = np.array([table[e]["metres"] - data[0][1][e]["metres"] for e in same], dtype=float)
        mean, low, high = bootstrap_ci(diff)
        print(f"{name:14s}{'metres(same tasks)':16s}{mean:+8.2f}  [{low:+.2f}, {high:+.2f}]  in {len(same)} of {len(common)} episodes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("run")
    one.add_argument("--label", required=True)
    one.add_argument("--nav-model")
    one.add_argument("--high-model", default="models/ppo_curriculum/ppo01/latest.zip")
    one.add_argument("--episodes", type=int, default=300)
    one.add_argument("--first-seed", type=int, default=6_000_000)
    two = sub.add_parser("compare")
    two.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        run(args.label, args.nav_model, args.high_model, args.episodes, args.first_seed)
    else:
        compare(args.folders)


if __name__ == "__main__":
    main()
