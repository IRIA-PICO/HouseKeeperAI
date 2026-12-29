r"""Diagnose a low-level controller INSIDE AssistEnv: what it hits, when, and how it fell short.

It plays the full assistance task with the (frozen) high-level PPO of Lucia, exactly like
`train_ppo_curriculum --eval`, and records, without changing anything:

  collisions   one row per NEW collision, with
                 category / body / side / visibility (same classification as diagnose_collisions)
                 the assistive action being executed and the place (door, hall, room, tight space)
                 measured speed v, w, LiDAR (nearest beam, minimum over the last second)
                 current waypoint (distance, bearing), how far it jumped in the last second,
                 the turn of the path after the waypoint (a corner ahead), the distance to
                 the person, and how long ago the assistive action changed
  exposure     time driving and distance travelled per action and per place, so that the
               number of collisions can be turned into rates (per metre, per driving minute)
  falls        one row per fall of the person: when, how far the robot was, whether and
               when the alert reached the caregivers, what the robot did meanwhile
  episodes     the high-level actions chosen in each episode (to replay the episode with another
               controller, see render_assist_cases.py)

Usage (from the HouseKeeperAI folder, with the .venv activated):
    python -m housekeeper.scripts.diagnose_assist --label scripted
    python -m housekeeper.scripts.diagnose_assist --label curr_s3 --nav-model models\nav\curr_s3\final_model.zip

Seeds 1000000+ (the ones train_ppo_curriculum --eval uses). Results in
results/diagnostics/assist_<label>_<date>/. Nothing of AssistEnv or of the high-level scripts is modified.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from housekeeper.envs.actions import Action
from housekeeper.envs.behaviors import _point_along_path
from housekeeper.envs.controllers import LowLevelController
from housekeeper.envs.obstacles import DOORWAYS
from housekeeper.rl.evaluation import new_run_dir
from housekeeper.scripts.diagnose_collisions import CollisionRecorder
from housekeeper.scripts.train_ppo_curriculum import STAGES, CurriculumAssistEnv, make_controller

HISTORY_TICKS = 10        # 1 s of history at 10 Hz
DOOR_RADIUS = 1.0         # m from a doorway centre
HALL_HALF_WIDTH = 1.2     # the hall is |y| < 1.2
TIGHT_BEAMS, TIGHT_READING = 5, 0.6   # >= 5 beams closer than 0.6 m: a tight place
JUMP = 0.3                # m: a waypoint that moves more than this in 0.1 s changed target
DT = 0.1


class RecordingController(LowLevelController):
    """Passes everything to the real controller and remembers what it was given."""

    def __init__(self, inner: LowLevelController | None):
        from housekeeper.envs.controllers import ScriptedController
        self.inner = inner or ScriptedController()
        self.lookahead = self.inner.lookahead
        self.calls = 0
        self.waypoint = None
        self.is_final = False
        self.command = (0.0, 0.0)
        self.last_jump = 0.0

    def reset(self) -> None:
        self.inner.reset()

    def velocity(self, robot, waypoint, is_final):
        if self.waypoint is not None:   # Diagnosis clears it after a tick without driving
            self.last_jump = float(np.hypot(waypoint[0] - self.waypoint[0], waypoint[1] - self.waypoint[1]))
        else:
            self.last_jump = 0.0
        self.waypoint, self.is_final = waypoint, is_final
        self.calls += 1
        self.command = self.inner.velocity(robot, waypoint, is_final)
        return self.command


class TunedController(LowLevelController):
    """DIAGNOSTIC wrapper around a learned controller (not a learned skill).

    lookahead   distance along the path of the waypoint handed to the network
    angle_gate  scale the forward speed by max(0, cos(bearing))**3, the rule of ScriptedController.
                Only forward speed is scaled: reversing is left alone, and the gate is off while the
                bumper is pressed (recovery) and when the waypoint is closer than GATE_MIN_DISTANCE
                (the bearing of a point under the robot is noise).
    """

    GATE_MIN_DISTANCE = 0.10

    def __init__(self, inner: LowLevelController, lookahead: float | None, angle_gate: bool,
                 speed_cap: float | None = None):
        self.inner, self.angle_gate, self.speed_cap = inner, angle_gate, speed_cap
        self.lookahead = inner.lookahead if lookahead is None else lookahead
        self.gated_ticks = self.ticks = 0

    def reset(self) -> None:
        self.inner.reset()

    def velocity(self, robot, waypoint, is_final):
        from housekeeper.envs.nav_env import goal_polar
        v, w = self.inner.velocity(robot, waypoint, is_final)
        self.ticks += 1
        if self.angle_gate and v > 0 and not robot.bumper_pressed():
            distance, bearing = goal_polar(robot, waypoint)
            if distance >= self.GATE_MIN_DISTANCE:
                gated = v * max(0.0, float(np.cos(bearing))) ** 3
                self.gated_ticks += int(gated < v - 0.05)
                v = gated
        if self.speed_cap is not None:
            v = min(v, self.speed_cap)   # forward only: reversing is left alone
        return v, w


def zone_of(x: float, y: float, lidar: np.ndarray) -> str:
    near_door = min(np.hypot(x - dx, y - dy) for dx, dy in DOORWAYS) < DOOR_RADIUS
    tight = int((lidar < TIGHT_READING).sum()) >= TIGHT_BEAMS
    base = "door" if near_door else "hall" if abs(y) < HALL_HALF_WIDTH else "room"
    return f"{base}+tight" if tight else base


class Diagnosis:
    """Hooks into one AssistEnv and collects the measurements."""

    def __init__(self, env: CurriculumAssistEnv, controller: RecordingController):
        self.env, self.controller = env, controller
        self.recorder = CollisionRecorder(env)
        self.history: deque = deque(maxlen=HISTORY_TICKS)
        self.jumps: deque = deque(maxlen=HISTORY_TICKS)
        self.exposure_time = Counter()        # driving ticks by "action" and "zone:..." keys
        self.exposure_moving = Counter()      # ticks with measured |v| > 0.05
        self.exposure_distance = defaultdict(float)
        self.previous_calls = 0
        self.previous_pose = None
        self.driving = defaultdict(list)      # waypoint statistics over ALL driving ticks
        self.action = ""
        self.action_changed_tick = 0
        self.tick = 0
        self.stalled_run = self.stalled_ticks = self.stuck_events = 0
        env.frame_hook = self.on_tick

    def start_episode(self, seed: int, episode: int) -> None:
        self.history.clear()
        self.jumps.clear()
        self.previous_calls = self.controller.calls
        self.previous_pose = None
        self.tick = 0
        self.stalled_run = 0
        self.action_changed_tick = 0
        self.recorder.context = {"episode": episode, "seed": seed, "history": [], "action": ""}

    def set_action(self, action: Action) -> None:
        if action.name != self.action:
            self.action_changed_tick = self.tick
        self.action = action.name
        self.recorder.context = {**self.recorder.context, "action": self.action}

    def on_tick(self) -> None:
        """Called by AssistEnv after every control period (10 Hz)."""
        env, ctrl = self.env, self.controller
        robot = env.world.robot
        x, y, yaw = robot.true_pose()
        lidar = robot.read_lidar()
        v, w = robot.read_odometry()
        driving = ctrl.calls > self.previous_calls
        self.previous_calls = ctrl.calls
        self.tick += 1
        self.history.append(lidar.copy())
        self.jumps.append(ctrl.last_jump if driving else 0.0)

        zone = zone_of(x, y, lidar)
        if self.previous_pose is not None:
            step = float(np.hypot(x - self.previous_pose[0], y - self.previous_pose[1]))
            self.exposure_distance[f"action:{self.action}"] += step
            self.exposure_distance[f"zone:{zone}"] += step
            self.exposure_distance["all"] += step
        self.previous_pose = (x, y)
        if driving:
            self.exposure_time[f"action:{self.action}"] += 1
            self.exposure_time[f"zone:{zone}"] += 1
            self.exposure_time["driving"] += 1
        # stuck: driving but (almost) not moving for 2 s in a row, while the target is not reached
        stalled = driving and abs(v) < 0.03 and abs(w) < 0.1 and ctrl.waypoint is not None \
            and not ctrl.is_final
        self.stalled_run = self.stalled_run + 1 if stalled else 0
        self.stalled_ticks += int(stalled)
        self.stuck_events += int(self.stalled_run == 20)
        if abs(v) > 0.05:
            self.exposure_moving[f"action:{self.action}"] += 1
            self.exposure_moving[f"zone:{zone}"] += 1
            self.exposure_moving["all"] += 1

        context = {"history": list(self.history), "action": self.action, "zone": zone,
                   "t": env.world.time, "driving": driving,
                   "ticks_since_action_change": self.tick - self.action_changed_tick,
                   "distance_to_person": env.world.robot_person_distance(),
                   "person_state": int(env.world.person.state),
                   "tight_beams": int((lidar < TIGHT_READING).sum()),
                   "episode": self.recorder.context.get("episode"), "seed": self.recorder.context.get("seed")}
        if driving and ctrl.waypoint is not None:
            wx, wy = ctrl.waypoint
            bearing = float(np.arctan2(wy - y, wx - x) - yaw)
            bearing = float((bearing + np.pi) % (2 * np.pi) - np.pi)
            context.update({
                "waypoint_distance": float(np.hypot(wx - x, wy - y)),
                "waypoint_bearing_deg": float(np.degrees(bearing)),
                "waypoint_is_final": bool(ctrl.is_final),
                "waypoint_jump_last_1s": float(max(self.jumps)),
                "cmd_v": ctrl.command[0], "cmd_w": ctrl.command[1],
                "path_turn_deg": self._path_turn((x, y), ctrl.waypoint),
            })
        self.recorder.context = context
        if "waypoint_distance" in context:
            for key in ("waypoint_distance", "waypoint_bearing_deg", "waypoint_jump_last_1s", "path_turn_deg"):
                self.driving[key].append(context[key])
            self.driving["waypoint_is_final"].append(context["waypoint_is_final"])
            self.driving["action"].append(self.action)
        if not driving:
            ctrl.waypoint = None   # the next jump is measured only between consecutive driving ticks

    def _path_turn(self, position, waypoint) -> float:
        """Angle of the turn the path makes just after the waypoint (0 = straight on)."""
        path = self.env.executor._path
        if not path:
            return 0.0
        beyond, is_end = _point_along_path(position, path, self.controller.lookahead + 0.6)
        first = np.subtract(waypoint, position)
        second = np.subtract(beyond, waypoint)
        if np.hypot(*first) < 1e-3 or np.hypot(*second) < 1e-3:
            return 0.0
        angle = np.arctan2(second[1], second[0]) - np.arctan2(first[1], first[0])
        return float(abs(np.degrees((angle + np.pi) % (2 * np.pi) - np.pi)))


class FallTracker:
    """One record per fall of the person, built from the per-decision info."""

    def __init__(self):
        self.records: list[dict] = []
        self.current: dict | None = None

    def update(self, episode: int, seed: int, info: dict, action: str, previous_info: dict | None) -> None:
        fallen = info["person_fallen"]
        if fallen and self.current is None:
            self.current = {"episode": episode, "seed": seed,
                            "onset_s": info["elapsed_time"] - 1.0,
                            "distance_at_onset": (previous_info or info)["distance_to_person"],
                            "actions": Counter(), "min_distance": info["distance_to_person"],
                            "alert_s": None, "alert_unverified_steps": 0, "collisions": 0,
                            "los_steps": 0, "steps": 0}
        if self.current is not None:
            c = self.current
            c["actions"][action] += 1
            c["steps"] += 1
            c["min_distance"] = min(c["min_distance"], info["distance_to_person"])
            c["alert_unverified_steps"] += int(info["alert_unverified"])
            c["los_steps"] += int(info["line_of_sight"])
            if info["alert_raised"] and c["alert_s"] is None:
                c["alert_s"] = info["elapsed_time"]
            if not fallen:
                self._close("got up", info)

    def finish_episode(self, info: dict) -> None:
        if self.current is not None:
            self._close("episode ended", info)

    def _close(self, how: str, info: dict) -> None:
        c = self.current
        c["alerted"] = c["alert_s"] is not None
        c["seconds_to_alert"] = None if c["alert_s"] is None else c["alert_s"] - c["onset_s"]
        c["ended_by"] = how if not c["alerted"] else ("alert" if how == "got up" else how)
        c["lying_s_observed"] = c["steps"]
        c["actions"] = dict(c["actions"])
        self.records.append(c)
        self.current = None


def run(label: str, nav_model: str | None, high_model: str, episodes: int, first_seed: int,
        stage: int | None = None, lookahead: float | None = None, angle_gate: bool = False,
        speed_cap: float | None = None) -> Path:
    import torch
    torch.set_num_threads(1)
    high = PPO.load(high_model, device="cpu")
    inner = make_controller(nav_model)
    if nav_model is not None and (lookahead is not None or angle_gate or speed_cap):
        inner = TunedController(inner, lookahead, angle_gate, speed_cap)
    controller = RecordingController(inner)
    env = CurriculumAssistEnv(stage=(len(STAGES) if stage is None else stage) - 1, controller=controller)
    diag = Diagnosis(env, controller)
    falls = FallTracker()
    episode_rows = []

    for episode in range(episodes):
        seed = first_seed + episode
        obs, info = env.reset(seed=seed)
        diag.start_episode(seed, episode)
        done, actions, previous = False, [], None
        while not done:
            action = Action(int(high.predict(obs, deterministic=True)[0]))
            diag.set_action(action)
            actions.append(int(action))
            obs, _, terminated, truncated, info = env.step(int(action))
            falls.update(episode, seed, info, action.name, previous)
            previous = info
            done = terminated or truncated
        falls.finish_episode(info)
        episode_rows.append({"episode": episode, "seed": seed, "actions": actions,
                             "collisions": info["collisions"], "falls": info["falls"],
                             "falls_alerted": info["falls_alerted_count"],
                             "falls_ignored": info["falls_ignored_count"],
                             "help_requests": info["help_requests"],
                             "help_delivered": info["help_delivered_count"],
                             "requests_ignored": info["requests_ignored"]})
        print(f"[{label}] episode {episode + 1}/{episodes}: collisions {info['collisions']}, "
              f"falls {info['falls']} (alerted {info['falls_alerted_count']})", flush=True)
    env.close()

    records = diag.recorder.records
    summary = summarize(label, nav_model, episode_rows, records, falls.records, diag)
    folder = new_run_dir("diagnostics", f"assist_{label}")
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (folder / "episodes.json").write_text(json.dumps(episode_rows), encoding="utf-8")
    write_csv(folder / "collisions.csv", records)
    write_csv(folder / "falls.csv", falls.records)
    print(f"saved in {folder}")
    return folder


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(label, nav_model, episodes, records, falls, diag) -> dict:
    known = [r for r in records if "v" in r]
    n_episodes = len(episodes)
    driving_minutes = diag.exposure_time["driving"] * DT / 60
    moving_minutes = diag.exposure_moving["all"] * DT / 60
    metres = diag.exposure_distance["all"]

    def rates(prefix: str, key_of) -> dict:
        counts = Counter(key_of(r) for r in known)
        out = {}
        for key in sorted(set(counts) | {k.split(":", 1)[1] for k in diag.exposure_time if k.startswith(prefix)}):
            minutes = diag.exposure_moving[f"{prefix}{key}"] * DT / 60
            metres_k = diag.exposure_distance[f"{prefix}{key}"]
            out[key] = {"collisions": counts.get(key, 0), "moving_minutes": round(minutes, 1),
                        "metres": round(metres_k, 1),
                        "per_100m": round(100 * counts.get(key, 0) / metres_k, 2) if metres_k else None,
                        "per_moving_minute": round(counts.get(key, 0) / minutes, 3) if minutes else None}
        return out

    def median(key):
        values = [abs(r[key]) for r in known if key in r and r[key] is not None]
        return float(np.median(values)) if values else None

    with_wp = [r for r in known if "waypoint_distance" in r]
    alerted = sum(1 for f in falls if f["alerted"])
    summary = {
        "label": label, "nav_model": nav_model, "episodes": n_episodes,
        "collisions": len(records), "collisions_per_episode": len(records) / n_episodes,
        "episodes_with_collision": sum(e["collisions"] > 0 for e in episodes),
        "metres_driven": round(metres, 1), "moving_minutes": round(moving_minutes, 1),
        "driving_minutes": round(driving_minutes, 1),
        "stuck_events_2s": diag.stuck_events, "stalled_seconds": round(diag.stalled_ticks * DT, 1),
        "mean_help_delivery_rate": (sum(e["help_delivered"] for e in episodes)
                                    / max(1, sum(e["help_requests"] for e in episodes))),
        "person_collisions": sum(1 for r in records if r.get("category") == "person"),
        "collisions_per_100m": round(100 * len(records) / metres, 2) if metres else None,
        "collisions_per_moving_minute": round(len(records) / moving_minutes, 3) if moving_minutes else None,
        "by_category": dict(Counter(r.get("category", "unknown") for r in records).most_common()),
        "by_side": dict(Counter(r.get("side", "unknown") for r in known).most_common()),
        "by_visibility": dict(Counter(r.get("visibility", "unknown") for r in known).most_common()),
        "by_action": rates("action:", lambda r: r["action"]),
        "by_zone": rates("zone:", lambda r: r["zone"]),
        "median_abs_v_at_hit": median("v"), "median_abs_w_at_hit": median("w"),
        "median_beam_reading_at_hit": median("beam_reading"),
        "median_beam_min_last_1s": median("beam_min_last_1s"),
        "median_distance_to_person_at_hit": median("distance_to_person"),
        "waypoint": {
            "records_with_waypoint": len(with_wp),
            "median_distance": float(np.median([r["waypoint_distance"] for r in with_wp])) if with_wp else None,
            "median_abs_bearing_deg": float(np.median([abs(r["waypoint_bearing_deg"]) for r in with_wp])) if with_wp else None,
            "share_waypoint_jumped_last_1s": float(np.mean([r["waypoint_jump_last_1s"] > JUMP for r in with_wp])) if with_wp else None,
            "share_corner_ahead_over_45deg": float(np.mean([r["path_turn_deg"] > 45 for r in with_wp])) if with_wp else None,
            "share_waypoint_is_final": float(np.mean([r["waypoint_is_final"] for r in with_wp])) if with_wp else None,
            "share_within_2s_of_action_change": float(np.mean([r["ticks_since_action_change"] <= 20 for r in known])) if known else None,
        },
        "all_driving_ticks": driving_ticks_summary(diag.driving),
        "falls": {
            "total": len(falls), "alerted": alerted,
            "got_up_unreported": sum(1 for f in falls if f["ended_by"] == "got up"),
            "still_lying_at_episode_end": sum(1 for f in falls if f["ended_by"] == "episode ended"),
            "median_seconds_to_alert": float(np.median([f["seconds_to_alert"] for f in falls if f["alerted"]])) if alerted else None,
            "median_distance_at_onset": float(np.median([f["distance_at_onset"] for f in falls])) if falls else None,
        },
        "help": {"requests": sum(e["help_requests"] for e in episodes),
                 "delivered": sum(e["help_delivered"] for e in episodes),
                 "ignored": sum(e["requests_ignored"] for e in episodes)},
    }
    return summary


def driving_ticks_summary(driving: dict) -> dict:
    """What the controller is given in ALL the ticks it drives (not only when it collides)."""
    if not driving["waypoint_distance"]:
        return {}
    d = np.array(driving["waypoint_distance"])
    bearing = np.abs(np.array(driving["waypoint_bearing_deg"]))
    jump = np.array(driving["waypoint_jump_last_1s"])
    turn = np.array(driving["path_turn_deg"])
    return {
        "ticks": int(len(d)),
        "waypoint_distance_percentiles_10_50_90": [round(float(x), 3) for x in np.percentile(d, [10, 50, 90])],
        "share_waypoint_closer_than_0.15m": float(np.mean(d < 0.15)),
        "share_waypoint_closer_than_0.25m": float(np.mean(d < 0.25)),
        "share_waypoint_closer_than_0.5m": float(np.mean(d < 0.5)),
        "share_waypoint_at_1m_or_more": float(np.mean(d >= 0.95)),
        "median_abs_bearing_deg": float(np.median(bearing)),
        "share_bearing_over_45deg": float(np.mean(bearing > 45)),
        "share_waypoint_jumped_last_1s": float(np.mean(jump > JUMP)),
        "share_corner_ahead_over_45deg": float(np.mean(turn > 45)),
        "share_waypoint_is_final": float(np.mean(driving["waypoint_is_final"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", required=True, help="name of the folder: assist_<label>_<date>")
    parser.add_argument("--nav-model", help="low-level policy (.zip); default: ScriptedController")
    parser.add_argument("--high-model", default="models/ppo_curriculum/ppo01/latest.zip")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--first-seed", type=int, default=1_000_000)
    parser.add_argument("--stage", type=int, choices=range(1, len(STAGES) + 1),
                        help="default: the full task")
    parser.add_argument("--lookahead", type=float, help="DIAGNOSTIC: waypoint distance along the path [m]")
    parser.add_argument("--angle-gate", action="store_true",
                        help="DIAGNOSTIC: scale forward speed by cos(bearing)^3 (hand-written rule)")
    parser.add_argument("--speed-cap", type=float, help="DIAGNOSTIC: maximum forward speed [m/s]")
    args = parser.parse_args()
    run(args.label, args.nav_model, args.high_model, args.episodes, args.first_seed, args.stage,
        args.lookahead, args.angle_gate, args.speed_cap)


if __name__ == "__main__":
    main()
