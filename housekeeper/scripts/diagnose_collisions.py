r"""Diagnose the collisions of a policy: what is hit, from which side, and could the LiDAR see it?

Every NEW collision (the same ones NavEnv counts in info["collisions"]) is captured
in the physics sub-step where it happens, not at the end of the 0.1 s step, so the
counts match evaluate_nav exactly.

For each collision it records:
    category      wall / furniture / obstacle / person
    contact_z     height of the contact point (the LiDAR beams are at 0.08 m)
    angle         direction of the contact in the robot frame (0 = front, +90 = left)
    v, w          measured speed when it happened
    visibility    on_beam       the nearest LiDAR beam hits that same object
                  between_beams a ray at LiDAR height towards the contact hits the object,
                                but the beams (22.5 deg apart) miss it
                  not_visible   the object is not at LiDAR height in that direction
                                (e.g. a table top or a high shelf): the LiDAR cannot see it
    beam_reading  the nearest beam's reading when it happened, and its minimum over the last 1 s

Usage (from the HouseKeeperAI folder, with the .venv activated):
    python -m housekeeper.scripts.diagnose_collisions --model runs\<run>\final_model.zip --person
    python -m housekeeper.scripts.diagnose_collisions --policy greedy --person --episodes 100
    python -m housekeeper.scripts.diagnose_collisions --braking          # stopping distance test

Default seeds: the pilot validation set 25000+ (never the final test set 40000+).
Results: results/diagnostics/<label>_<date>/collisions.csv and summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, deque
from pathlib import Path

import mujoco
import numpy as np

from housekeeper.envs.nav_env import NavEnv
from housekeeper.rl.evaluation import new_run_dir
from housekeeper.rl.policies import POLICIES, ModelNavPolicy, make_policy
from housekeeper.robot.hk01 import LIDAR_ANGLES, LIDAR_SITE_RADIUS, MAX_LINEAR_SPEED

LIDAR_HEIGHT = 0.08          # m, z of the LiDAR sites in hk01.xml
HISTORY_STEPS = 10           # 1 s of LiDAR history before each collision


class CollisionRecorder:
    """Wraps world.advance so that every new collision is inspected in its own sub-step."""

    def __init__(self, env: NavEnv):
        self.env, self.model = env, env.world.model
        self.robot_root = self.model.body("hk01").id
        self.records: list[dict] = []
        self.context: dict = {}
        original_advance = env.world.advance

        def advance(seconds, on_step=None):
            def wrapped():
                before = env._collisions
                if on_step is not None:
                    on_step()
                if env._collisions > before:
                    self._record()
            original_advance(seconds, wrapped)

        env.world.advance = advance

    def _robot_geom(self, geom: int) -> bool:
        return self.model.body_rootid[self.model.geom_bodyid[geom]] == self.robot_root

    def _category(self, geom: int) -> str:
        if self.env.world.person_enabled and geom in self.env.world.person.collision_geom_ids:
            return "person"
        body = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[geom]) or ""
        if body.startswith("obstacle"):
            return "obstacle"
        return "wall" if self.model.geom_bodyid[geom] == 0 else "furniture"

    def _ray(self, origin, direction) -> tuple[int, float]:
        geom = np.zeros(1, dtype=np.int32)
        distance = mujoco.mj_ray(self.model, self.env.world.data, origin, direction, None, 1,
                                 self.robot_root, geom)
        return int(geom[0]), float(distance)

    def _record(self) -> None:
        data, robot = self.env.world.data, self.env.world.robot
        context = {k: v for k, v in self.context.items() if k != "history"}
        contact, other = None, -1
        for c in data.contact:
            g1, g2 = int(c.geom1), int(c.geom2)
            if self._robot_geom(g1) == self._robot_geom(g2):
                continue
            candidate = g2 if self._robot_geom(g1) else g1
            if self.model.geom_type[candidate] != mujoco.mjtGeom.mjGEOM_PLANE:   # not the floor
                contact, other = c, candidate
                break
        if contact is None:
            self.records.append({**context, "category": "unknown"})
            return
        x, y, yaw = robot.true_pose()
        dx, dy = contact.pos[0] - x, contact.pos[1] - y
        angle = float(np.arctan2(dy, dx) - yaw)
        angle = float((angle + np.pi) % (2 * np.pi) - np.pi)
        beam = int(np.argmin(np.abs((LIDAR_ANGLES - angle + np.pi) % (2 * np.pi) - np.pi)))

        # Ray along the nearest beam, and a ray at LiDAR height straight at the contact point.
        beam_world = yaw + LIDAR_ANGLES[beam]
        beam_dir = np.array([np.cos(beam_world), np.sin(beam_world), 0.0])
        beam_geom, _ = self._ray(np.array([x, y, LIDAR_HEIGHT]) + LIDAR_SITE_RADIUS * beam_dir, beam_dir)
        to_contact = np.array([np.cos(yaw + angle), np.sin(yaw + angle), 0.0])
        direct_geom, _ = self._ray(np.array([x, y, LIDAR_HEIGHT]), to_contact)
        same_object = lambda g: g == other or (g >= 0 and self.model.geom_bodyid[g] == self.model.geom_bodyid[other]
                                                and self.model.geom_bodyid[g] != 0)
        visibility = ("on_beam" if same_object(beam_geom) else
                      "between_beams" if same_object(direct_geom) else "not_visible")
        lidar = robot.read_lidar()
        history = [reading[beam] for reading in self.context["history"]] + [lidar[beam]]
        v, w = robot.read_odometry()
        self.records.append({
            **context,
            "category": self._category(other),
            "geom": mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, other) or f"geom{other}",
            "body": mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[other]) or "",
            "contact_z": float(contact.pos[2]),
            "angle_deg": float(np.degrees(angle)),
            "side": side_of(angle),
            "v": v, "w": w,
            "visibility": visibility,
            "nearest_beam": beam,
            "beam_reading": float(lidar[beam]),
            "beam_min_last_1s": float(min(history)),
        })


def side_of(angle: float) -> str:
    degrees = abs(np.degrees(angle))
    return "front" if degrees <= 45 else "side" if degrees <= 135 else "back"


def run(env: NavEnv, policy, episodes: int, first_seed: int) -> tuple[list[dict], dict]:
    recorder = CollisionRecorder(env)
    counted = collided_episodes = 0
    for seed in range(first_seed, first_seed + episodes):
        obs, info = env.reset(seed=seed)
        policy.reset(env, seed=seed)
        history: deque = deque(maxlen=HISTORY_STEPS)
        done, step = False, 0
        while not done:
            history.append(env.world.robot.read_lidar())
            recorder.context = {"seed": seed, "step": step, "history": list(history)}
            obs, _, terminated, truncated, info = env.step(policy.act(obs, env))
            done, step = terminated or truncated, step + 1
        counted += info["collisions"]
        collided_episodes += info["collisions"] > 0
    return recorder.records, {"episodes": episodes, "first_seed": first_seed,
                              "collisions_counted_by_env": counted,
                              "collisions_recorded_here": len(recorder.records),
                              "collision_rate": collided_episodes / episodes}


def braking_test() -> None:
    """How far does the robot travel after a full stop command, from each speed?"""
    env = NavEnv(num_obstacles=0)
    print("speed   stop distance  stop time   (command 0 after driving straight for 2 s)")
    for fraction in (1.0, 0.66, 0.33):
        env.reset(seed=0)
        robot = env.world.robot
        robot.set_velocity(fraction * MAX_LINEAR_SPEED, 0.0)
        env.world.advance(2.0)
        start = np.array(robot.true_pose()[:2])
        robot.stop()
        elapsed = 0.0
        while abs(robot.read_odometry()[0]) > 0.01 and elapsed < 2.0:
            env.world.advance(0.01)
            elapsed += 0.01
        distance = float(np.linalg.norm(np.array(robot.true_pose()[:2]) - start))
        print(f"{fraction * MAX_LINEAR_SPEED:.2f} m/s   {distance:.3f} m        {elapsed:.2f} s")
    env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose the collisions of a NavEnv policy")
    parser.add_argument("--model", help="trained PPO model (.zip)")
    parser.add_argument("--policy", choices=sorted(POLICIES), help="reference policy instead of a model")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=25_000, help="first seed (pilot validation set)")
    parser.add_argument("--person", action="store_true")
    parser.add_argument("--braking", action="store_true", help="only run the stopping distance test")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()
    if args.braking:
        braking_test()
        return
    if not (args.model or args.policy):
        parser.error("give --model or --policy")

    policy = ModelNavPolicy(args.model) if args.model else make_policy(args.policy)
    label = args.policy or Path(args.model).parent.name
    env = NavEnv(include_person=args.person)
    records, summary = run(env, policy, args.episodes, args.seed)
    env.close()

    for key in ("category", "visibility", "side"):
        summary[f"by_{key}"] = dict(Counter(r.get(key, "unknown") for r in records).most_common())
    known = [r for r in records if "v" in r]
    if known:
        summary["median_speed_at_hit"] = float(np.median([abs(r["v"]) for r in known]))
        summary["median_beam_reading_1s_before"] = float(np.median([r["beam_min_last_1s"] for r in known]))
        summary["by_category_and_visibility"] = dict(Counter(
            f"{r['category']}/{r['visibility']}" for r in known).most_common())
    print(json.dumps(summary, indent=2))
    if not args.no_save:
        folder = new_run_dir("diagnostics", f"{label}_{'person' if args.person else 'noperson'}")
        (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if records:
            fields = list(dict.fromkeys(k for r in records for k in r))
            with open(folder / "collisions.csv", "w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                writer.writerows(records)
        print(f"saved in {folder}")


if __name__ == "__main__":
    main()
