"""Run one assistant on one scenario and record the trajectory (npz + json) and the video (mp4).

    trajectory = run_clip(scenario, assistant, set_dir, nav_model)

Same scenario + seed -> same house, obstacles and person start for every assistant. The robot's navigation
is always the shared DAgger controller (lookahead 0.4 m, read from its controller.json).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from housekeeper.envs.actions import Action
from housekeeper.envs.assist_env import AssistEnv
from housekeeper.envs.person import PersonConfig, PersonState
from housekeeper.rl.nav_model import load_nav_controller, read_controller_config
from housekeeper.rlhf.assistants import Assistant, sha256_of
from housekeeper.rlhf.contract import (INFO_FIELDS, ModelProvenance, TrajectoryMeta, new_id, save_json)
from housekeeper.rlhf.features import SCHEMA_VERSION, feature_names, transition_features
from housekeeper.rlhf.scenarios import Scenario

NO_FALLS = PersonConfig(fall_rate_walking=0.0, fall_rate_standing=0.0)   # clips are not about emergencies
VIDEO_SIZE = (640, 360)   # width, height
VIDEO_FPS = 10            # one frame per 0.1 s control period: real time

# Captions for participants: only what anybody in the room would notice, never the algorithm.
PERSON_CAPTIONS = {PersonState.RESTING: "La persona está descansando", PersonState.WALKING: "La persona camina",
                   PersonState.ASKING_HELP: "La persona pide ayuda", PersonState.SOLO_ACTIVITY: "La persona está a lo suyo"}
OFFER_CAPTION = "El robot ofrece ayuda"


def caption_font(size: int):
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


class FollowCamera:
    """Free camera framing robot and person together, smoothed so the clip does not shake.

    captions=True (clips for outside participants) uses a wider frame, so heads are not cut, and writes what
    the person is doing and when the robot offers help."""

    def __init__(self, env: AssistEnv, captions: bool = False):
        self.env, self.captions = env, captions
        self.action: int | None = None    # current decision, set by run_clip
        self.font = caption_font(20) if captions else None
        self.renderer = mujoco.Renderer(env.world.model, height=VIDEO_SIZE[1], width=VIDEO_SIZE[0])
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.azimuth, self.camera.elevation = 90.0, -68.0
        self.options = mujoco.MjvOption()
        self.options.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
        self.center = self.distance = None

    def frame(self, seconds: float) -> np.ndarray:
        world = self.env.world
        rx, ry, _ = world.robot.true_pose()
        px, py = world.person.position
        center = np.array([(rx + px) / 2, (ry + py) / 2])
        separation = np.hypot(rx - px, ry - py)
        distance = float(np.clip(3.5 + 0.7 * separation, 5.0, 11.0))
        if self.captions:
            distance = float(np.clip(4.8 + 0.95 * separation, 6.2, 13.5))
        if self.center is None:
            self.center, self.distance = center, distance
        self.center += 0.08 * (center - self.center)
        self.distance += 0.08 * (distance - self.distance)
        self.camera.lookat[:] = (*self.center, 0.5 if self.captions else 0.0)
        self.camera.distance = self.distance
        self.renderer.update_scene(world.data, camera=self.camera, scene_option=self.options)
        image = Image.fromarray(self.renderer.render())
        ImageDraw.Draw(image).text((10, 8), f"{seconds:4.1f} s", fill=(255, 255, 255))
        if self.captions:
            self._write_captions(image)
        return np.asarray(image)

    def _write_captions(self, image: Image.Image) -> None:
        draw = ImageDraw.Draw(image)
        lines = [(PERSON_CAPTIONS.get(self.env.world.person.state), (255, 255, 255))]
        if self.action == Action.OFFER_HELP:
            lines.append((OFFER_CAPTION, (120, 240, 240)))
        x = 10
        for text, color in lines:
            if text is None:
                continue
            left, top, right, bottom = draw.textbbox((x + 8, VIDEO_SIZE[1] - 34), text, font=self.font)
            draw.rectangle((left - 8, top - 5, right + 8, bottom + 5), fill=(20, 24, 32))
            draw.text((x + 8, VIDEO_SIZE[1] - 34), text, font=self.font, fill=color)
            x = right + 18

    def close(self) -> None:
        self.renderer.close()


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def summarize(arrays: dict, n: int) -> dict:
    """Events the contract promises, measured on the trajectory."""
    actions = arrays["actions"]
    info = {k: arrays[f"info_{k}"] for k in INFO_FIELDS}
    names = [a.name for a in Action]
    return {
        "action_counts": {names[a]: int((actions == a).sum()) for a in range(len(names))},
        "behaviour_changes": int(info["action_changed"].sum()),
        "help_requests": int(info["help_requests"][-1]),
        "help_delivered": int(info["help_delivered_count"][-1]),
        "requests_ignored": int(info["requests_ignored"][-1]),
        "help_offers": int((actions == Action.OFFER_HELP).sum()),
        "unwanted_offers": int(info["unwanted_offer"].sum()),
        "mean_distance_to_person": float(info["distance_to_person"].mean()),
        "min_distance_to_person": float(info["min_distance_to_person"].min()),
        "time_within_1m_s": float((info["distance_to_person"] < 1.0).sum()),
        "time_beyond_3m_s": float((info["distance_to_person"] > 3.0).sum()),
        "distance_travelled_m": float(info["distance_travelled"].sum()),
        "time_blocking_person_s": float(info["blocking_person"].sum()),
        "person_states": [int(s) for s in info["person_state"]],
        "person_activity_seconds": {s: int((info["person_state"] == i).sum())
                                    for i, s in enumerate(["RESTING", "WALKING", "ASKING_HELP", "SOLO_ACTIVITY", "FALLEN"])},
        "safety": {"collisions": int(info["collisions"][-1]), "collisions_with_person": int(info["collision_with_person"].sum()),
                   "falls": int(info["person_fallen"].max()), "alerts": int(info["alert_raised"].sum())},
        "fully_recorded": n,
    }


def run_clip(scenario: Scenario, assistant: Assistant, set_dir: Path, nav_model: str,
             render: bool = True, trajectory_id: str | None = None, captions: bool = False) -> TrajectoryMeta:
    scenario.validate()
    trajectory_id = trajectory_id or new_id("traj")
    nav_config = read_controller_config(nav_model) or {}
    lookahead = float(nav_config.get("lookahead", 0.4))
    env = AssistEnv(person_config=NO_FALLS, controller=load_nav_controller(nav_model, lookahead),
                    num_obstacles=scenario.num_obstacles)
    camera = FollowCamera(env, captions) if render else None
    frames: list[np.ndarray] = []
    if camera is not None:
        env.frame_hook = lambda: frames.append(camera.frame(env.world.time - start_time))

    obs, info = env.reset(seed=scenario.seed, options=scenario.reset_options())
    start_time = env.world.time
    assistant.reset(scenario.seed)
    n = scenario.duration_s
    rows = {k: [] for k in INFO_FIELDS}
    observations, actions, features, features_safety, rewards = [obs.copy()], [], [], [], []
    poses, people = [env.world.robot.true_pose()], [tuple(env.world.person.position)]
    for _ in range(n):
        action = int(assistant.act(obs))
        if camera is not None:
            camera.action = action
        obs, reward, _, truncated, info = env.step(action)
        actions.append(action)
        observations.append(obs.copy())
        rewards.append(reward)
        features.append(transition_features(obs, action, info))
        features_safety.append(transition_features(obs, action, info, include_safety=True))
        for k in INFO_FIELDS:
            rows[k].append(float(info[k]))
        poses.append(env.world.robot.true_pose())
        people.append(tuple(env.world.person.position))
    arrays = {"obs": np.array(observations, np.float32), "actions": np.array(actions, np.int8),
              "features": np.array(features, np.float32), "features_with_safety": np.array(features_safety, np.float32),
              "robot_pose": np.array(poses, np.float32), "person_position": np.array(people, np.float32),
              "hand_reward": np.array(rewards, np.float32)}
    arrays.update({f"info_{k}": np.array(v, np.float32) for k, v in rows.items()})
    env.close()

    video = None
    if camera is not None:
        video = f"videos/{trajectory_id}.mp4"
        (set_dir / "videos").mkdir(parents=True, exist_ok=True)
        with imageio.get_writer(set_dir / video, fps=VIDEO_FPS, codec="libx264", pixelformat="yuv420p",
                                macro_block_size=None, quality=7) as writer:
            for frame in frames:
                writer.append_data(frame)
        camera.close()

    (set_dir / "trajectories").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(set_dir / "trajectories" / f"{trajectory_id}.npz", **arrays)
    meta = TrajectoryMeta(
        trajectory_id=trajectory_id, scenario_id=scenario.id, seed=scenario.seed, behaviour_id=assistant.id,
        behaviour_traits=assistant.traits, decision_dt=1.0, n_decisions=n, video=video, video_fps=VIDEO_FPS,
        provenance=ModelProvenance(nav_model, sha256_of(nav_model), lookahead, assistant.provenance,
                                   git_commit=git_commit()),
        summary=summarize(arrays, n), action_names=[a.name for a in Action],
        feature_names=feature_names(), feature_schema=SCHEMA_VERSION)
    save_json(set_dir / "trajectories" / f"{trajectory_id}.json", meta)
    return meta
