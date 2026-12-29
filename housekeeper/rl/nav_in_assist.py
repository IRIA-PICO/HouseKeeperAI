r"""PPO for the low-level navigation policy INSIDE AssistEnv, with Lucia's high-level PPO frozen.

Problem: AssistEnv.step() is one HIGH-LEVEL decision (1 s) and inside it the executor calls the controller
10 times. PPO needs one step per CONTROL tick (10 Hz), because the low-level network is the one learning.

Solution without touching AssistEnv and without duplicating its physics or logic: AssistNavEnv runs the
real AssistEnv episode in a helper thread. When the BehaviorExecutor asks the controller for a velocity, the
controller (the same PolicyController used in every evaluation) hands the 24-observation to this
environment and waits for PPO's action. So

    gym step      = one tick in which the executor drives (a waypoint exists)
    high level    = chosen every 1 s by the FROZEN high-level PPO inside the helper thread, as always
    other ticks   = waiting, facing the person, alerting ...: not PPO steps (the network is not used)

The thread is only a hand-over device: exactly one side runs at a time, nothing is simulated twice.
tests/test_nav_in_assist.py checks that the trajectory equals the one of a plain AssistEnv run.

Low-level reward (per driving tick, weights in LowLevelRewardConfig):
  path following   progress towards the waypoint (clipped at 0.45 m/s: no reason to go faster than the
                   ScriptedController) and a small penalty for the heading error
  collisions       new collision, contact with the bumper, collision with the person
  person safety    speed close to the person
  smoothness       change of the action between ticks
  efficiency       a small cost per driving tick
  braking/arrival  speed above the arrival speed in the last stretch of the path (is_final), and speed
                   above what the angle to the waypoint allows (the rule ScriptedController uses)
The high-level reward of AssistEnv is not used: Lucia's policy is not being trained.
"""

from __future__ import annotations

import json
import queue
import threading
from dataclasses import asdict, dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from housekeeper.envs.controllers import PolicyController
from housekeeper.envs.nav_env import NUM_LIDAR_BEAMS, OBS_SIZE, build_nav_observation

TRAIN_FIRST_SEED = 4_000_000        # environment seeds drawn from [4M, 4.9M): never used for evaluation
HANDOVER_TIMEOUT = 300.0            # s: a stuck helper thread raises an error instead of hanging forever
PERSON_SPACE = 0.8                  # m (the same PERSONAL_SPACE AssistEnv uses for its measurements)
SCRIPTED_MAX_SPEED = 0.45


@dataclass
class LowLevelRewardConfig:
    progress: float = 1.0               # per metre towards the waypoint, clipped at 0.45 m/s
    heading: float = -0.02              # x |bearing| / pi, while driving forward
    collision: float = -2.0             # per NEW collision
    contact: float = -0.1               # per tick with the bumper pressed
    person_collision: float = -3.0      # once per high-level step with a person contact
    person_speed: float = -0.3          # x forward speed [m/s] x closeness (within 0.8 m of the person)
    smoothness: float = -0.01           # x |action - previous action|^2
    time: float = -0.005                # per driving tick
    arrival: float = -1.0               # x speed [m/s] above 0.8 d + 0.05 when the waypoint is the end of the path
    overspeed: float = -0.5             # x speed [m/s] above 0.45 cos(bearing)^3 (turn first, then drive)


class _Abort(Exception):
    """Raised inside the helper thread to end an unfinished episode."""


class BridgedController(PolicyController):
    """PolicyController whose network is "the other side of the queue"; remembers what it was given."""

    def __init__(self, predict, lookahead: float):
        super().__init__(predict)
        self.lookahead = lookahead
        self.calls = 0
        self.context: dict = {}

    def velocity(self, robot, waypoint, is_final):
        x, y, yaw = robot.true_pose()
        self.context = {"pose": (x, y, yaw), "waypoint": tuple(waypoint), "is_final": bool(is_final)}
        self.calls += 1
        command = super().velocity(robot, waypoint, is_final)
        self.context["command"] = command
        return command


class AssistNavEnv(gym.Env):
    """The navigation network drives inside AssistEnv; Lucia's PPO decides what to do (frozen)."""

    metadata: dict = {}

    def __init__(self, high_model: str = "models/ppo_curriculum/ppo01/latest.zip", lookahead: float = 0.4,
                 reward: dict | None = None):
        super().__init__()
        from stable_baselines3 import PPO

        from housekeeper.scripts.train_ppo_curriculum import STAGES, CurriculumAssistEnv
        self.reward_config = LowLevelRewardConfig(**(reward or {}))
        self.high = PPO.load(high_model, device="cpu")
        self.controller = BridgedController(self._ask, lookahead)
        self.env = CurriculumAssistEnv(stage=len(STAGES) - 1, controller=self.controller)
        self.env.frame_hook = self._on_tick
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        low = np.concatenate([np.zeros(NUM_LIDAR_BEAMS + 1), -np.ones(4), [0.0], -np.ones(2)])
        self.observation_space = spaces.Box(low.astype(np.float32), np.ones(OBS_SIZE, np.float32), dtype=np.float32)
        self._thread: threading.Thread | None = None
        self._to_main: queue.Queue = queue.Queue()
        self._to_worker: queue.Queue = queue.Queue()
        self._pending = 0.0
        self._empty = False
        self._episode_seed = None
        self._reset_trackers()

    # ---------------- helper thread side ---------------- #
    def _ask(self, observation):
        self._to_main.put(("obs", observation))
        action = self._to_worker.get()
        if action is None:
            raise _Abort
        return action

    def _run_episode(self, seed: int) -> None:
        try:
            obs, _ = self.env.reset(seed=seed)
            self._reset_trackers()
            done, info = False, {}
            while not done:
                action = int(self.high.predict(obs, deterministic=True)[0])
                obs, _, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
            self._to_main.put(("done", info))
        except _Abort:
            pass
        except BaseException as error:   # surface it in the main thread
            self._to_main.put(("error", error))

    def _reset_trackers(self) -> None:
        self._collisions_seen = 0
        self._calls_seen = self.controller.calls
        self._person_hit_counted = False
        self._previous_command = None
        self._ticks_since_call = 0

    def _on_tick(self) -> None:
        """After every control tick (10 Hz): the reward terms of that tick."""
        cfg, env, ctrl = self.reward_config, self.env, self.controller
        robot = env.world.robot
        reward = cfg.collision * (env._collisions - self._collisions_seen)
        self._collisions_seen = env._collisions
        if robot.bumper_pressed():
            reward += cfg.contact
        hit = env._events.get("collision_with_person", False)
        if hit and not self._person_hit_counted:
            reward += cfg.person_collision
        self._person_hit_counted = bool(hit)
        if ctrl.calls > self._calls_seen:       # the network drove during this tick
            self._calls_seen = ctrl.calls
            x0, y0, _ = ctrl.context["pose"]
            x1, y1, yaw = robot.true_pose()
            wx, wy = ctrl.context["waypoint"]
            to_waypoint = np.array([wx - x0, wy - y0])
            distance = float(np.hypot(*to_waypoint))
            v, _w = ctrl.context["command"]
            if distance > 1e-6:
                progress = float(np.dot([x1 - x0, y1 - y0], to_waypoint / distance))
                reward += cfg.progress * min(progress, SCRIPTED_MAX_SPEED * env.config.control_dt)
                bearing = float(np.arctan2(wy - y0, wx - x0) - ctrl.context["pose"][2])
                bearing = abs((bearing + np.pi) % (2 * np.pi) - np.pi)
                if v > 0:
                    reward += cfg.heading * bearing / np.pi
                reward += cfg.overspeed * max(0.0, v - SCRIPTED_MAX_SPEED * max(0.0, np.cos(bearing)) ** 3)
                if ctrl.context["is_final"]:
                    reward += cfg.arrival * max(0.0, v - (0.8 * distance + 0.05))
            person_distance = env.world.robot_person_distance()
            if person_distance < PERSON_SPACE and v > 0:
                reward += cfg.person_speed * v * (PERSON_SPACE - person_distance) / PERSON_SPACE
            action = np.asarray(ctrl._prev_action)
            if self._previous_command is not None and self._ticks_since_call == 0:
                reward += cfg.smoothness * float(np.sum((action - self._previous_command) ** 2))
            self._previous_command, self._ticks_since_call = action.copy(), 0
        else:
            self._ticks_since_call += 1
            if self._ticks_since_call > 1:
                self._previous_command = None
        self._pending += reward

    # ---------------- gym API (main thread) ---------------- #
    def _wait(self):
        try:
            return self._to_main.get(timeout=HANDOVER_TIMEOUT)
        except queue.Empty:
            raise RuntimeError("AssistNavEnv: the AssistEnv thread did not answer") from None

    def _stop_thread(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._to_worker.put(None)
            self._thread.join(timeout=60)
        self._thread = None
        for q in (self._to_main, self._to_worker):
            while not q.empty():
                q.get_nowait()

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        self._stop_thread()
        self._pending, self._empty = 0.0, False
        self._episode_seed = (seed if seed is not None
                              else TRAIN_FIRST_SEED + int(self.np_random.integers(0, 900_000)))
        self._thread = threading.Thread(target=self._run_episode, args=(self._episode_seed,), daemon=True)
        self._thread.start()
        kind, payload = self._wait()
        if kind == "error":
            raise payload
        if kind == "done":      # an episode without a single driving tick (never seen): nothing to learn from
            self._empty, self._last_info = True, payload
            return np.zeros(OBS_SIZE, np.float32), {}
        return payload, {"episode_seed": self._episode_seed}

    def step(self, action):
        if self._empty:
            return np.zeros(OBS_SIZE, np.float32), 0.0, False, True, self._episode_info(self._last_info)
        self._to_worker.put(np.asarray(action, dtype=np.float32))
        kind, payload = self._wait()
        if kind == "error":
            raise payload
        reward, self._pending = self._pending, 0.0
        if kind == "obs":
            return payload, reward, False, False, {}
        context = self.controller.context
        final = build_nav_observation(self.env.world.robot, context["waypoint"], self.controller._prev_action)
        return final, reward, False, True, self._episode_info(payload)

    @staticmethod
    def _episode_info(info: dict) -> dict:
        return {"collisions": info["collisions"], "falls": info["falls"],
                "falls_alerted": info["falls_alerted_count"], "help_requests": info["help_requests"],
                "help_delivered": info["help_delivered_count"]}

    def close(self) -> None:
        self._stop_thread()
        self.env.close()


EPISODE_INFO_KEYS = ("collisions", "falls", "falls_alerted", "help_requests", "help_delivered")


# --------------------------------------------------------------------------- #
#  Training
# --------------------------------------------------------------------------- #
@dataclass
class NavPPOConfig:
    start: str = ""                     # the DAgger model the policy starts from (never modified)
    name: str = "navppo"
    timesteps: int = 100_000            # PPO steps = control ticks in which the network drove
    chunk: int = 20_000                 # a checkpoint and an evaluation every `chunk` steps
    n_envs: int = 6
    n_steps: int = 512
    batch_size: int = 256
    n_epochs: int = 5
    learning_rate: float = 3e-5         # conservative: the imitation policy is already good
    clip_range: float = 0.1
    target_kl: float = 0.02
    gamma: float = 0.99
    gae_lambda: float = 0.95
    init_log_std: float = -2.0          # exploration noise std 0.135 (BC left -1.0 = 0.37, too much noise)
    value_warmup: int = 20_000          # steps with the actor frozen: the critic must learn THIS reward first
    lookahead: float = 0.4
    high_model: str = "models/ppo_curriculum/ppo01/latest.zip"
    eval_episodes: int = 50
    eval_first_seed: int = 5_000_000    # monitoring seeds: not the training ones, not 1M / 3M, not the test
    seed: int = 0
    workers_eval: int = 2


def _freeze_actor(policy, frozen: bool) -> None:
    for module in (policy.mlp_extractor.policy_net, policy.action_net):
        for parameter in module.parameters():
            parameter.requires_grad_(not frozen)
    policy.log_std.requires_grad_(not frozen)


def run_nav_ppo(config: NavPPOConfig, runs_dir) -> "Path":
    import hashlib
    import multiprocessing as mp
    from pathlib import Path

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv

    from housekeeper.rl.dagger import DaggerConfig, evaluate_round, flatten_eval, write_metrics
    from housekeeper.rl.evaluation import new_run_dir
    torch.set_num_threads(4)
    folder = new_run_dir("", config.name, root=Path(runs_dir))
    high_hash = hashlib.sha256(Path(config.high_model).read_bytes()).hexdigest()
    (folder / "config.json").write_text(json.dumps({**asdict(config), "reward": asdict(LowLevelRewardConfig()),
                                                    "high_model_sha256": high_hash}, indent=2), encoding="utf-8")

    env = make_vec_env(AssistNavEnv, n_envs=config.n_envs, seed=config.seed,
                       env_kwargs={"high_model": config.high_model, "lookahead": config.lookahead},
                       vec_env_cls=SubprocVecEnv, vec_env_kwargs={"start_method": "spawn"},
                       monitor_kwargs={"info_keywords": EPISODE_INFO_KEYS})
    model = PPO.load(config.start, env=env, device="cpu", seed=config.seed, verbose=0,
                     custom_objects={"learning_rate": config.learning_rate, "clip_range": config.clip_range,
                                     "n_steps": config.n_steps, "batch_size": config.batch_size,
                                     "n_epochs": config.n_epochs, "target_kl": config.target_kl,
                                     "gamma": config.gamma, "gae_lambda": config.gae_lambda, "ent_coef": 0.0})
    model.num_timesteps = 0
    model.ep_info_buffer = model.ep_success_buffer = None   # statistics of the old NavEnv training
    with torch.no_grad():
        model.policy.log_std.fill_(config.init_log_std)

    def checkpoint(step: int) -> str:
        path = folder / f"step_{step:07d}" / "model.zip"
        path.parent.mkdir(exist_ok=True)
        model.save(path)
        return str(path)

    eval_config = DaggerConfig(high_model=config.high_model, eval_episodes=config.eval_episodes,
                               lookahead=config.lookahead)
    context = mp.get_context("spawn")
    eval_pool = context.Pool(config.workers_eval)
    handles, metrics = {}, []

    def submit(step: int, path: str | None, label: str) -> None:
        metrics.append({"step": step, "label": label, "model": path})
        handles[len(metrics) - 1] = eval_pool.apply_async(
            evaluate_round, (f"{config.name}_{label}", path, eval_config, config.eval_first_seed))

    def collect(block: bool) -> None:
        for index, handle in list(handles.items()):
            if block or handle.ready():
                result = handle.get()
                metrics[index].update(flatten_eval(result["summary"]))
                metrics[index]["eval_folder"] = result["folder"]
                del handles[index]
                write_metrics(folder, metrics)
                print(f"[{metrics[index]['label']}] validation (seeds {config.eval_first_seed}+): "
                      f"{metrics[index]['collisions_per_episode']:.2f} collisions/episode, "
                      f"{metrics[index]['collisions_per_100m']} per 100 m, help {metrics[index]['help_delivered']}/"
                      f"{metrics[index]['help_requests']}, falls alerted {metrics[index]['falls_alerted']}/"
                      f"{metrics[index]['falls']}", flush=True)

    try:
        submit(0, config.start, "start")
        submit(0, None, "scripted")
        done = 0
        if config.value_warmup:
            _freeze_actor(model.policy, True)
            print(f"critic warm-up: {config.value_warmup} steps with the actor frozen", flush=True)
            model.learn(config.value_warmup, reset_num_timesteps=False, progress_bar=False)
            _freeze_actor(model.policy, False)
            done = model.num_timesteps
            _log_training(model, "warm-up")
        while done < config.timesteps + config.value_warmup:
            model.learn(min(config.chunk, config.timesteps + config.value_warmup - done),
                        reset_num_timesteps=False, progress_bar=False)
            done = model.num_timesteps
            step = done - config.value_warmup
            _log_training(model, f"step {step}")
            submit(step, checkpoint(step), f"step{step}")
            collect(block=False)
        collect(block=True)
    finally:
        eval_pool.terminate()
        env.close()
    return folder


def _log_training(model, label: str) -> None:
    buffer = list(model.ep_info_buffer)
    if not buffer:
        return
    print(f"[{label}] training episodes: return {np.mean([e['r'] for e in buffer]):.1f}, "
          f"collisions {np.mean([e['collisions'] for e in buffer]):.2f}/episode, "
          f"help {np.mean([e['help_delivered'] for e in buffer]):.2f}, std "
          f"{float(np.exp(model.policy.log_std.detach().numpy()).mean()):.3f}", flush=True)
