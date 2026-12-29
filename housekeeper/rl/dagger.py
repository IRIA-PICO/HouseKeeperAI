r"""DAgger INSIDE AssistEnv: the student drives, the ScriptedController says what it would have done.

Why: the policies are trained in NavEnv (fixed goals 1-3.5 m, no assistive task) and used in AssistEnv
(a moving waypoint 0.1-1 m away, produced by the BehaviorExecutor). DAgger collects the states the
STUDENT visits in the real conditions and labels them with the expert, so the student learns to recover
from its own mistakes (Ross et al. 2011).

Pieces
  DaggerController    a LowLevelController. The student (the network) drives. Every time it is called,
                      a shadow ScriptedController is asked what it would command for the SAME state
                      (same robot, same waypoint, same is_final), which is the label. The shadow only
                      reads the robot, it never writes to the simulation, so the queries do not change
                      what happens (tests/test_dagger.py checks it). Optionally the expert drives with
                      probability beta (a gentler start, as in the original DAgger).
  Local goal          the expert and the student receive the SAME waypoint. For that the student uses the
                      lookahead of the ScriptedController (0.4 m); this is a setting of the executor, not a
                      patch on the output of the network.
  collect_episodes    plays AssistEnv episodes with the frozen high-level PPO of Lucia (never trained or
                      modified) and returns the visited observations, the expert actions and extra
                      features (is_final, backup state, path turn ...) that are NOT in the observation,
                      to study whether the 24 observations are enough (observation_check).
  train_round         continues training the student's actor by weighted regression on the aggregate
                      of ALL the data so far (the NavEnv demonstrations + every round). Ticks within
                      3 s before a collision, and ticks near corners / near waypoints, weigh more.
  run_dagger          the loop: collect with model k-1, evaluate model k-1 (in parallel), aggregate,
                      train model k, save a checkpoint. Evaluation is the same as diagnose_assist
                      (seeds 1_000_000+), with NO speed cap and NO angular gate: what the net learned.

Seeds: collection 2_000_000 + 1000 * round + i (never used in evaluation, validation or test).
"""

from __future__ import annotations

import csv
import json
import multiprocessing as mp
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from housekeeper.envs.behaviors import _point_along_path
from housekeeper.envs.controllers import LowLevelController, ScriptedController
from housekeeper.envs.nav_env import action_to_velocity, build_nav_observation
from housekeeper.rl.policies import velocity_to_action

COLLECTION_FIRST_SEED = 2_000_000
EVAL_FIRST_SEED = 1_000_000
PRE_COLLISION_SECONDS, POST_COLLISION_SECONDS = 3.0, 1.0
FEATURES = ("is_final", "backup_active", "contact_count", "path_turn_deg", "next_bearing_deg",
            "waypoint_distance", "front_gap")


@dataclass
class DaggerConfig:
    student: str = ""                    # .zip of the student (best BC + PPO)
    demos: str = ""                      # NavEnv demonstrations folder (kept in the aggregate)
    name: str = "dagger"
    rounds: int = 4
    episodes_per_round: int = 60
    epochs: int = 30
    learning_rate: float = 3e-4
    batch_size: int = 256
    lookahead: float = 0.4               # the ScriptedController's: expert and student share the waypoint
    beta: list[float] = field(default_factory=lambda: [0.0])   # expert-drives probability, per round (last repeats)
    weight_pre_collision: float = 3.0    # ticks from 3 s before to 1 s after a collision
    weight_hard: float = 2.0             # near a corner, a close waypoint, an obstacle ahead, backing up
    val_every: int = 7                   # every 7th episode is held out to monitor the fit
    workers: int = 6
    eval_episodes: int = 100
    high_model: str = "models/ppo_curriculum/ppo01/latest.zip"
    seed: int = 0


# --------------------------------------------------------------------------- #
#  The controller
# --------------------------------------------------------------------------- #
class DaggerController(LowLevelController):
    """The student drives; a shadow ScriptedController labels every state (see the module docstring)."""

    def __init__(self, predict, lookahead: float = 0.4, beta: float = 0.0, collect: bool = True,
                 rng: np.random.Generator | None = None):
        self.predict, self.lookahead, self.beta, self.collect = predict, lookahead, beta, collect
        self.rng = rng or np.random.default_rng(0)
        self.expert = ScriptedController()
        self.env = None          # AssistEnv, only to read the planned path for the extra features
        self.now = 0.0           # simulated time, updated by the frame hook
        self.records: list[tuple] = []
        self.reset()

    def reset(self) -> None:
        self._prev_action = np.zeros(2, np.float32)
        self.expert.reset()

    def velocity(self, robot, waypoint, is_final):
        observation = build_nav_observation(robot, waypoint, self._prev_action)
        action = np.clip(np.asarray(self.predict(observation), dtype=np.float32).reshape(2), -1.0, 1.0)
        if self.collect:
            contact_before = self.expert._contact_count
            expert_v, expert_w = self.expert.velocity(robot, waypoint, is_final)   # read-only on the simulation
            expert_action = velocity_to_action(expert_v, expert_w)
            expert_drives = self.beta > 0 and self.rng.random() < self.beta
            self.records.append((observation, action, expert_action, expert_drives, self.now,
                                 *self._features(robot, waypoint, is_final, contact_before, expert_v)))
            if expert_drives:
                action = expert_action
        self._prev_action = action.astype(np.float32)
        return action_to_velocity(action)

    def _features(self, robot, waypoint, is_final, contact_before, expert_v) -> tuple:
        x, y, yaw = robot.true_pose()
        path_turn = next_bearing = 0.0
        path = self.env.executor._path if self.env is not None else None
        if path:
            beyond, _ = _point_along_path((x, y), path, self.lookahead + 0.6)
            first, second = np.subtract(waypoint, (x, y)), np.subtract(beyond, waypoint)
            if np.hypot(*first) > 1e-3 and np.hypot(*second) > 1e-3:
                angle = np.arctan2(second[1], second[0]) - np.arctan2(first[1], first[0])
                path_turn = abs(float(np.degrees((angle + np.pi) % (2 * np.pi) - np.pi)))
            heading = np.arctan2(beyond[1] - y, beyond[0] - x) - yaw
            next_bearing = float(np.degrees((heading + np.pi) % (2 * np.pi) - np.pi))
        front = float(robot.read_lidar()[list(ScriptedController._front_beams)].min())
        return (float(is_final), float(expert_v < 0), float(contact_before), path_turn, next_bearing,
                float(np.hypot(waypoint[0] - x, waypoint[1] - y)), front)


# --------------------------------------------------------------------------- #
#  Collection (runs in worker processes)
# --------------------------------------------------------------------------- #
def load_predict(model_path: str):
    from stable_baselines3 import PPO
    policy = PPO.load(model_path, device="cpu")
    return lambda obs: policy.predict(obs, deterministic=True)[0]


def collect_episodes(model_path: str, seeds: list[int], lookahead: float, beta: float, high_model: str,
                     worker_seed: int = 0) -> dict:
    """Play AssistEnv episodes with the student driving. Returns arrays + one row per episode."""
    import torch
    from stable_baselines3 import PPO

    from housekeeper.envs.actions import Action
    from housekeeper.scripts.train_ppo_curriculum import STAGES, CurriculumAssistEnv
    torch.set_num_threads(1)
    high = PPO.load(high_model, device="cpu")
    controller = DaggerController(load_predict(model_path), lookahead, beta, True, np.random.default_rng(worker_seed))
    env = CurriculumAssistEnv(stage=len(STAGES) - 1, controller=controller)
    controller.env = env
    state = {"collisions": 0, "hits": []}

    def on_tick():
        controller.now = env.world.time
        if env._collisions > state["collisions"]:
            state["hits"].append(env.world.time)
        state["collisions"] = env._collisions

    env.frame_hook = on_tick
    rows, episodes = [], []
    for seed in seeds:
        controller.records.clear()
        state.update(collisions=0, hits=[])
        obs, _ = env.reset(seed=seed)
        controller.now = 0.0
        done = False
        while not done:
            obs, _, terminated, truncated, info = env.step(int(Action(int(high.predict(obs, deterministic=True)[0]))))
            done = terminated or truncated
        for record in controller.records:
            t = record[4]
            near_hit = any(h - PRE_COLLISION_SECONDS <= t <= h + POST_COLLISION_SECONDS for h in state["hits"])
            rows.append((*record, float(near_hit), float(seed)))
        episodes.append({"seed": seed, "collisions": int(info["collisions"]), "falls": int(info["falls"]),
                         "ticks": len(controller.records)})
    env.close()
    return {"rows": rows, "episodes": episodes}


COLUMNS = ("obs", "student", "expert", "expert_drives", "time", *FEATURES, "pre_collision", "seed")


def stack(rows: list[tuple]) -> dict[str, np.ndarray]:
    """list of record tuples -> dict of arrays (obs (N,24), student/expert (N,2), the rest (N,))."""
    out = {"obs": np.array([r[0] for r in rows], np.float32).reshape(-1, 24),
           "student": np.array([r[1] for r in rows], np.float32).reshape(-1, 2),
           "expert": np.array([r[2] for r in rows], np.float32).reshape(-1, 2)}
    for i, key in enumerate(COLUMNS[3:], start=3):
        out[key] = np.array([r[i] for r in rows], np.float32)
    return out


def sample_weights(data: dict[str, np.ndarray], config: DaggerConfig) -> np.ndarray:
    """Pre-collision ticks and the hard situations count more (they are what the student gets wrong)."""
    weight = np.ones(len(data["obs"]), np.float32)
    weight[data["pre_collision"] > 0] *= config.weight_pre_collision
    hard = ((data["path_turn_deg"] > 45) | (data["waypoint_distance"] < 0.25) | (data["front_gap"] < 0.4)
            | (data["backup_active"] > 0))
    weight[hard] *= config.weight_hard
    return weight


# --------------------------------------------------------------------------- #
#  Training
# --------------------------------------------------------------------------- #
def fit_actor(policy, x, y, w, val, epochs, lr, batch_size, rng, label="") -> dict:
    """Weighted MSE regression of the actor mean on the expert actions (the weights pick the samples)."""
    import torch
    from torch import nn
    parameters = list(policy.mlp_extractor.policy_net.parameters()) + list(policy.action_net.parameters())

    def predict(inputs):
        latent_pi, _ = policy.mlp_extractor(policy.extract_features(inputs, policy.pi_features_extractor))
        return policy.action_net(latent_pi)

    policy.set_training_mode(True)
    optimiser, loss_fn = torch.optim.Adam(parameters, lr=lr), nn.MSELoss()
    x_t, y_t = torch.as_tensor(x), torch.as_tensor(y)
    probabilities = w / w.sum()
    history = []
    for epoch in range(1, epochs + 1):
        draw = rng.choice(len(x), size=len(x), p=probabilities)
        losses = []
        for batch in np.array_split(draw, max(1, len(draw) // batch_size)):
            loss = loss_fn(predict(x_t[batch]), y_t[batch])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            losses.append(loss.item())
        with torch.no_grad():
            val_mse = loss_fn(predict(torch.as_tensor(val[0])), torch.as_tensor(val[1])).item() if len(val[0]) else float("nan")
        history.append((float(np.mean(losses)), val_mse))
    policy.set_training_mode(False)
    print(f"  {label}: train MSE {history[0][0]:.4f} -> {history[-1][0]:.4f}, "
          f"held-out MSE {history[0][1]:.4f} -> {history[-1][1]:.4f}", flush=True)
    return {"train_mse_first": history[0][0], "train_mse_last": history[-1][0],
            "val_mse_first": history[0][1], "val_mse_last": history[-1][1]}


def evaluate_round(label: str, model_path: str | None, config: DaggerConfig,
                   first_seed: int = EVAL_FIRST_SEED) -> dict:
    """The same measurements as diagnose_assist (no speed cap, no angular gate). Runs in a worker."""
    from housekeeper.scripts.diagnose_assist import run
    folder = run(label, model_path, config.high_model, config.eval_episodes, first_seed,
                 lookahead=config.lookahead)
    summary = json.loads((Path(folder) / "summary.json").read_text(encoding="utf-8"))
    return {"folder": str(folder), "summary": summary}


def flatten_eval(summary: dict) -> dict:
    door = summary["by_zone"].get("door", {})
    wp = summary["waypoint"]
    return {"collisions_per_episode": summary["collisions_per_episode"],
            "collisions_per_100m": summary["collisions_per_100m"],
            "episodes_with_collision": summary["episodes_with_collision"],
            "door_collisions_per_100m": door.get("per_100m"),
            "share_hits_with_corner_ahead": wp["share_corner_ahead_over_45deg"],
            "person_collisions": summary.get("person_collisions"),
            "stuck_events_2s": summary.get("stuck_events_2s"), "stalled_seconds": summary.get("stalled_seconds"),
            "metres_driven": summary["metres_driven"],
            "help_delivered": summary["help"]["delivered"], "help_requests": summary["help"]["requests"],
            "falls": summary["falls"]["total"], "falls_alerted": summary["falls"]["alerted"]}


def beta_for(config: DaggerConfig, round_index: int) -> float:
    return config.beta[min(round_index - 1, len(config.beta) - 1)]


def run_dagger(config: DaggerConfig, runs_dir: Path) -> Path:
    import shutil

    import torch
    from stable_baselines3 import PPO

    from housekeeper.rl import demonstrations
    from housekeeper.rl.evaluation import new_run_dir
    torch.set_num_threads(4)
    rng = np.random.default_rng(config.seed)
    folder = new_run_dir("", config.name, root=Path(runs_dir))
    (folder / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")

    def checkpoint(k: int) -> str:
        path = folder / f"round_{k:02d}" / "model.zip"
        path.parent.mkdir(exist_ok=True)
        return str(path)

    model = PPO.load(config.student, device="cpu")
    model.save(checkpoint(0))          # round 0: the student as it is (best BC + PPO)
    transitions, episodes, _ = demonstrations.load(config.demos)
    keep = demonstrations.clean_episode_mask(transitions, episodes)
    base = {"obs": transitions["obs"][keep], "expert": transitions["action"][keep]}
    base_episode = transitions["episode"][keep] + 10_000_000     # distinct from the AssistEnv seeds
    print(f"NavEnv demonstrations kept in the aggregate: {len(base['obs'])} transitions", flush=True)
    aggregate: list[dict] = []
    metrics: list[dict] = []
    context = mp.get_context("spawn")
    pool, eval_pool = context.Pool(config.workers), context.Pool(2)
    evals = {}

    def collect_finished_evals(block: bool) -> None:
        for k, handle in list(evals.items()):
            if block or handle.ready():
                result = handle.get()
                metrics[k].update(flatten_eval(result["summary"]))
                metrics[k]["eval_folder"] = result["folder"]
                del evals[k]
                write_metrics(folder, metrics)
                print(f"[round {k}] evaluation done: {metrics[k]['collisions_per_episode']:.2f} collisions/episode, "
                      f"{metrics[k]['collisions_per_100m']} per 100 m", flush=True)

    try:
        for k in range(0, config.rounds + 1):
            metrics.append({"round": k, "model": checkpoint(k)})
            evals[k] = eval_pool.apply_async(evaluate_round, (f"{config.name}_r{k}", checkpoint(k), config))
            if k == config.rounds:
                break
            # 1. collect with the current student, in the real conditions
            start = time.perf_counter()
            seeds = [COLLECTION_FIRST_SEED + 1000 * k + i for i in range(config.episodes_per_round)]
            beta = beta_for(config, k + 1)
            chunks = [seeds[i::config.workers] for i in range(config.workers)]
            results = pool.starmap(collect_episodes, [(checkpoint(k), c, config.lookahead, beta, config.high_model, 100 * k + i)
                                                      for i, c in enumerate(chunks) if c])
            rows = [row for r in results for row in r["rows"]]
            new = stack(rows)
            new["weight"] = sample_weights(new, config)
            aggregate.append(new)
            np.savez_compressed(folder / f"round_{k + 1:02d}_data.npz", **new)
            episode_rows = [e for r in results for e in r["episodes"]]
            disagreement = np.abs(new["student"] - new["expert"])
            metrics[k].update({
                "collected_ticks": len(rows), "collection_beta": beta,
                "collection_collisions_per_episode": float(np.mean([e["collisions"] for e in episode_rows])),
                "student_expert_mean_abs_dv": float(disagreement[:, 0].mean() * 0.6),
                "student_expert_mean_abs_dw": float(disagreement[:, 1].mean()),
                "collect_seconds": round(time.perf_counter() - start)})
            print(f"[round {k + 1}] collected {len(rows)} ticks in {metrics[k]['collect_seconds']} s "
                  f"(collisions/episode while collecting {metrics[k]['collection_collisions_per_episode']:.2f}, "
                  f"beta {beta}); student/expert mean |dv| {metrics[k]['student_expert_mean_abs_dv']:.3f} m/s", flush=True)
            # 2. aggregate and train the next student
            x = np.concatenate([base["obs"]] + [d["obs"] for d in aggregate])
            y = np.concatenate([base["expert"]] + [d["expert"] for d in aggregate])
            w = np.concatenate([np.ones(len(base["obs"]), np.float32)] + [d["weight"] for d in aggregate])
            episode_id = np.concatenate([base_episode] + [d["seed"].astype(np.int64) for d in aggregate])
            held_out = (episode_id % config.val_every) == 0
            model = PPO.load(checkpoint(k), device="cpu")
            fit = fit_actor(model.policy, x[~held_out], y[~held_out], w[~held_out], (x[held_out], y[held_out]),
                            config.epochs, config.learning_rate, config.batch_size, rng, f"round {k + 1}")
            model.save(checkpoint(k + 1))
            metrics[k + 1 - 1].update({f"fit_{key}": value for key, value in fit.items()})
            metrics[k]["aggregate_transitions"] = len(x)
            write_metrics(folder, metrics)
            collect_finished_evals(block=False)
        collect_finished_evals(block=True)
        if aggregate:
            joined = {key: np.concatenate([d[key] for d in aggregate]) for key in aggregate[0]}
            check = observation_check(joined)
            (folder / "observation_check.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
            print("observation check (held-out MSE of the expert action, all ticks):",
                  {k: round(v["all"], 4) for k, v in check["held_out_mse"].items()}, flush=True)
    finally:
        pool.terminate()
        eval_pool.terminate()
    return folder


def write_metrics(folder: Path, metrics: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in metrics for key in row))
    with open(folder / "metrics.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(metrics)
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- #
#  Do the 24 observations determine the expert's action?
# --------------------------------------------------------------------------- #
def observation_check(data: dict[str, np.ndarray], epochs: int = 40, seed: int = 0) -> dict:
    """Train small networks from scratch on the DAgger data with the 24 observations and with extra
    information, and compare the error on held-out episodes (overall and in the hard situations).

    If an extra input lowers the error a lot exactly where the student fails, the 24 observations
    are missing that information. Extra inputs: is_final; backup/contact state (a memory the
    expert has and the observation only hints at through the bumper); the turn of the path after the
    waypoint and the bearing of the next point of the path.
    """
    import torch
    from torch import nn
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    obs, target = data["obs"], data["expert"]
    extra = {
        "is_final": data["is_final"][:, None],
        "backup_state": np.stack([data["backup_active"], data["contact_count"] / 6.0], axis=1),
        "path_ahead": np.stack([data["path_turn_deg"] / 180.0, np.sin(np.radians(data["next_bearing_deg"])),
                                np.cos(np.radians(data["next_bearing_deg"]))], axis=1),
    }
    variants = {"obs24": obs, "obs24+is_final": np.hstack([obs, extra["is_final"]]),
                "obs24+backup_state": np.hstack([obs, extra["backup_state"]]),
                "obs24+path_ahead": np.hstack([obs, extra["path_ahead"]]),
                "obs24+all": np.hstack([obs, *extra.values()])}
    held = (data["seed"].astype(np.int64) % 5) == 0
    subsets = {"all": np.ones(len(obs), bool), "is_final": data["is_final"] > 0,
               "backing_up": data["backup_active"] > 0, "corner_ahead": data["path_turn_deg"] > 45,
               "waypoint<0.25": data["waypoint_distance"] < 0.25, "pre_collision": data["pre_collision"] > 0}
    out = {"transitions": int(len(obs)), "held_out_transitions": int(held.sum()),
           "subset_sizes_held_out": {k: int((m & held).sum()) for k, m in subsets.items()}, "held_out_mse": {}}
    for name, features in variants.items():
        net = nn.Sequential(nn.Linear(features.shape[1], 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 2))
        optimiser = torch.optim.Adam(net.parameters(), lr=1e-3)
        x_train, y_train = torch.as_tensor(features[~held], dtype=torch.float32), torch.as_tensor(target[~held])
        for _ in range(epochs):
            order = rng.permutation(len(x_train))
            for batch in np.array_split(order, max(1, len(order) // 256)):
                loss = nn.functional.mse_loss(net(x_train[batch]), y_train[batch])
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
        with torch.no_grad():
            error = ((net(torch.as_tensor(features, dtype=torch.float32)).numpy() - target) ** 2).mean(axis=1)
        out["held_out_mse"][name] = {k: (float(error[m & held].mean()) if (m & held).any() else None)
                                     for k, m in subsets.items()}
    return out
