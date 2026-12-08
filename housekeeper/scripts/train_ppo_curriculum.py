"""PPO + curriculum learning on HK01Assist-v0.

Usage (from the HouseKeeperAI folder, with the .venv activated):
    python -m housekeeper.scripts.train_ppo_curriculum --run ppo01
    python -m housekeeper.scripts.train_ppo_curriculum --run ppo01 --resume   # continue
    python -m housekeeper.scripts.train_ppo_curriculum --run nocurr01 --no-curriculum
    python -m housekeeper.scripts.train_ppo_curriculum --run ppo01 --eval --render --episodes 5
    tensorboard --logdir logs                                           # another terminal

To move the robot with a trained low-level policy instead of the scripted one:
    add  --nav-model models/nav/curr_s3/final_model.zip  (also when resuming or evaluating)

Stop it with Ctrl+C: the model is saved before exiting.

Output
    models/ppo_curriculum/<run>/latest.zip         last model (used by --resume and --eval)
    models/ppo_curriculum/<run>/stageN_passed.zip  model at the moment it passed stage N
    models/ppo_curriculum/<run>/checkpoints/       periodic copies
    models/ppo_curriculum/<run>/state.json         current curriculum stage
    logs/ppo_curriculum/<run>/                     TensorBoard events, progress CSV, episode CSVs

Curriculum: a stage is passed when, over the last `--window` episodes, the robot
attends at least `threshold` of the help requests AND (if the stage has falls)
reports at least `threshold` of the falls. These are real outcomes, not reward.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from housekeeper.envs.assist_env import AssistEnv
from housekeeper.envs.behaviors import Action
from housekeeper.envs.controllers import PolicyController
from housekeeper.envs.person import PersonConfig

_NO_FALLS = {"fall_rate_walking": 0.0, "fall_rate_standing": 0.0}

# From easy to the full task. "person" overrides PersonConfig fields.
# num_obstacles=None means random (3..6). Thresholds are first guesses: tune them.
STAGES = [
    {"name": "solo_peticiones", "threshold": 0.70, "falls": False, "num_obstacles": 0,
     "person": {**_NO_FALLS, "p_help_after_rest": 0.7, "p_help_after_activity": 0.6}},
    {"name": "peticiones_y_caidas", "threshold": 0.70, "falls": True, "num_obstacles": 0,
     "person": {"p_help_after_rest": 0.5, "p_help_after_activity": 0.4,
                "fall_rate_walking": 0.02, "fall_rate_standing": 0.005}},
    {"name": "con_obstaculos", "threshold": 0.70, "falls": True, "num_obstacles": 3,
     "person": {"fall_rate_walking": 0.012, "fall_rate_standing": 0.003}},
    {"name": "tarea_completa", "threshold": 0.75, "falls": True, "num_obstacles": None,
     "person": {}},
]

# Episode counters copied from the last info of each episode.
OUTCOMES = ("help_delivered_count", "requests_ignored", "falls_alerted_count",
            "falls_ignored_count", "collisions")


class CurriculumAssistEnv(AssistEnv):
    """AssistEnv whose difficulty can be changed while training."""

    def __init__(self, stage: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.stage = self._episode_stage = stage

    def set_stage(self, stage: int) -> None:
        """Takes effect from the next episode."""
        self.stage = stage

    def reset(self, **kwargs):
        self._episode_stage = self.stage
        settings = STAGES[self.stage]
        self.config = type(self.config)(**{**vars(self.config),
                                           "num_obstacles": settings["num_obstacles"]})
        self.world.person.config = PersonConfig(**settings["person"])
        return super().reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        info["stage"] = self._episode_stage
        return obs, reward, terminated, truncated, info


def make_controller(nav_model: str | None):
    if nav_model is None:
        return None   # AssistEnv uses the scripted controller
    policy = PPO.load(nav_model, device="cpu")
    return PolicyController(lambda obs: policy.predict(obs, deterministic=True)[0])


def make_env(seed: int, stage: int, monitor_file: str, nav_model: str | None):
    def _init():
        torch.set_num_threads(1)
        env = CurriculumAssistEnv(stage=stage, controller=make_controller(nav_model))
        env.action_space.seed(seed)
        return Monitor(env, monitor_file, info_keywords=(*OUTCOMES, "stage"))
    return _init


def success_rates(episodes) -> tuple[float | None, float | None]:
    """(share of requests attended, share of falls reported); None if there were none."""
    total = Counter()
    for info in episodes:
        total.update({k: info[k] for k in OUTCOMES})

    def share(good, bad):
        return total[good] / (total[good] + total[bad]) if total[good] + total[bad] else None

    return (share("help_delivered_count", "requests_ignored"),
            share("falls_alerted_count", "falls_ignored_count"))


def final_rates(episodes) -> dict:
    """Like success_rates, but what is still unattended when an episode ends also counts.

    For evaluation only (the curriculum keeps using success_rates). Needs the LAST
    info of each episode.
    """
    pending_help = [e["help_waiting_time"] for e in episodes if e["person_asking_help"]]
    pending_falls = [e["fall_waiting_time"] for e in episodes
                     if e["person_fallen"] and not e["alert_active"]]

    def summary(good, bad, pending):
        done = sum(e[good] for e in episodes)
        total = done + sum(e[bad] for e in episodes) + len(pending)
        return {"rate": done / total if total else None, "done": done, "total": total,
                "pending": len(pending),
                "pending_wait": float(np.mean(pending)) if pending else 0.0}

    return {"help": summary("help_delivered_count", "requests_ignored", pending_help),
            "falls": summary("falls_alerted_count", "falls_ignored_count", pending_falls)}


class CurriculumCallback(BaseCallback):
    def __init__(self, stage: int, model_dir: Path, window: int, threshold: float | None,
                 checkpoint_every: int):
        super().__init__()
        self.stage = stage
        self.model_dir = model_dir
        self.window = window
        self.threshold_override = threshold
        self.checkpoint_every = checkpoint_every
        self.episodes: deque[dict] = deque(maxlen=window)
        self.reward_terms: dict[str, list[float]] = defaultdict(list)
        self.actions: Counter = Counter()
        self._next_checkpoint = 0

    def save_latest(self) -> None:
        self.model.save(self.model_dir / "latest")
        state = {"stage": self.stage, "stage_name": STAGES[self.stage]["name"],
                 "num_timesteps": int(self.model.num_timesteps)}
        (self.model_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")

    def _on_training_start(self) -> None:
        self._next_checkpoint = self.num_timesteps + self.checkpoint_every

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            for name, value in info.get("reward_terms", {}).items():
                self.reward_terms[name].append(float(value))
            self.actions[info["action_name"]] += 1
            # Episodes started in the previous stage do not count for this one.
            if done and info["stage"] == self.stage:
                self.episodes.append({k: info[k] for k in OUTCOMES})
        return True

    def _on_rollout_end(self) -> None:
        help_rate, fall_rate = success_rates(self.episodes)
        self.logger.record("curriculum/stage", self.stage + 1)
        if help_rate is not None:
            self.logger.record("curriculum/help_rate", help_rate)
        if fall_rate is not None:
            self.logger.record("curriculum/fall_report_rate", fall_rate)
        if self.episodes:
            self.logger.record("curriculum/collisions_per_episode",
                               float(np.mean([e["collisions"] for e in self.episodes])))
        # Means per decision. The action shares help to spot odd behaviour (reward hacking).
        for name, values in self.reward_terms.items():
            self.logger.record(f"reward_terms/{name}", float(np.mean(values)))
        total = sum(self.actions.values())
        for action in Action:
            self.logger.record(f"actions/{action.name}", self.actions[action.name] / total)
        self.reward_terms.clear()
        self.actions.clear()

        settings = STAGES[self.stage]
        threshold = (settings["threshold"] if self.threshold_override is None
                     else self.threshold_override)
        needed = [help_rate, fall_rate] if settings["falls"] else [help_rate]
        passed = len(self.episodes) == self.window and all(r is not None and r >= threshold
                                                           for r in needed)
        if passed:
            self.model.save(self.model_dir / f"stage{self.stage + 1}_passed")
            print(f"\n*** Etapa {self.stage + 1} ({settings['name']}) superada "
                  f"en el paso {self.num_timesteps} ***")
            if self.stage + 1 < len(STAGES):
                self.stage += 1
                self.training_env.env_method("set_stage", self.stage)
                self.episodes.clear()
                print(f"*** Pasa a la etapa {self.stage + 1}: {STAGES[self.stage]['name']} ***\n")

        self.save_latest()
        if self.num_timesteps >= self._next_checkpoint:
            self.model.save(self.model_dir / "checkpoints" / f"step_{self.num_timesteps}")
            self._next_checkpoint += self.checkpoint_every


def evaluate(args, latest: Path) -> None:
    model = PPO.load(latest, device="cpu")
    stage = len(STAGES) if args.stage is None else args.stage
    env = CurriculumAssistEnv(stage=stage - 1, controller=make_controller(args.nav_model),
                              render_mode="human" if args.render else None)
    episodes, returns, actions = [], [], Counter()
    for episode in range(args.episodes):
        obs, info = env.reset(seed=1_000_000 + episode)   # not seen in training
        done, total = False, 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            actions[info["action_name"]] += 1
            total += reward
            done = terminated or truncated
        episodes.append(info)
        returns.append(total)
    env.close()

    help_rate, fall_rate = success_rates(episodes)
    print(f"\nEtapa {stage} ({STAGES[stage - 1]['name']}), {args.episodes} episodios")
    print(f"  recompensa media:    {np.mean(returns):.1f}")
    print(f"  peticiones atendidas: {'sin peticiones' if help_rate is None else f'{help_rate:.0%}'}")
    print(f"  caidas avisadas:      {'sin caidas' if fall_rate is None else f'{fall_rate:.0%}'}")
    print(f"  colisiones/episodio:  {np.mean([e['collisions'] for e in episodes]):.2f}")
    print("  Contando lo que queda pendiente al acabar el episodio:")
    for label, r in zip(("peticiones atendidas", "caidas avisadas"), final_rates(episodes).values()):
        if r["rate"] is None:
            print(f"    {label}: ninguna")
        else:
            print(f"    {label}: {r['rate']:.0%} ({r['done']}/{r['total']}), "
                  f"pendientes {r['pending']} (espera media {r['pending_wait']:.1f} s)")
    print("  acciones: " + ", ".join(f"{name} {n / sum(actions.values()):.0%}"
                                     for name, n in actions.most_common()))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default=time.strftime("ppo_%Y%m%d_%H%M"), help="run name")
    parser.add_argument("--resume", action="store_true", help="continue the run named --run")
    parser.add_argument("--timesteps", type=int, default=1_000_000,
                        help="total decisions, including those before --resume")
    parser.add_argument("--n-envs", type=int, default=8, help="parallel environments")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-curriculum", action="store_true",
                        help="train on the full task from the first step")
    parser.add_argument("--window", type=int, default=100, help="episodes to judge a stage")
    parser.add_argument("--threshold", type=float, default=None,
                        help="same threshold for all stages (default: per stage)")
    parser.add_argument("--checkpoint-every", type=int, default=100_000)
    parser.add_argument("--n-steps", type=int, default=256, help="PPO steps per env and update")
    parser.add_argument("--nav-model", default=None, help="trained low-level policy (.zip)")
    parser.add_argument("--out", type=Path, default=Path("."), help="folder for models/ and logs/")
    parser.add_argument("--eval", action="store_true", help="evaluate instead of training")
    parser.add_argument("--episodes", type=int, default=50, help="with --eval")
    parser.add_argument("--stage", type=int, default=None, choices=range(1, len(STAGES) + 1),
                        help="with --eval (default: full task)")
    parser.add_argument("--render", action="store_true", help="with --eval: MuJoCo window")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_dir = args.out / "models" / "ppo_curriculum" / args.run
    latest = model_dir / "latest.zip"

    if (args.resume or args.eval) and not latest.exists():
        raise SystemExit(f"No existe {latest}. Revisa --run.")
    if args.eval:
        evaluate(args, latest)
        return
    if not args.resume and latest.exists():
        raise SystemExit(f"La ejecucion '{args.run}' ya existe. Usa --resume o cambia --run.")

    stage = len(STAGES) - 1 if args.no_curriculum else 0
    if args.resume:
        stage = json.loads((model_dir / "state.json").read_text(encoding="utf-8"))["stage"]
    (model_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    # A new folder for each launch, so that resuming does not overwrite the CSV files.
    session = args.out / "logs" / "ppo_curriculum" / args.run / time.strftime("%Y%m%d_%H%M%S")
    session.mkdir(parents=True)
    settings = {**{k: str(v) for k, v in vars(args).items()}, "stages": STAGES}
    (session / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    # A resumed run must not repeat the same episodes.
    seed = args.seed + int(time.time()) % 100_000 if args.resume else args.seed
    env_fns = [make_env(seed + i, stage, str(session / f"env{i}"), args.nav_model)
               for i in range(args.n_envs)]
    env = SubprocVecEnv(env_fns) if args.n_envs > 1 else DummyVecEnv(env_fns)
    env.seed(seed)

    if args.resume:
        model = PPO.load(latest, env=env, device="cpu")
    else:
        model = PPO(
            "MlpPolicy", env, device="cpu", seed=args.seed, verbose=1,
            learning_rate=3e-4, n_steps=args.n_steps, batch_size=128, n_epochs=10,
            gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01,
            policy_kwargs={"net_arch": [128, 128]},
        )
    model.set_logger(configure(str(session), ["stdout", "csv", "tensorboard"]))
    torch.set_num_threads(4)

    callback = CurriculumCallback(stage, model_dir, args.window, args.threshold,
                                  args.checkpoint_every)
    remaining = args.timesteps - model.num_timesteps
    if remaining <= 0:
        env.close()
        raise SystemExit(f"Ya hay {model.num_timesteps} pasos. Sube --timesteps para seguir.")

    print(f"Ejecucion '{args.run}': etapa {stage + 1}/{len(STAGES)}, "
          f"{args.n_envs} entornos, {remaining} pasos por delante.")
    try:
        model.learn(remaining, callback=callback, reset_num_timesteps=not args.resume)
    except KeyboardInterrupt:
        print("\nInterrumpido por el usuario.")
    finally:
        callback.model = model
        callback.save_latest()
        print(f"Modelo guardado en {latest} (etapa {callback.stage + 1})")
        try:
            env.close()
        except (BrokenPipeError, EOFError, ConnectionError):
            pass   # on Windows, Ctrl+C also stops the worker processes


if __name__ == "__main__":
    main()
