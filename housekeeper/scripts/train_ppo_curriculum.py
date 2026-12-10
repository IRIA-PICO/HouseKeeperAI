"""PPO + curriculum learning on HK01Assist-v0.

Usage (from the HouseKeeperAI folder, with the .venv activated):
    python -m housekeeper.scripts.train_ppo_curriculum --run ppo01
    python -m housekeeper.scripts.train_ppo_curriculum --run ppo01 --resume   # continue
    python -m housekeeper.scripts.train_ppo_curriculum --run nocurr01 --no-curriculum
    python -m housekeeper.scripts.train_ppo_curriculum --run ppo01 --eval --render --episodes 5
    tensorboard --logdir logs                                           # another terminal

To move the robot with a trained low-level policy instead of the scripted one:
    add  --nav-model models/nav/curr_s3/final_model.zip  (also when resuming or evaluating)
    The waypoint distance (lookahead) is read from controller.json next to the model (0.4 m for
    dagger_s2_r4 and dagger_ppo_s2); --nav-lookahead overrides it.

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
from stable_baselines3.common.utils import get_schedule_fn
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from housekeeper.envs.assist_env import AssistEnv
from housekeeper.envs.behaviors import Action
from housekeeper.rl.nav_model import load_nav_controller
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


def make_controller(nav_model: str | None, nav_lookahead: float | None = None):
    if nav_model is None:
        return None   # AssistEnv uses the scripted controller
    # the lookahead comes from controller.json next to the model unless --nav-lookahead is given
    return load_nav_controller(nav_model, nav_lookahead)


def make_env(seed: int, stage: int, monitor_file: str, nav_model: str | None,
             nav_lookahead: float | None = None):
    def _init():
        torch.set_num_threads(1)
        env = CurriculumAssistEnv(stage=stage, controller=make_controller(nav_model, nav_lookahead))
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


class PeriodicEvalCallback(BaseCallback):
    """Every `every` timesteps, evaluate the model being trained on fixed TUNING seeds.

    Uses the same frozen low-level controller as training, in separate worker processes.
    Seeds must not be the validation (25000+) nor the final test (40000+) ones.
    Writes <session>/eval_history.csv and keeps models/<run>/best_eval.zip (by mean reward).
    """

    def __init__(self, every: int, episodes: int, first_seed: int, nav_model, nav_lookahead,
                 model_dir: Path, session: Path, workers: int = 8):
        super().__init__()
        self.every, self.episodes, self.first_seed = every, episodes, first_seed
        self.nav_model, self.nav_lookahead = nav_model, nav_lookahead
        self.model_dir, self.session, self.workers = model_dir, session, workers
        self.best = -float("inf")
        self._next = 0
        self._pool = None

    def _evaluate(self) -> None:
        from housekeeper.rl import assist_evaluation as ae
        if self._pool is None:
            self._pool = ae.make_pool(self.workers)
        tmp = self.session / "_eval_tmp.zip"
        self.model.save(tmp)
        eps, _ = ae.evaluate_parallel(tmp, self.nav_model or ae.SCRIPTED,
                                      range(self.first_seed, self.first_seed + self.episodes),
                                      self._pool, self.nav_lookahead)
        s = ae.summarize(eps)
        row = {"timesteps": self.num_timesteps, "reward": s["reward_mean"], "help_rate": s["help_rate"],
               "fall_rate": s["fall_rate"], "help_response_s": s["help_response_s_mean"],
               "false_alarms": s["false_alarms"], "unwanted_offers": s["unwanted_offers"],
               "collisions_per_episode": s["collisions_per_episode"],
               "person_collision_steps": s["person_collision_steps_total"]}
        path = self.session / "eval_history.csv"
        new = not path.exists()
        with open(path, "a", encoding="utf-8") as f:
            if new:
                f.write(",".join(row) + "\n")
            f.write(",".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in row.values()) + "\n")
        for k, v in row.items():
            if k != "timesteps":
                self.logger.record(f"eval/{k}", v)
        if s["reward_mean"] > self.best:
            self.best = s["reward_mean"]
            self.model.save(self.model_dir / "best_eval")
        print(f"\n[eval @ {self.num_timesteps}] reward {row['reward']:+.2f} help {row['help_rate']:.0%} "
              f"falls {row['fall_rate']:.0%} false_alarms {row['false_alarms']} "
              f"unwanted {row['unwanted_offers']} coll/ep {row['collisions_per_episode']:.3f}", flush=True)

    def _on_training_start(self) -> None:
        self._next = self.num_timesteps          # baseline evaluation before any update
        self._evaluate()
        self._next += self.every

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        if self.num_timesteps >= self._next:
            self._evaluate()
            self._next += self.every

    def _on_training_end(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool.join()


def evaluate(args, latest: Path) -> None:
    model = PPO.load(latest, device="cpu")
    stage = len(STAGES) if args.stage is None else args.stage
    env = CurriculumAssistEnv(stage=stage - 1, controller=make_controller(args.nav_model, args.nav_lookahead),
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
    parser.add_argument("--nav-lookahead", type=float, default=None,
                        help="waypoint distance [m]; default: the one in controller.json next to --nav-model "
                             "(0.4 for dagger_s2_r4 / dagger_ppo_s2; 1.0 if the model has no controller.json)")
    parser.add_argument("--init-from", default=None,
                        help="start a NEW run from this PPO zip (weights, optimizer, timestep count); "
                             "the curriculum stage is read from state.json next to it")
    parser.add_argument("--extra-timesteps", type=int, default=None,
                        help="train this many decisions more than the starting model (instead of --timesteps)")
    parser.add_argument("--learning-rate", type=float, default=None,
                        help="override the learning rate of a loaded model (the saved one is 3e-4)")
    parser.add_argument("--eval-every", type=int, default=0,
                        help="decisions between evaluations on tuning seeds (0 = never)")
    parser.add_argument("--eval-episodes", type=int, default=40)
    parser.add_argument("--eval-first-seed", type=int, default=30000,
                        help="tuning seeds (NOT 25000+ validation, NOT 40000+ final test)")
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
    if args.init_from and (args.resume or not Path(args.init_from).exists()):
        raise SystemExit("--init-from needs an existing zip and cannot be combined with --resume.")
    if args.eval_every and not (30000 <= args.eval_first_seed
                                and args.eval_first_seed + args.eval_episodes <= 40000):
        raise SystemExit("--eval-first-seed must keep tuning seeds in [30000, 40000).")

    stage = len(STAGES) - 1 if args.no_curriculum else 0
    if args.resume:
        stage = json.loads((model_dir / "state.json").read_text(encoding="utf-8"))["stage"]
    if args.init_from:
        src = Path(args.init_from).resolve().parent
        state_file = next((d / "state.json" for d in (src, src.parent) if (d / "state.json").exists()), None)
        if state_file is None:
            raise SystemExit(f"No state.json next to {args.init_from} (or in its parent folder).")
        stage = json.loads(state_file.read_text(encoding="utf-8"))["stage"]   # checkpoints/ -> run folder
    (model_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    # A new folder for each launch, so that resuming does not overwrite the CSV files.
    session = args.out / "logs" / "ppo_curriculum" / args.run / time.strftime("%Y%m%d_%H%M%S")
    session.mkdir(parents=True)
    from dataclasses import asdict
    from housekeeper.envs.rewards import AssistRewardWeights
    from housekeeper.rl.assist_evaluation import sha256
    extra = {"reward_weights": asdict(AssistRewardWeights()), "start_stage": stage + 1}
    if args.init_from:
        extra["init_from_sha256"] = sha256(args.init_from)
    if args.nav_model:
        from housekeeper.rl.nav_model import resolve_lookahead
        extra["nav_model_sha256"] = sha256(args.nav_model)
        extra["nav_lookahead_used"] = resolve_lookahead(args.nav_model, args.nav_lookahead)
    settings = {**{k: str(v) for k, v in vars(args).items()}, **extra, "stages": STAGES}
    (session / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    # A resumed run must not repeat the same episodes.
    seed = args.seed + int(time.time()) % 100_000 if (args.resume or args.init_from) else args.seed
    env_fns = [make_env(seed + i, stage, str(session / f"env{i}"), args.nav_model,
                    args.nav_lookahead)
               for i in range(args.n_envs)]
    env = SubprocVecEnv(env_fns) if args.n_envs > 1 else DummyVecEnv(env_fns)
    env.seed(seed)

    if args.resume or args.init_from:
        model = PPO.load(args.init_from if args.init_from else latest, env=env, device="cpu")
        if args.learning_rate is not None:
            model.learning_rate = args.learning_rate
            model.lr_schedule = get_schedule_fn(args.learning_rate)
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
    continuing = args.resume or bool(args.init_from)
    remaining = (args.extra_timesteps if args.extra_timesteps is not None
                 else args.timesteps - model.num_timesteps)
    callbacks = [callback]
    if args.eval_every:
        callbacks.append(PeriodicEvalCallback(args.eval_every, args.eval_episodes, args.eval_first_seed,
                                              args.nav_model, args.nav_lookahead, model_dir, session))
    if remaining <= 0:
        env.close()
        raise SystemExit(f"Ya hay {model.num_timesteps} pasos. Sube --timesteps para seguir.")

    print(f"Ejecucion '{args.run}': etapa {stage + 1}/{len(STAGES)}, "
          f"{args.n_envs} entornos, {remaining} pasos por delante.")
    try:
        model.learn(remaining, callback=callbacks, reset_num_timesteps=not continuing)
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
