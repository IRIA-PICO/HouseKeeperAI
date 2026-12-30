"""RLHF fine-tuning of the assistive PPO:  R_total = R_safety + R_task + lambda * R_preference (learned, frozen).

    python -m housekeeper.scripts.train_rlhf --profile companion --lam 0.1 --timesteps 2048 --eval-every 0   # smoke test
    python -m housekeeper.scripts.train_rlhf --profile companion --lam 0.1 --timesteps 20480 --seed 0
    ... the same command plus --resume                                                  # continue an interrupted run
    tensorboard --logdir logs/rlhf                                                                          # live curves

Same base policy, navigation, learning rate and full task as the control run ppo01_301k_dagger_r4; only the reward
changes. Before training it needs models/rlhf/integration.json and normalizer.json (check_reward_integration), and it
refuses a lambda with which a degenerate policy beats the best reference behaviour.
PPO collects 2048 decisions per update, so --timesteps is rounded up to a multiple of 2048.
--resume goes back to the last complete update: decisions collected after it were never learned from and are repeated,
with new episodes. The run ends with the same number of updates, but it is not bit-identical to an uninterrupted one.

Output
    models/rlhf_ppo/<run>/latest.zip, checkpoints/   the fine-tuned policy
    models/rlhf_ppo/<run>/result.json                settings and hashes before and after training
    logs/rlhf/<run>/resume<N>/                       progress.csv and monitors of the N-th continuation
    logs/rlhf/<run>/                                 progress.csv, TensorBoard, one monitor CSV per environment

progress.csv: rlhf/episode_{safety,task,preference,total} are mean returns of the episodes finished in each update.
rlhf/preference already includes lambda. eval/reward uses the ORIGINAL reward, so it can be compared with the control.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from housekeeper.pbrl.reward_composition import COMPOSED_INFO_KEYWORDS, ComposedRewardWrapper, RewardConfig
from housekeeper.scripts.pbrl_check_reward import BASE_PPO, DEGENERATE, NAV
from housekeeper.scripts.train_ppo_curriculum import (OUTCOMES, STAGES, CurriculumAssistEnv, CurriculumCallback,
                                                      PeriodicEvalCallback, make_controller)

FULL_TASK = len(STAGES) - 1
ROLLOUT = 2048          # decisions per PPO update, as in the base model (8 environments x 256)
PARTS = ("safety", "task", "preference", "total")


class RlhfEnv(ComposedRewardWrapper):
    """The composed reward, plus a fingerprint of the frozen networks that this process holds in memory."""

    def frozen_fingerprint(self) -> str:
        digest = hashlib.sha256()
        for w, b in self.composed.model.layers:
            digest.update(w.tobytes())
            digest.update(b.tobytes())
        controller = self.env.unwrapped.executor.controller
        for obs in np.random.default_rng(0).uniform(-1, 1, (16, 24)).astype(np.float32):
            digest.update(np.asarray(controller.predict(obs), dtype=np.float32).tobytes())
        return digest.hexdigest()


def make_env(monitor_file: str, config: RewardConfig):
    def _init():
        torch.set_num_threads(1)
        env = RlhfEnv(CurriculumAssistEnv(stage=FULL_TASK, controller=make_controller(NAV)), config)
        return Monitor(env, monitor_file, info_keywords=(*OUTCOMES, "stage", *COMPOSED_INFO_KEYWORDS))
    return _init


def file_hashes(reward_folder: Path) -> dict[str, str]:
    files = [Path(NAV), Path(NAV).parent / "controller.json", Path(BASE_PPO),
             *(reward_folder / name for name in ("config.json", "weights.npz", "normalizer.json"))]
    return {f.as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def saved_state(model_zip: str | Path) -> dict:
    with zipfile.ZipFile(model_zip) as z:
        return json.loads(z.read("data"))


def lambda_margin(report: dict, profile: str, lam: float) -> tuple[float, str, str]:
    """Return margin of the best reference behaviour over the best degenerate one, for any lambda."""
    table = report["models"][profile]["per_behaviour"]
    total = {name: t["obligations"] + lam * t["preference_lambda1"] for name, t in table.items()}
    reference = max((n for n in total if n not in DEGENERATE), key=total.get)
    degenerate = max((n for n in total if n in DEGENERATE), key=total.get)
    return total[reference] - total[degenerate], reference, degenerate


def check_ready(models: Path, profile: str, lam: float) -> Path:
    """Stops unless the reward model is real, calibrated, and safe with this lambda. Returns its folder."""
    folder, integration = models / f"reward_{profile}", models / "integration.json"
    for path in (folder / "config.json", folder / "weights.npz", folder / "normalizer.json", integration,
                 Path(BASE_PPO), Path(NAV)):
        if not path.exists():
            raise SystemExit(f"Missing {path}. Run first: python -m housekeeper.scripts.check_reward_integration "
                             f"--models {models}")
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if config.get("is_mock") or config.get("profile") != profile:
        raise SystemExit(f"{folder} is a mock or belongs to another profile: {config.get('profile')}")
    report = json.loads(integration.read_text(encoding="utf-8"))
    normalizer = json.loads((folder / "normalizer.json").read_text(encoding="utf-8"))
    if profile not in report["models"] or report["models"][profile]["normalizer"] != normalizer:
        raise SystemExit(f"{integration} does not match {folder}/normalizer.json: run check_reward_integration again.")
    margin, reference, degenerate = lambda_margin(report, profile, lam)
    print(f"lambda {lam}: best reference {reference} beats best degenerate {degenerate} by {margin:+.1f}")
    if margin <= 0:
        raise SystemExit(f"lambda {lam} is EXPLOITABLE for {profile}: choose a lower one.")
    if config.get("status") == "preliminary":
        print("PRELIMINARY reward model: this run tests the process, it is not evidence of learned preferences.")
    return folder


def next_multiple(start: int, now: int, every: int) -> int:
    """Next point of the schedule start + k * every, so that a resumed run keeps the original one."""
    return start + every * ((now - start) // every + 1)


class Saver(CurriculumCallback):
    def __init__(self, start: int, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start

    def _on_training_start(self) -> None:
        self._next_checkpoint = next_multiple(self.start, self.num_timesteps, self.checkpoint_every)


class ResumedEval(PeriodicEvalCallback):
    """No new baseline: it goes on with the evaluations of the original schedule and with the best one so far."""

    def __init__(self, start: int, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start
        history = self.session / "eval_history.csv"
        if history.exists():
            with open(history, encoding="utf-8") as f:
                self.best = max((float(row["reward"]) for row in csv.DictReader(f)), default=self.best)

    def _on_training_start(self) -> None:
        self._next = next_multiple(self.start, self.num_timesteps, self.every)


class RewardSplitCallback(BaseCallback):
    """Logs safety, task, preference and total separately, and prints one line per PPO update."""

    def _on_training_start(self) -> None:
        self.values: dict[str, list[float]] = defaultdict(list)

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            for part in PARTS:
                self.values[f"rlhf/{part}_per_decision"].append(info[f"reward_{part}"])
                if done:
                    self.values[f"rlhf/episode_{part}"].append(info[f"episode_reward_{part}"])
            self.values["rlhf/preference_gate_open"].append(info["reward_gate"])
        return True

    def _on_rollout_end(self) -> None:
        means = {name: float(np.mean(v)) for name, v in self.values.items()}
        for name, value in means.items():
            self.logger.record(name, value)
        if "rlhf/episode_total" in means:
            print(f"[{self.num_timesteps}] mean return of {len(self.values['rlhf/episode_total'])} episodes:  "
                  + "  ".join(f"{p} {means[f'rlhf/episode_{p}']:+.2f}" for p in PARTS), flush=True)
        self.values.clear()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", required=True, choices=("independent", "companion"))
    parser.add_argument("--lam", required=True, type=float, help="weight of the learned preference")
    parser.add_argument("--timesteps", required=True, type=int, help="decisions on top of the base model")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--models", type=Path, default=Path("models/rlhf"), help="folder of the reward models")
    parser.add_argument("--run", default=None, help="default: <profile>_lam<lam>_<timesteps>_s<seed>")
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--n-envs", type=int, default=8, choices=(1, 2, 4, 8),
                        help="parallel environments; fewer need less memory. The update size stays at 2048")
    parser.add_argument("--checkpoint-every", type=int, default=10_240)
    parser.add_argument("--eval-every", type=int, default=10_240,
                        help="decisions between evaluations on tuning seeds 30000-30039 (0 = never)")
    parser.add_argument("--eval-workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="continue an interrupted run, with the same arguments")
    args = parser.parse_args()
    if args.lam <= 0 or args.timesteps <= 0 or args.seed < 0:
        parser.error("--lam and --timesteps must be positive and --seed cannot be negative")
    return args


def main() -> None:
    args = parse_args()
    folder = check_ready(args.models, args.profile, args.lam)
    run = args.run or f"{args.profile}_lam{args.lam:g}_{args.timesteps}_s{args.seed}"
    model_dir, session = Path("models/rlhf_ppo") / run, Path("logs/rlhf") / run
    before = file_hashes(folder)
    base = saved_state(BASE_PPO)
    start = base["num_timesteps"]
    done, part, log_dir, source = 0, 0, session, Path(BASE_PPO)
    if args.resume:
        source = model_dir / "latest.zip"
        if not source.exists() or not (session / "config.json").exists():
            raise SystemExit(f"There is no interrupted run '{run}' to resume.")
        old = json.loads((session / "config.json").read_text(encoding="utf-8"))
        same = ("profile", "lam", "timesteps", "seed", "learning_rate", "n_envs", "checkpoint_every", "eval_every")
        different = [k for k in same if old[k] != str(getattr(args, k))]
        if different or old["sha256_before"] != before:
            raise SystemExit(f"Cannot resume '{run}': different arguments {different} or different frozen models.")
        # Count updates, not decisions: the last ones may have been collected but never learned from.
        done = (saved_state(source)["_n_updates"] - base["_n_updates"]) // base["n_epochs"] * ROLLOUT
        if done >= args.timesteps:
            raise SystemExit(f"The run '{run}' is already complete.")
        part = 1 + len(list(session.glob("resume*")))
        log_dir = session / f"resume{part}"
        log_dir.mkdir()
    else:
        if model_dir.exists() or session.exists():
            raise SystemExit(f"The run '{run}' already exists. Continue it with --resume or choose another --run.")
        (model_dir / "checkpoints").mkdir(parents=True)
        session.mkdir(parents=True)
    settings = {**{k: str(v) for k, v in vars(args).items()}, "run": run, "base_ppo": BASE_PPO, "navigation": NAV,
                "task": STAGES[FULL_TASK]["name"], "sha256_before": before,
                "resumed_after_decisions": done, "times_resumed": part}
    (log_dir / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    config = RewardConfig(source="learned", lam=args.lam, reward_model=str(folder))
    env_fns = [make_env(str(log_dir / f"env{i}"), config) for i in range(args.n_envs)]
    env = SubprocVecEnv(env_fns) if args.n_envs > 1 else DummyVecEnv(env_fns)
    finished, memory_unchanged = False, None
    try:
        memory_before = env.env_method("frozen_fingerprint")
        model = PPO.load(source, env=env, device="cpu", learning_rate=args.learning_rate,
                         n_steps=ROLLOUT // args.n_envs)
        model.num_timesteps = start + done
        if not args.resume:
            model.ep_info_buffer = None   # the base zip carries its last 100 episodes, paid with the original reward
        model.set_random_seed(args.seed + 1000 * part)
        # Episodes far from every evaluation range of seeds.py, and different for each training seed.
        env.seed(10_000_000 + 1000 * args.seed + 10 * part)
        model.set_logger(configure(str(log_dir), ["stdout", "csv", "tensorboard"]))
        torch.set_num_threads(4)

        # threshold 2.0 can never be reached: the run stays in the full task, with no "stage passed" files.
        saver = Saver(start, FULL_TASK, model_dir, window=100, threshold=2.0,
                      checkpoint_every=args.checkpoint_every)
        callbacks = [saver, RewardSplitCallback()]
        if args.eval_every:
            common = (args.eval_every, 40, 30000, NAV, None, model_dir, session, args.eval_workers)
            callbacks.append(ResumedEval(start, *common) if args.resume else PeriodicEvalCallback(*common))
        print(f"Run '{run}': {args.n_envs} environments, {args.timesteps - done} decisions to go"
              f"{f' (resumed after {done})' if done else ''}. Ctrl+C stops it and saves.")
        try:
            model.learn(args.timesteps - done, callback=callbacks, reset_num_timesteps=False)
            finished = True
        except KeyboardInterrupt:
            print("\nStopped by the user.")
        saver.model = model
        saver.save_latest()
        if finished:
            memory_unchanged = env.env_method("frozen_fingerprint") == memory_before
    finally:
        try:
            env.close()
        except (BrokenPipeError, EOFError, ConnectionError):
            pass   # on Windows, Ctrl+C also stops the worker processes

    after = file_hashes(folder)
    changed = [f for f in before if before[f] != after[f]]
    (model_dir / "result.json").write_text(json.dumps(
        {**settings, "finished": finished, "num_timesteps": int(model.num_timesteps), "sha256_after": after,
         "changed_files": changed, "networks_in_memory_unchanged": memory_unchanged}, indent=2), encoding="utf-8")
    print(f"\nModel saved in {model_dir / 'latest.zip'}")
    if changed or memory_unchanged is False:
        raise SystemExit(f"FROZEN MODELS CHANGED: files {changed}, in memory unchanged: {memory_unchanged}")
    print("Hash check: the files of navigation, reward model and base PPO have not changed.")
    if memory_unchanged:
        print("Memory check: the navigation and reward networks used in training have not changed.")


if __name__ == "__main__":
    main()
