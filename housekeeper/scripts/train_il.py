"""Imitation learning (Behavioral Cloning + DAgger) on HK01Assist-v0, full task.

The expert is a trained PPO model (by default models/ppo_curriculum/ppo01/latest.zip).

Usage (from the HouseKeeperAI folder, with the .venv activated):
    python -m housekeeper.scripts.train_il --run il01
    python -m housekeeper.scripts.train_il --run il01 --resume     # continue
    python -m housekeeper.scripts.train_il --run il01 --eval --render --episodes 5
    tensorboard --logdir logs                                      # another terminal

Pure Behavioral Cloning (the expert always drives):  add  --beta-decay 1.0

Each round collects `--round-steps` decisions, labels all of them with the expert's
action, adds them to the dataset and trains the imitator on the whole dataset.
In round k the expert drives each step with probability beta = beta_decay**k, so
round 0 is plain Behavioral Cloning and later rounds visit the imitator's own states.

Stop it with Ctrl+C: the model is saved. The unfinished round is discarded.

Output
    models/il/<run>/latest.zip      last model (used by --resume and --eval)
    models/il/<run>/bc_round0.zip   model after round 0 (Behavioral Cloning only)
    models/il/<run>/checkpoints/    periodic copies
    models/il/<run>/dataset.npz     expert-labelled observations (used by --resume)
    models/il/<run>/state.json      rounds and steps done
    logs/il/<run>/                  TensorBoard events, progress CSV, episode CSVs
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from housekeeper.envs.behaviors import Action
from housekeeper.scripts.train_ppo_curriculum import (
    OUTCOMES, STAGES, evaluate, make_env, success_rates,
)

FULL_TASK = len(STAGES) - 1
NUM_ACTIONS = len(Action)


def collect(env, obs, model, expert, steps: int, beta: float, rng):
    """Play at least `steps` decisions. Returns the data, finished episodes and last obs."""
    observations, labels, agreed, episodes, returns = [], [], [], [], []
    actions_used = Counter()
    model.policy.set_training_mode(False)
    for _ in range(-(-steps // env.num_envs)):
        expert_actions = expert.predict(obs, deterministic=True)[0]
        learner_actions = model.predict(obs, deterministic=True)[0]
        actions = np.where(rng.random(env.num_envs) < beta, expert_actions, learner_actions)
        observations.append(obs.copy())
        labels.append(expert_actions)
        agreed.append(learner_actions == expert_actions)
        actions_used.update(actions.tolist())
        obs, _, dones, infos = env.step(actions)
        for done, info in zip(dones, infos):
            if done:
                episodes.append({k: info[k] for k in OUTCOMES})
                returns.append(info["episode"]["r"])
    stats = {"agreement": float(np.mean(agreed)), "episodes": episodes, "returns": returns,
             "actions": actions_used}
    return np.concatenate(observations), np.concatenate(labels).astype(np.int64), stats, obs


def fit(model, observations, labels, args, rng) -> dict:
    """Supervised training of the policy (cross-entropy against the expert actions)."""
    policy = model.policy
    policy.set_training_mode(True)
    # Rare actions (ALERT, OFFER_HELP) matter the most, so they get a larger weight.
    counts = np.bincount(labels, minlength=NUM_ACTIONS)
    weights = np.where(counts > 0, (len(labels) / np.maximum(counts, 1)) ** args.class_weight_power, 0.0)
    weights /= (weights * counts).sum() / len(labels)
    weights = torch.as_tensor(weights, dtype=torch.float32)
    obs_t, labels_t = torch.from_numpy(observations), torch.from_numpy(labels)

    losses = []
    for _ in range(args.epochs):
        for batch in torch.from_numpy(rng.permutation(len(labels))).split(args.batch_size):
            logits = policy.get_distribution(obs_t[batch]).distribution.logits
            loss = torch.nn.functional.cross_entropy(logits, labels_t[batch], weight=weights)
            policy.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            policy.optimizer.step()
            losses.append(loss.item())

    policy.set_training_mode(False)
    with torch.no_grad():
        predicted = np.concatenate([
            policy.get_distribution(part).distribution.logits.argmax(1).numpy()
            for part in obs_t.split(8192)])
    metrics = {"loss": float(np.mean(losses)), "accuracy": float(np.mean(predicted == labels))}
    for action in Action:
        mask = labels == action
        if mask.any():
            metrics[f"recall_{action.name}"] = float(np.mean(predicted[mask] == action))
    return metrics


def save(model, model_dir: Path, state: dict) -> None:
    model.save(model_dir / "latest")
    (model_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default=time.strftime("il_%Y%m%d_%H%M"), help="run name")
    parser.add_argument("--resume", action="store_true", help="continue the run named --run")
    parser.add_argument("--expert", default="models/ppo_curriculum/ppo01/latest.zip")
    parser.add_argument("--timesteps", type=int, default=500_000,
                        help="total decisions, including those before --resume")
    parser.add_argument("--round-steps", type=int, default=20_000, help="decisions per round")
    parser.add_argument("--beta-decay", type=float, default=0.7,
                        help="1.0 = pure Behavioral Cloning")
    parser.add_argument("--epochs", type=int, default=4, help="passes over the dataset per round")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--class-weight-power", type=float, default=0.5,
                        help="0 = no weighting, 1 = fully balanced actions")
    parser.add_argument("--n-envs", type=int, default=8, help="parallel environments")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint-every", type=int, default=100_000)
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
    model_dir = args.out / "models" / "il" / args.run
    latest = model_dir / "latest.zip"
    dataset = model_dir / "dataset.npz"

    if (args.resume or args.eval) and not latest.exists():
        raise SystemExit(f"No existe {latest}. Revisa --run.")
    if args.eval:
        evaluate(args, latest)
        return
    if not args.resume and latest.exists():
        raise SystemExit(f"La ejecucion '{args.run}' ya existe. Usa --resume o cambia --run.")
    if not Path(args.expert).exists():
        raise SystemExit(f"No existe el experto {args.expert}. Revisa --expert.")

    state = {"round": 0, "num_timesteps": 0}
    observations, labels = None, None
    if args.resume:
        state = json.loads((model_dir / "state.json").read_text(encoding="utf-8"))
        if dataset.exists():
            with np.load(dataset) as data:
                observations, labels = data["observations"], data["labels"]
    if state["num_timesteps"] >= args.timesteps:
        raise SystemExit(f"Ya hay {state['num_timesteps']} pasos. Sube --timesteps para seguir.")

    (model_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    session = args.out / "logs" / "il" / args.run / time.strftime("%Y%m%d_%H%M%S")
    session.mkdir(parents=True)
    settings = {k: str(v) for k, v in vars(args).items()}
    (session / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    # A resumed run must not repeat the same episodes.
    seed = args.seed + state["num_timesteps"]
    env_fns = [make_env(seed + i, FULL_TASK, str(session / f"env{i}"), args.nav_model)
               for i in range(args.n_envs)]
    env = SubprocVecEnv(env_fns) if args.n_envs > 1 else DummyVecEnv(env_fns)
    env.seed(seed)

    expert = PPO.load(args.expert, device="cpu")
    if args.resume:
        model = PPO.load(latest, env=env, device="cpu")
    else:
        # Same network as the PPO agent, so both can be evaluated and compared alike.
        model = PPO("MlpPolicy", env, device="cpu", seed=args.seed,
                    policy_kwargs={"net_arch": [128, 128]})
    for group in model.policy.optimizer.param_groups:
        group["lr"] = args.lr
    logger = configure(str(session), ["stdout", "csv", "tensorboard"])
    torch.set_num_threads(4)
    rng = np.random.default_rng(seed)

    recent: deque[dict] = deque(maxlen=200)
    next_checkpoint = state["num_timesteps"] + args.checkpoint_every
    print(f"Ejecucion '{args.run}': {args.n_envs} entornos, "
          f"{args.timesteps - state['num_timesteps']} pasos por delante.")
    try:
        obs = env.reset()
        while state["num_timesteps"] < args.timesteps:
            start = time.time()
            beta = args.beta_decay ** state["round"]
            steps = min(args.round_steps, args.timesteps - state["num_timesteps"])
            new_obs, new_labels, stats, obs = collect(env, obs, model, expert, steps, beta, rng)
            observations = new_obs if observations is None else np.concatenate([observations, new_obs])
            labels = new_labels if labels is None else np.concatenate([labels, new_labels])
            metrics = fit(model, observations, labels, args, rng)

            state = {"round": state["round"] + 1,
                     "num_timesteps": state["num_timesteps"] + len(new_labels)}
            model.num_timesteps = state["num_timesteps"]
            save(model, model_dir, state)
            np.savez(dataset, observations=observations, labels=labels)
            if state["round"] == 1:
                model.save(model_dir / "bc_round0")
            if state["num_timesteps"] >= next_checkpoint:
                model.save(model_dir / "checkpoints" / f"step_{state['num_timesteps']}")
                next_checkpoint += args.checkpoint_every

            # Episode results: the driver is the expert/imitator mix given by beta.
            recent.clear()
            recent.extend(stats["episodes"])
            help_rate, fall_rate = success_rates(recent)
            logger.record("dagger/round", state["round"])
            logger.record("dagger/beta", beta)
            logger.record("dagger/dataset_size", len(labels))
            # Measured on new data, before training on it: the honest accuracy.
            logger.record("dagger/agreement_with_expert", stats["agreement"])
            for name, value in metrics.items():
                logger.record(f"train/{name}", value)
            if recent:
                logger.record("rollout/ep_rew_mean", float(np.mean(stats["returns"])))
                logger.record("rollout/collisions_per_episode",
                              float(np.mean([e["collisions"] for e in recent])))
            if help_rate is not None:
                logger.record("rollout/help_rate", help_rate)
            if fall_rate is not None:
                logger.record("rollout/fall_report_rate", fall_rate)
            total = sum(stats["actions"].values())
            for action in Action:
                logger.record(f"actions/{action.name}", stats["actions"][action] / total)
            logger.record("time/total_timesteps", state["num_timesteps"])
            logger.record("time/round_seconds", int(time.time() - start))
            logger.dump(step=state["num_timesteps"])
    except KeyboardInterrupt:
        print("\nInterrumpido por el usuario.")
    finally:
        save(model, model_dir, state)
        print(f"Modelo guardado en {latest} ({state['num_timesteps']} pasos)")
        logger.close()
        try:
            env.close()
        except (BrokenPipeError, EOFError, ConnectionError):
            pass   # on Windows, Ctrl+C also stops the worker processes


if __name__ == "__main__":
    main()
