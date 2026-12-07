"""Behavioral Cloning (Stage 3) with plain PyTorch, on the SAME network as PPO.

The student is an untrained SB3 PPO model (same TrainConfig: net_arch [64, 64],
24 observations, 2 actions). BC trains its actor by regression on the expert
actions, so the result is a normal PPO .zip:

    evaluate_nav / demo_nav       work with it unchanged
    BC + PPO                      train_nav --resume runs/bc_.../final_model.zip

Why each piece:
    actor        MSE between the policy's mean action and the expert action
    log_std      PPO starts with std = 1 (log_std 0): huge random actions that would
                 destroy the cloned behaviour in the first PPO updates, so BC sets a
                 smaller one (init_log_std). It does not affect deterministic evaluation.
    critic       optional: fitted to the discounted returns of the demonstrations, so
                 that PPO's first advantages are not pure noise (pretrain_value)
    validation   a share of the EPISODES is held out; steps of one episode are very
                 similar, so a split by steps would hide overfitting
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from housekeeper.rl import demonstrations
from housekeeper.rl.env_factory import make_nav_vec_env
from housekeeper.rl.evaluation import new_run_dir
from housekeeper.rl.training import RUNS_DIR, TrainConfig, _save_run_config, build_model


@dataclass
class BCConfig:
    demos: str = ""                  # folder written by scripts/collect_demos.py
    name: str = "bc"
    epochs: int = 50
    batch_size: int = 256
    learning_rate: float = 1e-3
    val_fraction: float = 0.15       # share of the episodes held out for validation
    only_clean: bool = True          # use only expert episodes with success and no collision
    init_log_std: float = -1.0       # std ~0.37 for a later PPO fine-tuning
    pretrain_value: bool = True
    value_epochs: int = 30
    seed: int = 0


def discounted_returns(reward: np.ndarray, done: np.ndarray, gamma: float) -> np.ndarray:
    """Monte Carlo return of every transition, episode by episode."""
    returns = np.zeros_like(reward, dtype=np.float32)
    running = 0.0
    for i in range(len(reward) - 1, -1, -1):
        if done[i]:
            running = 0.0
        running = reward[i] + gamma * running
        returns[i] = running
    return returns


def split_by_episode(episode_ids: np.ndarray, val_fraction: float, rng) -> tuple[np.ndarray, np.ndarray]:
    unique = rng.permutation(np.unique(episode_ids))
    n_val = max(1, int(round(val_fraction * len(unique))))
    val = np.isin(episode_ids, unique[:n_val])
    return ~val, val


def _fit(parameters, predict, inputs, targets, train_mask, val_mask, epochs, batch_size, lr,
         rng, curve, label) -> None:
    optimiser = torch.optim.Adam(parameters, lr=lr)
    loss_fn = nn.MSELoss()
    train_idx = np.flatnonzero(train_mask)
    x_val, y_val = inputs[val_mask], targets[val_mask]
    for epoch in range(1, epochs + 1):
        losses = []
        for batch in np.array_split(rng.permutation(train_idx), max(1, len(train_idx) // batch_size)):
            loss = loss_fn(predict(inputs[batch]), targets[batch])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            losses.append(loss.item())
        with torch.no_grad():
            val_loss = loss_fn(predict(x_val), y_val).item()
        curve.append({"part": label, "epoch": epoch, "train_mse": float(np.mean(losses)), "val_mse": val_loss})
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"  {label} epoch {epoch:3d}: train MSE {np.mean(losses):.4f}  validation MSE {val_loss:.4f}")


def train_bc(bc: BCConfig, train_config: TrainConfig | None = None, runs_dir: Path = RUNS_DIR) -> Path:
    """Train a BC policy from a demonstrations folder. Returns the run folder."""
    train_config = (train_config or TrainConfig(include_person=True)).resolve()
    torch.manual_seed(bc.seed)
    torch.set_num_threads(train_config.torch_threads)
    rng = np.random.default_rng(bc.seed)

    transitions, episodes, demo_meta = demonstrations.load(bc.demos)
    keep = demonstrations.clean_episode_mask(transitions, episodes) if bc.only_clean \
        else np.ones(len(transitions["obs"]), dtype=bool)
    returns = discounted_returns(transitions["reward"], transitions["done"], train_config.gamma)
    obs = torch.as_tensor(transitions["obs"][keep])
    actions = torch.as_tensor(transitions["action"][keep])
    value_targets = torch.as_tensor(returns[keep]).unsqueeze(1)
    train_mask, val_mask = split_by_episode(transitions["episode"][keep], bc.val_fraction, rng)
    print(f"{int(keep.sum())} transitions from {len(np.unique(transitions['episode'][keep]))} episodes "
          f"({int(train_mask.sum())} train / {int(val_mask.sum())} validation)")

    env = make_nav_vec_env(1, train_config.seed, subprocess=False, env_kwargs=train_config.env_kwargs)
    model = build_model(train_config, env, tensorboard_dir=None)
    policy = model.policy
    policy.set_training_mode(True)

    def predict_action(x):
        latent_pi, _ = policy.mlp_extractor(policy.extract_features(x, policy.pi_features_extractor))
        return policy.action_net(latent_pi)

    def predict_value(x):
        _, latent_vf = policy.mlp_extractor(policy.extract_features(x, policy.vf_features_extractor))
        return policy.value_net(latent_vf)

    curve: list[dict] = []
    start = time.perf_counter()
    actor_parameters = list(policy.mlp_extractor.policy_net.parameters()) + list(policy.action_net.parameters())
    _fit(actor_parameters, predict_action, obs, actions, train_mask, val_mask, bc.epochs,
         bc.batch_size, bc.learning_rate, rng, curve, "actor")
    if bc.pretrain_value:
        critic_parameters = list(policy.mlp_extractor.value_net.parameters()) + list(policy.value_net.parameters())
        _fit(critic_parameters, predict_value, obs, value_targets, train_mask, val_mask, bc.value_epochs,
             bc.batch_size, bc.learning_rate, rng, curve, "critic")
    with torch.no_grad():
        policy.log_std.fill_(bc.init_log_std)
    seconds = time.perf_counter() - start
    policy.set_training_mode(False)

    run_dir = new_run_dir("", bc.name, root=Path(runs_dir))
    model.save(run_dir / "final_model.zip")
    env.close()
    with open(run_dir / "bc_curve.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(curve[0]))
        writer.writeheader()
        writer.writerows(curve)
    _save_run_config(run_dir, train_config, resume_from=None, already_done=0)
    config_path = run_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    final = {row["part"]: row for row in curve}
    config["behavior_cloning"] = {
        **asdict(bc), "demos": str(Path(bc.demos).resolve()),
        "transitions_used": int(keep.sum()),
        "final_actor_val_mse": final["actor"]["val_mse"],
        "final_critic_val_mse": final.get("critic", {}).get("val_mse"),
    }
    config["cost"] = {"demo_generation_seconds": demo_meta.get("seconds"),
                      "demo_env_steps": demo_meta.get("transitions"),
                      "bc_training_seconds": seconds,
                      "ppo_env_steps": 0}
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"BC training: {seconds:.0f} s. Saved in {run_dir}")
    return run_dir
