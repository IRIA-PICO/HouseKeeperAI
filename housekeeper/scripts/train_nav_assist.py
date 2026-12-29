r"""PPO fine-tuning of the low-level navigation policy INSIDE AssistEnv (Lucia's high-level PPO frozen).

Usage (from the HouseKeeperAI folder, with the .venv activated):
    python -m housekeeper.scripts.train_nav_assist --start runs\dagger_s2_<date>\round_04\model.zip --name navppo_s2

Small budget, conservative learning rate, a checkpoint and a validation every --chunk steps
(seeds 5_000_000+, 50 episodes, no speed cap, no angular gate). The start model is never modified; every
checkpoint is a normal PPO zip in runs/<name>_<date>/step_NNNNNNN/model.zip (evaluate it with
diagnose_assist --nav-model ... --lookahead 0.4, look at it with render_assist_cases --watch ... --model ...).
The high-level model is only read: its SHA-256 is stored in config.json to show it did not change.
"""

from __future__ import annotations

import argparse

from housekeeper.rl.nav_in_assist import NavPPOConfig, run_nav_ppo
from housekeeper.rl.training import RUNS_DIR


def main() -> None:
    d = NavPPOConfig()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", required=True, help="DAgger model .zip to start from")
    parser.add_argument("--name", default=d.name)
    parser.add_argument("--timesteps", type=int, default=d.timesteps)
    parser.add_argument("--chunk", type=int, default=d.chunk)
    parser.add_argument("--n-envs", type=int, default=d.n_envs)
    parser.add_argument("--n-steps", type=int, default=d.n_steps)
    parser.add_argument("--lr", type=float, default=d.learning_rate)
    parser.add_argument("--clip", type=float, default=d.clip_range)
    parser.add_argument("--init-log-std", type=float, default=d.init_log_std)
    parser.add_argument("--value-warmup", type=int, default=d.value_warmup)
    parser.add_argument("--lookahead", type=float, default=d.lookahead)
    parser.add_argument("--eval-episodes", type=int, default=d.eval_episodes)
    parser.add_argument("--high-model", default=d.high_model)
    parser.add_argument("--seed", type=int, default=d.seed)
    a = parser.parse_args()
    config = NavPPOConfig(start=a.start, name=a.name, timesteps=a.timesteps, chunk=a.chunk, n_envs=a.n_envs,
                          n_steps=a.n_steps, learning_rate=a.lr, clip_range=a.clip, init_log_std=a.init_log_std,
                          value_warmup=a.value_warmup, lookahead=a.lookahead, eval_episodes=a.eval_episodes,
                          high_model=a.high_model, seed=a.seed)
    print(f"saved in {run_nav_ppo(config, RUNS_DIR)}")


if __name__ == "__main__":
    main()
