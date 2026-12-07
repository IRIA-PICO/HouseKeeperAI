r"""Train a Behavioral Cloning policy from expert demonstrations (a few minutes on CPU).

Usage (from the HouseKeeperAI folder, with the .venv activated):
    python -m housekeeper.scripts.train_bc --demos data\demos\demos_<date>
    python -m housekeeper.scripts.train_bc --demos data\demos\demos_<date> --epochs 100 --name bc_long

The result is a normal PPO model (same network), so:
    python -m housekeeper.scripts.evaluate_nav --model runs\bc_<date>\final_model.zip --person --seed 25000 --episodes 200
    python -m housekeeper.scripts.demo_nav --model runs\bc_<date>\final_model.zip --person
    # BC + PPO (Stage 3, next step): continue with reinforcement learning
    python -m housekeeper.scripts.train_nav --resume runs\bc_<date>\final_model.zip --timesteps 150000 --name bc_ppo_s1
"""

from __future__ import annotations

import argparse

from housekeeper.rl.behavior_cloning import BCConfig, train_bc
from housekeeper.rl.training import TrainConfig


def main() -> None:
    d = BCConfig()
    parser = argparse.ArgumentParser(description="Behavioral Cloning on expert demonstrations")
    parser.add_argument("--demos", required=True, help="folder written by collect_demos")
    parser.add_argument("--name", default=d.name)
    parser.add_argument("--epochs", type=int, default=d.epochs)
    parser.add_argument("--batch-size", type=int, default=d.batch_size)
    parser.add_argument("--lr", type=float, default=d.learning_rate)
    parser.add_argument("--val-fraction", type=float, default=d.val_fraction)
    parser.add_argument("--all-episodes", dest="only_clean", action="store_false",
                        help="also use expert episodes that failed or collided")
    parser.add_argument("--init-log-std", type=float, default=d.init_log_std)
    parser.add_argument("--no-value", dest="pretrain_value", action="store_false",
                        help="do not pretrain the critic")
    parser.add_argument("--seed", type=int, default=d.seed)
    parser.add_argument("--no-person", dest="person", action="store_false",
                        help="the environment saved with the model has no person")
    args = parser.parse_args()

    bc = BCConfig(demos=args.demos, name=args.name, epochs=args.epochs, batch_size=args.batch_size,
                  learning_rate=args.lr, val_fraction=args.val_fraction, only_clean=args.only_clean,
                  init_log_std=args.init_log_std, pretrain_value=args.pretrain_value, seed=args.seed)
    train_bc(bc, TrainConfig(name=args.name, include_person=args.person, seed=args.seed))


if __name__ == "__main__":
    main()
