r"""Train a navigation policy in NavEnv with Stable-Baselines3 (Stage 1: PPO).

Usage (from the HouseKeeperAI folder, with the .venv activated):

    # Smoke test (default: 10,000 steps, 8 environments, no person) ~1 minute
    python -m housekeeper.scripts.train_nav

    # A real experiment (launch it yourselves when you understand what it does)
    python -m housekeeper.scripts.train_nav --name ppo_base --timesteps 500000 --seed 1

    # Continue a run: +200,000 steps from a checkpoint (same settings unless you change them)
    python -m housekeeper.scripts.train_nav --resume runs\ppo_base_<date>\checkpoints\ppo_500000_steps.zip --timesteps 200000

    # Continue with a harder task
    python -m housekeeper.scripts.train_nav --resume runs\...\final_model.zip --timesteps 200000 --person

    # Curriculum Learning (Stage 2): same budget and hyperparameters, levels 1 -> 5
    python -m housekeeper.scripts.train_nav --curriculum --name ppo_curriculum --timesteps 500000 --person --seed 1
    # Quick check of the level transitions (artificially easy promotion, tiny budgets)
    python -m housekeeper.scripts.train_nav --curriculum --name curriculum_check --timesteps 12000 --n-envs 4 ^
        --min-success 0 0 0 0 --max-collision 1 1 1 1 --curriculum-eval-freq 1000 --curriculum-eval-episodes 3 ^
        --curriculum-min-steps 1000 --curriculum-patience 1 --level-budgets 0.15 0.15 0.15 0.15

Watch the training:      tensorboard --logdir runs
Evaluate the result:     python -m housekeeper.scripts.evaluate_nav --model runs\...\best_model.zip
Watch it drive:          python -m housekeeper.scripts.demo_nav --model runs\...\best_model.zip

Ctrl+C stops the training and still saves final_model.zip.
Everything is saved in a new folder runs/<name>_<date-time>/ (see housekeeper/rl/training.py).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, fields

from housekeeper.rl.training import MODEL_HYPERPARAMETERS, TrainConfig, find_run_config, train

# command-line option -> TrainConfig field
OPTION_TO_FIELD = {"timesteps": "total_timesteps", "lr": "learning_rate", "person": "include_person",
                   "obstacles": "num_obstacles", "start_level": "curriculum_start_level",
                   "level_budgets": "curriculum_budget_fractions", "min_success": "curriculum_min_success",
                   "max_collision": "curriculum_max_collision"}


def parse_args() -> argparse.Namespace:
    d = TrainConfig()
    parser = argparse.ArgumentParser(description="Train a NavEnv policy (PPO)")
    parser.add_argument("--resume", help="model .zip to continue training from")
    # Every option defaults to None = "not given": the value then comes from TrainConfig
    # (new run) or from the config.json of the run being resumed.
    parser.add_argument("--name", help=f"run folder prefix (default {d.name})")
    parser.add_argument("--timesteps", type=int,
                        help=f"steps to train (default {d.total_timesteps:,}); when resuming: steps to ADD")
    parser.add_argument("--seed", type=int, help=f"random seed (default {d.seed})")
    parser.add_argument("--n-envs", type=int, help=f"parallel environments (default {d.n_envs})")
    parser.add_argument("--person", action=argparse.BooleanOptionalAction,
                        help="include the moving person (default: no person)")
    parser.add_argument("--obstacles", type=int, help="number of obstacles 0..6 (default random 3..6)")
    parser.add_argument("--collision-penalty", type=float,
                        help="reward of each new collision (default -2, the NavRewardWeights value)")
    parser.add_argument("--proximity-penalty", type=float,
                        help="penalty per step when touching distance (default -0.05)")
    parser.add_argument("--proximity-distance", type=float,
                        help="LiDAR reading in m where the penalty starts (default 0.15)")
    parser.add_argument("--lr", type=float, help=f"learning rate (default {d.learning_rate})")
    parser.add_argument("--n-steps", type=int, help=f"rollout steps per environment (default {d.n_steps})")
    parser.add_argument("--batch-size", type=int, help=f"minibatch size (default {d.batch_size})")
    parser.add_argument("--n-epochs", type=int, help=f"passes over each rollout (default {d.n_epochs})")
    parser.add_argument("--gamma", type=float, help=f"discount factor (default {d.gamma})")
    parser.add_argument("--net-arch", type=int, nargs="+", help=f"hidden layer sizes (default {d.net_arch})")
    parser.add_argument("--checkpoint-freq", type=int, help="steps between checkpoints (default timesteps/10)")
    parser.add_argument("--eval-freq", type=int, help="steps between evaluations (default timesteps/10)")
    parser.add_argument("--eval-episodes", type=int, help=f"episodes per evaluation (default {d.eval_episodes})")
    parser.add_argument("--device", help=f"cpu or cuda (default {d.device})")
    parser.add_argument("--no-tensorboard", dest="tensorboard", action="store_const", const=False)

    group = parser.add_argument_group("curriculum learning")
    group.add_argument("--curriculum", action="store_const", const=True, help="train through levels 1 -> 5")
    group.add_argument("--start-level", type=int, help="first level (default 1)")
    group.add_argument("--level-budgets", type=float, nargs=4, metavar="FRACTION",
                       help=f"max share of the budget for levels 1-4 (default {d.curriculum_budget_fractions})")
    group.add_argument("--min-success", type=float, nargs=4, metavar="RATE",
                       help="success rate needed to pass levels 1-4 (default in rl/curriculum.py)")
    group.add_argument("--max-collision", type=float, nargs=4, metavar="RATE",
                       help="maximum collision rate to pass levels 1-4 (default in rl/curriculum.py)")
    group.add_argument("--curriculum-eval-freq", type=int,
                       help=f"steps between level evaluations (default {d.curriculum_eval_freq})")
    group.add_argument("--curriculum-eval-episodes", type=int,
                       help=f"episodes per level evaluation (default {d.curriculum_eval_episodes})")
    group.add_argument("--curriculum-patience", type=int,
                       help=f"consecutive passed evaluations to promote (default {d.curriculum_patience})")
    group.add_argument("--curriculum-min-steps", type=int,
                       help=f"minimum steps in a level (default {d.curriculum_min_steps})")
    group.add_argument("--replay-fraction", type=float,
                       help=f"share of episodes from earlier levels (default {d.replay_fraction})")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    given = {OPTION_TO_FIELD.get(k, k): v for k, v in vars(args).items() if k != "resume" and v is not None}

    values = asdict(TrainConfig())
    if args.resume:
        if "total_timesteps" not in given:
            raise SystemExit("When resuming, say how many more steps to train with --timesteps.")
        parent = find_run_config(args.resume)
        if parent:
            values.update({k: v for k, v in parent["train"].items() if k in values})
            values["checkpoint_freq"] = values["eval_freq"] = None   # recomputed for this run
        else:
            print("WARNING: config.json of the resumed run not found, using the defaults.")
        ignored = sorted(set(given) & set(MODEL_HYPERPARAMETERS))
        if ignored:
            print(f"WARNING: {', '.join(ignored)} are stored in the model and cannot change "
                  "when resuming: ignored.")
            for key in ignored:
                given.pop(key)
    values.update(given)
    if args.curriculum and not args.resume and "name" not in given:
        values["name"] = "ppo_curriculum"
    if "curriculum_budget_fractions" in given:
        values["curriculum_level_budgets"] = None   # recomputed from the new fractions
    config = TrainConfig(**{f.name: values[f.name] for f in fields(TrainConfig)})
    train(config, resume_from=args.resume)


if __name__ == "__main__":
    main()
