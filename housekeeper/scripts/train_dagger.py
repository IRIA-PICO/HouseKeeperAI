r"""DAgger inside AssistEnv (frozen high-level PPO of Lucia, ScriptedController as the expert).

Usage (from the HouseKeeperAI folder, with the .venv activated):
    python -m housekeeper.scripts.train_dagger --student runs\bcppo_s3_<date>\final_model.zip ^
        --demos data\demos\demos_200_<date> --name dagger_s3 --rounds 4 --episodes 60

Every round: collect episodes with the current student (seeds 2_000_000+), label the visited states with
the ScriptedController, add them to ALL the previous data, train, save a checkpoint and evaluate the
previous one (100 AssistEnv episodes, seeds 1_000_000+, no speed cap, no angular gate).

Results in runs/<name>_<date>/: round_NN/model.zip (a normal PPO zip: evaluate_nav, diagnose_assist and
render_assist_cases work with it), round_NN_data.npz, metrics.csv / metrics.json, observation_check.json.
To see the evolution in MuJoCo: python -m housekeeper.scripts.render_assist_cases --rounds runs\<name>_<date> --episode N
"""

from __future__ import annotations

import argparse

from housekeeper.rl.dagger import DaggerConfig, run_dagger
from housekeeper.rl.training import RUNS_DIR


def main() -> None:
    d = DaggerConfig()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--student", required=True, help="student .zip (best BC + PPO)")
    parser.add_argument("--demos", required=True, help="NavEnv demonstrations folder, kept in the aggregate")
    parser.add_argument("--name", default=d.name)
    parser.add_argument("--rounds", type=int, default=d.rounds)
    parser.add_argument("--episodes", type=int, default=d.episodes_per_round, help="AssistEnv episodes per round")
    parser.add_argument("--epochs", type=int, default=d.epochs)
    parser.add_argument("--lr", type=float, default=d.learning_rate)
    parser.add_argument("--lookahead", type=float, default=d.lookahead)
    parser.add_argument("--beta", default="0", help="probability that the expert drives, per round (comma list)")
    parser.add_argument("--weight-pre-collision", type=float, default=d.weight_pre_collision)
    parser.add_argument("--weight-hard", type=float, default=d.weight_hard)
    parser.add_argument("--workers", type=int, default=d.workers)
    parser.add_argument("--eval-episodes", type=int, default=d.eval_episodes)
    parser.add_argument("--high-model", default=d.high_model)
    parser.add_argument("--seed", type=int, default=d.seed)
    a = parser.parse_args()
    config = DaggerConfig(student=a.student, demos=a.demos, name=a.name, rounds=a.rounds,
                          episodes_per_round=a.episodes, epochs=a.epochs, learning_rate=a.lr, lookahead=a.lookahead,
                          beta=[float(b) for b in a.beta.split(",")], weight_pre_collision=a.weight_pre_collision,
                          weight_hard=a.weight_hard, workers=a.workers, eval_episodes=a.eval_episodes,
                          high_model=a.high_model, seed=a.seed)
    folder = run_dagger(config, RUNS_DIR)
    print(f"saved in {folder}")


if __name__ == "__main__":
    main()
