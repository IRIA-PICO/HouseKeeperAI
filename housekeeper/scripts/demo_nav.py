r"""Watch a policy drive HK-01 to goals in NavEnv (MuJoCo window, real time).

Usage (from the HouseKeeperAI folder, with the .venv activated):
    python -m housekeeper.scripts.demo_nav                         # expert, 3 episodes
    python -m housekeeper.scripts.demo_nav --policy greedy         # straight at the goal
    python -m housekeeper.scripts.demo_nav --policy random --episodes 1
    python -m housekeeper.scripts.demo_nav --person --seed 10005   # same task as evaluation seed 10005
    python -m housekeeper.scripts.demo_nav --model path\to\model.zip --person   # a trained model
    python -m housekeeper.scripts.demo_nav --level 2 --policy greedy  # a curriculum level (1-5)

The green disc marks the goal. The console prints the state every second and a
summary at the end of each episode. Close the window to stop.
"""

from __future__ import annotations

import argparse

from housekeeper.envs.curriculum_env import LEVELS, CurriculumNavEnv
from housekeeper.envs.nav_env import NavEnv
from housekeeper.rl.policies import POLICIES, ModelNavPolicy, make_policy


def main() -> None:
    parser = argparse.ArgumentParser(description="NavEnv demo")
    parser.add_argument("--policy", choices=sorted(POLICIES), default="expert",
                        help="reference policy (ignored when --model is given)")
    parser.add_argument("--model", help="trained Stable-Baselines3 model (.zip)")
    parser.add_argument("--algo", choices=("ppo", "sac"), default="ppo", help="algorithm of --model")
    parser.add_argument("--vecnormalize", help="VecNormalize statistics (.pkl) saved with the model")
    parser.add_argument("--stochastic", action="store_true",
                        help="sample the model actions instead of taking the most likely one")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=10_000, help="seed of the first episode")
    parser.add_argument("--person", action="store_true", help="include the moving person")
    parser.add_argument("--obstacles", type=int, help="number of obstacles 0..6")
    parser.add_argument("--level", type=int, choices=sorted(LEVELS),
                        help="curriculum level (levels 1-4 ignore --person and --obstacles)")
    args = parser.parse_args()

    env_kwargs = {"render_mode": "human", "include_person": args.person, "num_obstacles": args.obstacles}
    if args.level:
        env = CurriculumNavEnv(level=args.level, **env_kwargs)
        spec = LEVELS[args.level]
        print(f"Level {spec.number} ({spec.name}): {spec.skill}")
    else:
        env = NavEnv(**env_kwargs)
    if args.model:
        policy = ModelNavPolicy(args.model, args.algo, args.vecnormalize, deterministic=not args.stochastic)
    else:
        policy = make_policy(args.policy)
    for episode in range(args.episodes):
        seed = args.seed + episode
        obs, info = env.reset(seed=seed)
        policy.reset(env, seed=seed)
        print(f"Episode {episode + 1} (seed {seed}): goal {info['distance_to_goal']:.2f} m away, "
              f"shortest path {info['initial_path_length']:.2f} m")
        total_reward, terminated, truncated = 0.0, False, False
        while not (terminated or truncated):
            action = policy.act(obs, env)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            if info["steps"] % 10 == 0:
                v, w = info["velocity"]
                print(f"  t={info['elapsed_time']:4.1f}s  goal={info['distance_to_goal']:.2f} m  "
                      f"action=({action[0]:+.2f}, {action[1]:+.2f})  v={v:+.2f} m/s  w={w:+.2f} rad/s  "
                      f"closest={info['min_lidar']:.2f} m  reward so far={total_reward:+.2f}")
            if env._viewer is not None and not env._viewer.is_running():
                env.close()
                return
        outcome = "GOAL REACHED" if info["is_success"] else "time limit"
        print(f"  -> {outcome} at t={info['elapsed_time']:.1f} s, {info['collisions']} collisions, "
              f"total reward {total_reward:+.2f}")
    env.close()


if __name__ == "__main__":
    main()
