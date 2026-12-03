"""Run episodes with random actions (nothing is learned here).

Usage (from the HouseKeeperAI folder, with the .venv activated):
    python -m housekeeper.scripts.random_agent                      # high level, one 60 s episode
    python -m housekeeper.scripts.random_agent --seed 5 --hold 6    # keep each action 6 s
    python -m housekeeper.scripts.random_agent --action APPROACH    # watch a single behaviour
    python -m housekeeper.scripts.random_agent --env nav            # low level (reach a point)
    python -m housekeeper.scripts.random_agent --no-render --episodes 5   # no window

In the nav environment the green disc (and floating ball) marks the goal.
"""

from __future__ import annotations

import argparse
import time

import gymnasium as gym
import numpy as np

import housekeeper.envs  # noqa: F401  (registers the environments)
from housekeeper.envs.behaviors import Action
from housekeeper.envs.person import PersonState

# In nav, a random action is kept for this many steps; changing it at 10 Hz would
# only make the robot shake in place.
NAV_HOLD_STEPS = 8


def run_assist_episode(env, args) -> int:
    action = None
    total_reward, truncated = 0.0, False
    obs, info = env.reset(seed=args.seed + args.episode)
    print(f"  person starts {PersonState(info['person_state']).name}")
    while not truncated:
        if info["steps"] % args.hold == 0 or action is None:
            action = Action[args.action] if args.action else Action(env.action_space.sample())
        obs, reward, _, truncated, info = env.step(action)
        total_reward += reward
        if not args.no_render:
            note = ("  <- help delivered!" if info["help_delivered"] else
                    "  <- fall reported!" if info["alert_raised"] else "")
            print(f"  t={info['elapsed_time']:3.0f}s  {info['action_name']:<11} "
                  f"person={PersonState(info['person_state']).name:<13} "
                  f"distance={info['distance_to_person']:.2f} m{note}")
    print(f"  -> help {info['help_delivered_count']}/{info['help_requests']} requests, "
          f"{info['requests_ignored']} ignored, falls reported "
          f"{info['falls_alerted_count']}/{info['falls']}, {info['collisions']} collisions, "
          f"total reward {total_reward:.1f}")
    return info["steps"]


def run_nav_episode(env, args) -> int:
    obs, info = env.reset(seed=args.seed + args.episode)
    print(f"  goal {np.round(info['goal'], 2)}, {info['distance_to_goal']:.2f} m away")
    total_reward, terminated, truncated = 0.0, False, False
    while not (terminated or truncated):
        if info["steps"] % NAV_HOLD_STEPS == 0:
            action = env.action_space.sample()
            action[0] = abs(action[0])  # mostly drive forwards
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if not args.no_render and info["steps"] % 10 == 0:
            print(f"  t={info['elapsed_time']:4.1f}s  goal={info['distance_to_goal']:.2f} m  "
                  f"closest={info['min_lidar']:.2f} m  collisions={info['collisions']}")
    result = "goal reached" if info["is_success"] else "time limit" if truncated else "collision"
    print(f"  -> {result} after {info['elapsed_time']:.1f} s, "
          f"{info['collisions']} collisions, total reward {total_reward:.1f}")
    return info["steps"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Random agent for HouseKeeperAI")
    parser.add_argument("--env", choices=("assist", "nav"), default="assist")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hold", type=int, default=4,
                        help="assist: seconds each random action is kept (1 = new action every step)")
    parser.add_argument("--action", choices=[a.name for a in Action],
                        help="assist: always use this action")
    parser.add_argument("--obstacles", type=int, help="number of obstacles, 0..6")
    parser.add_argument("--no-person", action="store_true", help="nav only")
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()

    render_mode = None if args.no_render else "human"
    if args.env == "assist":
        env = gym.make("HK01Assist-v0", render_mode=render_mode, num_obstacles=args.obstacles)
        run_episode = run_assist_episode
    else:
        env = gym.make("HK01Nav-v0", render_mode=render_mode, num_obstacles=args.obstacles,
                       include_person=not args.no_person)
        run_episode = run_nav_episode
    env.action_space.seed(args.seed)

    total_steps, start_time = 0, time.perf_counter()
    for args.episode in range(args.episodes):
        print(f"Episode {args.episode + 1}")
        total_steps += run_episode(env, args)
    env.close()

    if args.no_render:
        print(f"{total_steps / (time.perf_counter() - start_time):.1f} environment steps per second")


if __name__ == "__main__":
    main()
