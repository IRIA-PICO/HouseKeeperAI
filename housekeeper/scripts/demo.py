"""Watch a fall or a help request, handled by a fixed rule (nothing is learned).

Usage (from the HouseKeeperAI folder, with the .venv activated):
    python -m housekeeper.scripts.demo --event fall
    python -m housekeeper.scripts.demo --event help --spot kitchen_counter
    python -m housekeeper.scripts.demo --event fall --seed 4

The fixed rule: go to the person; once close enough use ALERT (fall) or
OFFER_HELP (request); otherwise FOLLOW. The console shows the draft reward and its
main terms at every decision.
"""

from __future__ import annotations

import argparse

from housekeeper.envs.assist_env import AssistEnv
from housekeeper.envs.behaviors import Action
from housekeeper.envs.person import SPOTS, PersonConfig, PersonState


def choose_action(info: dict) -> Action:
    visible = info["line_of_sight"]
    if info["person_fallen"] and not info["alert_active"]:
        return Action.ALERT if visible and info["distance_to_person"] <= 1.65 else Action.APPROACH
    if info["person_asking_help"]:
        return Action.OFFER_HELP if visible and info["distance_to_person"] <= 1.2 else Action.APPROACH
    return Action.FOLLOW


def main() -> None:
    parser = argparse.ArgumentParser(description="HouseKeeperAI demo")
    parser.add_argument("--event", choices=("fall", "help"), default="fall")
    parser.add_argument("--spot", choices=[s.name for s in SPOTS], default="sofa")
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--seconds", type=int, default=40)
    args = parser.parse_args()

    # No other random falls, so that only the requested event happens at the start.
    env = AssistEnv(render_mode="human",
                    person_config=PersonConfig(fall_rate_walking=0.0, fall_rate_standing=0.0))
    state = PersonState.FALLEN if args.event == "fall" else PersonState.ASKING_HELP
    _, info = env.reset(seed=args.seed, options={"person_spot": args.spot, "person_state": state})
    total = 0.0
    for _ in range(args.seconds):
        action = choose_action(info)
        _, reward, _, truncated, info = env.step(action)
        total += reward
        main_terms = ", ".join(f"{k}={v:+.2f}" for k, v in info["reward_terms"].items() if v)
        print(f"t={info['elapsed_time']:3.0f}s {action.name:<11} {PersonState(info['person_state']).name:<13} "
              f"d={info['distance_to_person']:.2f} m  reward={reward:+6.2f}  {main_terms}")
        if info["alert_raised"]:
            print("  >>> FALL REPORTED")
        if info["help_delivered"]:
            print("  >>> HELP DELIVERED")
        if truncated:
            break
    print(f"Total reward: {total:+.1f}")
    env.close()


if __name__ == "__main__":
    main()
