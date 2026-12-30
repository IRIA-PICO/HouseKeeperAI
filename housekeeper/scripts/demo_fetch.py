r"""Demo: ask HK-01 for the water bottle, the TV remote or the book.

    python -m housekeeper.scripts.demo_fetch                      # window with buttons (keys 1-8, V speed, space pause)
    python -m housekeeper.scripts.demo_fetch --auto               # the person asks for things alone, by habit
    python -m housekeeper.scripts.demo_fetch --brain priority     # rules decide what to do first, not the DQN
    python -m housekeeper.scripts.demo_fetch --assistant ppo      # between missions, the trained PPO decides
    python -m housekeeper.scripts.demo_fetch --assistant models/rlhf_ppo/<run>/latest.zip     # the same with an RLHF one
    python -m housekeeper.scripts.demo_fetch --video delivery     # mp4 in results/fetch/videos/
    python -m housekeeper.scripts.demo_fetch --video fall
    python -m housekeeper.scripts.demo_fetch --video brain        # everything at once, decided by the DQN

Driving is the trained navigation policy (DAgger s2, round 4, lookahead 0.4 m). WHAT TO DO FIRST is decided by a
Double DQN (fetch/dqn.py). The steps inside each task are written by hand, a fall always comes first by a fixed
rule, and picking up and delivering are abstract: there is no arm and no learned manipulation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from housekeeper.envs.person import PersonConfig
from housekeeper.fetch.missions import MissionState
from housekeeper.fetch.objects import ObjectId
from housekeeper.fetch.sim import NAV_MODEL, FetchConfig, FetchSim
from housekeeper.fetch.visuals import MissionVideo

ASSISTANT_MODEL = "models/ppo_curriculum/ppo01/checkpoints/step_301056.zip"
VIDEO_DIR = Path("results/fetch/videos")
# For the videos and the live demo only what we ask for happens: no random falls or help requests.
CALM = PersonConfig(fall_rate_walking=0.0, fall_rate_standing=0.0, help_rate_while_walking=0.0,
                    p_help_after_rest=0.0, p_help_after_activity=0.0, resting_duration=(120.0, 180.0),
                    activity_duration=(120.0, 180.0), help_duration=(120.0, 150.0),
                    alert_response_time=(13.0, 15.0))   # time for the caregiver to be seen arriving


def make_sim(args, person: PersonConfig | None, brain: bool = True) -> FetchSim:
    from housekeeper.rl.nav_model import load_nav_controller
    assistant = None
    if args.assistant != "rules":
        from housekeeper.rlhf.assistants import PPOAssistant
        path = ASSISTANT_MODEL if args.assistant == "ppo" else args.assistant
        assistant = PPOAssistant("assistive_ppo", path, "assistive PPO")
    config = FetchConfig(auto_requests=args.auto, fall_detection=args.fall_detection)
    controller = load_nav_controller(args.nav_model)
    if not brain:
        return FetchSim(controller, config, person, assistant)
    from housekeeper.fetch.brain import BrainSim
    from housekeeper.scripts.evaluate_scheduler import get_policy
    try:
        policy = get_policy(args.brain)
    except (FileNotFoundError, RuntimeError):       # not trained yet, or trained with an older version
        print("No trained brain found (python -m housekeeper.scripts.train_scheduler): using the hand-written rules")
        policy = get_policy("priority")
    return BrainSim(policy, controller, config, person, assistant)


# --------------------------------------------------------------------------- #
#  Videos
# --------------------------------------------------------------------------- #
def play_delivery(sim: FetchSim, on_step) -> None:
    """Water, and the person changes place while the robot is bringing it."""
    sim.run(2.0, on_step)
    sim.request_object(ObjectId.WATER)
    manager = sim.manager
    sim.run(150.0, on_step, lambda: manager.state == MissionState.GO_TO_PERSON and manager.state_time > 6.0)
    sim.send_person_to("window")
    sim.run(150.0, on_step, lambda: manager.state == MissionState.COMPLETED and manager.state_time > 2.5)


def play_fall(sim: FetchSim, on_step) -> None:
    """The person falls in the living room while the robot is in the kitchen, going for the book."""
    sim.run(2.0, on_step)
    sim.request_object(ObjectId.BOOK)
    manager = sim.manager
    sim.run(150.0, on_step, lambda: manager.state == MissionState.GO_TO_OBJECT and manager.state_time > 9.0)
    sim.make_person_fall()
    sim.run(150.0, on_step, lambda: manager.state == MissionState.COMPLETED and manager.state_time > 2.5)


def play_brain(sim, on_step) -> None:
    """Three things at once, then a quiet moment in which the robot just waits, and one more request."""
    manager = sim.manager
    sim.run(2.0, on_step)
    for object_id in ObjectId:
        sim.request_object(object_id)
    sim.run(150.0, on_step, lambda: len(manager.history) == 3 and manager.state != MissionState.COMPLETED)
    sim.run(8.0, on_step)
    sim.request_object(ObjectId.REMOTE)
    sim.run(60.0, on_step, lambda: len(manager.history) == 4)
    sim.run(2.0, on_step)


VIDEOS = {"delivery": (play_delivery, "sofa"), "fall": (play_fall, "sofa"), "brain": (play_brain, "sofa")}


def record(args) -> None:
    play, spot = VIDEOS[args.video]
    sim = make_sim(args, CALM, brain=args.video == "brain")
    sim.reset(args.seed, person_spot=spot)
    path = VIDEO_DIR / f"{args.video}_seed{args.seed}.mp4"
    video = MissionVideo(sim, path, args.speed)
    try:
        play(sim, video.on_step)
    finally:
        video.close()
        sim.close()
    done = [(r.object_id.name, r.status.name, r.interruptions) for r in sim.manager.history]
    print(f"{path}: {done}, collisions {sim.collisions}, {sim.time:.1f} s simulated")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", choices=list(VIDEOS), help="record this scene instead of opening the window")
    parser.add_argument("--seed", type=int, default=0, help="obstacles and object places")
    parser.add_argument("--speed", type=float, default=2.0, help="speed of the video or of the window")
    parser.add_argument("--shadows", action="store_true", help="window with real shadows (slower)")
    parser.add_argument("--auto", action="store_true", help="the person also asks for objects alone")
    parser.add_argument("--assistant", default="rules",
                        help="who decides between missions: rules, ppo (the original one) or the .zip of another PPO")
    parser.add_argument("--brain", default="dqn", help="what to do first: dqn, or a rule: priority, nearest, planner...")
    parser.add_argument("--fall-detection", choices=("sight", "known"), default="known",
                        help="known: a simulated wristband tells the robot at once. sight: only what it sees")
    parser.add_argument("--nav-model", default=NAV_MODEL)
    args = parser.parse_args()
    if args.assistant not in ("rules", "ppo") and not Path(args.assistant).is_file():
        parser.error(f"--assistant: {args.assistant} is not rules, ppo or an existing .zip")
    if args.video:
        record(args)
    else:
        sim = make_sim(args, CALM)
        from housekeeper.fetch.window import SPEEDS, DemoWindow
        DemoWindow(sim, args.seed, min(SPEEDS, key=lambda s: abs(s - args.speed)), args.shadows).run()


if __name__ == "__main__":
    main()
