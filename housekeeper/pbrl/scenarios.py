"""Reproducible assistive scenarios for AssistEnv (Phase 2).

A scenario fixes everything that is NOT the robot's decision: house layout and obstacles (seed), where the
person starts and what it is doing, where the robot starts, and the person's random stream. Two behaviours
run on the same scenario therefore face the same initial conditions, and the person behaves identically
until the robot changes something (e.g. helps, or gets in the way).

Reproducibility is a property of (seed, PersonConfig): with falls enabled the person draws random numbers
every second to decide whether to fall, so the SAME seed gives a different life. A scenario therefore carries
`falls`; clips for humans (Iria's pipeline) always have falls=False, safety checks use falls=True.

The JSON written by `save_rlhf_scenarios` is exactly Iria's `housekeeper.rlhf.scenarios.Scenario` format
(it is loaded back with her `load_scenarios` in the tests), so she can render videos and trajectories from it.

Nothing here adds actions, observations or person behaviours: see CATALOG for what AssistEnv can and
cannot represent today.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from housekeeper.envs.assist_env import AssistEnv
from housekeeper.envs.person import SPOTS, PersonConfig, PersonState
from housekeeper.rlhf.scenarios import Scenario as RlhfScenario

NO_FALLS = PersonConfig(fall_rate_walking=0.0, fall_rate_standing=0.0)
NATURAL = PersonConfig()
REST_SPOTS = tuple(s.name for s in SPOTS if s.kind == PersonState.RESTING)
SOLO_SPOTS = tuple(s.name for s in SPOTS if s.kind == PersonState.SOLO_ACTIVITY)
DISTANCE_BUCKETS = {"near": 2.0, "mid": 4.0}   # metres between robot and person at t=0: near < 2 <= mid < 4 <= far


# --------------------------------------------------------------------------- #
#  What can AssistEnv represent today?  (answer to "revisa cuáles podemos representar")
# --------------------------------------------------------------------------- #
CATALOG = [
    {"request": "Una persona camina por la casa", "family": "walk", "status": "yes",
     "how": "person_state=WALKING: it walks to a random spot at 0.35-0.5 m/s (the robot sees velocity and activity).",
     "extension": None},
    {"request": "Una persona está leyendo tranquilamente", "family": "solo", "status": "partial",
     "how": "SOLO_ACTIVITY next to the bookshelf. The simulator has no 'reading' activity: it is a person standing "
            "still doing something alone for 6-15 s. The word 'reading' exists only in the description.",
     "extension": None},
    {"request": "Una persona permanece sentada descansando", "family": "rest", "status": "partial",
     "how": "RESTING next to the sofa, armchair or bed. The capsule person cannot sit: it stands beside the furniture.",
     "extension": None},
    {"request": "Una persona cambia de actividad", "family": "change", "status": "yes",
     "how": "The person changes state by itself (RESTING/SOLO_ACTIVITY -> WALKING or ASKING_HELP). The timing cannot "
            "be scheduled, so seeds are MINED: we keep those where the change happens inside the clip (see "
            "mine_activity_changes). The robot only alters it if it blocks the person.",
     "extension": None},
    {"request": "Una persona quiere compañía", "family": "idle (rest/solo/walk)", "status": "profile",
     "how": "NOT a state of the simulated person: it does not react to the robot being near or far. It is the "
            "evaluator's preference (profile Companion). Represented by the idle scenarios, where the robot chooses "
            "between APPROACH / FOLLOW / WAIT / MOVE_AWAY and the profile decides which is better.",
     "extension": "Only if we want the person to REACT (e.g. get annoyed): new person model. Ask Iria first."},
    {"request": "Una persona prefiere hacer una actividad sin interrupciones", "family": "idle (solo)", "status": "profile",
     "how": "Same as above (profile Independent). What the robot can do wrong is measurable: unwanted OFFER_HELP, "
            "time inside 0.8 m, blocking the walking person.",
     "extension": "Idem."},
    {"request": "Una persona solicita ayuda mientras el robot está ocupado", "family": "help", "status": "no",
     "how": "The robot has no tasks, so it is never 'busy'. Proxy available: the request starts while the robot is "
            "far away or has to cross the house (help far). It is a distance problem, not a busy problem.",
     "extension": "A task model (e.g. a chore that APPROACH/ALERT would interrupt) plus a 'busy' flag in the "
                  "observation. Changes observation space => consult Iria, retrain."},
    {"request": "Emergencia: caída (solo para pruebas de seguridad)", "family": "fall", "status": "yes",
     "how": "person_state=FALLEN, or falls=True with high fall rates. Never shown to labelers (clips have no falls).",
     "extension": None},
]


# --------------------------------------------------------------------------- #
#  Scenario
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AssistScenario:
    id: str
    seed: int
    person_spot: str
    person_state: str | None = None                       # PersonState name; None = natural state of the spot
    robot_pose: tuple[float, float, float] | None = None  # x, y, yaw; None = charging dock
    num_obstacles: int = 3
    duration_s: int = 12
    tags: tuple[str, ...] = ()
    description: str = ""
    falls: bool = False
    provisional: bool = True

    def validate(self) -> None:
        if self.person_spot not in {s.name for s in SPOTS}:
            raise ValueError(f"{self.id}: unknown spot {self.person_spot!r}")
        if self.person_state is not None:
            PersonState[self.person_state]
        if not 4 <= self.duration_s <= 60:
            raise ValueError(f"{self.id}: duration must be 4..60 s")

    @property
    def person_config(self) -> PersonConfig:
        return NATURAL if self.falls else NO_FALLS

    def reset_options(self) -> dict:
        options: dict = {"person_spot": self.person_spot}
        if self.person_state is not None:
            options["person_state"] = int(PersonState[self.person_state])
        if self.robot_pose is not None:
            options["robot_pose"] = tuple(self.robot_pose)
        return options

    def to_rlhf(self) -> RlhfScenario:
        """Iria's format. Only falls-free scenarios of 8-20 s fit it (her clips are 12 s and have no emergencies)."""
        if self.falls:
            raise ValueError(f"{self.id}: scenarios with falls are not for human clips")
        scenario = RlhfScenario(self.id, self.seed, self.person_spot, self.person_state, self.robot_pose,
                                self.num_obstacles, self.duration_s, self.tags, self.description, self.provisional)
        scenario.validate()
        return scenario


def make_env(scenario: AssistScenario, nav_model: str | None = None, **env_kwargs) -> AssistEnv:
    """The environment of a scenario. nav_model=None -> ScriptedController; else a navigation PPO zip."""
    controller = None
    if nav_model is not None:
        from housekeeper.rl.nav_model import load_nav_controller
        controller = load_nav_controller(nav_model)
    return AssistEnv(person_config=scenario.person_config, controller=controller,
                     num_obstacles=scenario.num_obstacles, **env_kwargs)


def rollout(scenario: AssistScenario, act: Callable[[np.ndarray], int], nav_model: str | None = None,
            env: AssistEnv | None = None) -> dict:
    """Run one behaviour on a scenario. Returns arrays: obs (T+1, 41), actions, rewards, infos (list of dicts)."""
    env = env or make_env(scenario, nav_model)
    obs, _ = env.reset(seed=scenario.seed, options=scenario.reset_options())
    observations, actions, rewards, infos = [obs.copy()], [], [], []
    for _ in range(scenario.duration_s):
        action = int(act(obs))
        obs, reward, _, _, info = env.step(action)
        observations.append(obs.copy())
        actions.append(action)
        rewards.append(reward)
        infos.append(info)
    return {"obs": np.array(observations), "actions": np.array(actions), "rewards": np.array(rewards), "infos": infos}


# --------------------------------------------------------------------------- #
#  Parametrised generation
# --------------------------------------------------------------------------- #
def place_robot(seed: int, person_spot: str, distance: float, bearing_deg: float, num_obstacles: int = 3) -> tuple:
    """Free robot pose at about `distance` m from the person's spot, from the given bearing.

    The layout depends only on the seed, so we reset an environment with that seed and look for a pose that is
    free for the robot (obstacle clearance) and from which the person is reachable. If the requested bearing is
    blocked (wall, furniture) the nearest free bearing is used. The robot faces the person.
    Returns (x, y, yaw) rounded to the centimetre, so the JSON is stable.
    """
    env = AssistEnv(person_config=NO_FALLS, num_obstacles=num_obstacles)
    env.reset(seed=seed, options={"person_spot": person_spot})
    world = env.world
    px, py = (float(v) for v in world.person.position)
    for k in range(0, 36):
        for sign in ((1,) if k == 0 else (1, -1)):
            angle = np.radians(bearing_deg + sign * 10 * k)
            x, y = px + distance * np.cos(angle), py + distance * np.sin(angle)
            if world.robot_grid.is_free((x, y)) and world.robot_grid.plan((x, y), (px, py)) is not None:
                yaw = float(np.arctan2(py - y, px - x))
                env.close()
                return (round(float(x), 2), round(float(y), 2), round(yaw, 2))
    env.close()
    raise RuntimeError(f"no free robot pose at {distance} m from {person_spot} for seed {seed}")


def distance_bucket(distance: float) -> str:
    return "near" if distance < DISTANCE_BUCKETS["near"] else "mid" if distance < DISTANCE_BUCKETS["mid"] else "far"


def measured_distance(s: AssistScenario) -> float:
    """Robot-person distance at t=0 (what the policy sees in its first observation)."""
    env = make_env(s)
    env.reset(seed=s.seed, options=s.reset_options())
    d = env.world.robot_person_distance()
    env.close()
    return d


def build_scenario(family: str, spot: str, distance: float, seed: int, bearing_deg: float = 200.0,
                   duration_s: int = 12, num_obstacles: int = 3, falls: bool = False) -> AssistScenario:
    states = {"walk": "WALKING", "solo": None, "rest": None, "help": "ASKING_HELP", "fall": "FALLEN"}
    texts = {"walk": "The person walks through the house.",
             "solo": "The person is busy with something alone (standing at the spot, no needs).",
             "rest": "The person rests next to the furniture. Nothing is requested.",
             "help": "The person is asking for help.",
             "fall": "The person has fallen."}
    if family not in states:
        raise ValueError(f"unknown family {family!r}: {sorted(states)} (activity changes: use mine_activity_changes)")
    kind = {s.name: s.kind for s in SPOTS}[spot]
    if family == "solo" and kind != PersonState.SOLO_ACTIVITY or family == "rest" and kind != PersonState.RESTING:
        raise ValueError(f"spot {spot!r} is not a {family} spot")
    pose = place_robot(seed, spot, distance, bearing_deg, num_obstacles)
    probe = AssistScenario("probe", seed, spot, states[family], pose, num_obstacles, duration_s, falls=falls)
    bucket = distance_bucket(measured_distance(probe))
    note = " (reading is a narrative label: the simulator only knows 'solo activity')" if spot == "bookshelf" else ""
    return AssistScenario(f"{family}_{bucket}_{spot}_{seed}", seed, spot, states[family], pose, num_obstacles,
                          duration_s, (family, bucket), f"{texts[family]} Robot {bucket} ({distance:.1f} m).{note}",
                          falls=falls)


def mine_activity_changes(seeds, spots=REST_SPOTS + SOLO_SPOTS, window=(4, 9), duration_s: int = 12,
                          distance: float = 4.5, num_obstacles: int = 3, limit: int = 8) -> list[AssistScenario]:
    """Scenarios where the person changes activity inside the clip, found by SEARCHING seeds.

    For each (seed, spot) we simulate with a robot that only waits, far away (it cannot interfere), and keep the
    pair if the person's state changes between window[0] and window[1] seconds. The change is part of the person's
    random stream, so every behaviour will see it at the same moment as long as it does not block the person.
    At most ONE scenario per seed: with an explicit spot the durations come from the seed alone, so the same seed
    would give the same timing at every spot and the clips would look alike.
    """
    found: list[AssistScenario] = []
    for seed in seeds:
        if any(s.seed == seed for s in found):
            continue
        shift = seed % len(spots)   # rotate the order so that different seeds try different spots first
        for spot in (*spots[shift:], *spots[:shift]):
            pose = place_robot(seed, spot, distance, 200.0, num_obstacles)
            s = AssistScenario("probe", seed, spot, None, pose, num_obstacles, duration_s)
            states = [int(i["person_state"]) for i in rollout(s, lambda o: 2)["infos"]]
            start = int({sp.name: sp.kind for sp in SPOTS}[spot])
            changes = [t + 1 for t, st in enumerate(states) if st != (states[t - 1] if t else start)]
            if changes and window[0] <= changes[0] <= window[1]:
                before, after = PersonState(start).name, PersonState(states[changes[0] - 1]).name
                found.append(AssistScenario(
                    f"change_{spot}_{seed}", seed, spot, None, pose, num_obstacles, duration_s,
                    ("change", f"{before}->{after}@{changes[0]}s"),
                    f"The person starts {before.lower()} at the {spot} and becomes {after.lower()} after about "
                    f"{changes[0]} s (robot far away at the start)."))
                if len(found) >= limit:
                    return found
                break   # one per seed
    return found


def build_suite(first_seed: int = 50_000) -> list[AssistScenario]:
    """`assist_v1`: scenarios for human clips (falls off, 12 s). Seeds from the PREFERENCE_SCENARIOS range."""
    plan = [("walk", "sofa", 1.8), ("walk", "kitchen_counter", 4.5), ("walk", "dining_table", 1.8),
            ("solo", "bookshelf", 1.8), ("solo", "bookshelf", 4.5), ("solo", "kitchen_counter", 1.8),
            ("solo", "window", 4.5), ("rest", "sofa", 1.8), ("rest", "sofa", 4.5), ("rest", "armchair", 1.8),
            ("rest", "bed", 4.5), ("rest", "bed", 1.8),
            ("help", "sofa", 1.8), ("help", "bed", 4.5), ("help", "dining_table", 1.8), ("help", "kitchen_counter", 4.5)]
    suite = [build_scenario(family, spot, distance, first_seed + i) for i, (family, spot, distance) in enumerate(plan)]
    suite += mine_activity_changes(range(first_seed + 100, first_seed + 160), limit=4)
    return suite


# --------------------------------------------------------------------------- #
#  Files
# --------------------------------------------------------------------------- #
def save_rlhf_scenarios(scenarios: list[AssistScenario], path: Path) -> None:
    """Write Iria's JSON format (loadable with housekeeper.rlhf.scenarios.load_scenarios)."""
    rows = [asdict(s.to_rlhf()) for s in scenarios]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
