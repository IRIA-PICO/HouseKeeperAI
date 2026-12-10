"""Assistive scenarios: the SAME initial conditions for every behaviour that is compared.

PROVISIONAL: the pilot scenarios below are mine; Lucia defines the final ones. The agreed format is
this JSON (one object per scenario), read by `load_scenarios`:

    {"id": "help_far_bed", "seed": 11, "person_spot": "bed", "person_state": "ASKING_HELP",
     "robot_pose": [-5.9, 0.0, 0.0], "num_obstacles": 3, "duration_s": 12,
     "tags": ["help_request"], "description": "..."}

person_spot / person_state / robot_pose are the options of AssistEnv.reset(); robot_pose may be null
(charging dock). The person's randomness comes from `seed`, so the person starts identically and
behaves identically until the robot changes what happens (e.g. by helping).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from housekeeper.envs.person import SPOTS, PersonState

PILOT_SCENARIOS = Path("data/rlhf/pilot/scenarios.json")


@dataclass(frozen=True)
class Scenario:
    id: str
    seed: int
    person_spot: str
    person_state: str | None = None          # PersonState name, None = the spot's own state
    robot_pose: tuple[float, float, float] | None = None
    num_obstacles: int = 3
    duration_s: int = 12
    tags: tuple[str, ...] = ()
    description: str = ""
    provisional: bool = True

    def validate(self) -> None:
        if self.person_spot not in {s.name for s in SPOTS}:
            raise ValueError(f"{self.id}: unknown spot {self.person_spot!r}")
        if self.person_state is not None:
            PersonState[self.person_state]
        if not 8 <= self.duration_s <= 20:
            raise ValueError(f"{self.id}: clips should last about 10-15 s")

    def reset_options(self) -> dict:
        options: dict = {"person_spot": self.person_spot}
        if self.person_state is not None:
            options["person_state"] = int(PersonState[self.person_state])
        if self.robot_pose is not None:
            options["robot_pose"] = tuple(self.robot_pose)
        return options


def _s(id, seed, spot, state, pose, tags, text, obstacles=3):
    return Scenario(id, seed, spot, state, pose, obstacles, 12, tuple(tags), text)


def pilot_scenarios() -> list[Scenario]:
    return [
        _s("help_far_bed", 11, "bed", "ASKING_HELP", (1.0, 0.5, 1.5), ["help_request", "far"],
           "The person on the bed asks for help; the robot is about 5 m away."),
        _s("help_near_sofa", 12, "sofa", "ASKING_HELP", (-3.2, 3.2, -1.0), ["help_request", "near"],
           "The person on the sofa asks for help and the robot is two metres away."),
        _s("rest_near_armchair", 13, "armchair", "RESTING", (-3.4, 2.6, 2.5), ["resting", "near"],
           "The person rests in the armchair and the robot is nearby. Nothing is requested."),
        _s("rest_far_sofa", 14, "sofa", "RESTING", (-1.5, 0.8, 1.5), ["resting", "far"],
           "The person rests on the sofa; the robot is about 5 m away."),
        _s("kitchen_activity", 15, "kitchen_counter", "SOLO_ACTIVITY", (-3.0, -3.0, 3.0),
           ["solo_activity", "near"], "The person is cooking and does not need anything."),
        _s("window_activity_far", 16, "window", "SOLO_ACTIVITY", (-3.0, 2.5, 0.0), ["solo_activity", "far"],
           "The person stands at the window; the robot is about 4 m away."),
        _s("bookshelf_activity", 17, "bookshelf", "SOLO_ACTIVITY", (-4.0, 2.0, 1.5),
           ["solo_activity", "near"], "The person looks at the bookshelf; the robot is close."),
        _s("table_help_near", 18, "dining_table", "ASKING_HELP", (2.6, -2.2, -0.5),
           ["help_request", "near"], "A help request at the dining table with the robot nearby."),
    ]


def save_scenarios(scenarios: list[Scenario], path: Path = PILOT_SCENARIOS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(s) for s in scenarios], indent=2), encoding="utf-8")


def load_scenarios(path: Path = PILOT_SCENARIOS) -> list[Scenario]:
    scenarios = []
    for row in json.loads(path.read_text(encoding="utf-8")):
        row["tags"] = tuple(row.get("tags", ()))
        if row.get("robot_pose") is not None:
            row["robot_pose"] = tuple(row["robot_pose"])
        scenario = Scenario(**row)
        scenario.validate()
        scenarios.append(scenario)
    return scenarios
