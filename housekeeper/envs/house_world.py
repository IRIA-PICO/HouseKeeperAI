"""The simulated house: MuJoCo model + HK-01 + person + random obstacles.

HouseWorld contains no RL concepts (no actions, observations or rewards). The
Gymnasium environments of the next phases are built on top of it.

Typical use:
    world = HouseWorld()
    world.reset(seed=0)
    world.robot.set_velocity(0.3, 0.0)
    world.advance(1.0)          # simulate one second
"""

from __future__ import annotations

from collections.abc import Callable

import mujoco
import numpy as np

from housekeeper.envs.navigation import OccupancyGrid, clearance_map
from housekeeper.envs.obstacles import NUM_OBSTACLES, ObstacleManager
from housekeeper.envs.person import PERSON_NAV_RADIUS, SPOTS, Person, PersonConfig, Spot
from housekeeper.robot.hk01 import ASSETS_DIR, HK01

HOUSE_XML = ASSETS_DIR / "scenes" / "house.xml"

HOME_POSE = (-5.9, 0.0, 0.0)     # robot charging dock: x, y, yaw
ROBOT_NAV_RADIUS = 0.30          # m, hull radius 0.25 + safety margin
BEHAVIOUR_DT = 0.05              # s, the person decides at 20 Hz
DEFAULT_OBSTACLE_RANGE = (3, NUM_OBSTACLES)  # random number of obstacles (inclusive)
_SETTLE_STEPS = 100              # let the robot rest on its wheels after a reset


class HouseWorld:
    def __init__(self, person_config: PersonConfig | None = None):
        self.model = mujoco.MjModel.from_xml_path(str(HOUSE_XML))
        self.data = mujoco.MjData(self.model)
        self.robot = HK01(self.model, self.data)
        self.person = Person(self.model, self.data, person_config)
        self.obstacles = ObstacleManager(self.model, self.data)
        self.rng = np.random.default_rng()
        self.seed: int | None = None
        self.person_enabled = True
        self.person_grid: OccupancyGrid | None = None
        self.robot_grid: OccupancyGrid | None = None
        self._steps_per_behaviour = max(1, round(BEHAVIOUR_DT / self.model.opt.timestep))
        self._step_count = 0
        self.reset()

    @property
    def time(self) -> float:
        """Seconds simulated since the last reset."""
        return self._step_count * self.model.opt.timestep

    def reset(self, seed: int | None = None, num_obstacles: int | None = None,
              person_spot: Spot | None = None, include_person: bool = True) -> None:
        """Start a new episode.

        seed: makes obstacles and person behaviour reproducible.
        num_obstacles: fixed number (0..6); random by default.
        person_spot: where the person starts; random by default.
        include_person: False removes the person from the house.
        """
        if seed is not None:
            self.seed = seed
            self.rng = np.random.default_rng(seed)
        # Independent streams: changing the obstacle code does not change the person.
        layout_rng, person_rng = self.rng.spawn(2)

        mujoco.mj_resetData(self.model, self.data)
        self.robot.reset_pose(*HOME_POSE)
        self.robot.set_expression("neutral")
        self.robot.set_action_light("idle")

        if person_spot is None:
            person_spot = SPOTS[person_rng.integers(len(SPOTS))]
        if num_obstacles is None:
            low, high = DEFAULT_OBSTACLE_RANGE
            num_obstacles = int(layout_rng.integers(low, high + 1))
        home = HOME_POSE[:2]
        self.obstacles.randomize(
            layout_rng, num_obstacles,
            must_reach=[home, *(s.position for s in SPOTS)],
            keep_out=[], nav_radius=ROBOT_NAV_RADIUS,
        )

        clearance = clearance_map(self.model, self.data)
        self.person_grid = OccupancyGrid(clearance, PERSON_NAV_RADIUS)
        self.robot_grid = OccupancyGrid(clearance, ROBOT_NAV_RADIUS)
        self.person_enabled = include_person
        self.person.reset(self.person_grid, person_rng, person_spot)
        if not include_person:
            self.person.park()

        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_step(self.model, self.data, nstep=_SETTLE_STEPS)
        self._step_count = 0

    def physics_step(self) -> None:
        """Advance one physics timestep (updates the person at 20 Hz)."""
        if self.person_enabled and self._step_count % self._steps_per_behaviour == 0:
            x, y, _ = self.robot.true_pose()
            self.person.update(self._steps_per_behaviour * self.model.opt.timestep, robot_xy=(x, y))
        mujoco.mj_step(self.model, self.data)
        self._step_count += 1

    def advance(self, seconds: float, on_step: Callable[[], None] | None = None) -> None:
        """Simulate `seconds`. on_step is called after every physics step."""
        for _ in range(round(seconds / self.model.opt.timestep)):
            self.physics_step()
            if on_step is not None:
                on_step()

    def robot_person_distance(self) -> float:
        """Distance [m] between the robot centre and the person centre (inf if no person)."""
        if not self.person_enabled:
            return float("inf")
        x, y, _ = self.robot.true_pose()
        return float(np.hypot(*(self.person.position - (x, y))))
