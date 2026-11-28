"""Random placement of floor obstacles (boxes, ball, laundry basket, shoes...).

Obstacles are MuJoCo "mocap" bodies: moving them needs no model recompilation.
A layout is accepted only if every person spot and the robot dock stay reachable.
"""

from __future__ import annotations

from collections.abc import Sequence

import mujoco
import numpy as np

from housekeeper.envs.navigation import OccupancyGrid, Point, clearance_map

NUM_OBSTACLES = 6
# Room interiors (x_min, x_max, y_min, y_max)
ROOMS = {
    "living_room": (-4.9, 0.9, 0.85, 3.9),
    "bedroom": (1.1, 4.9, 0.85, 3.9),
    "hall": (-3.4, 4.4, -0.65, 0.65),
    "kitchen": (-4.9, 0.9, -3.9, -0.85),
    "bathroom": (1.1, 4.9, -3.9, -0.85),
}
DOORWAYS: tuple[Point, ...] = ((-0.5, 0.75), (1.9, 0.75), (-1.0, -0.75), (1.9, -0.75))

DOORWAY_CLEARANCE = 0.75   # m, from obstacle centre to doorway centre
KEEP_OUT_RADIUS = 0.75     # m, around spots, dock, robot and person
SPACING = 0.65             # m, between obstacle centres
MAX_LAYOUT_ATTEMPTS = 50


class ObstacleManager:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model, self.data = model, data
        self._mocap_ids = [model.body(f"obstacle_{i}").mocapid[0] for i in range(NUM_OBSTACLES)]
        self._radii = []
        for i in range(NUM_OBSTACLES):
            geom = model.geom(f"obstacle_{i}_geom")
            if geom.type[0] == mujoco.mjtGeom.mjGEOM_BOX:
                self._radii.append(float(np.hypot(geom.size[0], geom.size[1])))
            else:
                self._radii.append(float(geom.size[0]))
        self.active: dict[int, Point] = {}  # obstacle index -> (x, y)

    @property
    def positions(self) -> list[Point]:
        return list(self.active.values())

    def clear(self) -> None:
        """Hide every obstacle (parked below the ground, outside the house)."""
        for i, mocap_id in enumerate(self._mocap_ids):
            self.data.mocap_pos[mocap_id] = (20.0 + i, 0.0, -5.0)
            self.data.mocap_quat[mocap_id] = (1.0, 0.0, 0.0, 0.0)
        self.active = {}
        mujoco.mj_forward(self.model, self.data)

    def randomize(self, rng: np.random.Generator, count: int,
                  must_reach: Sequence[Point], keep_out: Sequence[Point],
                  nav_radius: float) -> None:
        """Place `count` obstacles. must_reach[0] is the origin of the reachability test.

        If no valid layout is found, the number of obstacles is reduced.
        """
        if not 0 <= count <= NUM_OBSTACLES:
            raise ValueError(f"count must be between 0 and {NUM_OBSTACLES}")
        self.clear()
        static_clearance = clearance_map(self.model, self.data)
        protected = [*must_reach, *keep_out]
        for n in range(count, -1, -1):
            for _ in range(MAX_LAYOUT_ATTEMPTS):
                if self._try_layout(rng, n, static_clearance, protected):
                    grid = OccupancyGrid(clearance_map(self.model, self.data), nav_radius)
                    if grid.all_reachable(must_reach[0], must_reach[1:]):
                        return
                self.clear()
        raise RuntimeError("The house is not fully reachable even without obstacles: "
                           "check furniture positions, spots and nav_radius.")

    def _try_layout(self, rng, count, static_clearance, protected) -> bool:
        rooms = list(ROOMS.values())
        areas = np.array([(r[1] - r[0]) * (r[3] - r[2]) for r in rooms])
        helper = OccupancyGrid(static_clearance, 0.0)
        for index in rng.permutation(NUM_OBSTACLES)[:count]:
            index = int(index)
            radius = self._radii[index]
            for _ in range(100):
                room = rooms[rng.choice(len(rooms), p=areas / areas.sum())]
                point = (rng.uniform(room[0], room[1]), rng.uniform(room[2], room[3]))
                if static_clearance[helper.to_cell(point)] < radius + 0.03:
                    continue
                if _too_close(point, DOORWAYS, DOORWAY_CLEARANCE):
                    continue
                if _too_close(point, protected, KEEP_OUT_RADIUS):
                    continue
                if _too_close(point, self.positions, SPACING):
                    continue
                yaw = rng.uniform(-np.pi, np.pi)
                mocap_id = self._mocap_ids[index]
                self.data.mocap_pos[mocap_id] = (point[0], point[1], 0.0)
                self.data.mocap_quat[mocap_id] = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
                self.active[index] = (float(point[0]), float(point[1]))
                break
            else:
                return False
        mujoco.mj_forward(self.model, self.data)
        return True


def _too_close(point: Point, others: Sequence[Point], distance: float) -> bool:
    return any(np.hypot(point[0] - o[0], point[1] - o[1]) < distance for o in others)
