"""2D occupancy grid and A* path planning inside the house.

This is classic (non-learned) navigation. It is used to move the simulated person,
to check that random obstacles never block the house, and later by the provisional
hand-coded low-level controller.

The grid is built from the MuJoCo model itself: every geom with the "environment"
collision bit is drawn into it, so it always matches the physics.
"""

from __future__ import annotations

import heapq
from collections.abc import Sequence

import mujoco
import numpy as np

ENVIRONMENT_BIT = 2
HOUSE_BOUNDS = (-6.5, 6.5, -5.5, 5.5)  # x_min, x_max, y_min, y_max
RESOLUTION = 0.1                       # m per cell
# A geom blocks the way only if it overlaps this height range (robot hull height).
MIN_HEIGHT, MAX_HEIGHT = 0.03, 1.12

Point = tuple[float, float]
Circle = tuple[float, float, float]    # (x, y, radius)

_NEIGHBOURS = [(di, dj, float(np.hypot(di, dj)))
               for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0)]


def _cell_centres(bounds, resolution) -> tuple[np.ndarray, np.ndarray]:
    x_min, x_max, y_min, y_max = bounds
    xs = np.arange(x_min + resolution / 2, x_max, resolution)
    ys = np.arange(y_min + resolution / 2, y_max, resolution)
    return xs, ys


def clearance_map(model: mujoco.MjModel, data: mujoco.MjData,
                  exclude_bodies: Sequence[str] = ("hk01", "person")) -> np.ndarray:
    """Distance [m] from each grid cell centre to the nearest solid geom.

    Moving bodies (robot, person) are excluded. data must be forwarded.
    """
    xs, ys = _cell_centres(HOUSE_BOUNDS, RESOLUTION)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    clearance = np.full(gx.shape, np.inf)
    excluded_roots = {model.body(name).id for name in exclude_bodies}

    for gid in range(model.ngeom):
        if not model.geom_contype[gid] & ENVIRONMENT_BIT:
            continue
        if model.body_rootid[model.geom_bodyid[gid]] in excluded_roots:
            continue
        kind = model.geom_type[gid]
        size = model.geom_size[gid]
        cx, cy, cz = data.geom_xpos[gid]
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            half_height = size[2]
        elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            half_height = size[1]
        elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            half_height = size[2]
        elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            half_height = size[0]
        else:
            raise ValueError(f"Unsupported solid geom type for navigation: {model.geom(gid).name}")
        if cz + half_height < MIN_HEIGHT or cz - half_height > MAX_HEIGHT:
            continue

        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            # Signed distance to a rectangle rotated by the geom yaw.
            rot = data.geom_xmat[gid]
            cos_yaw, sin_yaw = rot[0], rot[3]
            local_x = cos_yaw * (gx - cx) + sin_yaw * (gy - cy)
            local_y = -sin_yaw * (gx - cx) + cos_yaw * (gy - cy)
            dx, dy = np.abs(local_x) - size[0], np.abs(local_y) - size[1]
            outside = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0))
            distance = outside + np.minimum(np.maximum(dx, dy), 0)
        else:
            distance = np.hypot(gx - cx, gy - cy) - size[0]
        np.minimum(clearance, distance, out=clearance)
    return clearance


class OccupancyGrid:
    """Free space for a circular agent of a given radius."""

    def __init__(self, clearance: np.ndarray, agent_radius: float):
        self.agent_radius = agent_radius
        self.free = clearance > agent_radius
        self.xs, self.ys = _cell_centres(HOUSE_BOUNDS, RESOLUTION)

    # ------------------------------------------------------------------ #
    #  Conversions and queries
    # ------------------------------------------------------------------ #
    def to_cell(self, point: Point) -> tuple[int, int]:
        i = int((point[0] - HOUSE_BOUNDS[0]) / RESOLUTION)
        j = int((point[1] - HOUSE_BOUNDS[2]) / RESOLUTION)
        return (min(max(i, 0), len(self.xs) - 1), min(max(j, 0), len(self.ys) - 1))

    def to_point(self, cell: tuple[int, int]) -> Point:
        return float(self.xs[cell[0]]), float(self.ys[cell[1]])

    def is_free(self, point: Point) -> bool:
        x_min, x_max, y_min, y_max = HOUSE_BOUNDS
        if not (x_min < point[0] < x_max and y_min < point[1] < y_max):
            return False
        return bool(self.free[self.to_cell(point)])

    def nearest_free_cell(self, cell: tuple[int, int], free: np.ndarray | None = None):
        free = self.free if free is None else free
        if free[cell]:
            return cell
        cells = np.argwhere(free)
        if len(cells) == 0:
            return None
        best = cells[np.argmin(((cells - cell) ** 2).sum(axis=1))]
        return int(best[0]), int(best[1])

    def line_is_free(self, a: Point, b: Point) -> bool:
        """True if the agent can move straight from a to b."""
        return self._line_is_free(self.free, a, b)

    def _line_is_free(self, free: np.ndarray, a: Point, b: Point) -> bool:
        length = np.hypot(b[0] - a[0], b[1] - a[1])
        # Sample every few millimetres so the line cannot clip the corner of a cell.
        t = np.linspace(0.0, 1.0, max(2, int(length / (RESOLUTION / 25)) + 1))
        i = ((a[0] + t * (b[0] - a[0]) - HOUSE_BOUNDS[0]) / RESOLUTION).astype(int)
        j = ((a[1] + t * (b[1] - a[1]) - HOUSE_BOUNDS[2]) / RESOLUTION).astype(int)
        return bool(free[np.clip(i, 0, free.shape[0] - 1), np.clip(j, 0, free.shape[1] - 1)].all())

    def all_reachable(self, origin: Point, goals: Sequence[Point]) -> bool:
        """True if every goal can be reached from origin (flood fill, much faster than A*).

        4-connected filling matches A* with 8 neighbours and no corner cutting.
        """
        reached = np.zeros_like(self.free)
        start = self.nearest_free_cell(self.to_cell(origin))
        if start is None:
            return False
        reached[start] = True
        count = 0
        while count != (count := int(reached.sum())):
            grown = reached.copy()
            grown[1:, :] |= reached[:-1, :]
            grown[:-1, :] |= reached[1:, :]
            grown[:, 1:] |= reached[:, :-1]
            grown[:, :-1] |= reached[:, 1:]
            reached = grown & self.free
        return all(self.is_free(g) and reached[self.to_cell(g)] for g in goals)

    # ------------------------------------------------------------------ #
    #  Path planning
    # ------------------------------------------------------------------ #
    def plan(self, start: Point, goal: Point, avoid: Sequence[Circle] = ()) -> list[Point] | None:
        """A* from start to goal. Returns waypoints (excluding start), or None.

        avoid: temporary circular obstacles, e.g. the current robot position.
        If start or goal lie too close to an obstacle, the nearest free cell is used.
        """
        free = self.free
        if avoid:
            free = free.copy()
            gx, gy = np.meshgrid(self.xs, self.ys, indexing="ij")
            for x, y, radius in avoid:
                free &= np.hypot(gx - x, gy - y) > radius + self.agent_radius

        start_cell = self.nearest_free_cell(self.to_cell(start), free)
        goal_cell = self.nearest_free_cell(self.to_cell(goal), free)
        if start_cell is None or goal_cell is None:
            return None

        cells = self._astar(free, start_cell, goal_cell)
        if cells is None:
            return None
        points = [self.to_point(c) for c in cells]
        if goal_cell == self.to_cell(goal):
            points[-1] = (float(goal[0]), float(goal[1]))
        result = self._shortcut(free, points)
        if start_cell != self.to_cell(start):
            # The agent is too close to an obstacle: first get back to free space.
            result.insert(0, self.to_point(start_cell))
        return result

    def _astar(self, free, start, goal):
        def heuristic(cell):
            di, dj = abs(cell[0] - goal[0]), abs(cell[1] - goal[1])
            return max(di, dj) + 0.41421356 * min(di, dj)

        rows, cols = free.shape
        cost = {start: 0.0}
        parent = {start: None}
        frontier = [(heuristic(start), start)]
        closed = set()
        while frontier:
            _, current = heapq.heappop(frontier)
            if current == goal:
                path = []
                while current is not None:
                    path.append(current)
                    current = parent[current]
                return path[::-1]
            if current in closed:
                continue
            closed.add(current)
            i, j = current
            for di, dj, step_cost in _NEIGHBOURS:
                ni, nj = i + di, j + dj
                if not (0 <= ni < rows and 0 <= nj < cols) or not free[ni, nj]:
                    continue
                if di and dj and not (free[i, nj] and free[ni, j]):
                    continue  # do not cut corners
                new_cost = cost[current] + step_cost
                if new_cost < cost.get((ni, nj), np.inf):
                    cost[(ni, nj)] = new_cost
                    parent[(ni, nj)] = current
                    heapq.heappush(frontier, (new_cost + heuristic((ni, nj)), (ni, nj)))
        return None

    def _shortcut(self, free, points: list[Point]) -> list[Point]:
        """Remove intermediate waypoints when a straight line is collision free."""
        result = []
        i = 0
        while i < len(points) - 1:
            j = len(points) - 1
            while j > i + 1 and not self._line_is_free(free, points[i], points[j]):
                j -= 1
            result.append(points[j])
            i = j
        return result or points[-1:]
