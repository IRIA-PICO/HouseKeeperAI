"""NavEnv with difficulty levels, for Curriculum Learning (Stage 2).

ONE environment, five ways of generating the task. Observation, actions, reward,
physics and episode rules are exactly those of NavEnv: only the start, the goal
and the obstacles change.

    Level 1  move             no obstacles; the straight line to the goal is free
    Level 2  dodge            ONE obstacle placed across the straight line: the robot
                              must go around it (a greedy policy would crash)
    Level 3  challenge        2-3 obstacles in patterns: slalom, wall, cluster
    Level 4  home             normal NavEnv tasks (3-6 random obstacles), keeping only
                              those through a doorway or with the straight line blocked
                              by furniture, walls or obstacles
    Level 5  living_together  exactly NavEnv(**base kwargs): the final environment

How levels 2 and 3 guarantee a useful situation (see _try_layout):
  1. start and goal lie in open space: a corridor around the straight line is
     free of furniture, so the obstacle is the only thing in the way;
  2. the straight line is BLOCKED for the robot once the obstacles are placed;
  3. A* finds a path around them, at most max_detour (1.4) times the straight line;
  4. no obstacle is too close to the start or the goal.
Each episode keeps trying until the four conditions hold.

The level is changed from outside with env.set_level(k) (the curriculum callback
does it through VecEnv.env_method) and applies from the next reset. With
replay_fraction > 0, that fraction of episodes uses an EARLIER level, so the
policy does not forget what it learned before.

reset(options={"level": k}) forces the level of one episode (useful for evaluation).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import mujoco
import numpy as np

from housekeeper.envs.house_world import ROBOT_NAV_RADIUS
from housekeeper.envs.nav_env import NavEnv, _path_length
from housekeeper.envs.navigation import HOUSE_BOUNDS, OccupancyGrid, clearance_map
from housekeeper.envs.obstacles import DOORWAYS, NUM_OBSTACLES
from housekeeper.envs.person import PERSON_NAV_RADIUS

FINAL_LEVEL = 5
COURSE_ATTEMPTS = 200        # tries to build a level 1-3 task before falling back
STRUCTURE_ATTEMPTS = 30      # level 4: tasks drawn from NavEnv until one is "interesting"
OBSTACLE_START_CLEARANCE = 0.6  # m, from the obstacle edge to the start / goal
DOORWAY_DISTANCE = 0.5       # m, a straight line this close to a doorway centre crosses it


@dataclass(frozen=True)
class LevelSpec:
    number: int
    name: str
    skill: str
    task: str                                  # open | dodge | challenge | structure | final
    goal_distance: tuple[float, float] = (1.0, 3.5)  # m, straight line (levels 1-3)
    corridor_margin: float = 0.0               # m of free space required beside the line
    num_obstacles: int | None = 0              # random obstacles placed by HouseWorld (levels 4-5)


LEVELS: dict[int, LevelSpec] = {
    1: LevelSpec(1, "move", "turn towards the goal, drive and arrive", "open"),
    2: LevelSpec(2, "dodge", "see an obstacle in the way with the LiDAR and go around it", "dodge",
                 goal_distance=(1.8, 3.5), corridor_margin=0.35),
    3: LevelSpec(3, "challenge", "chain manoeuvres between several obstacles", "challenge",
                 goal_distance=(2.2, 3.5), corridor_margin=0.45),
    4: LevelSpec(4, "home", "doorways, corridors and furniture", "structure", num_obstacles=None),
    5: LevelSpec(5, "living_together", "everything, with the person moving around", "final",
                 num_obstacles=None),
}


class CurriculumNavEnv(NavEnv):
    def __init__(self, level: int = 1, replay_fraction: float = 0.0, **nav_env_kwargs):
        """nav_env_kwargs: NavEnv arguments. They define level 5 (the final environment);
        levels 1-4 never include the person and choose their own obstacles."""
        super().__init__(**nav_env_kwargs)
        self._base_config = self.config
        self.replay_fraction = replay_fraction
        self.level = 1
        self.set_level(level)
        self.episode_level = self.level
        self.fallback_tasks = 0          # level 1-3 tasks that could not be built
        self._level_rng = np.random.default_rng()

    def set_level(self, level: int) -> None:
        if level not in LEVELS:
            raise ValueError(f"level must be one of {sorted(LEVELS)}")
        self.level = int(level)

    # ------------------------------------------------------------------ #
    #  Gymnasium API: choose the level of the episode, then reset as NavEnv
    # ------------------------------------------------------------------ #
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._level_rng = np.random.default_rng(seed)
        options = options or {}
        level = int(options.get("level", self.level))
        if "level" not in options and level > 1 and self._level_rng.random() < self.replay_fraction:
            level = int(self._level_rng.integers(1, level))   # replay an earlier level
        self.episode_level = level
        spec = LEVELS[level]
        if spec.task == "final":
            self.config = self._base_config
        else:
            self.config = replace(self._base_config, include_person=False, num_obstacles=spec.num_obstacles)
        obs, info = super().reset(seed=seed, options=options)
        info["curriculum_level"] = level
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        info["curriculum_level"] = self.episode_level
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------ #
    #  Task generation (called by NavEnv.reset after the house is reset)
    # ------------------------------------------------------------------ #
    def _sample_task(self, start, goal):
        spec = LEVELS[self.episode_level]
        if start is not None or goal is not None or spec.task == "final":
            return super()._sample_task(start, goal)
        if spec.task == "structure":
            return self._sample_structure_task()
        return self._sample_course_task(spec)

    def _sample_structure_task(self):
        """Level 4: a normal NavEnv task that crosses a doorway or has its line blocked."""
        for _ in range(STRUCTURE_ATTEMPTS):
            start, goal, length = super()._sample_task(None, None)
            origin = start[:2]
            if (not self.world.robot_grid.line_is_free(origin, goal)
                    or _segment_point_distance(origin, goal, DOORWAYS) < DOORWAY_DISTANCE):
                return start, goal, length
        return start, goal, length

    def _sample_course_task(self, spec: LevelSpec):
        """Levels 1-3: open-space start and goal, then (levels 2-3) obstacles in the way."""
        static = clearance_map(self.world.model, self.world.data)   # the house has no obstacles now
        corridor = OccupancyGrid(static, ROBOT_NAV_RADIUS + spec.corridor_margin)
        for _ in range(COURSE_ATTEMPTS):
            task = self._sample_open_task(corridor, spec.goal_distance)
            if task is None:
                continue
            start, goal = task
            if spec.task == "open":
                return start, goal, float(np.hypot(goal[0] - start[0], goal[1] - start[1]))
            layout = (_dodge_layout if spec.task == "dodge" else _challenge_layout)(
                self.np_random, start[:2], goal, self.world.obstacles.radii)
            length = self._try_layout(start[:2], goal, layout, static)
            if length is not None:
                return start, goal, length
        # Should be rare: an obstacle-free task, so that training never crashes.
        self.fallback_tasks += 1
        return self._sample_course_task(LEVELS[1])

    def _sample_open_task(self, corridor: OccupancyGrid, goal_distance):
        x_min, x_max, y_min, y_max = HOUSE_BOUNDS
        rng = self.np_random
        for _ in range(50):
            origin = (float(rng.uniform(x_min, x_max)), float(rng.uniform(y_min, y_max)))
            if corridor.is_free(origin):
                break
        else:
            return None
        for _ in range(20):
            radius, angle = rng.uniform(*goal_distance), rng.uniform(-np.pi, np.pi)
            goal = (origin[0] + float(radius * np.cos(angle)), origin[1] + float(radius * np.sin(angle)))
            if corridor.is_free(goal) and corridor.line_is_free(origin, goal):
                return (*origin, float(rng.uniform(-np.pi, np.pi))), goal
        return None

    def _try_layout(self, origin, goal, layout, static_clearance) -> float | None:
        """Place the obstacles; return the shortest path length if the task is valid."""
        world = self.world
        radii = world.obstacles.radii
        straight = float(np.hypot(goal[0] - origin[0], goal[1] - origin[1]))
        for index, x, y, _ in layout:
            for point in (origin, goal):
                if np.hypot(x - point[0], y - point[1]) < radii[index] + OBSTACLE_START_CLEARANCE:
                    return None
        world.obstacles.clear()
        for index, x, y, yaw in layout:
            world.obstacles.place(index, x, y, yaw)
        mujoco.mj_forward(world.model, world.data)
        clearance = clearance_map(world.model, world.data)
        grid = OccupancyGrid(clearance, ROBOT_NAV_RADIUS)
        path = None
        if grid.is_free(origin) and grid.is_free(goal) and not grid.line_is_free(origin, goal):
            path = grid.plan(origin, goal)
        if path is not None and _path_length(origin, path) <= self.config.max_detour * straight:
            world.robot_grid = grid
            world.person_grid = OccupancyGrid(clearance, PERSON_NAV_RADIUS)
            return _path_length(origin, path)
        # Invalid: remove the obstacles again.
        world.obstacles.clear()
        world.robot_grid = OccupancyGrid(static_clearance, ROBOT_NAV_RADIUS)
        world.person_grid = OccupancyGrid(static_clearance, PERSON_NAV_RADIUS)
        return None


# --------------------------------------------------------------------------- #
#  Obstacle layouts: lists of (obstacle index, x, y, yaw)
#  Positions are given along the start->goal line: t in [0, 1] (fraction of the
#  way) and u (metres to the left of the line, negative = right).
# --------------------------------------------------------------------------- #
def _along(origin, goal, t: float, u: float) -> tuple[float, float]:
    origin, goal = np.asarray(origin, float), np.asarray(goal, float)
    direction = (goal - origin) / np.linalg.norm(goal - origin)
    normal = np.array([-direction[1], direction[0]])
    point = origin + t * (goal - origin) + u * normal
    return float(point[0]), float(point[1])


def _blocking_offset(rng, radius: float) -> float:
    """Lateral offset that keeps the obstacle centre close to the line: the hull hits it."""
    return float(rng.uniform(-0.5, 0.5) * radius)


def _dodge_layout(rng, origin, goal, radii):
    """One obstacle across the straight line, between 35% and 65% of the way."""
    index = int(rng.integers(NUM_OBSTACLES))
    t = rng.uniform(0.35, 0.65)
    return [(index, *_along(origin, goal, t, _blocking_offset(rng, radii[index])),
             float(rng.uniform(-np.pi, np.pi)))]


def _challenge_layout(rng, origin, goal, radii):
    """slalom: two obstacles on alternate sides (an S-shaped path)
    wall:   two obstacles side by side across the line (a wider detour)
    cluster: one obstacle in the way plus two beside the path (less room to dodge)
    """
    pattern = ("slalom", "wall", "cluster")[int(rng.integers(3))]
    indices = [int(i) for i in rng.permutation(NUM_OBSTACLES)]
    side = float(rng.choice((-1.0, 1.0)))
    placed = []   # (index, t, u)
    if pattern == "slalom":
        a, b = indices[:2]
        placed = [(a, rng.uniform(0.3, 0.4), _blocking_offset(rng, radii[a])),
                  (b, rng.uniform(0.6, 0.75), -side * rng.uniform(0.3, 0.6))]
    elif pattern == "wall":
        a, b = indices[:2]
        t, gap, shift = rng.uniform(0.4, 0.6), rng.uniform(0.0, 0.3), rng.uniform(-0.2, 0.2)
        placed = [(a, t, shift + gap / 2 + radii[a]), (b, t, shift - gap / 2 - radii[b])]
    else:
        a, b, c = indices[:3]
        placed = [(a, rng.uniform(0.4, 0.6), _blocking_offset(rng, radii[a])),
                  (b, rng.uniform(0.2, 0.8), side * rng.uniform(0.5, 1.0)),
                  (c, rng.uniform(0.2, 0.8), -side * rng.uniform(0.5, 1.0))]
    return [(index, *_along(origin, goal, t, u), float(rng.uniform(-np.pi, np.pi)))
            for index, t, u in placed]


def _segment_point_distance(a, b, points) -> float:
    """Shortest distance from the segment a-b to any of the points."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    best = np.inf
    for p in points:
        p = np.asarray(p, float)
        t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0.0, 1.0)
        best = min(best, float(np.linalg.norm(a + t * ab - p)))
    return best
