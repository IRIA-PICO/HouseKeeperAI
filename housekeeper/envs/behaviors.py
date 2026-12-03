"""What each of the 7 high-level actions makes the robot do.

These are fixed, hand-written behaviours: WHEN to use each one is what your
high-level agent has to learn.

    APPROACH     go near the person (0.9 m), then face them
    FOLLOW       keep company at a respectful distance (about 1.5 m)
    WAIT         stay still
    OFFER_HELP   offer help WITHOUT moving closer (turns to face the person).
                 It only works within 1.3 m and with line of sight.
    MOVE_AWAY    go to a spot at least 2.0 m from the person
    ALERT        stay still and signal an alarm (red blinking light). It only reaches
                 the caregivers if the robot can SEE a fallen person (2.5 m)
    RETURN_HOME  drive back to the charging dock

Courtesy (built into EVERY action): the robot never stays on the path of a walking
person. If it is in the way it steps aside, even during WAIT, OFFER_HELP or ALERT,
and while driving it never plans a route that crosses in front of them. An assistive
robot must not get in the way, so this is not left for the agent to learn.
The robot knows where the person is heading (a real robot would have to predict it).

OFFER_HELP does not drive on purpose: otherwise it would make APPROACH pointless,
and the agent could not learn to get close first.
"""

from __future__ import annotations

import mujoco
import numpy as np

from housekeeper.envs.actions import Action
from housekeeper.envs.controllers import LowLevelController
from housekeeper.envs.house_world import HOME_POSE, HouseWorld
from housekeeper.envs.nav_env import goal_polar
from housekeeper.envs.person import wrap_angle
from housekeeper.robot.hk01 import ACTION_COLORS


APPROACH_DISTANCE = 0.9     # m between centres
FOLLOW_DISTANCE = 1.5
FOLLOW_RESUME = 1.8         # start moving again beyond this distance (hysteresis)
HELP_DISTANCE = 1.3         # OFFER_HELP works within this distance...
HELP_MAX_BEARING = np.radians(30)  # ...while facing the person
AWAY_DISTANCE = 2.0         # MOVE_AWAY is satisfied beyond this distance
HOME_RADIUS = 0.15
FALLEN_STOP_DISTANCE = 1.5  # m from the centre of a lying person (the body is long)
ALERT_VERIFY_DISTANCE = 2.5 # m, the robot must see a fall this close to report it
REPLAN_PERIOD = 0.5         # s
# Courtesy while the person walks (distances from the person's upcoming path)
CORRIDOR_CLEARANCE = 0.62   # m, closer than this the robot is in the way
CORRIDOR_TARGET = 0.75      # m, where it steps aside to
_SIGHT_HEIGHT = 1.2         # m: above furniture, below the top of the walls


def line_of_sight(world: HouseWorld) -> bool:
    """True if no wall or tall object stands between the robot and the person."""
    x, y, _ = world.robot.true_pose()
    delta = world.person.position - (x, y)
    distance = float(np.hypot(*delta))
    start = 0.28   # start the ray just outside the robot
    if distance <= start + 0.22:
        return True
    direction = np.array([delta[0] / distance, delta[1] / distance, 0.0])
    origin = np.array([x, y, _SIGHT_HEIGHT]) + start * direction
    geom_id = np.zeros(1, dtype=np.int32)
    hit = mujoco.mj_ray(world.model, world.data, origin, direction, None, 1, -1, geom_id)
    if hit < 0 or hit >= distance - start:
        return True
    return world.model.body_rootid[world.model.geom_bodyid[geom_id[0]]] == world.model.body("person").id


class BehaviorExecutor:
    """Runs the current high-level action. control() is called at 10 Hz."""

    def __init__(self, world: HouseWorld, controller: LowLevelController):
        self.world = world
        self.controller = controller
        self.reset()

    def reset(self) -> None:
        self.action: Action | None = None
        self._clear_path()
        self._follow_moving = True
        self._clock = 0.0
        self.controller.reset()

    def _clear_path(self) -> None:
        self._path: list | None = None
        self._plan_age = np.inf
        self._away_target = None
        self._aside_target = None

    # ------------------------------------------------------------------ #
    def start(self, action: Action) -> None:
        """Select the action for the next decision period."""
        if action != self.action:
            self.action = action
            self._clear_path()
            self._follow_moving = True
            self.controller.reset()
        self._clock = 0.0
        self.world.robot.set_action_light(action.name.lower())

    def control(self, dt: float) -> None:
        """Set the robot velocity (and face/lights) for the next dt seconds."""
        self._clock += dt
        self._plan_age += dt
        handler = getattr(self, f"_do_{self.action.name.lower()}")
        v, w = handler()
        self.world.robot.set_velocity(v, w)

    # ------------------------------------------------------------------ #
    #  The 7 behaviours
    # ------------------------------------------------------------------ #
    def _do_approach(self):
        self._express("happy")
        yielding = self._give_way()
        if yielding is not None:
            return yielding
        stop = FALLEN_STOP_DISTANCE if self.world.person.is_fallen else APPROACH_DISTANCE
        if self.world.robot_person_distance() <= stop and line_of_sight(self.world):
            return self._face_person()
        return self._drive_to(tuple(self.world.person.position), avoid_person=False)

    def _do_follow(self):
        self._express("neutral")
        yielding = self._give_way()
        if yielding is not None:
            return yielding
        distance = self.world.robot_person_distance()
        visible = line_of_sight(self.world)
        if visible and distance <= FOLLOW_DISTANCE:
            self._follow_moving = False
        elif not visible or distance > FOLLOW_RESUME:
            self._follow_moving = True
        if not self._follow_moving:
            return self._face_person()
        return self._drive_to(tuple(self.world.person.position), avoid_person=False)

    def _do_wait(self):
        self._express("neutral")
        return self._give_way() or (0.0, 0.0)

    def _do_offer_help(self):
        self._express("attentive")
        return self._give_way() or self._face_person()

    def _do_move_away(self):
        self._express("neutral")
        person = self.world.person.position
        yielding = self._give_way()
        if yielding is not None:
            return yielding
        if self.world.robot_person_distance() >= AWAY_DISTANCE + 0.2:
            return 0.0, 0.0
        if self._away_target is None or np.hypot(*(person - self._away_target)) < AWAY_DISTANCE:
            self._away_target = self._find_away_target()
            self._path = None
        if self._away_target is None:
            return 0.0, 0.0
        return self._drive_to(self._away_target, avoid_person=True)

    def _do_alert(self):
        self._express("alert")
        bright = (self._clock % 0.5) < 0.25
        color = np.array(ACTION_COLORS["alert"])
        self.world.robot.set_led_color(tuple(color if bright else 0.25 * color))
        return self._give_way() or (0.0, 0.0)

    def _do_return_home(self):
        x, y, yaw = self.world.robot.true_pose()
        if np.hypot(x - HOME_POSE[0], y - HOME_POSE[1]) <= HOME_RADIUS:
            self._express("sleeping")
            error = wrap_angle(HOME_POSE[2] - yaw)
            return 0.0, float(np.clip(2.0 * error, -1.5, 1.5)) if abs(error) > 0.05 else 0.0
        self._express("neutral")
        yielding = self._give_way()
        if yielding is not None:
            return yielding
        return self._drive_to(HOME_POSE[:2], avoid_person=True)

    # ------------------------------------------------------------------ #
    #  Helpers
    # ------------------------------------------------------------------ #
    def _express(self, name: str) -> None:
        if self.world.robot.expression != name:
            self.world.robot.set_expression(name)

    def _face_person(self):
        _, bearing = goal_polar(self.world.robot, tuple(self.world.person.position))
        if abs(bearing) < 0.08:
            return 0.0, 0.0
        return 0.0, float(np.clip(2.5 * bearing, -1.8, 1.8))

    def _give_way(self):
        """If the robot is on the walking person's path, step aside.

        Returns a velocity command while giving way, or None if the robot is not in the way.
        """
        route = self.world.person.upcoming_path()
        x, y, _ = self.world.robot.true_pose()
        if len(route) == 0 or not self._in_the_way(route, (x, y)):
            if self._aside_target is not None:
                self._aside_target, self._path = None, None
            return None
        target = self._aside_target
        if target is None or _distance_to_route(route, np.array([target]))[0] < CORRIDOR_CLEARANCE:
            self._aside_target = self._find_aside_target(route)
            self._path = None
        if self._aside_target is None:
            return 0.0, 0.0
        return self._drive_to(self._aside_target, avoid_person=True, courteous=False)

    def _in_the_way(self, route: np.ndarray, point) -> bool:
        distances = np.hypot(*(route - point).T)
        closest = int(np.argmin(distances))
        # Points whose closest route point is the person itself are beside or behind them.
        return bool(distances[closest] < CORRIDOR_CLEARANCE and closest >= 3)

    def _find_aside_target(self, route: np.ndarray):
        """Nearby free point away from the person's route (the farthest one if the place is narrow)."""
        grid = self.world.robot_grid
        px, py = self.world.person.position
        x, y, _ = self.world.robot.true_pose()
        gx, gy = np.meshgrid(grid.xs, grid.ys, indexing="ij")
        cells = np.argwhere(grid.free & (np.hypot(gx - x, gy - y) < 2.5) & (np.hypot(gx - px, gy - py) > 0.7))
        if len(cells) == 0:
            return None
        points = np.stack([grid.xs[cells[:, 0]], grid.ys[cells[:, 1]]], axis=1)
        clearance = _distance_to_route(route, points)
        good = clearance >= min(CORRIDOR_TARGET, float(clearance.max()) - 0.05)
        points = points[good]
        points = points[np.argsort(np.hypot(points[:, 0] - x, points[:, 1] - y))]
        for point in points[:: max(1, len(points) // 8)][:8]:
            target = (float(point[0]), float(point[1]))
            if grid.plan((x, y), target, avoid=[(float(px), float(py), 0.22)]) is not None:
                return target
        return None

    def _drive_to(self, target, avoid_person: bool, courteous: bool = True):
        x, y, _ = self.world.robot.true_pose()
        if self._path is None or self._plan_age >= REPLAN_PERIOD:
            grid = self.world.robot_grid
            path = None
            px, py = self.world.person.position
            route = self.world.person.upcoming_path() if courteous else np.empty((0, 2))
            if len(route):
                # Never cross in front of a walking person: if there is no other way, wait.
                avoid = [(float(px), float(py), 0.25)]
                avoid += [(float(a), float(b), 0.30) for a, b in route[6::4]
                          if np.hypot(a - x, b - y) > CORRIDOR_CLEARANCE]
                path = grid.plan((x, y), target, avoid=avoid)
            else:
                if avoid_person or self.world.person.is_fallen:
                    path = grid.plan((x, y), target, avoid=self.world.person.occupied_circles())
                if path is None:  # e.g. the person is standing in the only doorway
                    path = grid.plan((x, y), target)
            self._path, self._plan_age = path, 0.0
        if not self._path:
            return 0.0, 0.0
        grid, lookahead = self.world.robot_grid, self.controller.lookahead
        while len(self._path) > 1:
            gap = np.hypot(self._path[0][0] - x, self._path[0][1] - y)
            # Skip a node once reached, or when close and the next one is directly reachable.
            if gap < 0.05 or (gap < 0.2 and grid.line_is_free((x, y), self._path[1])):
                self._path.pop(0)
            else:
                break
        # Bring the waypoint closer if driving straight to it would cut a corner.
        waypoint, is_final = _point_along_path((x, y), self._path, lookahead)
        while lookahead > 0.15 and not grid.line_is_free((x, y), waypoint):
            lookahead *= 0.7
            waypoint, is_final = _point_along_path((x, y), self._path, lookahead)
        return self.controller.velocity(self.world.robot, waypoint, is_final)

    def _find_away_target(self):
        """The closest reachable free point at 2.0 .. 2.8 m from the person."""
        grid = self.world.robot_grid
        px, py = self.world.person.position
        x, y, _ = self.world.robot.true_pose()
        gx, gy = np.meshgrid(grid.xs, grid.ys, indexing="ij")
        from_person = np.hypot(gx - px, gy - py)
        cells = np.argwhere(grid.free & (from_person > AWAY_DISTANCE + 0.15) & (from_person < 2.8))
        if len(cells) == 0:
            return None
        points = np.stack([grid.xs[cells[:, 0]], grid.ys[cells[:, 1]]], axis=1)
        points = points[np.argsort(np.hypot(points[:, 0] - x, points[:, 1] - y))]
        fallback = None
        # Try candidates spread from near to far; reject long detours (e.g. other side of a wall).
        for point in points[:: max(1, len(points) // 12)][:12]:
            target = (float(point[0]), float(point[1]))
            path = grid.plan((x, y), target, avoid=self.world.person.occupied_circles())
            if path is None:
                continue
            nodes = np.array([(x, y), *path])
            length = np.linalg.norm(np.diff(nodes, axis=0), axis=1).sum()
            fallback = fallback or target
            if length <= 2.0 * np.hypot(target[0] - x, target[1] - y) + 0.5:
                return target
        return fallback


def _distance_to_route(route: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Distance from each of the (M, 2) points to the closest route point."""
    return np.linalg.norm(points[:, None, :] - route[None, :, :], axis=2).min(axis=1)


def _point_along_path(origin, path, lookahead):
    """The point `lookahead` metres along the path, and whether it is the path end."""
    previous = np.asarray(origin, dtype=float)
    remaining = lookahead
    for node in path:
        node = np.asarray(node, dtype=float)
        segment = float(np.linalg.norm(node - previous))
        if segment >= remaining:
            point = previous + (node - previous) * (remaining / segment)
            return (float(point[0]), float(point[1])), False
        remaining -= segment
        previous = node
    return (float(previous[0]), float(previous[1])), True
