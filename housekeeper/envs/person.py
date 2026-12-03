"""Simulated elderly person driven by a finite state machine.

States and transitions (durations are random, see PersonConfig):

    RESTING        --> WALKING | ASKING_HELP
    WALKING        --> RESTING or SOLO_ACTIVITY (depending on the destination)
                   --> ASKING_HELP (small chance at any moment)
    SOLO_ACTIVITY  --> WALKING | ASKING_HELP
    ASKING_HELP    --> RESTING | WALKING (after a while, or when help is received)

    any state except ASKING_HELP --> FALLEN (rare, mostly while walking)
    FALLEN         --> RESTING (soon after an alert is raised; otherwise much later)

All randomness comes from the numpy Generator passed to reset(), so an episode is
reproducible from its seed (needed to compare behaviours in RLHF clips).

The capsule person cannot sit: "resting" means standing still next to the sofa,
armchair or bed.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import mujoco
import numpy as np

from housekeeper.envs.navigation import OccupancyGrid

PERSON_RADIUS = 0.22        # m, collision capsule radius
PERSON_NAV_RADIUS = 0.28    # m, radius used for path planning (with margin)


class PersonState(IntEnum):
    RESTING = 0
    WALKING = 1
    ASKING_HELP = 2
    SOLO_ACTIVITY = 3
    FALLEN = 4


@dataclass(frozen=True)
class Spot:
    """A place in the house where the person rests or does something."""

    name: str
    x: float
    y: float
    yaw: float           # facing direction while there, rad
    kind: PersonState    # RESTING or SOLO_ACTIVITY

    @property
    def position(self) -> tuple[float, float]:
        return self.x, self.y


SPOTS: tuple[Spot, ...] = (
    Spot("sofa",            -4.25,  4.15, -np.pi / 2, PersonState.RESTING),
    Spot("armchair",        -5.00,  3.55,  0.0,       PersonState.RESTING),
    Spot("bed",              3.00,  4.10,  np.pi,     PersonState.RESTING),
    Spot("kitchen_counter", -5.40, -4.40, -np.pi / 2, PersonState.SOLO_ACTIVITY),
    Spot("fridge",          -2.30, -4.40, -np.pi / 2, PersonState.SOLO_ACTIVITY),
    Spot("dining_table",     4.40, -3.20,  np.pi,     PersonState.SOLO_ACTIVITY),
    Spot("bookshelf",       -5.70,  1.85,  np.pi,     PersonState.SOLO_ACTIVITY),
    Spot("window",           0.00,  4.95,  np.pi / 2, PersonState.SOLO_ACTIVITY),
    Spot("wardrobe",         5.45,  2.05,  0.0,       PersonState.SOLO_ACTIVITY),
)


@dataclass(frozen=True)
class PersonConfig:
    """Tunable behaviour parameters. Durations are (min, max) seconds."""

    resting_duration: tuple[float, float] = (6.0, 15.0)
    activity_duration: tuple[float, float] = (6.0, 15.0)
    # Long enough for the robot to cross the house (up to about 30 s from the dock to
    # the farthest spot); with shorter requests helping is usually impossible.
    help_duration: tuple[float, float] = (30.0, 40.0)
    walking_timeout: float = 50.0
    walking_speed: tuple[float, float] = (0.35, 0.50)   # m/s, drawn for each walk
    p_help_after_rest: float = 0.30
    p_help_after_activity: float = 0.25
    help_rate_while_walking: float = 0.01               # probability per second
    p_walk_after_help: float = 0.50                     # otherwise: rest where it is
    # Falls
    fall_rate_walking: float = 0.006                    # probability per second
    fall_rate_standing: float = 0.001                   # while resting or doing an activity
    fallen_duration: tuple[float, float] = (45.0, 60.0)  # if nobody raises an alert
    alert_response_time: tuple[float, float] = (5.0, 10.0)  # from the alert to recovery
    yield_distance: float = 0.65                        # stop if the robot is this close ahead


NORMAL_COLOR = (0.55, 0.35, 0.55, 1.0)
HELP_COLOR = (1.00, 0.45, 0.05, 1.0)
FALLEN_COLOR = (0.90, 0.08, 0.08, 1.0)
LYING_HALF_LENGTH = 0.6      # m, half length of the lying collision capsule axis
_LYING_OFFSET = -0.85        # m, shifts the tilted figure so that it is centred
_LYING_HEIGHT = 0.2          # m
_STANDING_BITS, _LYING_BIT = 2, 8
_CLOTHES_GEOMS = ("person_torso", "person_arm_l", "person_arm_r")
_WAYPOINT_TOLERANCE = 0.12   # m
_GOAL_TOLERANCE = 0.10       # m
_MAX_YAW_RATE = 2.0          # rad/s
_REPLAN_AFTER_BLOCKED = 1.0  # s
_REPLAN_PERIOD_BLOCKED = 1.0 # s, try again to walk around the robot
_GIVE_UP_AFTER_BLOCKED = 8.0 # s


def wrap_angle(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


class Person:
    """State machine + simple walking controller for the person body."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, config: PersonConfig | None = None):
        self.model = model
        self.data = data
        self.config = config or PersonConfig()
        self._qpos = [model.joint(f"person_{n}").qposadr[0] for n in ("x", "y", "yaw")]
        self._qvel = [model.joint(f"person_{n}").dofadr[0] for n in ("x", "y", "yaw")]
        self._ctrl = [model.actuator(f"person_{n}").id for n in ("vx", "vy", "wz")]
        self._clothes_ids = [model.geom(n).id for n in _CLOTHES_GEOMS]
        self._icon_material = model.material("mat_help_icon").id
        self._standing_geom = model.geom("person_collision").id
        self._lying_geom = model.geom("person_lying").id
        self.collision_geom_ids = (self._standing_geom, self._lying_geom)
        self._visual_body = model.body("person_visual").id
        # MuJoCo skips the offset of bodies compiled at the identity pose; we move this one.
        model.body_sameframe[self._visual_body] = 0
        self.falls = 0
        self.alert_raised = False       # True once an alert has been raised for this fall

        self.rng = np.random.default_rng()
        self.grid: OccupancyGrid | None = None
        self.state = PersonState.RESTING
        self.time_in_state = 0.0
        self.state_duration = np.inf
        self.spot: Spot | None = None          # spot where the person currently is
        self.destination: Spot | None = None   # spot being walked to
        self.path: list[tuple[float, float]] = []
        self.help_requests = 0
        self.blocked_by_robot = False   # True while the robot stops the person from walking
        self.walks_abandoned = 0        # walks given up because the way stayed blocked

    # ------------------------------------------------------------------ #
    #  Public queries
    # ------------------------------------------------------------------ #
    @property
    def position(self) -> np.ndarray:
        return np.array([self.data.qpos[self._qpos[0]], self.data.qpos[self._qpos[1]]])

    @property
    def yaw(self) -> float:
        return wrap_angle(self.data.qpos[self._qpos[2]])

    @property
    def is_asking_help(self) -> bool:
        return self.state == PersonState.ASKING_HELP

    @property
    def is_fallen(self) -> bool:
        return self.state == PersonState.FALLEN

    @property
    def velocity(self) -> np.ndarray:
        """(vx, vy) in the world frame [m/s]."""
        return np.array([self.data.qvel[self._qvel[0]], self.data.qvel[self._qvel[1]]])

    def occupied_circles(self, radius: float = 0.25) -> list[tuple[float, float, float]]:
        """Circles (x, y, r) covering the floor taken by the person, for path planning."""
        x, y = self.position
        if not self.is_fallen:
            return [(float(x), float(y), radius)]
        axis = np.array([np.cos(self.yaw), np.sin(self.yaw)])
        return [(float(x + t * axis[0]), float(y + t * axis[1]), 0.22)
                for t in np.linspace(-LYING_HALF_LENGTH, LYING_HALF_LENGTH, 5)]

    def upcoming_path(self, length: float = 2.5, spacing: float = 0.1) -> np.ndarray:
        """Points (N, 2) along the next `length` metres the person is going to walk.

        Empty if the person is not walking. The first point is the current position.
        """
        if self.state != PersonState.WALKING or not self.path:
            return np.empty((0, 2))
        points = [self.position]
        remaining = length
        for node in self.path:
            start = points[-1]
            segment = float(np.hypot(*(np.asarray(node) - start)))
            if segment < 1e-6:
                continue
            travel = min(segment, remaining)
            for t in np.linspace(0.0, travel / segment, int(travel / spacing) + 2)[1:]:
                points.append(start + t * (np.asarray(node) - start))
            remaining -= travel
            if remaining <= 1e-6:
                break
        return np.array(points)

    # ------------------------------------------------------------------ #
    #  Control
    # ------------------------------------------------------------------ #
    def reset(self, grid: OccupancyGrid, rng: np.random.Generator,
              spot: Spot | None = None) -> None:
        """Place the person at a spot (random by default), resting or doing an activity."""
        self.grid, self.rng = grid, rng
        if spot is None:
            spot = SPOTS[rng.integers(len(SPOTS))]
        self.data.qpos[self._qpos] = (spot.x, spot.y, spot.yaw)
        self.data.qvel[self._qvel] = 0.0
        self.data.ctrl[self._ctrl] = 0.0
        self.spot, self.destination, self.path = spot, None, []
        self.help_requests = 0
        self.falls = 0
        self.alert_raised = False
        self.blocked_by_robot = False
        self.walks_abandoned = 0
        self._enter(spot.kind)

    def park(self) -> None:
        """Remove the person from the house (for episodes without a person)."""
        self.data.qpos[self._qpos] = (30.0, 0.0, 0.0)
        self.data.qvel[self._qvel] = 0.0
        self.data.ctrl[self._ctrl] = 0.0
        self.spot, self.destination, self.path = None, None, []
        self._enter(PersonState.RESTING)

    def force_state(self, state: PersonState) -> None:
        """Switch state immediately (useful for tests, demos and recording scenarios)."""
        if state == PersonState.WALKING:
            self._start_walking()
        else:
            self._enter(state)

    def receive_help(self) -> bool:
        """The caller (e.g. an OFFER_HELP action) helps the person.

        Returns True if the person was actually asking for help; the request ends.
        The caller is responsible for checking that the robot is close enough.
        """
        if not self.is_asking_help:
            return False
        self._leave_help()
        return True

    def receive_alert(self) -> bool:
        """The caller raises an alarm: someone will come to help a fallen person.

        Returns True only for the first alert of a fall. The caller is responsible
        for checking that the robot could actually see the person.
        """
        if not self.is_fallen or self.alert_raised:
            return False
        self.alert_raised = True
        self.state_duration = self.time_in_state + self.rng.uniform(*self.config.alert_response_time)
        return True

    def update(self, dt: float, robot_xy: tuple[float, float] | None = None) -> None:
        """Advance the state machine by dt seconds and set the velocity commands."""
        self.time_in_state += dt
        velocity = np.zeros(2)
        yaw_target = None
        self.blocked_by_robot = False

        if self._falls_now(dt):
            self._enter(PersonState.FALLEN)
        elif self.state == PersonState.WALKING:
            if self.rng.random() < self.config.help_rate_while_walking * dt:
                self._enter(PersonState.ASKING_HELP)
            else:
                velocity, yaw_target = self._walk(dt, robot_xy)
        elif self.time_in_state >= self.state_duration:
            self._finish_stationary_state()
        elif self.state == PersonState.ASKING_HELP:
            # Turn towards the robot to ask for help.
            if robot_xy is not None:
                delta = np.asarray(robot_xy) - self.position
                yaw_target = float(np.arctan2(delta[1], delta[0]))
        elif self.spot is not None:
            yaw_target = self.spot.yaw

        self._apply(velocity, yaw_target)
        self._update_appearance()

    # ------------------------------------------------------------------ #
    #  State transitions
    # ------------------------------------------------------------------ #
    def _falls_now(self, dt: float) -> bool:
        if self.state in (PersonState.FALLEN, PersonState.ASKING_HELP):
            return False
        rate = (self.config.fall_rate_walking if self.state == PersonState.WALKING
                else self.config.fall_rate_standing)
        return rate > 0 and self.rng.random() < rate * dt

    def _turn_to_free_floor(self) -> None:
        """Choose the fall direction with the most free floor along the lying body."""
        offsets = np.linspace(-0.75, 0.75, 9)
        best_yaw, best_score = self.yaw, -1.0
        for yaw in self.yaw + np.arange(8) * np.pi / 4:
            axis = np.array([np.cos(yaw), np.sin(yaw)])
            free = sum(self.grid.is_free(tuple(self.position + t * axis)) for t in offsets)
            score = free + 0.1 * np.cos(yaw - self.yaw)   # ties: fall forwards
            if score > best_score:
                best_yaw, best_score = yaw, score
        self.data.qpos[self._qpos[2]] = wrap_angle(best_yaw)

    def _set_posture(self, lying: bool) -> None:
        """Switch collision volume, LiDAR visibility and appearance between poses."""
        model = self.model
        active, inactive = ((self._lying_geom, self._standing_geom) if lying
                            else (self._standing_geom, self._lying_geom))
        model.geom_contype[inactive] = model.geom_conaffinity[inactive] = 0
        model.geom_rgba[inactive, 3] = 0.0                     # invisible to LiDAR rays
        model.geom_contype[active] = _LYING_BIT if lying else _STANDING_BITS
        model.geom_conaffinity[active] = 0 if lying else _STANDING_BITS
        model.geom_rgba[active, 3] = 0.35
        if lying:   # rotate 90 degrees about y: head towards +x
            model.body_pos[self._visual_body] = (_LYING_OFFSET, 0.0, _LYING_HEIGHT)
            model.body_quat[self._visual_body] = (np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0)
        else:
            model.body_pos[self._visual_body] = (0.0, 0.0, 0.0)
            model.body_quat[self._visual_body] = (1.0, 0.0, 0.0, 0.0)

    def _enter(self, state: PersonState) -> None:
        cfg = self.config
        self.state = state
        self.time_in_state = 0.0
        self.alert_raised = False
        self._set_posture(lying=state == PersonState.FALLEN)
        if state == PersonState.FALLEN:
            self.state_duration = self.rng.uniform(*cfg.fallen_duration)
            self.falls += 1
            self.path, self.destination, self.spot = [], None, None
            if self.grid is not None:
                self._turn_to_free_floor()
            self.data.qvel[self._qvel] = 0.0
        elif state == PersonState.RESTING:
            self.state_duration = self.rng.uniform(*cfg.resting_duration)
        elif state == PersonState.SOLO_ACTIVITY:
            self.state_duration = self.rng.uniform(*cfg.activity_duration)
        elif state == PersonState.ASKING_HELP:
            self.state_duration = self.rng.uniform(*cfg.help_duration)
            self.help_requests += 1
            self.path, self.destination = [], None
        else:
            self.state_duration = cfg.walking_timeout
        self._update_appearance()

    def _finish_stationary_state(self) -> None:
        if self.state == PersonState.FALLEN:
            self._enter(PersonState.RESTING)   # gets up
            return
        if self.state == PersonState.ASKING_HELP:
            self._leave_help()
            return
        p_help = (self.config.p_help_after_rest if self.state == PersonState.RESTING
                  else self.config.p_help_after_activity)
        if self.rng.random() < p_help:
            self._enter(PersonState.ASKING_HELP)
        else:
            self._start_walking()

    def _leave_help(self) -> None:
        if self.rng.random() < self.config.p_walk_after_help:
            self._start_walking()
        else:
            self._enter(PersonState.RESTING)

    def _start_walking(self) -> None:
        candidates = [s for s in SPOTS
                      if np.hypot(*(self.position - s.position)) > 1.0]
        for index in self.rng.permutation(len(candidates)):
            destination = candidates[index]
            path = self.grid.plan(tuple(self.position), destination.position)
            if path:
                self.destination, self.path, self.spot = destination, path, None
                self._speed = self.rng.uniform(*self.config.walking_speed)
                self._blocked_time = 0.0
                self._since_replan = _REPLAN_PERIOD_BLOCKED
                self._progress_anchor = self.position
                self._progress_timer = 0.0
                self._enter(PersonState.WALKING)
                return
        self._enter(PersonState.RESTING)  # nowhere reachable: stay put

    # ------------------------------------------------------------------ #
    #  Walking
    # ------------------------------------------------------------------ #
    def _walk(self, dt: float, robot_xy) -> tuple[np.ndarray, float | None]:
        position = self.position
        while len(self.path) > 1 and np.hypot(*(position - self.path[0])) < _WAYPOINT_TOLERANCE:
            self.path.pop(0)

        to_target = np.asarray(self.path[0]) - position
        distance = float(np.hypot(*to_target))
        if len(self.path) == 1 and distance < _GOAL_TOLERANCE:
            self.spot, self.destination = self.destination, None
            self._enter(self.spot.kind)
            return np.zeros(2), self.spot.yaw
        if self.time_in_state >= self.state_duration:
            self._enter(PersonState.RESTING)
            return np.zeros(2), None

        direction = to_target / max(distance, 1e-6)
        heading = float(np.arctan2(direction[1], direction[0]))

        # Blocked: the robot is right in front, or no progress is being made.
        robot_ahead = False
        if robot_xy is not None:
            to_robot = np.asarray(robot_xy) - position
            gap = float(np.hypot(*to_robot))
            robot_ahead = gap < self.config.yield_distance and float(to_robot @ direction) > 0.5 * gap

        self._progress_timer += dt
        stuck = False
        if self._progress_timer >= 2.0:
            stuck = np.hypot(*(position - self._progress_anchor)) < 0.15
            self._progress_anchor, self._progress_timer = position, 0.0

        if robot_ahead or stuck:
            self._blocked_time += dt if robot_ahead else 2.0
        else:
            self._blocked_time = max(0.0, self._blocked_time - dt)
        self._since_replan += dt

        self.blocked_by_robot = robot_ahead
        if self._blocked_time > _GIVE_UP_AFTER_BLOCKED:
            self.walks_abandoned += 1
            self.path, self.destination = [], None
            self._enter(PersonState.RESTING)
            return np.zeros(2), None
        if (self._blocked_time > _REPLAN_AFTER_BLOCKED and self._since_replan >= _REPLAN_PERIOD_BLOCKED
                and robot_xy is not None):
            # Try to walk around the robot.
            detour = self.grid.plan(tuple(position), self.destination.position,
                                    avoid=[(robot_xy[0], robot_xy[1], 0.25)])
            self._since_replan = 0.0
            if detour:
                self.path = detour
        if robot_ahead:
            return np.zeros(2), heading  # wait politely

        # Turn first, then walk (people do not slide sideways).
        alignment = max(0.0, np.cos(wrap_angle(heading - self.yaw)))
        speed = min(self._speed, 2.0 * distance + 0.1) if len(self.path) == 1 else self._speed
        return direction * speed * alignment ** 2, heading

    def _apply(self, velocity: np.ndarray, yaw_target: float | None) -> None:
        yaw_rate = 0.0
        if yaw_target is not None:
            yaw_rate = np.clip(3.0 * wrap_angle(yaw_target - self.yaw), -_MAX_YAW_RATE, _MAX_YAW_RATE)
        self.data.ctrl[self._ctrl] = (velocity[0], velocity[1], yaw_rate)

    def _update_appearance(self) -> None:
        color = (FALLEN_COLOR if self.is_fallen else
                 HELP_COLOR if self.is_asking_help else NORMAL_COLOR)
        for gid in self._clothes_ids:
            self.model.geom_rgba[gid] = color
        # Blinking red marker above the head while asking for help or fallen.
        urgent = self.is_asking_help or self.is_fallen
        blink_on = urgent and (self.time_in_state % 0.8) < 0.55
        self.model.mat_rgba[self._icon_material, 3] = 1.0 if blink_on else 0.0
