"""Runs object missions inside an ordinary AssistEnv, without changing it.

FetchSim owns one AssistEnv and advances it at 10 Hz with the pieces the environment already has: HouseWorld for
the physics, BehaviorExecutor for the motion, A* for the route, the trained navigation policy as the controller,
and the environment's own collision, help and alert checks. It never calls AssistEnv.step(), so observations,
actions, rewards and the preference data are not involved.

Who is in charge, by priority:
    1. emergency   the existing fall rule (pbrl/safety.py): a fall -> APPROACH, then ALERT until the person is up again
                   (HELP requests also pause a mission; the assistant answers them)
    2. mission     the object request
    3. company     FOLLOW for a while, if the person asked for it
    4. assistant   any policy "AssistEnv observation -> action": a hand-written one or the trained PPO
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field


import numpy as np

from housekeeper.envs.actions import Action
from housekeeper.envs.assist_env import HISTORY_LENGTH, AssistEnv
from housekeeper.envs.behaviors import APPROACH_DISTANCE, FOLLOW_RESUME, BehaviorExecutor, line_of_sight
from housekeeper.envs.controllers import LowLevelController
from housekeeper.envs.nav_env import goal_polar
from housekeeper.envs.person import SPOTS, PersonConfig, PersonState
from housekeeper.fetch.missions import (Command, MissionConfig, MissionManager, MissionState, Request,
                                        RequestStatus, RequestType, Situation)
from housekeeper.fetch.objects import ObjectId, Site, place_objects
from housekeeper.pbrl.safety import ALERT_DISTANCE, fall_detectable
from housekeeper.rlhf.assistants import ScriptedAssistant

NAV_MODEL = "models/nav/dagger_s2_r4/final_model.zip"
CONTROL_DT = 0.1             # s, the navigation policy was trained at 10 Hz
ARRIVE_RADIUS = 0.15         # m from the floor point in front of the object
PERSON_ON_SITE = 0.50        # m: the person is standing exactly where the robot has to stop
STOP_FOR_ROBOT = 1.2         # m: a walking person stops when the robot arrives with their object
CLOSE_IN_FRONT = 0.62        # m between centres; they touch at 0.47
COMPANY_S = 10.0             # s next to the person
MISSION_LIGHT, EMERGENCY_LIGHT, DONE_LIGHT = (0.15, 0.45, 1.0), (1.0, 0.12, 0.1), (0.2, 0.9, 0.35)
COMPANY_LIGHT = (0.65, 0.3, 1.0)
REQUEST_STREAM = 7002


@dataclass(frozen=True)
class FetchConfig:
    mission: MissionConfig = field(default_factory=MissionConfig)
    #: "known": any fall is reported to the robot at once, as with a fall-detection wristband (simulated).
    #: "sight": only falls the robot can perceive (4 m and line of sight), like the safety shield.
    fall_detection: str = "known"
    auto_requests: bool = False
    auto_gap_s: tuple[float, float] = (5.0, 15.0)   # free time before the next automatic request
    randomize_objects: bool = True

    def __post_init__(self):
        if self.fall_detection not in ("sight", "known"):
            raise ValueError(f"fall_detection must be 'sight' or 'known', not {self.fall_detection!r}")


class FetchExecutor(BehaviorExecutor):
    """The 7 behaviours, unchanged, plus "drive to a point and look at another"."""

    blocked = False         # waiting for the person to let the robot through

    def go_and_face(self, stand, look_at, dt: float) -> None:
        if self.action is not None:
            self.action = None
            self._clear_path()
            self.controller.reset()
        self._plan_age += dt
        self._express("neutral")
        robot = self.world.robot
        command = self._give_way()
        self.blocked = False
        if command is None:
            x, y, _ = robot.true_pose()
            if np.hypot(x - stand[0], y - stand[1]) <= ARRIVE_RADIUS:
                _, bearing = goal_polar(robot, look_at)
                command = 0.0, float(np.clip(2.5 * bearing, -1.5, 1.5))
            elif np.hypot(*(self.world.person.position - stand)) < PERSON_ON_SITE and np.hypot(
                    x - stand[0], y - stand[1]) < 1.0:
                command = 0.0, 0.0          # wait until the person leaves the place
            else:
                command = self._drive_to(stand, avoid_person=True)
                self.blocked = self._person_in_front()
                if self.blocked:                # no way around: wait, never push
                    command = 0.0, command[1]
        robot.set_velocity(*command)

    def _person_in_front(self) -> bool:
        """So close that going on would touch the person."""
        distance, bearing = goal_polar(self.world.robot, tuple(self.world.person.position))
        return distance < CLOSE_IN_FRONT and abs(bearing) < 1.0


class FetchSim:
    def __init__(self, controller: LowLevelController | None = None, config: FetchConfig | None = None,
                 person_config: PersonConfig | None = None, assistant=None, num_obstacles: int | None = None):
        """assistant: object with reset(seed) and act(obs), used while there is no mission. By default the
        existing hand-written one that answers help requests and otherwise goes back to the dock."""
        self.config = config or FetchConfig()
        self.env = AssistEnv(person_config=person_config, controller=controller, num_obstacles=num_obstacles)
        self.world = self.env.world
        self.env.executor = self.executor = FetchExecutor(self.world, self.env.executor.controller)
        self.assistant = assistant or ScriptedAssistant("fetch_idle", "home", 0, "answers requests, else dock", {})
        self.manager = MissionManager(self.config.mission)

    def reset(self, seed: int = 0, **options) -> None:
        """options: the ones of AssistEnv.reset (person_spot, person_state, robot_pose)."""
        self.env.reset(seed=seed, options=options)
        self.executor.reset()
        self.assistant.reset(seed)
        self.manager.reset()
        self.layout: dict[ObjectId, Site] = place_objects(self.world, seed, self.config.randomize_objects)
        self.rng = np.random.default_rng([REQUEST_STREAM, seed])
        self.start_time = self.world.time
        self.metres = 0.0
        self.emergency, self.last_recovery = False, -np.inf
        self.falls: list[dict] = []          # one per fall: when it started, was seen and was reported
        self.company: Request | None = None
        self._company_s = 0.0
        self._decision_age = np.inf
        self._idle_action = Action.WAIT
        self._next_auto = self.time + self.rng.uniform(*self.config.auto_gap_s)

    # ------------------------------------------------------------------ #
    #  Requests
    # ------------------------------------------------------------------ #
    @property
    def time(self) -> float:
        return self.world.time

    @property
    def collisions(self) -> int:
        return self.env._collisions

    def request_object(self, object_id: ObjectId) -> bool:
        return self.manager.submit(Request(RequestType.FETCH_OBJECT, self.time, ObjectId(object_id)))

    def request_help(self) -> None:
        if not self.world.person.is_fallen:
            self.world.person.force_state(PersonState.ASKING_HELP)

    def request_company(self) -> None:
        if self.company is None:
            self.company, self._company_s = Request(RequestType.COMPANY, self.time), 0.0

    def make_person_fall(self) -> None:
        self.world.person.force_state(PersonState.FALLEN)

    def send_person_to(self, spot: str) -> bool:
        """Make the person walk to a spot now (to show that the destination is updated)."""
        person = self.world.person
        if person.is_fallen:
            return False
        destination = next(s for s in SPOTS if s.name == spot)
        path = person.grid.plan(tuple(person.position), destination.position)
        if not path:
            return False
        person.force_state(PersonState.WALKING)
        if person.state != PersonState.WALKING:
            return False
        person.destination, person.path = destination, path
        return True

    def _generate_request(self) -> None:
        busy = self.manager.state != MissionState.IDLE or self.manager.queue or self.emergency
        if busy or self.world.person.is_asking_help or self.world.person.is_fallen:
            self._next_auto = self.time + self.rng.uniform(*self.config.auto_gap_s)
        elif self.time >= self._next_auto:
            self.request_object(list(ObjectId)[self.rng.integers(len(ObjectId))])

    # ------------------------------------------------------------------ #
    #  One 10 Hz tick
    # ------------------------------------------------------------------ #
    def tick(self, on_step: Callable[[], None] | None = None) -> None:
        world, env = self.world, self.env
        if self.config.auto_requests:
            self._generate_request()
        self._watch_falls()
        action = self._drive(self.manager.update(self._situation()))

        def after_step():
            env._after_physics_step()
            if on_step is not None:
                on_step()

        before = world.robot.true_pose()[:2]
        world.advance(CONTROL_DT, after_step)
        self.metres += float(np.hypot(*np.subtract(world.robot.true_pose()[:2], before)))
        if action == Action.OFFER_HELP:
            env._try_to_help()
        elif action == Action.ALERT:
            env._try_to_alert()
            if world.person.alert_raised and self.falls and self.falls[-1]["reported"] is None:
                self.falls[-1]["reported"] = self.time

    def run(self, seconds: float, on_step: Callable[[], None] | None = None,
            until: Callable[[], bool] | None = None) -> None:
        end = self.time + seconds
        while self.time < end - 1e-9 and not (until is not None and until()):
            self.tick(on_step)

    def _watch_falls(self) -> None:
        person = self.world.person
        if not person.is_fallen:
            if self.emergency:
                self.last_recovery = self.time
            self.emergency = False
            return
        if len(self.falls) < person.falls:
            self.falls.append({"started": self.time, "detected": None, "arrived": None, "reported": None,
                               "during_mission": self.manager.active, "mission_state": self.manager.state.name})
        if not self.emergency and (self.config.fall_detection == "known" or fall_detectable(self.world)):
            self.emergency = True
            self.falls[-1]["detected"] = self.time

    def _situation(self) -> Situation:
        world, manager = self.world, self.manager
        at_object = can_deliver = False
        if manager.active and not self.emergency:
            x, y, _ = world.robot.true_pose()
            if manager.state == MissionState.GO_TO_OBJECT:
                target = self.layout[manager.request.object_id]
                _, bearing = goal_polar(world.robot, target.position[:2])
                at_object = (np.hypot(x - target.stand[0], y - target.stand[1]) <= ARRIVE_RADIUS + 0.03
                             and abs(bearing) < 0.12)
            elif manager.carrying and not world.person.is_fallen:
                distance = world.robot_person_distance()
                visible = distance < 2.0 and line_of_sight(world)
                if visible and distance <= STOP_FOR_ROBOT and world.person.state == PersonState.WALKING:
                    world.person.force_state(PersonState.RESTING)   # stops to take the object
                _, bearing = goal_polar(world.robot, tuple(world.person.position))
                slack = 0.15 if manager.state == MissionState.DELIVER else 0.05
                can_deliver = visible and distance <= APPROACH_DISTANCE + slack and abs(bearing) < 0.12 + slack
        return Situation(self.time, bool(at_object), bool(can_deliver), self.emergency,
                         world.person.is_asking_help)

    def _drive(self, command: Command) -> Action | None:
        """Turn the command into motion. Returns the AssistEnv action in use, if any."""
        robot, manager = self.world.robot, self.manager
        if command == Command.EMERGENCY:
            close = self.world.robot_person_distance() <= ALERT_DISTANCE and line_of_sight(self.world)
            action = Action.ALERT if close else Action.APPROACH
            if close and self.falls[-1]["arrived"] is None:
                self.falls[-1]["arrived"] = self.time
            self._behave(action)
            if action != Action.ALERT:      # ALERT already blinks in red
                robot.set_led_color(EMERGENCY_LIGHT)
            return action
        if command == Command.DRIVE_TO_OBJECT:
            target = self.layout[manager.request.object_id]
            self.executor.go_and_face(target.stand, target.position[:2], CONTROL_DT)
        elif command == Command.APPROACH_PERSON:
            self._behave(Action.APPROACH)
        elif command == Command.HOLD:
            self._behave(Action.WAIT)
            robot.set_expression("happy" if manager.state == MissionState.COMPLETED else "attentive")
        else:
            return self._without_mission()
        robot.set_led_color(DONE_LIGHT if manager.state == MissionState.COMPLETED else MISSION_LIGHT)
        return None

    def _without_mission(self) -> Action:
        if self.company is not None and not self.world.person.is_asking_help:
            self.company.status = RequestStatus.IN_PROGRESS
            self._behave(Action.FOLLOW)
            self.world.robot.set_led_color(COMPANY_LIGHT)
            if self.world.robot_person_distance() <= FOLLOW_RESUME and line_of_sight(self.world):
                self._company_s += CONTROL_DT
            if self._company_s >= COMPANY_S:
                self.company.status, self.company.finished = RequestStatus.COMPLETED, self.time
                self.company = None
            return Action.FOLLOW
        self._decision_age += CONTROL_DT
        if self._decision_age >= self.env.config.decision_dt - 1e-6:   # the assistant decides once per second
            self._idle_action = Action(int(self.assistant.act(self.env._observation())))
            self.env._history = [int(self._idle_action), *self.env._history][:HISTORY_LENGTH]
            self._decision_age = 0.0
        self._behave(self._idle_action)
        return self._idle_action

    def _behave(self, action: Action) -> None:
        if self.executor.action != action or self.executor._clock >= 1.0 - 1e-6:
            self.executor.start(action)
        self.executor.control(CONTROL_DT)

    def close(self) -> None:
        self.env.close()
