"""The decision problem of tasks.py inside the MuJoCo house: a policy chooses tasks, FetchSim drives the robot.

BrainSim is a FetchSim whose mission manager asks a policy (the trained DQN or a hand-written rule) what to do when
a task ends or something changes. Everything else is the same: navigation, abstract pick-up and hand-over, and the
rule that a fall comes first. The policy is not even asked during a fall.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from housekeeper.envs.actions import Action
from housekeeper.envs.behaviors import APPROACH_DISTANCE
from housekeeper.envs.person import SPOTS, PersonState
from housekeeper.fetch.missions import (Command, MissionConfig, MissionManager, MissionState, Request, RequestStatus,
                                        RequestType, Situation)
from housekeeper.fetch.objects import ObjectId
from housekeeper.fetch.sim import CONTROL_DT, FetchSim
from housekeeper.fetch.tasks import OBJECTS, Arrivals, House, Option, TaskConfig, View, distance_field

POLICY = Path("models/scheduler/dqn_A_s0.pt")
PICKS = {o: Option(k) for k, o in enumerate(OBJECTS)}


class BrainManager(MissionManager):
    """Same states as MissionManager, but the next task comes from decide() and the tray holds several objects."""

    def __init__(self, decide: Callable[[], int], config: MissionConfig | None = None):
        self.decide = decide
        super().__init__(config or MissionConfig(completed_s=2.0))

    def reset(self) -> None:
        super().reset()
        self.open: dict[ObjectId, Request] = {}      # asked for and not delivered yet
        self.on_tray: list[ObjectId] = []
        self._handing: list[ObjectId] = []            # what the person is being given
        self.option = Option.REST
        self.stale = True                            # something changed: ask the policy again
        self.log: list[tuple[float, Option]] = []
        self._helping = False
        self.handled = 0                             # things touched without being asked

    @property
    def tray(self) -> list[ObjectId]:
        return self.on_tray

    @property
    def handing(self) -> list[ObjectId]:
        return self._handing if self.state in (MissionState.DELIVER, MissionState.COMPLETED) else []

    @property
    def asked(self) -> list[ObjectId]:
        return list(self.open)

    @property
    def putting_back(self) -> bool:
        """A wrong guess goes back to its place."""
        return (self.state in (MissionState.GO_TO_OBJECT, MissionState.PICK_UP)
                and self.request.object_id in self.on_tray)

    def submit(self, request: Request) -> bool:
        if request.type != RequestType.FETCH_OBJECT:
            raise ValueError("the mission manager only runs FETCH_OBJECT requests")
        if request.object_id in self.open:
            return False
        self.open[request.object_id] = request
        self.stale = True
        return True

    def update(self, now: Situation) -> Command:
        dt = 0.0 if self._last_time is None else now.time - self._last_time
        self._last_time = now.time
        if now.emergency:
            if not self.paused:
                self.paused = True
                for request in self.open.values():
                    request.status = RequestStatus.INTERRUPTED
                    request.interruptions += 1
            for request in self.open.values():
                request.interrupted_s += dt
            return Command.EMERGENCY
        if self.paused:
            self.paused, self.stale = False, True
            for request in self.open.values():
                request.status = RequestStatus.PENDING
            if self.state != MissionState.COMPLETED:
                self._go(MissionState.IDLE)

        self.state_time += dt
        if now.help_pending != self._helping:
            self._helping, self.stale = now.help_pending, True
        busy = self.state in (MissionState.PICK_UP, MissionState.DELIVER, MissionState.COMPLETED)   # short, not cut
        if self.state == MissionState.PICK_UP and self.state_time >= self.config.pick_up_s:
            self.handled += self.request.object_id not in self.open
            if self.putting_back:
                self.on_tray.remove(self.request.object_id)
            else:
                self.on_tray.append(self.request.object_id)
            self._go(MissionState.IDLE)
            busy, self.stale = False, True
        elif self.state == MissionState.DELIVER:
            if not now.can_deliver:                   # the person moved away: go after them again
                self._go(MissionState.GO_TO_PERSON)
            elif self.state_time >= self.config.deliver_s:
                self._hand_over(now.time)
        elif self.state == MissionState.COMPLETED and self.state_time >= self.config.completed_s:
            self._handing = []
            self._go(MissionState.IDLE)
            busy, self.stale = False, True
        elif not busy and self.state != MissionState.IDLE and self.state_time > self.config.drive_timeout_s:
            self._give_up(now.time)
        if self.stale and not busy:
            self._choose(now.time)

        if self.state == MissionState.GO_TO_OBJECT:
            if not now.at_object:
                return Command.DRIVE_TO_OBJECT
            self._go(MissionState.PICK_UP)
        elif self.state == MissionState.GO_TO_PERSON:
            if not now.can_deliver:
                return Command.APPROACH_PERSON
            self._go(MissionState.DELIVER)
        elif self.state == MissionState.IDLE:
            return {Option.HELP: Command.HELP, Option.COMPANY: Command.COMPANY,
                    Option.STAY_NEAR: Command.STAY_NEAR, Option.WAIT_HERE: Command.HOLD}.get(self.option, Command.NONE)
        return Command.HOLD

    def _choose(self, time: float) -> None:
        self.stale = False
        option = Option(int(self.decide()))
        if option != self.option or not self.log:
            self.log.append((time, option))
        previous, self.option = (self.option, self.state), option
        self.carrying = option == Option.DELIVER
        if option <= Option.PICK_BOOK:
            object_id = OBJECTS[option]
            state = MissionState.GO_TO_OBJECT
            # An object nobody asked for still needs a request to be shown; it is not kept anywhere.
            self.request = self.open.get(object_id) or Request(RequestType.FETCH_OBJECT, time, object_id)
        elif option == Option.DELIVER:
            state = MissionState.GO_TO_PERSON
            self._handing = [o for o in self.on_tray if o in self.open]
            self.request = self.open[self._handing[0]]
        else:
            state, self.request = MissionState.IDLE, None
        for request in self.open.values():
            working = request is self.request or (option == Option.DELIVER and request.object_id in self._handing)
            request.status = RequestStatus.IN_PROGRESS if working else RequestStatus.PENDING
            if working and request.started is None:
                request.started = time
        if previous != (option, state):
            self._go(state)

    def _hand_over(self, time: float) -> None:
        for object_id in self._handing:
            request = self.open.pop(object_id)
            request.status, request.finished = RequestStatus.COMPLETED, time
            self.history.append(request)
            self.on_tray.remove(object_id)
        self.carrying = False
        self._go(MissionState.COMPLETED)

    def _give_up(self, time: float) -> None:
        if self.option == Option.DELIVER:
            self.state_time = 0.0                     # keep trying: the object is already on the tray
            return
        request = self.open.pop(self.request.object_id, None)
        if request is not None:
            request.status, request.finished = RequestStatus.INTERRUPTED, time
            request.failure = f"timeout in {self.state.name}"
            self.history.append(request)
        self._go(MissionState.IDLE)
        self.stale = True


class BrainSim(FetchSim):
    """FetchSim with several requests at once. policy: function View -> Option (LearnedPolicy or one of RULES)."""

    def __init__(self, policy, *args, tasks: TaskConfig | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.policy, self.tasks = policy, tasks or TaskConfig()
        self.manager = BrainManager(self._decide, self.manager.config if self.config.mission != MissionConfig() else None)
        self.last_view: View | None = None

    def reset(self, seed: int = 0, **options) -> None:
        super().reset(seed, **options)
        self.house = House(self.world, places=[s.stand for s in self.layout.values()])
        self.last_view = None
        self.arrivals = Arrivals(self.tasks, seed)
        self._person_state = self.world.person.state
        self._person_field: tuple | None = None

    # ------------------------------------------------------------------ #
    def view(self) -> View:
        """The same state as in HouseTasks, measured in the MuJoCo house."""
        house, speed, person = self.house, self.tasks.speed, self.world.person
        robot = house.cell(self.world.robot.true_pose()[:2])
        where = house.cell(person.position)
        if self._person_field is None or self._person_field[0] != where:
            self._person_field = where, distance_field(house.grid, person.position)
        to_person = self._person_field[1]
        stands = [house.cell(self.layout[o].stand) for o in OBJECTS]

        def seconds(field, cell, extra=0.0):
            metres = float(field[cell])
            if not np.isfinite(metres):        # an isolated cell next to a wall
                metres = 8.0
            return max(metres - extra, 0.0) / speed

        manager = self.manager
        asked_at = {k: manager.open[o].created for k, o in enumerate(OBJECTS) if o in manager.open}
        if person.is_asking_help:
            asked_at[3] = self.time - person.time_in_state
        if self.company is not None:
            asked_at[4] = self.company.created
        return View([o in manager.open for o in OBJECTS], [o in manager.on_tray for o in OBJECTS],
                    person.is_asking_help, self.company is not None,
                    [seconds(f, robot) for f in house.to_place], [seconds(to_person, c, APPROACH_DISTANCE) for c in stands],
                    [[seconds(f, c) for f in house.to_place] for c in stands],
                    seconds(to_person, robot, APPROACH_DISTANCE),
                    int(np.argmin([np.hypot(*(person.position - s.position)) for s in SPOTS])), self.tasks, asked_at)

    def _decide(self) -> int:
        self.last_view = self.view()
        if not hasattr(self.policy, "values"):
            return self.policy(self.last_view)
        self.last_values = self.policy.values(self.last_view)     # also shown in the window
        return int(np.argmax(self.last_values))

    def set_policy(self, policy) -> None:
        self.policy, self.manager.stale = policy, True

    # ------------------------------------------------------------------ #
    def tick(self, on_step=None) -> None:
        state, company = self.world.person.state, self.company
        if state != self._person_state and PersonState.WALKING in (state, self._person_state):
            self.manager.stale = True                 # the person leaves or arrives somewhere
        self._person_state = state
        super().tick(on_step)
        if self.company is not company:               # company finished
            self.manager.stale = True

    def request_company(self) -> None:
        super().request_company()
        self.manager.stale = True

    def _generate_request(self) -> None:
        """Automatic requests follow the habits of the person (see tasks.HABITS)."""
        if self.world.person.is_fallen:
            return
        for kind in self.arrivals.advance(self._spot(), CONTROL_DT, self.open_kinds()):
            self.arrivals.restart(kind)
            if kind < 3:
                self.request_object(OBJECTS[kind])
            elif kind == 3:
                self.request_help()
            else:
                self.request_company()

    def _spot(self) -> int:
        position = self.world.person.position
        return int(np.argmin([np.hypot(*(position - s.position)) for s in SPOTS]))

    def open_kinds(self) -> list[int]:
        kinds = [k for k, o in enumerate(OBJECTS) if o in self.manager.open]
        return kinds + [3] * self.world.person.is_asking_help + [4] * (self.company is not None)

    def _drive(self, command: Command) -> Action | None:
        if command == Command.STAY_NEAR:
            self._behave(Action.FOLLOW)               # keeps the respectful 1.5 m
            return Action.FOLLOW
        return super()._drive(Command.NONE if command == Command.COMPANY else command)
