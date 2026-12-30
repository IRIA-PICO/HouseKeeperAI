"""Requests and the mission state machine. Pure logic: no MuJoCo, no drawing, easy to test.

    IDLE -> GO_TO_OBJECT -> PICK_UP -> GO_TO_PERSON -> DELIVER -> COMPLETED -> IDLE

Picking up and delivering are ABSTRACT: the robot stops next to the object and, after a moment, the object is
on its tray. There is no arm and nothing about it is learned.

An emergency can stop the mission in any state, and a help request before the hand-over. The request becomes INTERRUPTED, the state is kept, and when the
emergency is over the mission continues where it was (or ends, with resume_after_emergency=False).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from housekeeper.fetch.objects import ObjectId


class RequestType(Enum):
    FETCH_OBJECT = "FETCH_OBJECT"
    HELP = "HELP"            # the ASKING_HELP state AssistEnv already has
    COMPANY = "COMPANY"
    EMERGENCY = "EMERGENCY"  # the FALLEN state AssistEnv already has


class RequestStatus(Enum):
    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"
    COMPLETED = "COMPLETED"
    INTERRUPTED = "INTERRUPTED"


class MissionState(Enum):
    IDLE = "IDLE"
    GO_TO_OBJECT = "GO_TO_OBJECT"
    PICK_UP = "PICK_UP"
    GO_TO_PERSON = "GO_TO_PERSON"
    DELIVER = "DELIVER"
    COMPLETED = "COMPLETED"


class Command(Enum):
    """What the robot has to do now. sim.py turns it into motion with the existing behaviours."""

    NONE = "none"                    # no mission: the usual assistant decides
    DRIVE_TO_OBJECT = "drive_to_object"
    HOLD = "hold"
    HELP = "help"                    # errand paused: the assistant answers the help request
    APPROACH_PERSON = "approach_person"
    EMERGENCY = "emergency"
    COMPANY = "company"              # these two only with several requests at once (brain.py)
    STAY_NEAR = "stay_near"


@dataclass
class Request:
    type: RequestType
    created: float
    object_id: ObjectId | None = None
    status: RequestStatus = RequestStatus.PENDING
    started: float | None = None
    finished: float | None = None
    interruptions: int = 0
    interrupted_s: float = 0.0
    failure: str | None = None       # why it ended without being completed

    def __post_init__(self):
        if (self.type == RequestType.FETCH_OBJECT) != (self.object_id is not None):
            raise ValueError("FETCH_OBJECT needs an object_id, and only FETCH_OBJECT has one")


@dataclass(frozen=True)
class Situation:
    """What the manager needs to know about the world, at 10 Hz."""

    time: float
    at_object: bool = False      # next to the object and facing it
    can_deliver: bool = False    # next to the person, facing them, with line of sight
    emergency: bool = False
    help_pending: bool = False   # the person asks for help: do not START another errand


@dataclass(frozen=True)
class MissionConfig:
    pick_up_s: float = 2.0
    deliver_s: float = 2.0
    completed_s: float = 3.0
    drive_timeout_s: float = 120.0
    resume_after_emergency: bool = True
    #: the person comes first: a help request also pauses the errand (it always waits before STARTING one)
    help_interrupts: bool = True


class MissionManager:
    def __init__(self, config: MissionConfig | None = None):
        self.config = config or MissionConfig()
        self.reset()

    def reset(self) -> None:
        self.state = MissionState.IDLE
        self.request: Request | None = None
        self.queue: list[Request] = []
        self.history: list[Request] = []     # finished requests, completed or not
        self.paused = False
        self.carrying = False
        self.state_time = 0.0                # s in this state, without counting interruptions
        self._last_time: float | None = None

    @property
    def active(self) -> bool:
        return self.state not in (MissionState.IDLE, MissionState.COMPLETED)

    @property
    def tray(self) -> list[ObjectId]:
        """What is on the tray."""
        return [self.request.object_id] if self.carrying else []

    @property
    def putting_back(self) -> bool:
        return False

    @property
    def handing(self) -> list[ObjectId]:
        """What the person is being given."""
        return [self.request.object_id] if self.state in (MissionState.DELIVER, MissionState.COMPLETED) else []

    @property
    def asked(self) -> list[ObjectId]:
        """What the person is waiting for, in the order the robot will bring it."""
        return [r.object_id for r in [*([self.request] if self.active else []), *self.queue]]

    def submit(self, request: Request) -> bool:
        """Queue a FETCH_OBJECT request. False if that object has already been asked for."""
        if request.type != RequestType.FETCH_OBJECT:
            raise ValueError("the mission manager only runs FETCH_OBJECT requests")
        waiting = [*self.queue, *([self.request] if self.active else [])]
        if any(r.object_id == request.object_id for r in waiting):
            return False
        self.queue.append(request)
        return True

    def update(self, now: Situation) -> Command:
        dt = 0.0 if self._last_time is None else now.time - self._last_time
        self._last_time = now.time

        if now.emergency:
            if self.active:
                if not self.paused:
                    self.paused = True
                    self.request.status = RequestStatus.INTERRUPTED
                    self.request.interruptions += 1
                    if not self.config.resume_after_emergency:
                        self._finish(RequestStatus.INTERRUPTED, now.time, "emergency")
                        return Command.EMERGENCY
                self.request.interrupted_s += dt
            return Command.EMERGENCY
        # Not while handing the object over: it only takes a moment and the robot is already there.
        if (now.help_pending and self.config.help_interrupts
                and self.state in (MissionState.GO_TO_OBJECT, MissionState.PICK_UP, MissionState.GO_TO_PERSON)):
            if not self.paused:
                self.paused = True
                self.request.status = RequestStatus.INTERRUPTED
                self.request.interruptions += 1
            self.request.interrupted_s += dt
            return Command.HELP
        if self.paused:
            self.paused = False
            self.request.status = RequestStatus.IN_PROGRESS

        self.state_time += dt
        if self.state == MissionState.COMPLETED and self.state_time >= self.config.completed_s:
            self._go(MissionState.IDLE)
        if self.state == MissionState.IDLE and self.queue and not now.help_pending:
            self.request = self.queue.pop(0)
            self.request.status, self.request.started = RequestStatus.IN_PROGRESS, now.time
            self._go(MissionState.GO_TO_OBJECT)

        if self.state in (MissionState.GO_TO_OBJECT, MissionState.GO_TO_PERSON):
            if self.state_time > self.config.drive_timeout_s:
                self._finish(RequestStatus.INTERRUPTED, now.time, f"timeout in {self.state.name}")
                return Command.NONE
        if self.state == MissionState.GO_TO_OBJECT:
            if not now.at_object:
                return Command.DRIVE_TO_OBJECT
            self._go(MissionState.PICK_UP)
        elif self.state == MissionState.PICK_UP and self.state_time >= self.config.pick_up_s:
            self.carrying = True
            self._go(MissionState.GO_TO_PERSON)
            return Command.APPROACH_PERSON
        elif self.state == MissionState.GO_TO_PERSON:
            if not now.can_deliver:
                return Command.APPROACH_PERSON
            self._go(MissionState.DELIVER)
        elif self.state == MissionState.DELIVER:
            if not now.can_deliver:          # the person moved away: go after them again
                self._go(MissionState.GO_TO_PERSON)
                return Command.APPROACH_PERSON
            if self.state_time >= self.config.deliver_s:
                self._finish(RequestStatus.COMPLETED, now.time)
        return Command.NONE if self.state == MissionState.IDLE else Command.HOLD

    def _go(self, state: MissionState) -> None:
        self.state, self.state_time = state, 0.0

    def _finish(self, status: RequestStatus, time: float, failure: str | None = None) -> None:
        self.request.status, self.request.finished, self.request.failure = status, time, failure
        self.history.append(self.request)
        self.carrying = self.paused = False
        self._go(MissionState.COMPLETED if status == RequestStatus.COMPLETED else MissionState.IDLE)
