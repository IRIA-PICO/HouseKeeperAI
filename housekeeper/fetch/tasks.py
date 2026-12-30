"""What to do first? The decision problem of a robot with several requests at once, and hand-written answers to it.

It is a semi-Markov decision process (options framework, Sutton, Precup & Singh 1999). An action is a whole task
that takes several seconds ("go and pick up the book"), and the robot decides again when the task ends or when
something changes: a new request, or the person moved. Driving stays with the trained navigation.

    state    what is asked for, what is on the tray, where the person is, and the travel times
    options  pick up one of 3 objects, hand over what was asked for, help, keep company, rest at the dock,
             stay near the person or wait where it is
    reward   minus the time every open request has to wait, weighted by its importance, and minus a little while
             the robot stays near a person who has not asked for anything

Several objects fit on the tray, so one trip can serve several requests. The robot only fetches what was asked for.
As an experiment (get_ahead=True) it may fetch ONE thing before it is asked for, and put it back if it was the wrong
guess: the person has habits (the remote on the sofa, the book in bed) that it can only learn from experience.
FALLS ARE NOT PART OF IT. A fall always comes first by a fixed rule (see brain.py); that is never learned.

HouseTasks simulates only times and distances (no physics), so that a policy can live for days in a minute. The
distances come from the real houses, obstacles included, and the durations were measured in MuJoCo.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from housekeeper.envs.behaviors import APPROACH_DISTANCE
from housekeeper.envs.house_world import HOME_POSE
from housekeeper.envs.navigation import RESOLUTION, OccupancyGrid
from housekeeper.envs.person import SPOTS
from housekeeper.fetch.objects import SITES, ObjectId, reachable_sites

OBJECTS = tuple(ObjectId)


class Option(IntEnum):
    PICK_WATER = 0
    PICK_REMOTE = 1
    PICK_BOOK = 2
    DELIVER = 3
    HELP = 4
    COMPANY = 5
    REST = 6
    STAY_NEAR = 7
    WAIT_HERE = 8


#: How much more (or less) often water, remote and book are asked for in each spot, for two different people.
#: The robot is never told this.
_QUIET = {s: (0.1, 0.1, 0.1) for s in ("kitchen_counter", "fridge", "bookshelf", "wardrobe")}
_WATER, _REMOTE, _BOOK = (6.0, 0.15, 0.15), (0.15, 6.0, 0.15), (0.15, 0.15, 6.0)
HABITS = {
    # A: television on the sofa, reads in bed and by the window, drinks at the table
    "A": _QUIET | {"sofa": _REMOTE, "armchair": _REMOTE, "bed": _BOOK, "window": _BOOK, "dining_table": _WATER},
    # B: reads on the sofa, television from the table, drinks in bed and by the window
    "B": _QUIET | {"sofa": _BOOK, "armchair": _BOOK, "bed": _WATER, "window": _WATER, "dining_table": _REMOTE},
}


@dataclass(frozen=True)
class TaskConfig:
    """Importance of each request (cost of one second of waiting) and durations."""

    #: water, remote, book, help, company
    weights: tuple[float, ...] = (1.5, 1.0, 1.0, 3.0, 1.0)
    #: mean time until the same thing is asked for again, once it has been served (s)
    gaps: tuple[float, ...] = (180.0, 180.0, 180.0, 250.0, 300.0)
    person_stays_s: float = 120.0
    #: cost of one second near the person when nothing was asked for: company nobody wanted
    intrusion: float = 0.25
    #: cost of picking up, or putting back, something nobody asked for
    handling: float = 1.0
    # Fitted to 95 tasks driven in MuJoCo by the trained navigation: seconds = metres / speed + the task itself.
    speed: float = 0.46             # m/s
    pick_s: float = 3.6             # turning and picking up
    deliver_s: float = 5.6
    help_s: float = 0.5
    company_s: float = 10.5
    discount: float = 0.99          # per second: about 100 s of foresight
    person: str = "A"               # whose habits
    #: may the robot fetch something nobody asked for? No, by design. True is only kept as an experiment
    get_ahead: bool = False


# --------------------------------------------------------------------------- #
#  Distances in a real house
# --------------------------------------------------------------------------- #
_MOVES = [(i, j, float(np.hypot(i, j))) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]


def distance_field(grid: OccupancyGrid, point) -> np.ndarray:
    """Driving distance (m) from every cell to the point: Dijkstra with the same moves as the A* of the robot."""
    free = grid.free
    field_ = np.full(free.shape, np.inf)
    start = grid.nearest_free_cell(grid.to_cell(point))
    allowed = free.tolist()
    best = {start: 0.0}
    heap = [(0.0, start)]
    rows, cols = free.shape
    while heap:
        d, (i, j) = heapq.heappop(heap)
        if d > best[i, j]:
            continue
        field_[i, j] = d
        for di, dj, step in _MOVES:
            a, b = i + di, j + dj
            if not (0 <= a < rows and 0 <= b < cols) or not allowed[a][b]:
                continue
            if di and dj and not (allowed[i][b] and allowed[a][j]):
                continue
            new = d + step
            if new < best.get((a, b), np.inf):
                best[a, b] = new
                heapq.heappush(heap, (new, (a, b)))
    return field_ * RESOLUTION


class House:
    """Distance fields of one house: to the 6 places, the 9 spots of the person and the dock."""

    def __init__(self, world, places=None):
        """places: only the fields to these floor points (enough for BrainSim), instead of all of them."""
        self.grid = world.robot_grid
        if places is not None:
            self.to_place = [distance_field(self.grid, p) for p in places]
            return
        self.sites = [SITES.index(s) for s in reachable_sites(world)]
        self.to_site = [distance_field(self.grid, s.stand) if k in self.sites else None for k, s in enumerate(SITES)]
        self.to_spot = [distance_field(self.grid, s.position) for s in SPOTS]
        self.to_home = distance_field(self.grid, HOME_POSE[:2])

    def cell(self, point) -> tuple[int, int]:
        return self.grid.nearest_free_cell(self.grid.to_cell(point))

    def walk(self, field_: np.ndarray, cell: tuple[int, int], metres: float) -> tuple[int, int]:
        """The cell after driving that far down the field."""
        goal = max(field_[cell] - metres, 0.0)
        while field_[cell] > goal + 1e-9:
            i, j = cell
            cell = min(((i + di, j + dj) for di, dj, _ in _MOVES
                        if 0 <= i + di < field_.shape[0] and 0 <= j + dj < field_.shape[1]), key=lambda c: field_[c])
        return cell


# --------------------------------------------------------------------------- #
#  What a policy sees
# --------------------------------------------------------------------------- #
@dataclass
class View:
    """The state at one decision. Travel times in seconds, without the time of the task itself."""

    wanted: list[bool]              # per object: asked for, wherever it is
    tray: list[bool]                # per object: on the tray
    help: bool
    company: bool
    robot_site: list[float]         # robot -> place of each object
    site_person: list[float]        # place of each object -> person
    site_site: list[list[float]]
    robot_person: float
    spot: int = 0                   # the spot nearest to the person
    config: TaskConfig = field(default_factory=TaskConfig)
    asked_at: dict = field(default_factory=dict)    # task index (as in weights) -> time; only for "first come"

    def mask(self) -> np.ndarray:
        """The options that make sense now. Never empty."""
        # Company waits while the person needs help: both are with the person, and help is quick.
        # PICK of an object that is on the tray and nobody asked for means: put it back.
        guess = any(t and not w for w, t in zip(self.wanted, self.tray))
        ahead = self.config.get_ahead
        pick = [not t if w else ahead and (t or not guess) for w, t in zip(self.wanted, self.tray)]
        ready = any(w and t for w, t in zip(self.wanted, self.tray))
        idle = not (any(self.wanted) or self.help or self.company)
        return np.array([*pick, ready, self.help, self.company and not self.help, idle, idle,
                         idle])

    @property
    def missing(self) -> list[bool]:
        """Asked for and not on the tray yet."""
        return [w and not t for w, t in zip(self.wanted, self.tray)]

    @property
    def ready(self) -> list[bool]:
        """Asked for and on the tray."""
        return [w and t for w, t in zip(self.wanted, self.tray)]

    def features(self) -> np.ndarray:
        s = self.site_site
        spot = np.zeros(len(SPOTS))
        spot[self.spot] = 1.0
        return np.array([*self.wanted, *self.tray, self.help, self.company,
                         *(t / 30.0 for t in (*self.robot_site, *self.site_person, s[0][1], s[0][2], s[1][2],
                                              self.robot_person)), *spot], np.float32)


N_FEATURES, N_OPTIONS = 18 + len(SPOTS), len(Option)


# --------------------------------------------------------------------------- #
#  Hand-written policies
# --------------------------------------------------------------------------- #
def first_come(view: View) -> int:
    """One request at a time, in the order they were made."""
    if any(view.ready):
        return Option.DELIVER
    if not view.asked_at:
        return Option.REST
    task = min(view.asked_at, key=view.asked_at.get)
    if task == 4 and view.help:
        return Option.HELP
    return Option(task) if task < 3 else Option.HELP if task == 3 else Option.COMPANY


def fixed_priority(view: View) -> int:
    """The rules of the first demo: help, then objects one at a time in order of arrival, then company."""
    if view.help:
        return Option.HELP
    if any(view.ready):
        return Option.DELIVER
    objects = {k: t for k, t in view.asked_at.items() if k < 3}
    if objects:
        return Option(min(objects, key=objects.get))
    return Option.COMPANY if view.company else Option.REST


def nearest(view: View) -> int:
    """Whatever can be finished soonest."""
    c = view.config
    times = [*(t + c.pick_s if m else np.inf for t, m in zip(view.robot_site, view.missing)), view.robot_person + c.deliver_s, view.robot_person + c.help_s,
             view.robot_person + c.company_s, 0.0, 1.0, 1.0]
    return Option(int(np.argmin(np.where(view.mask(), times, np.inf))))


def planner(view: View) -> int:
    """Searches every order of the open requests for the least weighted waiting, as if nothing else would be asked.

    It knows the durations and the weights exactly, so it is the reference to get close to, not a simple rule."""
    c, memo = view.config, {}

    def travel(here, there):        # places: 0-2 object, 3 person, -1 where the robot is now
        if here == there:
            return 0.0
        if here == -1:
            return view.robot_person if there == 3 else view.robot_site[there]
        if there == 3 or here == 3:
            return view.site_person[min(here, there)]
        return view.site_site[here][there]

    def solve(here, wanted, tray, help_, company):
        key = here, wanted, tray, help_, company
        if key in memo:
            return memo[key]
        waiting = (sum(c.weights[k] for k in range(3) if wanted[k] or tray[k])
                   + help_ * c.weights[3] + company * c.weights[4])
        best = 0.0, Option.REST
        if waiting:
            choices = []
            for k in range(3):
                if wanted[k]:
                    left = tuple(w and i != k for i, w in enumerate(wanted))
                    have = tuple(t or i == k for i, t in enumerate(tray))
                    choices.append((travel(here, k) + c.pick_s, Option(k), (k, left, have, help_, company)))
            if any(tray):
                choices.append((travel(here, 3) + c.deliver_s, Option.DELIVER,
                                (3, wanted, (False,) * 3, help_, company)))
            if help_:
                choices.append((travel(here, 3) + c.help_s, Option.HELP, (3, wanted, tray, False, company)))
            elif company:
                choices.append((travel(here, 3) + c.company_s, Option.COMPANY, (3, wanted, tray, False, False)))
            best = min((seconds * waiting + solve(*after)[0], option) for seconds, option, after in choices)
        memo[key] = best
        return best

    return solve(-1, tuple(map(bool, view.missing)), tuple(map(bool, view.ready)), bool(view.help), bool(view.company))[1]


def expert(view: View) -> int:
    """The planner plus the habits, written by hand: with nothing to do, it gets the most likely object and stays near.

    It is told what the learner has to find out, so it shows how much anticipation can give."""
    option = planner(view)
    if option != Option.REST:
        return option
    rates = np.array(HABITS[view.config.person][SPOTS[view.spot].name]) * view.config.weights[:3]
    likely = int(np.argmax(rates))
    if view.tray[likely]:
        return Option.STAY_NEAR
    return Option(view.tray.index(True) if any(view.tray) else likely)      # first put the wrong one back


def nearest_ahead(view: View) -> int:
    """The planner, and with nothing to do it gets whatever is closest: getting ahead without knowing the habits."""
    option = planner(view)
    if option != Option.REST:
        return option
    return Option.STAY_NEAR if any(view.tray) else Option(int(np.argmin(view.robot_site)))


def planner_near(view: View) -> int:
    """The planner, and with nothing to do it stays near the person instead of going back to the dock."""
    option = planner(view)
    return Option.STAY_NEAR if option == Option.REST else option


def waiting_here(rule):
    """The same rule, but it waits where it is and not next to the person. Written AFTER seeing the DQN do it."""
    def policy(view: View) -> int:
        option = rule(view)
        return Option.WAIT_HERE if option == Option.STAY_NEAR else option
    return policy


RULES = {"first_come": first_come, "priority": fixed_priority, "nearest": nearest, "planner": planner,
         "planner_near": planner_near, "planner_wait": waiting_here(planner_near)}
#: only with TaskConfig(get_ahead=True)
AHEAD_RULES = {"nearest_ahead": nearest_ahead, "expert": expert, "nearest_ahead_wait": waiting_here(nearest_ahead),
               "expert_wait": waiting_here(expert)}


# --------------------------------------------------------------------------- #
#  The fast simulator
# --------------------------------------------------------------------------- #
class Arrivals:
    """When each thing is asked for. Each kind has its own random stream, so every policy faces the same person.

    left[k] is what remains of the wait, and it runs out faster where the person usually asks for that."""

    def __init__(self, config: TaskConfig, seed: int):
        self.config = config
        self.streams = [np.random.default_rng([7003, seed, k]) for k in range(5)]
        self.left = np.zeros(5)
        for k in range(5):
            self.restart(k)

    def restart(self, kind: int) -> None:
        self.left[kind] = self.streams[kind].exponential()

    def rates(self, spot: int) -> np.ndarray:
        return np.array([*HABITS[self.config.person][SPOTS[spot].name], 1.0, 1.0]) / self.config.gaps

    def times(self, spot: int) -> np.ndarray:
        """Seconds until each kind is asked for, if the person stays in this spot."""
        return self.left / self.rates(spot)

    def advance(self, spot: int, seconds: float, already_open) -> list[int]:
        """Let the time pass; returns the kinds asked for now."""
        self.left -= [0.0 if k in already_open else rate * seconds for k, rate in enumerate(self.rates(spot))]
        return [k for k in range(5) if k not in already_open and self.left[k] <= 1e-9]


class HouseTasks:
    """step(option) -> (seconds, reward). Look at view() for the state."""

    def __init__(self, houses: list[House], config: TaskConfig | None = None):
        self.houses, self.config = houses, config or TaskConfig()

    def reset(self, seed: int) -> View:
        self.rng = np.random.default_rng([7004, seed])
        self.house = self.houses[self.rng.integers(len(self.houses))]
        self.places = self.rng.permutation(self.house.sites)[:3]
        self.arrivals = Arrivals(self.config, seed)
        self.cell = self.house.cell(HOME_POSE[:2])
        self.spot = int(self.rng.integers(len(SPOTS)))
        self.move_at = float(self.rng.exponential(self.config.person_stays_s))
        self.time = 0.0
        self.open: dict[int, float] = {}        # task -> when it was asked for
        self.tray = [False] * 3
        self.handled = 0                        # things touched without being asked
        self.intruded = 0.0                     # seconds near the person without being asked
        self.waited = np.zeros(5)               # seconds of open request, per kind
        self.asked, self.served = np.zeros(5, int), np.zeros(5, int)
        return self.view()

    def _to_person(self, cell) -> float:
        return max(self.house.to_spot[self.spot][cell] - APPROACH_DISTANCE, 0.0) / self.config.speed

    def view(self) -> View:
        house, speed = self.house, self.config.speed
        stands = [house.cell(SITES[k].stand) for k in self.places]
        fields = [house.to_site[k] for k in self.places]
        return View([k in self.open for k in range(3)], list(self.tray), 3 in self.open,
                    4 in self.open, [f[self.cell] / speed for f in fields], [self._to_person(c) for c in stands],
                    [[f[c] / speed for f in fields] for c in stands], self._to_person(self.cell), self.spot, self.config,
                    dict(self.open))

    def _advance(self, until: float, near: bool = False) -> float:
        """Let the time pass; returns the cost, discounted from the start of the step. New requests appear at the end."""
        seconds = until - self.time
        waiting = sum(self.config.weights[k] for k in self.open)
        for k in self.open:
            self.waited[k] += seconds
        if near and not self.open:
            waiting = self.config.intrusion
            self.intruded += seconds
        rate = -np.log(self.config.discount)
        start, end = self.time - self._begin, until - self._begin
        self.time = until
        for k in self.arrivals.advance(self.spot, seconds, self.open):
            self.open[k] = until
            self.asked[k] += 1
        return waiting * (np.exp(-rate * start) - np.exp(-rate * end)) / rate

    def _next_request(self) -> float:
        times = self.arrivals.times(self.spot)
        return self.time + min((t for k, t in enumerate(times) if k not in self.open), default=np.inf)

    def _person_moves(self) -> None:
        self.spot = int((self.spot + self.rng.integers(1, len(SPOTS))) % len(SPOTS))
        self.move_at = self.time + float(self.rng.exponential(self.config.person_stays_s))

    def _serve(self, kinds) -> None:
        for k in kinds:
            del self.open[k]
            self.served[k] += 1
            self.arrivals.restart(k)

    def step(self, option: int) -> tuple[float, float]:
        c, house = self.config, self.house
        self._begin, cost = self.time, 0.0
        waits = option >= Option.REST
        if option in (Option.REST, Option.WAIT_HERE):
            target, extra, duration = house.to_home, 0.0 if option == Option.REST else np.inf, np.inf
        elif option <= Option.PICK_BOOK:
            target, extra, duration = house.to_site[self.places[option]], 0.0, c.pick_s
        else:
            target, extra = house.to_spot[self.spot], APPROACH_DISTANCE
            duration = {Option.DELIVER: c.deliver_s, Option.HELP: c.help_s, Option.COMPANY: c.company_s}.get(option, np.inf)
        travel = max(target[self.cell] - extra, 0.0) / c.speed
        leaves = np.inf if 3 in self.open else self.move_at     # nobody walks away while asking for help
        change = min(self._next_request(), leaves)
        if waits or change < self.time + travel:                # something changed on the way: decide again
            arrival, begin = self.time + travel, self.time
            if option == Option.STAY_NEAR and change > arrival:
                cost += self._advance(arrival)
            cost += self._advance(change, near=option == Option.STAY_NEAR and change > arrival)
            self.cell = house.walk(target, self.cell, min(change - begin, travel) * c.speed)
            if change == leaves:
                self._person_moves()
        else:
            self.cell = house.walk(target, self.cell, travel * c.speed)
            end = self.time + travel + duration
            if option > Option.PICK_BOOK:                       # the person stays while the robot attends to them
                self.move_at = max(self.move_at, end)
            serves = [k for k in range(3) if self.tray[k] and k in self.open]
            # The task itself is not interrupted, but the person goes on with their life. (In a first version they
            # did not leave while an object was being picked up, and the policy learned to pick up and put back
            # the same thing for ever, to keep the person where they ask for little.)
            while (change := min(self._next_request(), np.inf if 3 in self.open else self.move_at)) < end:
                cost += self._advance(change)
                if 3 not in self.open and change == self.move_at:
                    self._person_moves()
            cost += self._advance(end)
            if option <= Option.PICK_BOOK:
                if option not in self.open:
                    self.handled += 1
                    cost += c.handling * c.discount ** (end - self._begin)
                self.tray[option] = not self.tray[option]
            elif option == Option.DELIVER:
                self._serve(serves)
                for k in serves:
                    self.tray[k] = False
            else:
                self._serve([3 if option == Option.HELP else 4])
        return self.time - self._begin, -cost


def evaluate(policy, houses: list[House], seeds, config: TaskConfig | None = None, seconds: float = 600.0) -> list[dict]:
    """One row per episode. cost_per_min: weighted waiting (the smaller, the better)."""
    env, rows = HouseTasks(houses, config), []
    for seed in seeds:
        view = env.reset(seed)
        while env.time < seconds:
            env.step(policy(view))
            view = env.view()
        w = np.array(env.config.weights)
        rows.append({"seed": seed, "cost_per_min": float((w @ env.waited + env.config.intrusion * env.intruded + env.config.handling * env.handled)
                                           / env.time * 60.0),
                     "served": int(env.served.sum()), "near_pct": 100.0 * env.intruded / env.time,
                     **{f"wait_{n}": float(env.waited[k] / max(env.asked[k], 1))
                        for k, n in enumerate(("water", "remote", "book", "help", "company"))}})
    return rows


def make_houses(seeds) -> list[House]:
    """The houses that AssistEnv builds for these seeds, with their obstacles."""
    from housekeeper.envs.assist_env import AssistEnv
    env, houses = AssistEnv(), []
    for seed in seeds:
        env.reset(seed=int(seed))
        house = House(env.world)
        if len(house.sites) >= len(OBJECTS):
            houses.append(house)
    env.close()
    return houses
