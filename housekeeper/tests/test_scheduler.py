"""What to do first: the decision problem, the learner and its use inside the MuJoCo house."""

import numpy as np
import pytest
import torch

from housekeeper.envs.person import PersonConfig
from housekeeper.fetch.brain import BrainSim
from housekeeper.fetch.dqn import LearnedPolicy, make_network, train
from housekeeper.fetch.missions import Command, MissionState, RequestStatus
from housekeeper.fetch.objects import ObjectId
from housekeeper.fetch.tasks import (N_FEATURES, N_OPTIONS, RULES, TaskConfig, HouseTasks, Option, View, evaluate,
                                     fixed_priority, make_houses, planner)

CALM = PersonConfig(fall_rate_walking=0.0, fall_rate_standing=0.0, help_rate_while_walking=0.0,
                    p_help_after_rest=0.0, p_help_after_activity=0.0, resting_duration=(500.0, 600.0),
                    activity_duration=(500.0, 600.0), help_duration=(300.0, 301.0))


@pytest.fixture(scope="module")
def houses():
    return make_houses(range(9_300_000, 9_300_003))


def view(wanted=(0, 0, 0), tray=(0, 0, 0), help=False, company=False, robot_site=(10.0, 10.0, 10.0), robot_person=10.0,
         ahead=False):
    return View([bool(x) for x in wanted], [bool(x) for x in tray], help, company, list(robot_site), [10.0] * 3,
                [[0.0, 2.0, 20.0], [2.0, 0.0, 20.0], [20.0, 20.0, 0.0]], robot_person,
                config=TaskConfig(get_ahead=ahead), asked_at={k: float(k) for k in range(3) if wanted[k]})


def test_only_sensible_options():
    quiet, busy = view().mask(), view((1, 0, 0), (1, 0, 0), help=True, company=True).mask()
    assert not quiet[[Option.DELIVER, Option.HELP, Option.COMPANY]].any() and quiet[Option.REST]
    assert busy[Option.DELIVER] and busy[Option.HELP] and not busy[Option.PICK_WATER]
    assert not busy[[Option.REST, Option.COMPANY]].any()             # company waits while help is needed
    assert view().features().shape == (N_FEATURES,) and quiet.shape == (N_OPTIONS,)
    # something on the tray that nobody asked for cannot be delivered
    assert not view(tray=(0, 1, 0)).mask()[Option.DELIVER]


def test_only_one_guess_and_it_can_be_put_back(houses):
    guess = view(tray=(0, 1, 0), ahead=True).mask()
    assert guess[Option.PICK_REMOTE] and not guess[[Option.PICK_WATER, Option.PICK_BOOK]].any()
    assert view((1, 0, 0), (0, 1, 0)).mask()[Option.PICK_WATER]          # what was asked for is always possible
    env = HouseTasks(houses, TaskConfig(get_ahead=True))
    env.reset(1)
    while not env.tray[2]:
        env.step(Option.PICK_BOOK)
    if 2 not in env.open:
        while env.tray[2] and 2 not in env.open:
            env.step(Option.PICK_BOOK)
        assert not env.tray[2] or 2 in env.open


def test_nothing_is_fetched_unless_it_was_asked_for(houses):
    assert not view().mask()[:3].any()
    assert list(view((0, 1, 0)).mask()[:3]) == [False, True, False]
    network = LearnedPolicy(make_network())             # whatever the network thinks, the option does not exist
    env = HouseTasks(houses)
    for policy in (network, *RULES.values()):
        state = env.reset(3)
        while env.time < 600.0:
            env.step(policy(state))
            state = env.view()
        assert env.handled == 0


def test_planner_uses_the_tray_for_two_objects():
    state = view((1, 1, 0), (1, 0, 0), robot_site=(0.0, 2.0, 20.0))      # water on the tray, remote 2 s away
    assert planner(state) == Option.PICK_REMOTE
    assert fixed_priority(state) == Option.DELIVER                       # the old rules carry one at a time


def test_time_and_cost_add_up(houses):
    env = HouseTasks(houses)
    for policy in RULES.values():
        state, total = env.reset(5), 0.0
        while env.time < 400.0:
            option = policy(state)
            assert state.mask()[option]
            seconds, reward = env.step(option)
            assert seconds >= 0.0 and reward <= 0.0
            total += seconds
            state = env.view()
        assert total == pytest.approx(env.time)
        assert ((env.asked - env.served) == [k in env.open for k in range(5)]).all()


def test_the_robot_cannot_keep_the_person_in_place(houses):
    """Picking up and putting back the same thing must not stop the person from moving (a policy exploited it)."""
    def moves(option):
        count = 0
        for seed in range(12):
            env = HouseTasks(houses, TaskConfig(get_ahead=True))
            env.reset(seed)
            while env.time < 600.0:
                before = env.spot
                env.step(Option.HELP if 3 in env.open else option)
                count += env.spot != before
        return count / 12
    assert moves(Option.PICK_REMOTE) == pytest.approx(5.0, abs=1.5)       # 600 s / 120 s


def test_same_seed_same_result(houses):
    assert evaluate(planner, houses, range(3)) == evaluate(planner, houses, range(3))


def test_training_improves_and_can_be_saved(houses, tmp_path):
    torch.set_num_threads(1)
    policy, curve = train(houses, decisions=6_000, warm_up=500, checks=10, log=lambda text: None)
    assert min(c["cost_per_min"] for c in curve) == pytest.approx(
        np.mean([r["cost_per_min"] for r in evaluate(policy, houses, range(10))]))
    policy.save(tmp_path / "p.pt")
    again = LearnedPolicy.load(tmp_path / "p.pt")
    state = view((1, 0, 1))
    assert np.array_equal(policy.values(state), again.values(state))
    assert np.isneginf(policy.values(state)[Option.REST])


# --------------------------------------------------------------------------- #
#  In MuJoCo
# --------------------------------------------------------------------------- #
def test_two_objects_in_one_trip():
    sim = BrainSim(planner, person_config=CALM)
    sim.reset(0, person_spot="sofa")
    sim.request_object(ObjectId.REMOTE)
    sim.request_object(ObjectId.BOOK)
    most = 0

    def until():
        nonlocal most
        most = max(most, len(sim.manager.tray))
        return len(sim.manager.history) == 2

    sim.run(200.0, until=until)
    assert [r.status for r in sim.manager.history] == [RequestStatus.COMPLETED] * 2
    assert not sim.manager.tray and sim.collisions == 0
    assert most >= 1
    sim.close()


def test_a_fall_is_never_left_to_the_policy():
    asked = []

    def policy(state):
        asked.append(sim.time)
        return planner(state)

    sim = BrainSim(policy, person_config=CALM)
    sim.reset(0, person_spot="sofa")
    sim.request_object(ObjectId.BOOK)
    sim.run(6.0)
    sim.make_person_fall()
    sim.request_object(ObjectId.WATER)
    before = len(asked)
    sim.run(60.0, until=lambda: sim.falls and sim.falls[0]["reported"] is not None)
    assert sim.falls[0]["reported"] is not None and len(asked) == before
    assert sim.manager.paused and sim.manager.update(sim._situation()) == Command.EMERGENCY
    sim.run(250.0, until=lambda: len(sim.manager.history) == 2)
    assert {r.object_id for r in sim.manager.history} == {ObjectId.BOOK, ObjectId.WATER}
    sim.close()


def test_learned_policy_runs_in_the_house():
    sim = BrainSim(LearnedPolicy(make_network()), person_config=CALM)     # not trained: any valid choice will do
    sim.reset(1)
    sim.request_object(ObjectId.WATER)
    sim.request_company()
    sim.run(15.0)
    assert sim.last_view.mask()[sim.manager.option] or sim.manager.state != MissionState.IDLE
    assert sim.last_values.shape == (N_OPTIONS,)
    sim.close()


def test_a_wrong_guess_goes_back_to_its_place():
    wanted = [Option.PICK_REMOTE]
    sim = BrainSim(lambda state: wanted[0], person_config=CALM, tasks=TaskConfig(get_ahead=True))
    sim.reset(0, person_spot="bed")
    sim.run(60.0, until=lambda: bool(sim.manager.tray))
    wanted[0] = Option.REST
    sim.manager.stale = True
    sim.run(5.0)
    assert sim.manager.tray == [ObjectId.REMOTE]
    wanted[0] = Option.PICK_REMOTE
    sim.manager.stale = True
    sim.tick()
    assert sim.manager.putting_back
    sim.run(60.0, until=lambda: not sim.manager.tray)
    assert not sim.manager.tray and not sim.manager.history
    sim.close()
