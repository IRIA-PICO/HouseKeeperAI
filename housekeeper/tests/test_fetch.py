"""Object missions: the state machine, and that nothing of the existing environment is affected."""

import mujoco
import numpy as np
import pytest

from housekeeper.envs.person import PersonConfig, PersonState
from housekeeper.fetch.missions import (Command, MissionConfig, MissionManager, MissionState, Request, RequestStatus,
                                        RequestType, Situation)
from housekeeper.fetch.objects import ObjectId, place_objects
from housekeeper.fetch.sim import FetchSim
from housekeeper.fetch.visuals import TRAY_HEIGHT, Caregiver, add_props, bubbles, goal_text, object_pose, overlays, robot_bubble

CALM = PersonConfig(fall_rate_walking=0.0, fall_rate_standing=0.0, resting_duration=(500.0, 500.0),
                    activity_duration=(500.0, 500.0))


def water(time=0.0):
    return Request(RequestType.FETCH_OBJECT, time, ObjectId.WATER)


def advance(manager, seconds, start, **situation):
    """Update at 10 Hz. Returns the last command and the time."""
    command = None
    for _ in range(round(seconds * 10)):
        start += 0.1
        command = manager.update(Situation(start, **situation))
    return command, start


def test_states_in_order():
    manager = MissionManager()
    assert manager.update(Situation(0.0)) == Command.NONE
    manager.submit(water())
    assert manager.update(Situation(0.1)) == Command.DRIVE_TO_OBJECT
    seen, t = [manager.state], 0.1
    for _ in range(200):
        t += 0.1
        manager.update(Situation(t, at_object=True, can_deliver=True))
        if manager.state != seen[-1]:
            seen.append(manager.state)
    assert [s.name for s in seen] == ["GO_TO_OBJECT", "PICK_UP", "GO_TO_PERSON", "DELIVER", "COMPLETED", "IDLE"]
    assert manager.history[0].status == RequestStatus.COMPLETED and not manager.carrying


def test_emergency_interrupts_and_the_mission_continues_where_it_was():
    manager = MissionManager()
    manager.submit(water())
    _, t = advance(manager, 3, 0.0, at_object=True)
    assert manager.state == MissionState.GO_TO_PERSON and manager.carrying
    command, t = advance(manager, 5, t, emergency=True, can_deliver=True)
    assert command == Command.EMERGENCY and manager.state == MissionState.GO_TO_PERSON and manager.carrying
    assert manager.request.status == RequestStatus.INTERRUPTED
    command, t = advance(manager, 0.1, t)
    assert command == Command.APPROACH_PERSON and manager.request.status == RequestStatus.IN_PROGRESS
    assert manager.request.interruptions == 1 and manager.request.interrupted_s == pytest.approx(5.0, abs=0.2)


def test_emergency_can_end_the_mission():
    manager = MissionManager(MissionConfig(resume_after_emergency=False))
    manager.submit(water())
    _, t = advance(manager, 1, 0.0)
    advance(manager, 1, t, emergency=True)
    assert manager.state == MissionState.IDLE and manager.history[0].status == RequestStatus.INTERRUPTED


def test_help_goes_before_a_new_errand_and_timeouts_are_reported():
    manager = MissionManager(MissionConfig(drive_timeout_s=2.0))
    manager.submit(water())
    assert not manager.submit(water())                 # already asked for
    command, t = advance(manager, 1, 0.0, help_pending=True)
    assert command == Command.NONE and manager.state == MissionState.IDLE
    advance(manager, 3, t)
    assert manager.history[0].status == RequestStatus.INTERRUPTED and "timeout" in manager.history[0].failure


def test_requests_are_validated():
    with pytest.raises(ValueError):
        Request(RequestType.FETCH_OBJECT, 0.0)
    with pytest.raises(ValueError):
        MissionManager().submit(Request(RequestType.HELP, 0.0))


@pytest.fixture(scope="module")
def sim():
    sim = FetchSim(person_config=CALM)     # scripted controller: no trained model needed
    yield sim
    sim.close()


def test_object_places_are_reproducible_and_reachable(sim):
    layouts = []
    for seed in (3, 4, 5, 3):
        sim.reset(seed)
        layouts.append(tuple(s.name for s in sim.layout.values()))
        assert len(set(layouts[-1])) == 3
        assert all(sim.world.robot_grid.is_free(s.stand) for s in sim.layout.values())
    assert layouts[0] == layouts[3] and len(set(layouts)) > 1
    assert [s.name for s in place_objects(sim.world, 3, randomize=False).values()] == [
        "counter_right", "tv_stand", "nightstand"]


def test_tray_and_objects_change_neither_the_model_nor_the_motion(sim):
    model = sim.world.model
    physical = ("body_mass", "body_inertia", "geom_size", "geom_pos", "geom_contype", "geom_conaffinity", "site_pos")
    before = {name: getattr(model, name).copy() for name in physical}
    count = model.ngeom, model.nbody
    scene = mujoco.MjvScene(model, maxgeom=2000)
    runs = []
    for draw in (False, True):
        sim.reset(1)
        sim.request_object(ObjectId.BOOK)
        trace = []
        for _ in range(60):
            sim.tick()
            if draw:
                scene.ngeom = 0
                add_props(scene, sim, Caregiver())
                assert scene.ngeom > 15
            trace.append([*sim.world.robot.true_pose(), *sim.world.robot.read_lidar()])
        runs.append(trace)
    assert np.array_equal(*runs)
    assert (model.ngeom, model.nbody) == count
    # Expressions legitimately resize and move the eyes (geoms without mass): compare the solid ones.
    solid = model.geom_contype > 0
    for name, value in before.items():
        now = getattr(model, name)
        same = (value[solid], now[solid]) if name.startswith("geom_") else (value, now)
        assert np.array_equal(*same), name


def test_whole_delivery_with_a_fall_in_the_middle(sim):
    sim.reset(1, person_spot="fridge")
    sim.request_object(ObjectId.REMOTE)       # on the counter with this seed, next to the fridge
    assert bubbles(sim)[0][0] == "object"
    manager = sim.manager
    sim.run(120, until=lambda: manager.state == MissionState.GO_TO_PERSON)
    position, _ = object_pose(sim, ObjectId.REMOTE)
    x, y, _ = sim.world.robot.true_pose()
    assert np.hypot(position[0] - x, position[1] - y) < 0.02 and position[2] > TRAY_HEIGHT
    sim.make_person_fall()
    sim.run(20, until=lambda: manager.request.status == RequestStatus.INTERRUPTED)
    assert goal_text(sim)[0] == "emergency" and bubbles(sim)[0][0] == "emergency"
    sim.run(60, until=lambda: manager.state == MissionState.COMPLETED)
    assert sim.falls[0]["reported"] is not None
    assert manager.history[0].status == RequestStatus.COMPLETED and manager.history[0].interruptions == 1
    assert bubbles(sim)[0][0] == "done"


def test_help_and_company_between_missions(sim):
    sim.reset(1, person_spot="bookshelf")
    sim.request_help()
    assert goal_text(sim)[0] == "help"
    sim.run(40, until=lambda: sim.env._help_delivered_count > 0)
    assert sim.env._help_delivered_count == 1 and sim.world.person.state != PersonState.ASKING_HELP
    sim.request_company()
    assert goal_text(sim)[0] == "company"
    sim.run(60, until=lambda: sim.company is None)
    assert sim.company is None


def test_a_fall_in_another_room_stops_the_errand_at_once(sim):
    """The person comes first: the robot goes to them although it cannot see the fall."""
    sim.reset(1, person_spot="wardrobe")
    sim.request_object(ObjectId.BOOK)            # in the kitchen; the person is in the bedroom
    manager = sim.manager
    sim.run(60, until=lambda: manager.state == MissionState.GO_TO_OBJECT and manager.state_time > 12)
    before = sim.world.robot_person_distance()
    assert before > 5.0 and not manager.paused
    sim.make_person_fall()
    sim.run(0.3)
    assert manager.paused and sim.emergency and robot_bubble(sim)[0] == "emergency"
    sim.run(45, until=lambda: sim.falls[0]["reported"] is not None)
    assert sim.falls[0]["reported"] is not None and sim.world.robot_person_distance() < 2.6
    assert manager.state == MissionState.GO_TO_OBJECT and not manager.carrying


def test_a_help_request_pauses_the_errand_but_not_the_hand_over():
    manager = MissionManager()
    manager.submit(water())
    command, t = advance(manager, 1, 0.0)
    command, t = advance(manager, 2, t, help_pending=True)
    assert command == Command.HELP and manager.request.status == RequestStatus.INTERRUPTED
    command, t = advance(manager, 0.1, t)
    assert command == Command.DRIVE_TO_OBJECT and manager.request.interruptions == 1
    _, t = advance(manager, 3, t, at_object=True, can_deliver=False)
    _, t = advance(manager, 0.2, t, can_deliver=True)
    command, t = advance(manager, 0.2, t, can_deliver=True, help_pending=True)
    assert command == Command.HOLD and manager.state == MissionState.DELIVER


def test_bubbles_stay_inside_the_picture_and_off_the_panel(sim):
    sim.reset(1, person_spot="sofa")
    sim.request_object(ObjectId.WATER)
    sim.request_company()
    sim.request_help()
    size = 1280, 664
    for pixel in ((-300.0, 200.0), (30.0, 40.0), (200.0, 150.0), (1279.0, 660.0), (640.0, -500.0), None):
        panel, *said = overlays(sim, lambda point: pixel, size)
        for image, x, y in said:
            assert 0 <= x and x + image.width <= size[0] and 0 <= y and y + image.height <= size[1]
            assert x >= panel[1] + panel[0].width or y >= panel[2] + panel[0].height


def test_waits_instead_of_pushing_the_person():
    sim = FetchSim(person_config=CALM)
    sim.reset(0, person_spot="sofa")
    sim.request_object(ObjectId.BOOK)
    sim.run(3.0)
    person, (x, y, yaw) = sim.world.person, sim.world.robot.true_pose()
    person.data.qpos[person._qpos] = (x + 0.55 * np.cos(yaw), y + 0.55 * np.sin(yaw), 0.0)
    sim.tick()
    assert sim.executor.blocked
    sim.run(5.0)
    assert not sim.env._events.get("collision_with_person") and sim.collisions == 0
    sim.close()
