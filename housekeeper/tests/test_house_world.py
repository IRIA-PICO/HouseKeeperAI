"""Tests for the house world: scene, navigation, obstacles and simulated person.

Run from the HouseKeeperAI folder:
    python -m pytest housekeeper/tests -v
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from housekeeper.envs.house_world import HOME_POSE, HouseWorld
from housekeeper.envs.obstacles import DOORWAY_CLEARANCE, DOORWAYS, NUM_OBSTACLES
from housekeeper.envs.person import HELP_COLOR, NORMAL_COLOR, SPOTS, PersonConfig, PersonState

SPOT = {s.name: s for s in SPOTS}


@pytest.fixture(scope="module")
def shared_world():
    return HouseWorld()


@pytest.fixture
def world(shared_world):
    shared_world.person.config = PersonConfig()
    shared_world.reset(seed=0, num_obstacles=0, person_spot=SPOT["sofa"])
    return shared_world


# --------------------------------------------------------------------------- #
#  Scene
# --------------------------------------------------------------------------- #
def test_robot_starts_at_rest_on_the_dock(world):
    assert world.robot.true_pose() == pytest.approx(HOME_POSE, abs=0.01)
    assert not world.robot.bumper_pressed()
    world.advance(2.0)
    assert world.robot.true_pose() == pytest.approx(HOME_POSE, abs=0.01)
    assert not world.robot.bumper_pressed()


@pytest.mark.parametrize("name", ["coffee_table", "dining_table", "chair_3"])
def test_lidar_sees_the_footprint_under_furniture(world, name):
    """Without footprints the beams would pass between the legs."""
    geom = world.data.geom(f"fp_{name}")
    x, y = geom.xpos[:2]
    south = name != "chair_3"
    start_y = y - 1.0 if south else y + 1.0
    if name == "coffee_table":
        x, start_y = x + 0.0, y - 0.75   # stay in front of the TV stand
    yaw = np.pi / 2 if south else -np.pi / 2
    world.robot.reset_pose(float(x), float(start_y), yaw)
    half_depth = world.model.geom(f"fp_{name}").size[1 if name != "coffee_table" else 0]
    expected = abs(y - start_y) - half_depth - 0.26
    assert world.robot.read_lidar()[0] == pytest.approx(expected, abs=0.02)


def test_every_spot_is_reachable(world):
    for grid in (world.person_grid, world.robot_grid):
        for spot in SPOTS:
            assert grid.is_free(spot.position), spot.name
            assert grid.plan(HOME_POSE[:2], spot.position) is not None, spot.name


def test_planned_path_stays_in_free_space(world):
    path = world.person_grid.plan(SPOT["sofa"].position, SPOT["dining_table"].position)
    points = [SPOT["sofa"].position, *path]
    for a, b in zip(points, points[1:]):
        for t in np.linspace(0, 1, 50):
            assert world.person_grid.is_free((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))


# --------------------------------------------------------------------------- #
#  Obstacles
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", range(8))
def test_random_obstacles_never_block_the_house(shared_world, seed):
    shared_world.reset(seed=seed, num_obstacles=NUM_OBSTACLES)
    positions = shared_world.obstacles.positions
    assert len(positions) == NUM_OBSTACLES
    assert shared_world.robot_grid.all_reachable(HOME_POSE[:2], [s.position for s in SPOTS])
    for p in positions:
        assert all(np.hypot(p[0] - d[0], p[1] - d[1]) >= DOORWAY_CLEARANCE for d in DOORWAYS)


def test_obstacle_layout_changes_with_the_seed(shared_world):
    shared_world.reset(seed=1, num_obstacles=4)
    first = shared_world.obstacles.positions
    shared_world.reset(seed=2, num_obstacles=4)
    assert shared_world.obstacles.positions != first


# --------------------------------------------------------------------------- #
#  Person state machine
# --------------------------------------------------------------------------- #
def test_asking_help_changes_colour_and_can_be_helped(world):
    person, model = world.person, world.model
    assert np.allclose(model.geom("person_torso").rgba, NORMAL_COLOR)
    assert person.receive_help() is False
    person.force_state(PersonState.ASKING_HELP)
    world.advance(0.1)
    assert person.is_asking_help and person.help_requests == 1
    assert np.allclose(model.geom("person_torso").rgba, HELP_COLOR)
    assert model.mat("mat_help_icon").rgba[3] == 1.0
    assert person.receive_help() is True
    world.advance(0.1)
    assert not person.is_asking_help
    assert np.allclose(model.geom("person_torso").rgba, NORMAL_COLOR)
    assert model.mat("mat_help_icon").rgba[3] == 0.0


def test_resting_ends_after_its_random_duration(world):
    person = world.person
    assert person.state == PersonState.RESTING
    low, high = person.config.resting_duration
    assert low <= person.state_duration <= high
    world.advance(person.state_duration + 0.2)
    assert person.state in (PersonState.WALKING, PersonState.ASKING_HELP)


@pytest.mark.parametrize("start, goal", [("sofa", "dining_table"), ("bed", "kitchen_counter")])
def test_person_walks_between_rooms(world, start, goal):
    person = world.person
    person.config = PersonConfig(help_rate_while_walking=0.0, fall_rate_walking=0.0, fall_rate_standing=0.0)
    world.reset(seed=0, num_obstacles=0, person_spot=SPOT[start])
    person.force_state(PersonState.WALKING)
    person.destination = SPOT[goal]
    person.path = world.person_grid.plan(tuple(person.position), SPOT[goal].position)
    for _ in range(80):
        world.advance(0.5)
        if person.state != PersonState.WALKING:
            break
    assert person.state == SPOT[goal].kind
    assert np.linalg.norm(person.position - SPOT[goal].position) < 0.25


def test_person_stops_for_the_robot(world):
    """The person must not walk into a robot standing in the way."""
    person = world.person
    person.config = PersonConfig(help_rate_while_walking=0.0, fall_rate_walking=0.0, fall_rate_standing=0.0)
    world.robot.reset_pose(-0.5, 0.0, 0.0)  # in the hall, in front of the living room door
    person.force_state(PersonState.WALKING)
    person.destination = SPOT["fridge"]
    person.path = world.person_grid.plan(tuple(person.position), SPOT["fridge"].position)
    distances = []
    world.advance(20.0, lambda: distances.append(world.robot_person_distance()))
    assert min(distances) > 0.47, "the person ran into the robot (collision radii sum 0.47 m)"


def test_same_seed_gives_the_same_episode(shared_world):
    def rollout():
        shared_world.reset(seed=123)
        trace = []
        for _ in range(60):
            shared_world.advance(0.5)
            trace.append((*shared_world.person.position, shared_world.person.state))
        return shared_world.obstacles.positions, np.array(trace)

    obstacles_a, trace_a = rollout()
    shared_world.reset(seed=7)
    obstacles_b, trace_b = rollout()
    assert obstacles_a == obstacles_b
    np.testing.assert_allclose(trace_a, trace_b, atol=1e-9)


def test_all_states_happen_in_normal_episodes(shared_world):
    seen = set()
    for seed in range(4):
        shared_world.reset(seed=seed)
        for _ in range(120):
            shared_world.advance(0.5)
            seen.add(shared_world.person.state)
    assert seen >= set(PersonState) - {PersonState.FALLEN}  # falls are rare: tested apart
