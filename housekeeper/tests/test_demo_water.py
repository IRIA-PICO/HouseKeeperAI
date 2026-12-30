"""The water demo: right order of steps, glass drawn where it should be, and nothing else modified."""

import numpy as np
import pytest

from housekeeper.envs.controllers import ScriptedController
from housekeeper.envs.person import PersonState
from housekeeper.scripts.demo_water import TRAY_HEIGHT, Phase, WaterDemo


@pytest.fixture(scope="module")
def recorded():
    """One whole run with the scripted controller, so that the test needs no trained model."""
    demo = WaterDemo(ScriptedController())
    demo.reset(seed=0, spot="kitchen_counter", num_obstacles=0)
    phases, glass = [], {}

    def on_step():
        if not phases or phases[-1] != demo.phase:
            phases.append(demo.phase)
        glass[demo.phase] = (demo.glass_position(), demo.tray_position())   # last one of each phase

    return demo, demo.run(on_step), phases, glass


def test_steps_happen_in_order_and_the_glass_is_delivered(recorded):
    demo, result, phases, _ = recorded
    assert phases == [Phase.REQUEST, Phase.TO_KITCHEN, Phase.PICK_UP, Phase.BRING, Phase.HAND_OVER, Phase.DONE]
    assert result.delivered and result.failed_in is None
    assert result.collisions == 0 and result.policy_calls > 0
    assert demo.world.person.state == PersonState.RESTING


def test_glass_waits_in_the_kitchen_then_travels_on_the_robot(recorded):
    demo, _, _, glass = recorded
    assert np.allclose(glass[Phase.TO_KITCHEN][0], demo.glass_start)
    position, tray = glass[Phase.BRING]
    assert np.hypot(*(position - tray)[:2]) < 0.12 and position[2] >= TRAY_HEIGHT
    position, _ = glass[Phase.DONE]
    assert np.hypot(*(position[:2] - demo.world.person.position)) < 0.35


def test_drive_that_takes_too_long_is_reported_as_failed(monkeypatch):
    monkeypatch.setattr("housekeeper.scripts.demo_water.LEG_TIMEOUT", 0.5)
    demo = WaterDemo(ScriptedController())
    demo.reset(seed=0, spot="sofa", num_obstacles=0)
    result = demo.run()
    assert not result.delivered and result.failed_in == "TO_KITCHEN"
    assert np.allclose(demo.glass_position(), demo.glass_start)   # it never left the counter


def test_unknown_spot():
    with pytest.raises(ValueError):
        WaterDemo(ScriptedController()).reset(seed=0, spot="moon")
