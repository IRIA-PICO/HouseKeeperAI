"""DAgger in AssistEnv: the expert queries must not change the simulation, and the labels must be the
ScriptedController's own output for the same waypoint."""

import numpy as np

from housekeeper.envs.actions import Action
from housekeeper.envs.assist_env import AssistEnv
from housekeeper.envs.controllers import ScriptedController
from housekeeper.rl.dagger import DaggerConfig, DaggerController, sample_weights, stack
from housekeeper.rl.policies import velocity_to_action


def student(obs):
    return np.array([0.7, 0.3 * np.sin(obs[17] if len(obs) > 17 else 0.0)], np.float32)


def play(collect: bool, steps: int = 12):
    controller = DaggerController(student, lookahead=0.4, collect=collect)
    env = AssistEnv(controller=controller)
    controller.env = env
    env.reset(seed=5)
    for _ in range(steps):
        env.step(int(Action.APPROACH))
    pose = env.world.robot.true_pose()
    env.close()
    return pose, controller


def test_expert_queries_do_not_change_the_simulation():
    pose_with, controller = play(collect=True)
    pose_without, _ = play(collect=False)
    assert controller.records, "the student never drove"
    np.testing.assert_allclose(pose_with, pose_without, atol=1e-9)


def test_label_is_the_scripted_controller_on_the_same_waypoint():
    controller = DaggerController(student, lookahead=0.4, collect=True)
    env = AssistEnv(controller=controller)
    controller.env = env
    env.reset(seed=6)
    robot = env.world.robot
    waypoint = (robot.true_pose()[0] + 0.4, robot.true_pose()[1] + 0.2)
    controller.velocity(robot, waypoint, False)
    label = controller.records[0][2]
    reference = ScriptedController().velocity(robot, waypoint, False)
    np.testing.assert_allclose(label, velocity_to_action(*reference), atol=1e-6)
    env.close()


def test_weights_favour_pre_collision_and_hard_states():
    rows = [(np.zeros(24), np.zeros(2), np.zeros(2), False, 0.0,
             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, pre, 1.0)   # ... waypoint_distance 0.0, front_gap 1.0
            for pre in (0.0, 1.0)]
    data = stack(rows)
    weight = sample_weights(data, DaggerConfig())
    assert weight[1] == 3.0 * weight[0]
    assert weight[0] == 2.0   # waypoint_distance 0.0 < 0.25 counts as hard
