"""Visualise the HK-01 robot in the test arena.

Usage (from the HouseKeeperAI folder, with the .venv activated):
    python -m housekeeper.scripts.view_robot                 # viewer + expression/light demo
    python -m housekeeper.scripts.view_robot --no-demo       # viewer, robot stays neutral
    python -m housekeeper.scripts.view_robot --screenshot out  # save PNGs instead of opening the viewer

In the viewer:
    - Left drag: rotate, right drag: pan, wheel: zoom, double-click: focus on an object.
    - Rendering > Camera: overview, top, hk01_chase, hk01_head_cam.
    - Group enable > Geom groups 3: show collision geometry.
    - Group enable > Site groups 4: show sensor sites (LiDAR, IMU, bumper zone).
    - Rangefinder beams (yellow lines) are drawn by default.
"""

from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from housekeeper.robot.hk01 import ACTION_COLORS, EXPRESSIONS, HK01, load_test_arena

DEMO_PERIOD_S = 2.5  # seconds between expression/light changes in demo mode

# Pairs (expression, action light) shown by the demo
DEMO_SEQUENCE = [
    ("neutral", "idle"),
    ("happy", "approach"),
    ("attentive", "wait"),
    ("happy", "offer_help"),
    ("neutral", "move_away"),
    ("concerned", "alert"),
    ("alert", "alert"),
    ("sleeping", "return_home"),
]


def run_viewer(demo: bool) -> None:
    model, data = load_test_arena()
    robot = HK01(model, data)
    sequence = itertools.cycle(DEMO_SEQUENCE)
    next_change = 0.0

    steps_per_frame = max(1, round(1.0 / 60.0 / model.opt.timestep))  # ~60 fps
    frame_time = steps_per_frame * model.opt.timestep

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.perf_counter()

            if demo and data.time >= next_change:
                expression, action = next(sequence)
                robot.set_expression(expression)
                robot.set_action_light(action)
                print(f"t={data.time:5.1f}s  expression={expression:<10} light={action}")
                next_change = data.time + DEMO_PERIOD_S

            mujoco.mj_step(model, data, nstep=steps_per_frame)
            viewer.sync()

            # Run in (approximately) real time.
            remaining = frame_time - (time.perf_counter() - step_start)
            if remaining > 0:
                time.sleep(remaining)


def save_screenshots(prefix: str) -> None:
    """Save an overview image and a sheet with every expression/light combination."""
    import imageio.v3 as iio

    model, data = load_test_arena()
    robot = HK01(model, data)
    # Let the robot settle on its wheels first.
    for _ in range(500):
        mujoco.mj_step(model, data)

    with mujoco.Renderer(model, height=720, width=1280) as renderer:
        renderer.update_scene(data, camera="overview")
        overview = renderer.render()

    # Close-up of the face from the front of the robot.
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = (0.0, 0.0, 0.7)
    cam.distance = 1.6
    cam.azimuth = 200.0
    cam.elevation = -8.0

    tiles = []
    with mujoco.Renderer(model, height=360, width=320) as renderer:
        pairs = list(zip(EXPRESSIONS, ["idle", "approach", "wait", "alert", "alert", "return_home"]))
        for expression, action in pairs:
            robot.set_expression(expression)
            robot.set_action_light(action)
            renderer.update_scene(data, camera=cam)
            tiles.append(renderer.render())
    sheet = np.concatenate(tiles, axis=1)

    out_overview = Path(f"{prefix}_overview.png")
    out_sheet = Path(f"{prefix}_expressions.png")
    iio.imwrite(out_overview, overview)
    iio.imwrite(out_sheet, sheet)
    print(f"Saved {out_overview} and {out_sheet}")
    print("Expressions (left to right):", ", ".join(f"{e} [{a}]" for e, a in pairs))


def main() -> None:
    parser = argparse.ArgumentParser(description="HK-01 robot viewer")
    parser.add_argument("--no-demo", action="store_true", help="do not cycle expressions and lights")
    parser.add_argument("--screenshot", metavar="PREFIX", help="save PNG images instead of opening the viewer")
    args = parser.parse_args()

    model, _ = load_test_arena()
    print(f"HK-01 loaded: total mass {model.body_subtreemass[model.body('hk01').id]:.1f} kg, "
          f"{model.nu} actuators, {model.nsensor} sensors")
    print(f"Available action colours: {', '.join(ACTION_COLORS)}")

    if args.screenshot:
        save_screenshots(args.screenshot)
    else:
        run_viewer(demo=not args.no_demo)


if __name__ == "__main__":
    main()
