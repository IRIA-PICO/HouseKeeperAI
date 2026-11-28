"""Watch the simulated person live in the house (HK-01 stays on its dock).

Usage (from the HouseKeeperAI folder, with the .venv activated):
    python -m housekeeper.scripts.view_house                    # random episode
    python -m housekeeper.scripts.view_house --seed 3           # reproducible episode
    python -m housekeeper.scripts.view_house --obstacles 6
    python -m housekeeper.scripts.view_house --screenshot out.png [--camera top]

Every change of the person's state is printed in the console.
Viewer: left drag rotates, right drag pans, wheel zooms, double-click focuses.
Rendering > Camera offers: overview, top, hk01_chase, hk01_head_cam.
"""

from __future__ import annotations

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from housekeeper.envs.house_world import HouseWorld

FRAME_S = 1.0 / 60.0
# set_texts() is slow: calling it every frame makes the simulation lag.
HUD_PERIOD_S = 0.2


def describe_person(world: HouseWorld) -> str:
    person = world.person
    if person.destination is not None:
        return f"{person.state.name} -> {person.destination.name}"
    if person.spot is not None:
        return f"{person.state.name} (at {person.spot.name})"
    return person.state.name


def run_viewer(world: HouseWorld, duration: float | None) -> None:
    steps_per_frame = max(1, round(FRAME_S / world.model.opt.timestep))
    frame_time = steps_per_frame * world.model.opt.timestep
    last = None

    with mujoco.viewer.launch_passive(world.model, world.data) as viewer:
        with viewer.lock():
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0  # hide LiDAR beams
        start = time.perf_counter()
        next_hud = 0.0
        while viewer.is_running():
            frame_start = time.perf_counter()
            if duration is not None and frame_start - start > duration:
                break
            with viewer.lock():
                for _ in range(steps_per_frame):
                    world.physics_step()
                status = describe_person(world)
            if status != last:
                print(f"t={world.time:6.1f}s  {status}")
                last = status
            if frame_start >= next_hud:
                viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                  "Time\nPerson", f"{world.time:.0f} s\n{status}"))
                next_hud = frame_start + HUD_PERIOD_S
            viewer.sync()
            remaining = frame_time - (time.perf_counter() - frame_start)
            if remaining > 0:
                time.sleep(remaining)


def save_screenshot(world: HouseWorld, path: str, camera: str) -> None:
    """Render one image without opening a window."""
    import imageio.v3 as iio

    options = mujoco.MjvOption()
    options.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
    with mujoco.Renderer(world.model, height=720, width=1280) as renderer:
        renderer.update_scene(world.data, camera=camera, scene_option=options)
        iio.imwrite(path, renderer.render())
    print(f"Saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="HouseKeeperAI house viewer")
    parser.add_argument("--seed", type=int, help="episode seed (random if omitted)")
    parser.add_argument("--obstacles", type=int, help="number of obstacles, 0..6 (random if omitted)")
    parser.add_argument("--screenshot", metavar="PNG", help="save an image instead of opening the viewer")
    parser.add_argument("--camera", default="overview", help="screenshot camera: overview or top")
    parser.add_argument("--duration", type=float, help="close the viewer after N seconds")
    args = parser.parse_args()

    seed = args.seed if args.seed is not None else int(np.random.default_rng().integers(10_000))
    world = HouseWorld()
    world.reset(seed=seed, num_obstacles=args.obstacles)
    print(f"Episode seed {seed}: {len(world.obstacles.active)} obstacles, person: {describe_person(world)}")

    if args.screenshot:
        save_screenshot(world, args.screenshot, args.camera)
    else:
        run_viewer(world, args.duration)


if __name__ == "__main__":
    main()
