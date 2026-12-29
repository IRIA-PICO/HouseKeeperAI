r"""Replay a collision found by diagnose_assist, next to the ScriptedController doing the same orders.

For a case "<label>:<episode>" (for example curr_s3:15) it
  1. loads the high-level actions Lucia's PPO chose in that episode (episodes.json),
  2. replays the SAME seed with the SAME actions using the learned controller and then the
     ScriptedController: the person and the obstacles are identical, the high-level orders too,
     only the low-level driving differs,
  3. renders a top-down view that follows each robot, with the LiDAR rays and a green marker on the
     waypoint the controller is given, and writes
        sheet.png   rows: learned / scripted, columns: before the first collision ... the collision
        anim.gif    both side by side, 10 frames per simulated second
        info.txt    what happened in each replay

Nothing of AssistEnv or of the high-level scripts is modified. Usage (from the HouseKeeperAI folder):
    python -m housekeeper.scripts.render_assist_cases --case curr_s3:15 --case curr_s3:37
    python -m housekeeper.scripts.render_assist_cases --watch curr_s3:15            # MuJoCo window, learned controller
    python -m housekeeper.scripts.render_assist_cases --watch curr_s3:15 --scripted  # the same, ScriptedController
Results in results/diagnostics/cases/<label>_ep<episode>/.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from housekeeper.envs.actions import Action
from housekeeper.rl.evaluation import PROJECT_ROOT
from housekeeper.scripts.diagnose_assist import RecordingController, TunedController
from housekeeper.scripts.train_ppo_curriculum import STAGES, CurriculumAssistEnv, make_controller

SIZE = 400                 # pixels of each frame
VIEW_DISTANCE = 4.5        # m between the camera and the robot
BEFORE, AFTER = 3.0, 1.5   # s of video around the first collision
SHEET_OFFSETS = (-2.0, -1.0, -0.4, 0.0)   # s relative to the first collision


def find_diagnosis(label: str) -> Path:
    folders = sorted(glob.glob(str(PROJECT_ROOT / "results" / "diagnostics" / f"assist_{label}_2*")))
    if not folders:
        raise SystemExit(f"No diagnosis for {label!r}: run diagnose_assist --label {label} first.")
    return Path(folders[-1])


def load_case(spec: str) -> dict:
    label, episode = spec.split(":")
    folder = find_diagnosis(label)
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    episodes = json.loads((folder / "episodes.json").read_text(encoding="utf-8"))
    row = next(e for e in episodes if e["episode"] == int(episode))
    with open(folder / "collisions.csv", newline="", encoding="utf-8") as file:
        hits = [r for r in csv.DictReader(file) if int(r["episode"]) == int(episode)]
    if not hits:
        raise SystemExit(f"{label}: episode {episode} has no collision")
    return {"label": label, "episode": int(episode), "seed": row["seed"], "actions": row["actions"],
            "nav_model": summary["nav_model"], "hits": hits}


def make_env(nav_model: str | None, render_mode: str | None = None, tuned: tuple | None = None):
    inner = make_controller(nav_model)
    if tuned is not None and nav_model is not None:   # (lookahead, angle_gate): DIAGNOSTIC wrapper
        inner = TunedController(inner, *tuned)
    controller = RecordingController(inner)
    env = CurriculumAssistEnv(stage=len(STAGES) - 1, controller=controller, render_mode=render_mode)
    return env, controller


class Camera:
    """Top-down camera that follows the robot, LiDAR rays visible, size SIZE x SIZE."""

    def __init__(self, env):
        self.env = env
        self.renderer = mujoco.Renderer(env.world.model, height=SIZE, width=SIZE)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.distance, self.camera.azimuth, self.camera.elevation = VIEW_DISTANCE, 90.0, -89.0
        self.options = mujoco.MjvOption()
        self.options.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 1
        self.marker = env.world.model.body("goal_marker").mocapid[0]

    def frame(self, waypoint, lines: list[str], hit: bool) -> np.ndarray:
        world = self.env.world
        x, y, _ = world.robot.true_pose()
        world.data.mocap_pos[self.marker] = (waypoint[0], waypoint[1], 0.0) if waypoint else (0.0, 0.0, -5.0)
        mujoco.mj_kinematics(world.model, world.data)   # only moves the marker: it never collides
        self.camera.lookat[:] = (x, y, 0.0)
        self.renderer.update_scene(world.data, camera=self.camera, scene_option=self.options)
        image = Image.fromarray(self.renderer.render())
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, SIZE, 14 * len(lines) + 4), fill=(0, 0, 0))
        for i, line in enumerate(lines):
            draw.text((4, 2 + 14 * i), line, fill=(255, 255, 255))
        if hit:
            draw.rectangle((0, 0, SIZE - 1, SIZE - 1), outline=(255, 0, 0), width=6)
            draw.text((SIZE - 58, SIZE - 18), "COLLISION", fill=(255, 60, 60))
        return np.asarray(image)

    def close(self):
        self.renderer.close()


def replay(case: dict, nav_model: str | None, name: str, t_start: float, t_end: float,
           tuned: tuple | None = None) -> dict:
    """Replay the episode with the given controller; frames of [t_start, t_end] seconds."""
    env, controller = make_env(nav_model, tuned=tuned)
    camera = Camera(env)
    frames: list[tuple[float, np.ndarray]] = []
    state = {"collisions": 0, "hit_times": [], "action": "", "decision": 0}

    def on_tick():
        world = env.world
        driving = driving_now(controller)
        waypoint = controller.waypoint if driving else None
        new_hit = env._collisions > state["collisions"]
        if new_hit:
            state["hit_times"].append(world.time)
        state["collisions"] = env._collisions
        if t_start <= world.time <= t_end:
            v, w = world.robot.read_odometry()
            lines = [f"{name}   t = {world.time:5.1f} s   {state['action']}",
                     f"v {v:+.2f} m/s   w {w:+.2f} rad/s   collisions so far: {env._collisions}"]
            if waypoint is not None:
                x, y, yaw = world.robot.true_pose()
                lines.append(f"waypoint at {np.hypot(waypoint[0] - x, waypoint[1] - y):.2f} m")
            else:
                lines.append("no driving (waiting / turning to face)")
            frames.append((world.time, camera.frame(waypoint, lines, new_hit)))

    env.frame_hook = on_tick
    env.reset(seed=case["seed"])
    for action in case["actions"]:
        if env.world.time > t_end:
            break
        state["action"] = Action(action).name
        state["decision"] += 1
        env.step(action)
    env.close()
    camera.close()
    return {"frames": frames, "hit_times": state["hit_times"], "collisions": state["collisions"]}


def driving_now(controller) -> bool:
    """True if the controller was called since the last check: its waypoint is then current."""
    previous, controller._seen_calls = getattr(controller, "_seen_calls", -1), controller.calls
    return controller.calls != previous


def nearest(frames: list[tuple[float, np.ndarray]], time: float) -> np.ndarray:
    return min(frames, key=lambda item: abs(item[0] - time))[1]


def make_case(spec: str, out_root: Path, tuned: tuple | None = None) -> Path:
    case = load_case(spec)
    first_hit = float(case["hits"][0]["t"]) + 0.1
    t_start, t_end = first_hit - BEFORE - 0.5, first_hit + AFTER + 0.5
    learned = replay(case, case["nav_model"], case["label"], t_start, t_end)
    scripted = replay(case, None, "ScriptedController", t_start, t_end)
    fixed = None
    if tuned is not None:
        fixed = replay(case, case["nav_model"], f"{case['label']} + lookahead {tuned[0]} + angle gate",
                       t_start, t_end, tuned)
    # The replay must reproduce the original collision, otherwise the comparison means nothing.
    t0 = learned["hit_times"][0] if learned["hit_times"] else first_hit
    folder = out_root / f"{case['label']}_ep{case['episode']}{'_fix' if tuned else ''}"
    folder.mkdir(parents=True, exist_ok=True)

    rows = []
    for result in (learned, fixed, scripted) if fixed else (learned, scripted):
        rows.append(np.concatenate([nearest(result["frames"], t0 + offset) for offset in SHEET_OFFSETS], axis=1))
    Image.fromarray(np.concatenate(rows, axis=0)).save(folder / "sheet.png")

    times = sorted({round(t, 1) for t, _ in learned["frames"] if t0 - BEFORE <= t <= t0 + AFTER})
    shown = [r for r in (learned, fixed, scripted) if r]
    movie = [np.concatenate([nearest(r["frames"], t) for r in shown], axis=1) for t in times]
    imageio.mimsave(folder / "anim.gif", movie, duration=0.1, loop=0)

    hit = case["hits"][0]
    lines = [f"case {case['label']} episode {case['episode']} (seed {case['seed']})",
             f"first collision (original run): t = {first_hit:.1f} s, {hit['category']} ({hit['body']}), "
             f"side {hit['side']}, action {hit['action']}, zone {hit['zone']}",
             f"  v = {float(hit['v']):+.2f} m/s, w = {float(hit['w']):+.2f} rad/s, "
             f"waypoint {float(hit.get('waypoint_distance') or 0):.2f} m at {float(hit.get('waypoint_bearing_deg') or 0):+.0f} deg, "
             f"corner ahead {float(hit.get('path_turn_deg') or 0):.0f} deg",
             f"original run collisions in this episode: {len(case['hits'])}",
             f"replay {case['label']}: collisions up to the end of the clip {learned['collisions']} "
             f"(first at t = {t0:.1f} s; {'reproduced' if learned['hit_times'] else 'NOT reproduced'})",
             f"replay ScriptedController, same orders: collisions {scripted['collisions']}"]
    if fixed:
        lines.append(f"replay with lookahead {tuned[0]} + angle gate (diagnostic, not learned): "
                     f"collisions {fixed['collisions']}")
    (folder / "info.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), f"\n -> {folder}")
    return folder


def make_rounds_case(run_dir: str, episode: int, out_root: Path, lookahead: float = 0.4) -> Path:
    """Evolution of a DAgger run: the same episode (same seed, same high-level orders) driven by the model
    of every round and by the ScriptedController. The orders come from the evaluation of round 0."""
    run_dir = Path(run_dir)
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    base = Path(metrics[0]["eval_folder"])
    episodes = json.loads((base / "episodes.json").read_text(encoding="utf-8"))
    row = next(e for e in episodes if e["episode"] == episode)
    with open(base / "collisions.csv", newline="", encoding="utf-8") as file:
        hits = [r for r in csv.DictReader(file) if int(r["episode"]) == episode]
    if not hits:
        raise SystemExit(f"episode {episode}: round 0 had no collision; pick one from {base / 'collisions.csv'}")
    case = {"seed": row["seed"], "actions": row["actions"]}
    first_hit = float(hits[0]["t"]) + 0.1
    t_start, t_end = first_hit - BEFORE - 0.5, first_hit + AFTER + 0.5
    results = [(f"round {m['round']}", replay(case, m["model"], f"round {m['round']}", t_start, t_end,
                                              (lookahead, False))) for m in metrics]
    results.append(("scripted", replay(case, None, "ScriptedController", t_start, t_end)))
    folder = out_root / f"{run_dir.name}_ep{episode}_rounds"
    folder.mkdir(parents=True, exist_ok=True)
    rows = [np.concatenate([nearest(r["frames"], first_hit + o) for o in SHEET_OFFSETS], axis=1) for _, r in results]
    Image.fromarray(np.concatenate(rows, axis=0)).save(folder / "sheet.png")
    times = sorted({round(t, 1) for t, _ in results[0][1]["frames"] if first_hit - BEFORE <= t <= first_hit + AFTER})
    imageio.mimsave(folder / "anim.gif", [np.concatenate([nearest(r["frames"], t) for _, r in results], axis=1)
                                          for t in times], duration=0.1, loop=0)
    lines = [f"{name}: collisions up to the end of the clip {r['collisions']}" for name, r in results]
    (folder / "info.txt").write_text(f"episode {episode} (seed {row['seed']}), first collision of round 0 at "
                                     f"t = {first_hit:.1f} s" + chr(10) + chr(10).join(lines), encoding="utf-8")
    print(chr(10).join(lines), f"{chr(10)} -> {folder}")
    return folder


def watch(spec: str, scripted: bool, model: str | None = None, lookahead: float | None = None) -> None:
    """Replay the episode in the MuJoCo window (real time), with the learned or the scripted controller."""
    case = load_case(spec)
    nav_model = None if scripted else (model or case["nav_model"])
    env, controller = make_env(nav_model, render_mode="human",
                               tuned=(lookahead, False) if lookahead is not None and not scripted else None)
    marker = env.world.model.body("goal_marker").mocapid[0]
    state = {"lidar_on": False}

    def on_tick():
        waypoint = controller.waypoint if driving_now(controller) else None
        env.world.data.mocap_pos[marker] = (waypoint[0], waypoint[1], 0.0) if waypoint else (0.0, 0.0, -5.0)
        if env._viewer is not None and not state["lidar_on"]:
            with env._viewer.lock():
                env._viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 1
            state["lidar_on"] = True

    env.frame_hook = on_tick
    env.reset(seed=case["seed"])
    who = "ScriptedController" if scripted else case["label"]
    print(f"{who}, episode {case['episode']} (seed {case['seed']}); first collision of the original run "
          f"at t = {float(case['hits'][0]['t']):.1f} s. Close the window to stop.")
    for action in case["actions"]:
        _, _, _, _, info = env.step(action)
        if env._viewer is not None and not env._viewer.is_running():
            break
    print(f"collisions in this replay: {env._collisions}")
    env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", action="append", default=[], help="<label>:<episode>, repeatable")
    parser.add_argument("--watch", help="<label>:<episode>: play it in a MuJoCo window")
    parser.add_argument("--rounds", help="DAgger run folder: show the same episode driven by every round's model")
    parser.add_argument("--episode", type=int, help="with --rounds: the episode (of round 0's evaluation)")
    parser.add_argument("--model", help="with --watch: another model .zip (e.g. runs/<dagger>/round_03/model.zip)")
    parser.add_argument("--lookahead", type=float, help="with --watch --model: lookahead of the controller")
    parser.add_argument("--fix", action="store_true",
                        help="add a middle row: the same network with lookahead 0.7 + angle gate (diagnostic)")
    parser.add_argument("--scripted", action="store_true", help="with --watch: use the ScriptedController")
    args = parser.parse_args()
    if args.rounds:
        make_rounds_case(args.rounds, args.episode, PROJECT_ROOT / "results" / "diagnostics" / "cases")
        return
    if args.watch:
        watch(args.watch, args.scripted, args.model, args.lookahead)
        return
    if not args.case:
        parser.error("give --case <label>:<episode> (or --watch)")
    out_root = PROJECT_ROOT / "results" / "diagnostics" / "cases"
    for spec in args.case:
        make_case(spec, out_root, (0.7, True) if args.fix else None)


if __name__ == "__main__":
    main()
