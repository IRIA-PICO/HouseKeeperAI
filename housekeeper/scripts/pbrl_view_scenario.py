"""Watch (or print) one assistive scenario with a chosen behaviour.

    python -m housekeeper.scripts.pbrl_view_scenario --list
    python -m housekeeper.scripts.pbrl_view_scenario --scenario rest_near_sofa_50007 --behaviour s_companion
    python -m housekeeper.scripts.pbrl_view_scenario --scenario help_far_bed_50013 --behaviour ppo_301k --text
    python -m housekeeper.scripts.pbrl_view_scenario --scenario fall_near_sofa_52000 --behaviour always_move_away --shield
    python -m housekeeper.scripts.pbrl_view_scenario --episode 51182 --behaviour models/rlhf_ppo/<run>/latest.zip

--episode SEED plays a whole 60 s episode of the full task, the same one that compare_rlhf evaluates with that seed.
Behaviours: a PPO .zip, Iria's pilot assistants (s_companion, s_space, s_still, s_follow, s_home, s_proactive, ppo_301k...) and the
test policies of pbrl/safety.py (always_wait, always_move_away, random, ignore_emergency...).
Scenarios: data/rlhf/assist_v1/scenarios.json, plus on-the-fly falls: fall_<near|mid|far>_<spot>_<seed>
(e.g. fall_near_sofa_52000), always with falls enabled.
--text prints one line per decision instead of opening the MuJoCo window. --shield / --contact add the safety shield.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from housekeeper.envs.person import PersonState
from housekeeper.pbrl.safety import SafetyShield, ShieldConfig, make_policy
from housekeeper.pbrl.scenarios import AssistScenario, build_scenario, make_env
from housekeeper.pbrl.seeds import assert_not_final_test
from housekeeper.rlhf.scenarios import load_scenarios

SUITE = Path("data/rlhf/assist_v1/scenarios.json")
NAV = "models/nav/dagger_s2_r4/final_model.zip"
BASE_PPO = "models/ppo_curriculum/ppo01/checkpoints/step_301056.zip"


def find_scenario(name: str) -> AssistScenario:
    for s in load_scenarios(SUITE):
        if s.id == name:
            return AssistScenario(s.id, s.seed, s.person_spot, s.person_state, s.robot_pose, s.num_obstacles,
                                  s.duration_s, s.tags, s.description)
    parts = name.split("_")           # fall_near_sofa_52000
    if parts[0] == "fall" and len(parts) >= 4:
        distance = {"near": 1.8, "mid": 3.0, "far": 6.0}[parts[1]]
        return build_scenario("fall", "_".join(parts[2:-1]), distance, int(parts[-1]), falls=True, duration_s=20)
    raise SystemExit(f"Unknown scenario {name!r}. Use --list.")


def find_behaviour(name: str):
    from housekeeper.rlhf.assistants import default_assistants
    assistants = {a.id: a for a in default_assistants(BASE_PPO)}
    if name in assistants:
        return assistants[name]
    policy = make_policy("ppo", name) if name.endswith(".zip") else make_policy(name, BASE_PPO)
    policy.reset = lambda seed: None
    return type("P", (), {"act": staticmethod(policy.act), "reset": staticmethod(lambda seed: None)})()


def maximize_window() -> bool:
    """Maximise the MuJoCo viewer window (Windows only; MuJoCo cannot choose the size when it opens it)."""
    try:
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        found = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def visit(hwnd, _):
            buffer = ctypes.create_unicode_buffer(256)
            user32.GetWindowTextW(hwnd, buffer, 256)
            if buffer.value.startswith("MuJoCo") and user32.IsWindowVisible(hwnd):
                found.append(hwnd)
            return True

        user32.EnumWindows(visit, 0)
        for hwnd in found:
            user32.ShowWindow(hwnd, 3)   # SW_MAXIMIZE
        return bool(found)
    except Exception:   # not Windows, or no window yet: harmless
        return False


def speed_up_playback(env, speed: float) -> None:
    """Show the simulation `speed` times faster in the window. Only the display changes, not the physics."""
    inner = env.unwrapped

    def show_frame() -> None:
        if inner._viewer is None:
            from mujoco import viewer as mujoco_viewer
            import mujoco
            inner._viewer = mujoco_viewer.launch_passive(inner.world.model, inner.world.data)
            with inner._viewer.lock():
                inner._viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
                inner._viewer.cam.distance, inner._viewer.cam.azimuth, inner._viewer.cam.elevation = 17.0, 90.0, -65.0
            inner._next_frame_time = time.perf_counter()
        if not inner._viewer.is_running():
            return
        inner._viewer.sync()
        inner._next_frame_time += 1 / 30 / speed
        delay = inner._next_frame_time - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        elif delay < -0.5:
            inner._next_frame_time = time.perf_counter()

    inner._show_frame = show_frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--scenario")
    parser.add_argument("--episode", type=int, metavar="SEED", help="a whole episode of the full task instead")
    parser.add_argument("--behaviour", default="s_still")
    parser.add_argument("--text", action="store_true", help="no window: print the decisions")
    parser.add_argument("--speed", type=float, default=1.5, help="playback speed in the window (1 = real time)")
    parser.add_argument("--windowed", action="store_true", help="do not maximise the window")
    parser.add_argument("--shield", action="store_true", help="safety shield for detectable falls")
    parser.add_argument("--contact", type=float, default=None, help="with --shield: visual-contact timeout (s)")
    args = parser.parse_args()
    if args.list or (not args.scenario and args.episode is None):
        for s in load_scenarios(SUITE):
            print(f"{s.id:38s} {s.person_state or 'natural':14s} {s.tags}")
        print("falls: fall_<near|mid|far>_<spot>_<seed>, e.g. fall_near_sofa_52000")
        return
    render_mode = None if args.text else "human"
    if args.episode is not None:
        assert_not_final_test([args.episode])
        from housekeeper.scripts.train_ppo_curriculum import STAGES, CurriculumAssistEnv, make_controller
        name, seed, duration, options = f"episode {args.episode}: full task", args.episode, 60, None
        env = CurriculumAssistEnv(stage=len(STAGES) - 1, controller=make_controller(NAV), render_mode=render_mode)
    else:
        scenario = find_scenario(args.scenario)
        name, seed = f"{scenario.id}: {scenario.description}", scenario.seed
        duration, options = scenario.duration_s, scenario.reset_options()
        env = make_env(scenario, NAV, render_mode=render_mode)
    if args.shield:
        env = SafetyShield(env, ShieldConfig(contact_timeout_s=args.contact))
    if not args.text:
        speed_up_playback(env, args.speed)
    behaviour = find_behaviour(args.behaviour)
    obs, _ = env.reset(seed=seed, options=options)
    behaviour.reset(seed)
    if not args.text and not args.windowed:
        time.sleep(0.5)   # let the window appear
        maximize_window()
    print(name)
    total = 0.0
    for t in range(duration):
        obs, reward, _, _, info = env.step(int(behaviour.act(obs)))
        total += reward
        note = " [SHIELD]" if info.get("shield_override") else ""
        print(f"{t + 1:3d}s {info['action_name']:11s}{note:9s} person={PersonState(info['person_state']).name:13s} "
              f"d={info['distance_to_person']:.2f} m  r={reward:+.2f}"
              + ("  >>> HELP DELIVERED" if info.get("help_delivered") else "")
              + ("  >>> FALL REPORTED" if info.get("alert_raised") else ""))
    print(f"return {total:+.2f}")
    viewer = getattr(env.unwrapped, "_viewer", None)
    if viewer is not None:   # keep the window open after the scenario ends, until the user closes it
        print("Scenario finished. Close the MuJoCo window to exit.")
        while viewer.is_running():
            time.sleep(0.2)
    env.close()


if __name__ == "__main__":
    main()
