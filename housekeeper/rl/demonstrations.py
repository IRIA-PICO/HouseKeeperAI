"""Expert demonstrations for Imitation Learning (Stage 3).

The expert (ExpertNavPolicy: A* + ScriptedController) drives the robot through the
curriculum levels and every transition is stored:

    obs        (N, 24)  observation BEFORE the action (the 24 NavEnv observations)
    action     (N, 2)   expert action in [-1, 1]
    reward     (N,)     NavEnv reward (original weights)
    next_obs   (N, 24)
    done       (N,)     the episode ended after this transition (success or time limit)
    terminated (N,)     ended by success (not by the time limit): needed for value targets
    episode    (N,)     episode index (to split train/validation by EPISODE, not by step)
    level      (N,)     curriculum level of the episode (5 = the final NavEnv)

plus one row per episode in `episodes` (seed, level, success, collisions, length).

The expert sees the map (A*), the student only sees the 24 observations. So the
student can copy what the expert does, but not always why.

Seeds: demonstrations use 50000 + 1000 * level + i, separate from validation
(20000-25199), calibration (30000+) and the final test set (40000+).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from housekeeper.envs.curriculum_env import CurriculumNavEnv
from housekeeper.rl.evaluation import PROJECT_ROOT, new_run_dir
from housekeeper.rl.policies import ExpertNavPolicy

DEMOS_DIR = PROJECT_ROOT / "data" / "demos"
DEMO_FIRST_SEED = 50_000
# Default mix of the 200 initial trajectories: most of them where avoiding matters
# (levels 2-4), plus the final environment with the person (level 5).
DEFAULT_EPISODES_PER_LEVEL = {1: 20, 2: 50, 3: 50, 4: 40, 5: 40}


def demo_seed(level: int, index: int) -> int:
    return DEMO_FIRST_SEED + 1000 * level + index


def collect(episodes_per_level: dict[int, int], include_person: bool = True,
            verbose: bool = True) -> tuple[dict[str, np.ndarray], list[dict], float]:
    """Run the expert. Returns (transitions, episode rows, wall-clock seconds)."""
    env = CurriculumNavEnv(include_person=include_person)
    expert = ExpertNavPolicy()
    keys = ("obs", "action", "reward", "next_obs", "done", "terminated", "episode", "level")
    buffers: dict[str, list] = {key: [] for key in keys}
    episodes: list[dict] = []
    start = time.perf_counter()
    for level, count in sorted(episodes_per_level.items()):
        env.set_level(level)
        for index in range(count):
            seed = demo_seed(level, index)
            obs, info = env.reset(seed=seed)
            expert.reset(env, seed=seed)
            episode_id, done = len(episodes), False
            while not done:
                action = expert.act(obs, env)
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                for key, value in zip(keys, (obs, action, reward, next_obs, done, terminated,
                                             episode_id, level)):
                    buffers[key].append(value)
                obs = next_obs
            episodes.append({"episode": episode_id, "seed": seed, "level": level,
                             "success": bool(info["is_success"]), "collisions": int(info["collisions"]),
                             "length": int(info["steps"])})
        if verbose:
            rows = [e for e in episodes if e["level"] == level]
            print(f"level {level}: {len(rows)} episodes, "
                  f"success {np.mean([e['success'] for e in rows]):.0%}, "
                  f"collision-free {np.mean([e['collisions'] == 0 for e in rows]):.0%}, "
                  f"{sum(e['length'] for e in rows)} transitions")
    env.close()
    transitions = {
        "obs": np.asarray(buffers["obs"], dtype=np.float32),
        "action": np.asarray(buffers["action"], dtype=np.float32),
        "reward": np.asarray(buffers["reward"], dtype=np.float32),
        "next_obs": np.asarray(buffers["next_obs"], dtype=np.float32),
        "done": np.asarray(buffers["done"], dtype=bool),
        "terminated": np.asarray(buffers["terminated"], dtype=bool),
        "episode": np.asarray(buffers["episode"], dtype=np.int32),
        "level": np.asarray(buffers["level"], dtype=np.int8),
    }
    return transitions, episodes, time.perf_counter() - start


def save(name: str, transitions: dict, episodes: list[dict], meta: dict, root: Path = DEMOS_DIR) -> Path:
    """data/demos/<name>_<date>/ with transitions.npz, episodes.json and meta.json."""
    folder = new_run_dir("", name, root=Path(root))
    np.savez_compressed(folder / "transitions.npz", **transitions)
    (folder / "episodes.json").write_text(json.dumps(episodes, indent=1), encoding="utf-8")
    (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return folder


def load(folder: str | Path) -> tuple[dict[str, np.ndarray], list[dict], dict]:
    folder = Path(folder)
    with np.load(folder / "transitions.npz") as data:
        transitions = {key: data[key] for key in data.files}
    episodes = json.loads((folder / "episodes.json").read_text(encoding="utf-8"))
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    return transitions, episodes, meta


def clean_episode_mask(transitions: dict, episodes: list[dict]) -> np.ndarray:
    """Transitions of the episodes where the expert succeeded without touching anything."""
    good = {e["episode"] for e in episodes if e["success"] and e["collisions"] == 0}
    return np.isin(transitions["episode"], sorted(good))
