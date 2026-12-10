"""Load a trained navigation policy as a PolicyController with the RIGHT lookahead.

A navigation model only works with the waypoint distance it was trained with: the NavEnv
policies expect 1.0 m, the DAgger / DAgger+PPO ones 0.4 m. Using 1.0 m with a 0.4 m model
silently changes its behaviour, so the lookahead travels with the model:

    models/nav/<name>/final_model.zip
    models/nav/<name>/controller.json     {"observation_dim": 24, "action_dim": 2, "lookahead": 0.4, ...}

Resolution order: explicit `lookahead` argument  >  controller.json next to the model  >
legacy default (1.0, with a warning). An explicit value that disagrees with controller.json is
allowed (diagnostics need it) but it is reported.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from stable_baselines3 import PPO

from housekeeper.envs.controllers import PolicyController

CONTROLLER_FILE = "controller.json"
LEGACY_LOOKAHEAD = PolicyController.lookahead   # 1.0: NavEnv-trained policies


def read_controller_config(model_path: str | Path) -> dict | None:
    path = Path(model_path).parent / CONTROLLER_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def resolve_lookahead(model_path: str | Path, lookahead: float | None = None) -> float:
    config = read_controller_config(model_path)
    if lookahead is not None:
        if config is not None and abs(config["lookahead"] - lookahead) > 1e-9:
            print(f"[nav-model] WARNING: lookahead {lookahead} m overrides the {config['lookahead']} m "
                  f"declared in {CONTROLLER_FILE} for {model_path}", file=sys.stderr)
        return float(lookahead)
    if config is not None:
        return float(config["lookahead"])
    print(f"[nav-model] {model_path} has no {CONTROLLER_FILE}: using the legacy lookahead "
          f"{LEGACY_LOOKAHEAD} m (pass --nav-lookahead if it was trained with another)", file=sys.stderr)
    return LEGACY_LOOKAHEAD


def load_nav_controller(model_path: str | Path, lookahead: float | None = None) -> PolicyController:
    """Deterministic PolicyController for a PPO navigation zip (24 observations, 2 actions)."""
    config = read_controller_config(model_path) or {}
    policy = PPO.load(str(model_path), device="cpu")
    expected = (config.get("observation_dim", 24), config.get("action_dim", 2))
    got = (policy.observation_space.shape[0], policy.action_space.shape[0])
    if got != expected:
        raise ValueError(f"{model_path}: expects (observation, action) = {expected}, the model has {got}")
    return PolicyController(lambda obs: policy.predict(obs, deterministic=True)[0],
                            lookahead=resolve_lookahead(model_path, lookahead))
