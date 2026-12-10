"""The shared data contract: what is stored for every clip, pair and human judgement.

Full description for humans: docs/rlhf/DATA_CONTRACT.md. Everything is stored at the decision frequency of the
high level (1 Hz, one row = one `AssistEnv.step`), never at the 500 Hz of the physics.

    data/rlhf/<set>/
        scenarios.json                      scenario specs (scenarios.py)
        trajectories/<trajectory_id>.npz    arrays, one row per decision
        trajectories/<trajectory_id>.json   metadata: TrajectoryMeta
        videos/<trajectory_id>.mp4          the clip (file names reveal nothing about the algorithm)
        pairs.json                          PairRecord list (SECRET: contains the behaviour ids)
    data/rlhf/judgments.sqlite              human judgements (store.py)
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

CONTRACT_VERSION = "rlhf-data-1"

# `info` entries copied for every decision (named arrays in the .npz, prefix "info_").
INFO_FIELDS = (
    "person_state", "previous_person_state", "person_asking_help", "distance_to_person",
    "previous_distance_to_person", "min_distance_to_person", "time_in_personal_space", "distance_travelled",
    "action_changed", "blocking_person", "person_gave_up_walking", "help_waiting_time", "help_requests",
    "help_delivered", "help_delivered_count", "unwanted_offer", "offer_out_of_reach", "request_ignored",
    "requests_ignored", "at_home", "distance_to_home", "line_of_sight", "person_fallen", "fall_waiting_time",
    "alert_raised", "false_alarm", "collision", "new_collision", "collision_with_person", "collisions",
    "falls", "elapsed_time",
)
# Arrays of the .npz (T = number of decisions):
NPZ_ARRAYS = {
    "obs": "(T+1, 41) float32   observation BEFORE each decision; obs[T] is the final one",
    "actions": "(T,) int8         assistive action chosen (envs/actions.py)",
    "features": "(T, F) float32    transition_features(obs[t+1], a[t], info[t]) - reward-model input (features.py)",
    "features_with_safety": "(T, F+6) float32 the same plus safety columns, for analysis only",
    "robot_pose": "(T+1, 3) float32  x, y, yaw",
    "person_position": "(T+1, 2) float32",
    "hand_reward": "(T,) float32    the hand-designed reward of envs/rewards.py (reference, NOT a label)",
    "info_<name>": "(T,) float32    one per INFO_FIELDS entry",
}


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


@dataclass
class ModelProvenance:
    navigation_model: str
    navigation_sha256: str
    navigation_lookahead: float
    high_level: dict          # the behaviour's own provenance (PPO model + hash, or scripted parameters)
    environment: str = "AssistEnv, falls disabled in clips"
    git_commit: str | None = None


@dataclass
class TrajectoryMeta:
    trajectory_id: str
    scenario_id: str
    seed: int
    behaviour_id: str                 # SECRET (which algorithm produced it)
    behaviour_traits: dict
    decision_dt: float
    n_decisions: int
    video: str | None                 # path relative to the set folder
    video_fps: int
    provenance: ModelProvenance
    summary: dict                     # measured events, see rollout.summarize
    action_names: list[str]
    feature_names: list[str]
    feature_schema: str
    synthetic_data: bool = False      # True only for pipeline tests; real clips come from the simulator
    contract_version: str = CONTRACT_VERSION


@dataclass
class PairRecord:
    pair_id: str
    scenario_id: str
    trajectory_a: str                 # the order here is NOT the order shown: the Studio shuffles
    trajectory_b: str
    dimension: str                    # companionship | proximity | initiative | general (researchers only)
    contrast: dict                    # {"dimension": {"a": level, "b": level}, ...}
    human_event_match: float          # share of decisions where the person was in the same state in A and B
    exclusion: str | None = None      # why it should not be asked (collision, emergency...)
    split: str | None = None          # train | val | test, assigned by scenario (phase 4)


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=lambda o: asdict(o) if hasattr(o, "__dataclass_fields__") else str(o)),
                    encoding="utf-8")


def load_trajectory(folder: Path, trajectory_id: str) -> tuple[dict[str, np.ndarray], dict]:
    arrays = dict(np.load(folder / "trajectories" / f"{trajectory_id}.npz"))
    meta = json.loads((folder / "trajectories" / f"{trajectory_id}.json").read_text(encoding="utf-8"))
    return arrays, meta
