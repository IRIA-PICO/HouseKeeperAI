"""Per-transition features: THE input of the reward model, in training and in PPO.

    features = transition_features(obs, action, info)

`obs`, `action` and `info` are exactly the arguments of AssistEnv.reward_function(obs, action, info),
so the same function is called when the clips are recorded (rollout.py) and when a learned reward
replaces the hand-written one during PPO:

    class LearnedRewardEnv(AssistEnv):
        def reward_function(self, obs, action, info):
            return reward_model.reward(transition_features(obs, action, info))

Only quantities the robot could know or measure at the decision frequency (1 Hz) are used.
Safety events (collisions, falls) are excluded by default: safety is evaluated separately and must not
dominate the preferences. Changing FEATURES or their order changes SCHEMA_VERSION.
"""

from __future__ import annotations

import numpy as np

from housekeeper.envs.actions import Action
from housekeeper.envs.assist_env import NUM_ACTIONS
from housekeeper.envs.person import PersonState

SCHEMA_VERSION = "rlhf-features-1"
N_STATES = len(PersonState)

# (name, group). Groups let a reward model mask whole families (ablations, linear baselines).
_SCALARS = [
    ("distance_to_person", "proximity"),             # m / 5, clipped to [0, 1]
    ("previous_distance_to_person", "proximity"),    # m / 5
    ("min_distance_to_person", "proximity"),         # m / 5
    ("time_in_personal_space", "proximity"),         # fraction of the decision closer than 0.8 m
    ("distance_travelled", "motion"),                # m (clipped at 2)
    ("action_changed", "behaviour_change"),
    ("blocking_person", "courtesy"),
    ("person_gave_up_walking", "courtesy"),
    ("help_requested", "help"),                      # the person is asking for help now
    ("help_waiting_time", "help"),                   # s / 60
    ("help_delivered", "help"),
    ("unwanted_offer", "help"),                      # OFFER_HELP without a request
    ("offer_out_of_reach", "help"),
    ("request_ignored", "help"),
    ("at_home", "base"),
    ("distance_to_home", "base"),                    # m / 10
    ("line_of_sight", "proximity"),
]
SAFETY_SCALARS = [
    ("new_collision", "safety"), ("collision_with_person", "safety"), ("person_fallen", "safety"),
    ("fall_waiting_time", "safety"), ("alert_raised", "safety"), ("false_alarm", "safety"),
]

ACTION_NAMES = [a.name for a in Action]
STATE_NAMES = [s.name for s in PersonState]


def feature_names(include_safety: bool = False) -> list[str]:
    names = [f"action_{n}" for n in ACTION_NAMES]
    names += [f"person_state_{n}" for n in STATE_NAMES]
    names += [n for n, _ in _SCALARS]
    if include_safety:
        names += [n for n, _ in SAFETY_SCALARS]
    return names


def feature_groups(include_safety: bool = False) -> dict[str, str]:
    groups = {f"action_{n}": "action" for n in ACTION_NAMES}
    groups.update({f"person_state_{n}": "person_state" for n in STATE_NAMES})
    groups.update(dict(_SCALARS))
    if include_safety:
        groups.update(dict(SAFETY_SCALARS))
    return groups


def _scale(name: str, value: float) -> float:
    if name in ("distance_to_person", "previous_distance_to_person", "min_distance_to_person"):
        return min(value / 5.0, 1.0)
    if name == "distance_travelled":
        return min(value, 2.0)
    if name in ("help_waiting_time", "fall_waiting_time"):
        return min(value / 60.0, 1.0)
    if name == "distance_to_home":
        return min(value / 10.0, 1.0)
    return float(value)


def transition_features(obs, action: int, info: dict, include_safety: bool = False) -> np.ndarray:
    """Feature vector of ONE decision (1 s). `obs` is accepted for the common interface and future use:
    everything needed today is already in `info`, which AssistEnv builds from the same state as obs."""
    del obs
    values = np.zeros(NUM_ACTIONS + N_STATES)
    values[int(action)] = 1.0
    values[NUM_ACTIONS + int(info["person_state"])] = 1.0
    source = dict(info)
    source["help_requested"] = info["person_asking_help"]
    scalars = _SCALARS + (SAFETY_SCALARS if include_safety else [])
    extra = [_scale(name, float(source[name])) for name, _ in scalars]
    return np.concatenate([values, extra]).astype(np.float32)
