"""Composed reward for RLHF:   R_total = R_safety + R_task + lambda * R_preference      (Phase 4)

Where each hand-written term of envs/rewards.py goes
----------------------------------------------------
    R_safety      fall_reported, fall_waiting, fall_ignored, false_alarm, person_collision, new_collision,
                  personal_space_floor  (the part of too_close below 0.6 m: touching distance)
    R_task        help_delivered, help_waiting, request_ignored, blocking (not obstructing the walking person)
    R_preference  comfort, too_far, too_close_soft (0.6-0.85 m), unwanted_offer, action_change
                  = the terms that encode HOW the robot should behave (distance, company, comfort, interruptions,
                  style). Everything a person could reasonably disagree about.

    The three groups partition envs/rewards.py: with source="manual" and lam=1 the total is EXACTLY the original
    reward (tested). So this module changes nothing until a learned reward is switched on.

R_preference has three sources (RewardConfig.source):
    "none"     no preference term (control: safety + task only)
    "manual"   the hand-written preference terms, optionally with the weights of a profile
               (= "PPO personalised with manual rewards", the Phase 6 baseline)
    "learned"  a frozen reward model of human preferences REPLACES the manual preference terms
Never both at once: that would reward the same behaviour twice.

Four mechanisms against paying twice or paying for the wrong thing
    1. partition: in "learned" mode the manual preference terms are zero.
    2. feature mask: the reward model's input still has columns for events that R_task / R_safety already pay
       (help_delivered, request_ignored, help_waiting_time, blocking_person, person_gave_up_walking). They are set to 0
       before the model sees them, so it can only judge style. (Proposal for Iria: train the model without them.)
    3. gate: R_preference = 0 while the person is fallen and when the action is ALERT. The clips never contained
       falls, so the model has no data there; its output would be extrapolation, and in an emergency only R_safety counts.
    4. scale: the raw model output has an arbitrary scale (a Bradley-Terry logit). It is standardised on reference
       behaviours, clipped, and rescaled so that lam=1 means "as strong, per step, as the manual preference terms".

The reward model stays frozen: it is a numpy forward pass over read-only arrays; nothing in PPO can change it.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import gymnasium as gym
import numpy as np

from housekeeper.envs.actions import Action
from housekeeper.envs.person import PersonState
from housekeeper.envs.rewards import CONTACT_DISTANCE, AssistRewardWeights, assist_reward_terms
from housekeeper.rlhf.features import SCHEMA_VERSION, feature_names, transition_features

# --------------------------------------------------------------------------- #
#  1. Which hand-written term belongs to which component
# --------------------------------------------------------------------------- #
SAFETY_TERMS = ("fall_reported", "fall_waiting", "fall_ignored", "false_alarm", "person_collision",
                "new_collision", "personal_space_floor")
TASK_TERMS = ("help_delivered", "help_waiting", "request_ignored", "blocking")
PREFERENCE_TERMS = ("comfort", "too_far", "too_close_soft", "unwanted_offer", "action_change")
PERSONAL_SPACE_FLOOR = 0.6   # m between centres; below this the robot is practically touching (contact at 0.47)

# Features of the reward model that duplicate events already paid by R_task / R_safety.
OBLIGATION_FEATURES = ("help_delivered", "request_ignored", "help_waiting_time", "blocking_person",
                       "person_gave_up_walking")

# Illustrative manual profiles (weights of the PREFERENCE terms only). To be validated with the human data.
MANUAL_PROFILES: dict[str, AssistRewardWeights] = {
    "default": AssistRewardWeights(),
    "independent": AssistRewardWeights(comfort_min=1.3, comfort_max=3.0, comfort_bonus=0.1, too_far=-0.02,
                                       too_far_limit=-0.05, unwanted_offer=-2.0),
    "companion": AssistRewardWeights(comfort_min=1.0, comfort_max=1.8, comfort_bonus=0.2, too_far=-0.15,
                                     too_far_limit=-0.5, unwanted_offer=-0.3),
}


def personal_space_floor(min_distance: float, weight: float) -> float:
    """Quadratic penalty from 0.6 m down to contact (0.47 m); 0 above 0.6 m."""
    depth = min(1.0, max(0.0, (PERSONAL_SPACE_FLOOR - min_distance) / (PERSONAL_SPACE_FLOOR - CONTACT_DISTANCE)))
    return weight * depth ** 2


def hand_components(info, action: int, weights: AssistRewardWeights,
                    preference_weights: AssistRewardWeights | None = None) -> dict[str, dict[str, float]]:
    """The hand-written reward split in safety / task / preference. Sum of all values == envs/rewards.py (default).

    `preference_weights` (a profile) replaces the weights ONLY for the preference terms.
    """
    base = assist_reward_terms(info, action, weights)
    pref_source = base if preference_weights is None else assist_reward_terms(info, action, preference_weights)
    # too_close is split: the touching zone belongs to safety, the rest is a matter of taste.
    floor_total = base["too_close"]
    floor = max(floor_total, personal_space_floor(info["min_distance_to_person"], weights.too_close))
    soft = pref_source["too_close"] - floor if preference_weights is not None else floor_total - floor
    base = {**base, "personal_space_floor": floor}
    pref = {**pref_source, "too_close_soft": min(0.0, soft)}
    groups = {"safety": {k: base[k] for k in SAFETY_TERMS},
              "task": {k: base[k] for k in TASK_TERMS},
              "preference": {k: pref[k] for k in PREFERENCE_TERMS}}
    return groups


# --------------------------------------------------------------------------- #
#  2. Reward model interface (frozen)
# --------------------------------------------------------------------------- #
@runtime_checkable
class RewardModel(Protocol):
    feature_schema: str
    feature_names: list[str]
    is_mock: bool

    def reward(self, features: np.ndarray) -> float: ...


def _freeze(a: np.ndarray) -> np.ndarray:
    a = np.array(a, dtype=np.float64)
    a.setflags(write=False)
    return a


class NumpyRewardModel:
    """Linear (one layer) or MLP reward model evaluated with numpy. Read-only weights => cannot be trained by accident.

    layers: list of (W, b); activation between layers, none after the last. The output is a scalar.
    """

    def __init__(self, layers, names, activation="tanh", is_mock=False, schema=SCHEMA_VERSION, info=None,
                 input_mean=None, input_std=None):
        self.layers = [(_freeze(w), _freeze(b)) for w, b in layers]
        self.feature_names, self.feature_schema, self.is_mock = list(names), schema, is_mock
        self.activation, self.info = activation, info or {}
        self.input_mean = None if input_mean is None else _freeze(input_mean)
        self.input_std = None if input_std is None else _freeze(input_std)
        if self.layers[0][0].shape[0] != len(self.feature_names):
            raise ValueError("first layer does not match the number of features")

    def reward(self, features: np.ndarray) -> float:
        x = np.asarray(features, dtype=np.float64)
        if self.input_mean is not None:
            x = (x - self.input_mean) / np.maximum(self.input_std, 1e-8)
        for i, (w, b) in enumerate(self.layers):
            x = x @ w + b
            if i < len(self.layers) - 1:
                x = np.tanh(x) if self.activation == "tanh" else np.maximum(x, 0.0)
        return float(np.ravel(x)[0])


class MockRewardModel(NumpyRewardModel):
    """A hand-set linear model per profile. ONLY to check the integration: it is not learned from people,
    and nothing trained against it is a RLHF result."""

    _WEIGHTS = {
        "companion": {"distance_to_person": -1.5, "min_distance_to_person": -0.5, "action_APPROACH": 0.3,
                      "action_FOLLOW": 0.4, "action_MOVE_AWAY": -0.6, "action_RETURN_HOME": -0.5,
                      "action_changed": -0.1, "unwanted_offer": -0.2},
        "independent": {"distance_to_person": 0.8, "time_in_personal_space": -1.0, "action_WAIT": 0.2,
                        "action_MOVE_AWAY": 0.2, "action_APPROACH": -0.3, "action_FOLLOW": -0.2,
                        "unwanted_offer": -1.0, "action_changed": -0.1},
    }

    def __init__(self, profile: str):
        names = feature_names()
        w = np.zeros((len(names), 1))
        for name, value in self._WEIGHTS[profile].items():
            w[names.index(name), 0] = value
        super().__init__([(w, np.zeros(1))], names, is_mock=True, info={"profile": profile, "kind": "mock"})


def load_reward_model(folder: str | Path) -> NumpyRewardModel:
    """Folder format PROPOSED to Iria (docs/rlhf/FASE4_recompensa_compuesta.md):

        config.json   {"kind": "linear"|"mlp", "feature_schema": "rlhf-features-1", "feature_names": [...],
                       "activation": "tanh"|"relu", "is_mock": false, "profile": "...", "trained_on": "..."}
        weights.npz   linear: w (F,) or (F,1), b (); mlp: W0, b0, W1, b1, ... (last layer -> 1 output)
                      optional: input_mean, input_std (F,)
    Fails if the feature schema or the feature names differ from the ones the environment produces.
    """
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    names = config["feature_names"]
    if config["feature_schema"] != SCHEMA_VERSION or names != feature_names():
        raise ValueError(f"{folder}: reward model trained with {config['feature_schema']}, features differ from "
                         f"the environment's ({SCHEMA_VERSION}). Retrain or convert.")
    arrays = np.load(folder / "weights.npz")
    if config["kind"] == "linear":
        layers = [(np.reshape(arrays["w"], (len(names), 1)), np.reshape(arrays["b"], (1,)))]
    else:
        layers, i = [], 0
        while f"W{i}" in arrays:
            layers.append((arrays[f"W{i}"], arrays[f"b{i}"]))
            i += 1
    return NumpyRewardModel(layers, names, config.get("activation", "tanh"), bool(config.get("is_mock", False)),
                            info=config, input_mean=arrays["input_mean"] if "input_mean" in arrays else None,
                            input_std=arrays["input_std"] if "input_std" in arrays else None)


def save_reward_model(model: NumpyRewardModel, folder: str | Path, **extra) -> None:
    """Writes the proposed folder format (used by the tests and by the mock models)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    kind = "linear" if len(model.layers) == 1 else "mlp"
    config = {**model.info, "kind": kind, "feature_schema": model.feature_schema, "feature_names": model.feature_names,
              "activation": model.activation, "is_mock": model.is_mock, **extra}
    (folder / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    arrays = {}
    if kind == "linear":
        arrays = {"w": model.layers[0][0], "b": model.layers[0][1]}
    else:
        for i, (w, b) in enumerate(model.layers):
            arrays[f"W{i}"], arrays[f"b{i}"] = w, b
    if model.input_mean is not None:
        arrays["input_mean"], arrays["input_std"] = model.input_mean, model.input_std
    np.savez(folder / "weights.npz", **arrays)


# --------------------------------------------------------------------------- #
#  3. Normalisation of the learned reward
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Normalizer:
    """z = clip((raw - mean) / std, -clip, +clip);  R = scale * z.

    mean, std   of the raw model output on reference behaviours (calibrate_normalizer)
    clip        in standard deviations: a few extrapolated outliers cannot dominate the return
    scale       per-step reward units that z=1 is worth. Calibrated so that the std of R equals the std of the
                manual preference terms it replaces: lam=1 then means 'same strength as the manual terms'.
    """
    mean: float = 0.0
    std: float = 1.0
    clip: float = 3.0
    scale: float = 1.0

    def __call__(self, raw: float) -> float:
        return self.scale * float(np.clip((raw - self.mean) / max(self.std, 1e-8), -self.clip, self.clip))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> "Normalizer":
        return Normalizer(**json.loads(Path(path).read_text(encoding="utf-8")))


def calibrate_normalizer(raw_scores: np.ndarray, hand_preference: np.ndarray, clip: float = 3.0) -> Normalizer:
    """raw_scores: model output on reference transitions (NOT gated ones); hand_preference: the manual preference
    reward on the same transitions. Both 1-D, same length."""
    raw = np.asarray(raw_scores, float)
    target = float(np.std(hand_preference))
    return Normalizer(mean=float(raw.mean()), std=float(raw.std()), clip=clip, scale=target if target > 0 else 1.0)


# --------------------------------------------------------------------------- #
#  4. The composed reward
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RewardConfig:
    source: str = "manual"                        # none | manual | learned
    lam: float = 1.0
    manual_profile: str = "default"               # profile of the manual preference weights ("manual" source)
    reward_model: str | None = None               # folder (source="learned")
    normalizer: str | None = None                 # json; default <reward_model>/normalizer.json
    mask_features: tuple[str, ...] = OBLIGATION_FEATURES
    gate_fallen: bool = True
    gate_alert: bool = True
    weights: AssistRewardWeights = field(default_factory=AssistRewardWeights)

    def __post_init__(self):
        if self.source not in ("none", "manual", "learned"):
            raise ValueError("source must be none | manual | learned")
        if self.source == "learned" and not self.reward_model:
            raise ValueError("source='learned' needs reward_model")


class ComposedReward:
    """Callable: (obs, action, info) -> dict with safety, task, preference, total (+ raw model score, gate).

    A model object can be passed directly (tests, mocks); otherwise it is loaded from config.reward_model.
    """

    def __init__(self, config: RewardConfig, model: RewardModel | None = None, normalizer: Normalizer | None = None):
        self.config = config
        self.model = model
        self.normalizer = normalizer
        if config.source == "learned":
            self.model = model or load_reward_model(config.reward_model)
            if self.model.feature_names != feature_names():
                raise ValueError("reward model features differ from the environment's")
            if normalizer is None:
                path = Path(config.normalizer or Path(config.reward_model) / "normalizer.json")
                if not path.exists():
                    raise FileNotFoundError(f"{path}: calibrate the normaliser first (pbrl_check_reward.py)")
                self.normalizer = Normalizer.load(path)
        self._mask = np.array([n in set(config.mask_features) for n in feature_names()])
        self.is_mock = bool(getattr(self.model, "is_mock", False))

    def gate(self, action: int, info) -> float:
        c = self.config
        if c.gate_fallen and info["person_state"] == int(PersonState.FALLEN):
            return 0.0
        if c.gate_alert and int(action) == int(Action.ALERT):
            return 0.0
        return 1.0

    def model_input(self, obs, action: int, info) -> np.ndarray:
        features = transition_features(obs, action, info).astype(np.float64)
        features[self._mask] = 0.0
        return features

    def __call__(self, obs, action: int, info) -> dict:
        c = self.config
        manual = c.source == "manual"
        profile = MANUAL_PROFILES[c.manual_profile] if manual else None
        parts = hand_components(info, action, c.weights, profile)
        safety, task = sum(parts["safety"].values()), sum(parts["task"].values())
        gate, raw, terms = 1.0, 0.0, {}
        if c.source == "none":
            preference = 0.0
        elif manual:
            terms = parts["preference"]
            preference = c.lam * sum(terms.values())
        else:
            gate = self.gate(action, info)
            if gate:
                raw = self.model.reward(self.model_input(obs, action, info))
                preference = c.lam * self.normalizer(raw)
            else:
                preference = 0.0
        return {"safety": float(safety), "task": float(task), "preference": float(preference),
                "total": float(safety + task + preference), "preference_raw": float(raw), "gate": gate,
                "terms": {**{f"safety/{k}": v for k, v in parts["safety"].items()},
                          **{f"task/{k}": v for k, v in parts["task"].items()},
                          **{f"preference/{k}": c.lam * v for k, v in terms.items()}}}


COMPOSED_INFO_KEYWORDS = ("episode_reward_safety", "episode_reward_task", "episode_reward_preference",
                          "episode_reward_total")


class ComposedRewardWrapper(gym.Wrapper):
    """Replaces the environment's reward by R_safety + R_task + lam * R_preference and logs the four values.

    Put it INSIDE SB3's Monitor (Monitor(ComposedRewardWrapper(env), info_keywords=COMPOSED_INFO_KEYWORDS)) so that the
    episode return that PPO logs is the composed one and the four episode sums are recorded.
    info gets: reward_safety/_task/_preference/_total (this decision), episode_reward_* (so far),
    reward_preference_raw, reward_gate, reward_original (what the environment would have paid),
    reward_model_is_mock, and reward_terms (flat, read by CurriculumCallback for TensorBoard).
    """

    def __init__(self, env: gym.Env, config: RewardConfig, model: RewardModel | None = None,
                 normalizer: Normalizer | None = None):
        super().__init__(env)
        self.composed = ComposedReward(config, model, normalizer)
        self._sums = dict.fromkeys(("safety", "task", "preference", "total"), 0.0)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self.env.unwrapped, name)

    def reset(self, **kwargs):
        self._sums = dict.fromkeys(self._sums, 0.0)
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, original, terminated, truncated, info = self.env.step(action)
        executed = int(info.get("executed_action", action))
        out = self.composed(obs, executed, info)
        for key in self._sums:
            self._sums[key] += out[key]
        info.update({f"reward_{k}": out[k] for k in ("safety", "task", "preference", "total")})
        info.update({f"episode_reward_{k}": v for k, v in self._sums.items()})
        info.update(reward_preference_raw=out["preference_raw"], reward_gate=out["gate"], reward_original=float(original),
                    reward_model_is_mock=self.composed.is_mock, reward_terms=out["terms"])
        return obs, out["total"], terminated, truncated, info
