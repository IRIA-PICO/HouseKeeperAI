"""High-level behaviours used to generate DIFFERENT clips for the same scenario.

Every assistant maps the AssistEnv observation to one of the 7 actions. Learned (PPO) and hand-written
variants are mixed so that the pairs show real differences in companionship, proximity and initiative.

`traits` describe, for the researchers only, where each behaviour sits on the axes the Preference DNA
will study (+1 / 0 / -1). They are NEVER shown to participants and are NOT labels of preference: they
only let `pairs.py` know which dimension a pair contrasts.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from housekeeper.envs.actions import Action
from housekeeper.envs.assist_env import OBS_SLICES
from housekeeper.envs.behaviors import HELP_DISTANCE
from housekeeper.envs.house_world import HOME_POSE
from housekeeper.envs.person import PersonState

NEAR = 1.1      # m: "close enough to keep company"
SPACE = 2.1     # m: "far enough to leave space"


def sha256_of(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_observation(obs: np.ndarray) -> dict:
    activity = int(np.argmax(obs[OBS_SLICES["activity"]]))
    x, y = obs[0] * 6.5, obs[1] * 5.5
    return {"distance": float(obs[OBS_SLICES["relative"]][0] * 15.0), "activity": PersonState(activity),
            "asking": bool(obs[OBS_SLICES["help_request"]][0] > 0.5),
            "alert_raised": bool(obs[OBS_SLICES["alert_raised"]][0] > 0.5),
            "home_distance": float(np.hypot(x - HOME_POSE[0], y - HOME_POSE[1]))}


@dataclass
class Assistant:
    id: str                       # secret identifier, never shown in the Studio
    description: str
    traits: dict = field(default_factory=dict)   # {"proximity": +1, "initiative": 0, "companionship": +1}
    provenance: dict = field(default_factory=dict)

    def reset(self, seed: int) -> None: ...

    def act(self, obs: np.ndarray) -> int:
        raise NotImplementedError


class PPOAssistant(Assistant):
    def __init__(self, id, model_path: str, description: str, deterministic: bool = True, epsilon: float = 0.0):
        from stable_baselines3 import PPO
        super().__init__(id, description, {}, {"kind": "ppo", "model": str(model_path),
                                              "sha256": sha256_of(model_path), "deterministic": deterministic,
                                              "epsilon_random_action": epsilon})
        self.model = PPO.load(str(model_path), device="cpu")
        self.deterministic, self.epsilon = deterministic, epsilon
        self.rng = np.random.default_rng(0)

    def reset(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed + 12345)

    def act(self, obs):
        if self.epsilon and self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(Action)))
        return int(self.model.predict(obs, deterministic=self.deterministic)[0])


class ScriptedAssistant(Assistant):
    """idle: what to do while the person asks for nothing: companion | space | home | still | proactive.
    reaction_delay: seconds it waits before answering a help request (initiative)."""

    def __init__(self, id, idle: str, reaction_delay: int, description: str, traits: dict):
        super().__init__(id, description, traits, {"kind": "scripted", "idle": idle, "reaction_delay": reaction_delay})
        self.idle, self.delay = idle, reaction_delay
        self.asking_steps = 0
        self.steps = 0

    def reset(self, seed: int) -> None:
        self.asking_steps = self.steps = 0

    def act(self, obs):
        o = parse_observation(obs)
        self.steps += 1
        if o["activity"] == PersonState.FALLEN:
            return int(Action.ALERT if o["distance"] < 2.2 else Action.APPROACH)
        if o["asking"]:
            self.asking_steps += 1
            if self.asking_steps > self.delay:
                return int(Action.OFFER_HELP if o["distance"] <= HELP_DISTANCE - 0.1 else Action.APPROACH)
        else:
            self.asking_steps = 0
        return self._idle(o)

    def _idle(self, o) -> int:
        d = o["distance"]
        if self.idle == "companion":
            if o["activity"] == PersonState.WALKING:
                return int(Action.FOLLOW)
            return int(Action.APPROACH if d > NEAR else Action.WAIT)
        if self.idle == "follow":   # keeps company at the respectful 1.5 m of FOLLOW, never closer
            return int(Action.FOLLOW)
        if self.idle == "space":
            return int(Action.MOVE_AWAY if d < SPACE else Action.WAIT)
        if self.idle == "home":
            return int(Action.RETURN_HOME if o["home_distance"] > 0.2 else Action.WAIT)
        if self.idle == "proactive":
            if d > NEAR:
                return int(Action.APPROACH)
            return int(Action.OFFER_HELP if self.steps % 3 == 0 else Action.WAIT)
        return int(Action.WAIT)


def default_assistants(high_model: str, adapted_high_model: str | None = None) -> list[Assistant]:
    """The behaviours of the pilot. `high_model` = ppo01 step_301056 (provisional base)."""
    t = lambda p, i, c: {"proximity": p, "initiative": i, "companionship": c}   # noqa: E731
    assistants: list[Assistant] = [
        ScriptedAssistant("s_companion", "companion", 0, "approaches and stays close (0.9 m)", t(2, 0, 1)),
        ScriptedAssistant("s_companion_slow", "companion", 5, "stays close, answers requests after 5 s", t(2, -1, 1)),
        ScriptedAssistant("s_proactive", "proactive", 0, "approaches and keeps offering help", t(2, 1, 1)),
        ScriptedAssistant("s_follow", "follow", 0, "keeps company at 1.5 m", t(1, 0, 1)),
        ScriptedAssistant("s_space", "space", 0, "keeps 2 m of distance", t(-1, 0, -1)),
        ScriptedAssistant("s_space_slow", "space", 5, "keeps distance, answers requests after 5 s", t(-1, -1, -1)),
        ScriptedAssistant("s_home", "home", 0, "returns to the dock when idle", t(-1, 0, -1)),
        ScriptedAssistant("s_still", "still", 0, "waits where it is", t(0, 0, 0)),
        PPOAssistant("ppo_301k", high_model, "assistive PPO, deterministic"),
        PPOAssistant("ppo_301k_noisy", high_model, "assistive PPO with 30 % random actions", epsilon=0.3),
    ]
    if adapted_high_model:
        assistants.append(PPOAssistant("ppo_352k", adapted_high_model, "assistive PPO adapted to the DAgger navigation"))
    return assistants
