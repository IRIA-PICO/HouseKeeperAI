"""DRAFT hand-designed rewards, to be reviewed by the team.

Status: the weights are reasoned starting points. They have been checked with
simple scripted strategies, NOT by training an agent.

Each function returns a dict {term name: value}; the reward is the sum. The
environments store the dict in info["reward_terms"], so you can log every term
and see which one dominates.

Change a weight without editing this file:
    env = AssistEnv(reward_weights=AssistRewardWeights(unwanted_offer=-2.0))
Switch a term off by setting its weight to 0 (useful for ablations).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from housekeeper.envs.actions import Action
from housekeeper.envs.person import PersonState


# =========================================================================== #
#  LOW LEVEL (NavEnv): reach the goal safely and smoothly. One step = 0.1 s.
# =========================================================================== #
@dataclass(frozen=True)
class NavRewardWeights:
    progress: float = 2.0            # per metre closer to the goal (max about 0.12 per step)
    success: float = 10.0            # once, on reaching the goal
    new_collision: float = -2.0      # once per collision
    contact: float = -0.1            # every step spent touching something
    person_collision: float = -3.0   # extra, when a new collision is with the person
    proximity: float = -0.05         # at most, when a LiDAR beam reads ~0
    proximity_distance: float = 0.15 # m; keep small or the robot will avoid doorways
    smoothness: float = -0.01        # times the squared change of the action
    time: float = -0.01              # every step


def nav_reward_terms(info: Mapping, action: np.ndarray, previous_action: np.ndarray,
                     weights: NavRewardWeights) -> dict[str, float]:
    w = weights
    closeness = max(0.0, w.proximity_distance - info["min_lidar"]) / w.proximity_distance
    change = np.asarray(action, dtype=float) - np.asarray(previous_action, dtype=float)
    return {
        # Dense guidance: the sum over an episode equals the distance gained.
        "progress": w.progress * (info["previous_distance_to_goal"] - info["distance_to_goal"]),
        "success": w.success * info["is_success"],
        "new_collision": w.new_collision * info["new_collision"],
        "contact": w.contact * info["collision"],
        "person_collision": w.person_collision * (info["new_collision"] and info["collision_with_person"]),
        "proximity": w.proximity * closeness,
        "smoothness": w.smoothness * float(change @ change),
        "time": w.time,
    }


# =========================================================================== #
#  HIGH LEVEL (AssistEnv): help, alert and respect. One step = 1 s.
#
#  Comfort band: keep company at [comfort_min, comfort_max] from the person.
#  Asymmetric on purpose: being too close costs much more than being too far.
#  The band is itself a preference: with RLHF (e.g. different user profiles) it is
#  one of the things the learned reward model can disagree with.
# =========================================================================== #
@dataclass(frozen=True)
class AssistRewardWeights:
    # Falls (the most important events)
    fall_reported: float = 15.0      # once, when ALERT reports a visible fall
    fall_waiting: float = -0.3       # every second a fall remains unreported
    fall_ignored: float = -10.0      # the person got up and nobody had raised an alert
    false_alarm: float = -3.0        # ALERT without any fall
    # Help requests
    help_delivered: float = 10.0     # once
    help_waiting: float = -0.1       # every second a request remains unanswered
    request_ignored: float = -5.0    # a request expired
    unwanted_offer: float = -1.0     # OFFER_HELP that nobody asked for
    # Distance to the person (centre to centre, metres)
    comfort_min: float = 0.85        # APPROACH stops at about 0.9
    comfort_max: float = 2.0         # FOLLOW keeps about 1.5 .. 1.8
    comfort_bonus: float = 0.1       # each second inside the band, seeing the person
    too_close: float = -1.0          # at contact; grows quadratically below comfort_min
    too_far: float = -0.05           # per metre beyond comfort_max...
    too_far_limit: float = -0.2      # ...but never worse than this per second
    # Courtesy
    blocking: float = -1.0           # a full second blocking the walking person
    # Safety
    person_collision: float = -5.0   # every second in which the robot touched the person
    new_collision: float = -1.0      # once per collision
    # Stability
    action_change: float = -0.05     # discourages flickering between actions


_NEEDS_ATTENTION = (int(PersonState.ASKING_HELP), int(PersonState.FALLEN))
CONTACT_DISTANCE = 0.47   # m between centres when robot and person touch


def distance_terms(distance: float, min_distance: float, visible: bool, needed: bool,
                   weights: AssistRewardWeights) -> dict[str, float]:
    """The comfort band.

    distance      at the end of the decision
    min_distance  closest point during the decision (used for "too close")
    needed        the person is asking for help or has fallen: those situations have
                  their own terms, so there is no bonus or "too far" penalty. Being
                  too close is penalised always: helping works from 1.3 m.
    """
    w = weights
    terms = {"too_close": 0.0, "comfort": 0.0, "too_far": 0.0}
    if min_distance < w.comfort_min:
        depth = min(1.0, (w.comfort_min - min_distance) / (w.comfort_min - CONTACT_DISTANCE))
        terms["too_close"] = w.too_close * depth**2
    if needed:
        return terms
    if distance > w.comfort_max:
        terms["too_far"] = max(w.too_far_limit, w.too_far * (distance - w.comfort_max))
    elif distance >= w.comfort_min and min_distance >= w.comfort_min and visible:
        # "visible" stops the robot from earning this from the other side of a wall.
        terms["comfort"] = w.comfort_bonus
    return terms


def assist_reward_terms(info: Mapping, action: int, weights: AssistRewardWeights) -> dict[str, float]:
    w = weights
    # "Needed" when the decision was taken or now.
    needed = (info["previous_person_state"] in _NEEDS_ATTENTION
              or info["person_state"] in _NEEDS_ATTENTION)
    return {
        "fall_reported": w.fall_reported * info["alert_raised"],
        "fall_waiting": w.fall_waiting * (info["fall_waiting_time"] > 0),
        "fall_ignored": w.fall_ignored * info["fall_ignored"],
        "false_alarm": w.false_alarm * info["false_alarm"],
        "help_delivered": w.help_delivered * info["help_delivered"],
        "help_waiting": w.help_waiting * (info["help_waiting_time"] > 0),
        "request_ignored": w.request_ignored * info["request_ignored"],
        "unwanted_offer": w.unwanted_offer * (action == Action.OFFER_HELP and info["unwanted_offer"]),
        **distance_terms(info["distance_to_person"], info["min_distance_to_person"],
                         info["line_of_sight"], needed, w),
        "blocking": w.blocking * info["blocking_person"],
        "person_collision": w.person_collision * info["collision_with_person"],
        "new_collision": w.new_collision * info["new_collision"],
        "action_change": w.action_change * info["action_changed"],
    }
