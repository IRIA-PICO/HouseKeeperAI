# RLHF data contract (version `rlhf-data-1`, features `rlhf-features-1`)

Shared between Iria (preference learning) and Lucia (reward integration and assistive training).
**Status: proposal, to be agreed with Lucia before either side builds on it.**
Code: `housekeeper/rlhf/`. Nothing in `housekeeper/envs` or the assistive training scripts is modified.

## Principles
1. **Decision frequency.** One row = one `AssistEnv.step` (1 s, 10 control periods). Never 500 Hz physics.
2. **The reward model sees what PPO will see.** Its input is `transition_features(obs, action, info)`
   (`rlhf/features.py`), whose arguments are exactly those of `AssistEnv.reward_function(obs, action, info)`.
   The same function builds the features when clips are recorded and when the learned reward is used in PPO.
3. **Safety is separate.** Collisions and falls are recorded, but the default features exclude them
   (`include_safety=False`); pairs with safety events are not asked (`PairRecord.exclusion`).
4. **No fake labels.** Preferences exist only in `judgments.sqlite`, written by people through the Studio.
   Rows created to test the pipeline carry `synthetic=1` and are excluded from every statistic and export.

## Files
```
data/rlhf/<set>/scenarios.json                scenarios (Scenario in rlhf/scenarios.py)
data/rlhf/<set>/trajectories/<id>.npz|.json   arrays + metadata (TrajectoryMeta in rlhf/contract.py)
data/rlhf/<set>/videos/<id>.mp4               640x360, 10 fps, 12 s, no text revealing the algorithm
data/rlhf/<set>/pairs.json                    chosen pairs (SECRET: contains behaviour ids)
data/rlhf/<set>/pairs_candidates.json         every candidate pair and why it was excluded
data/rlhf/judgments.sqlite                    presentations + judgments (rlhf/store.py)
```

## Trajectory arrays (`<id>.npz`, T = decisions)
| array | shape | meaning |
|---|---|---|
| `obs` | (T+1, 41) | AssistEnv observation before each decision; `obs[T]` is the last one |
| `actions` | (T,) | assistive action (`envs/actions.py`: APPROACH, FOLLOW, WAIT, OFFER_HELP, MOVE_AWAY, ALERT, RETURN_HOME) |
| `features` | (T, F) | reward-model input of transition t = `transition_features(obs[t+1], a[t], info[t])` |
| `features_with_safety` | (T, F+6) | same plus safety columns (analysis only) |
| `robot_pose`, `person_position` | (T+1, 3), (T+1, 2) | x, y (, yaw) |
| `hand_reward` | (T,) | the hand-written reward of `envs/rewards.py`, for reference; **not** a label |
| `info_<name>` | (T,) | the `info` entries in `contract.INFO_FIELDS`: distance to the person, person state / activity, help requests and offers (`unwanted_offer`, `offer_out_of_reach`), `help_delivered`, `action_changed` (behaviour change), `blocking_person`, `collision*`, `person_fallen`, `alert_raised`... |

## Metadata (`<id>.json`)
`trajectory_id`, `scenario_id`, `seed`, `behaviour_id` (secret), `behaviour_traits` (secret), `decision_dt`, `n_decisions`,
`video`, `provenance` (navigation model + SHA-256 + lookahead, the behaviour's own provenance: PPO file + SHA-256, or scripted
parameters, git commit), `summary` (action counts, behaviour changes, help requests/offers/deliveries, distances, safety events,
person activity seconds), `feature_names`, `feature_schema`, `synthetic_data`, `contract_version`.

## Feature vector (`rlhf-features-1`, F = 29)
7 one-hot action + 5 one-hot person state + 17 scalars grouped as proximity, motion, behaviour_change, courtesy, help, base.
Groups let a reward model mask whole families (ablations, linear baseline). `feature_names()` / `feature_groups()` give the order.

## Scenarios (to agree with Lucia)
One JSON object per scenario: `id, seed, person_spot, person_state, robot_pose, num_obstacles, duration_s, tags, description`.
`person_spot`, `person_state`, `robot_pose` are the `options` of `AssistEnv.reset`. The seed fixes the house, obstacles and the
person's random stream, so the person starts and behaves identically until the robot changes what happens.
Clips run with falls disabled (`PersonConfig(fall_rate_* = 0)`). The pilot scenarios are provisional.

## Pairs
Same scenario, different behaviours. `dimension` (researchers only): companionship | proximity | initiative | mixed | general,
from the traits of the two behaviours. `human_event_match` = share of decisions where the person is in the same state in A and B
(pairs below 0.7 are excluded). `split` (train/val/test) is assigned **per scenario**, so no scenario or video is in two sets.

## Judgments (SQLite)
`presentations(id, set_name, participant, profile, pair_id, left_trajectory, right_trajectory, issued_at, synthetic)` and
`judgments(presentation_id, choice in {left,right,equal,unsure}, preferred_trajectory, response_ms, watched_fully, answered_at)`.
The left/right order is random and stored. `unsure` is never used for training; `equal` is a tie.

## Reward-model interface (proposal for Lucia)
```python
reward_model = load_reward_model("models/rlhf/reward_independent")   # folder: weights, normalisation, schema, config
r = reward_model.reward(transition_features(obs, action, info))       # float per decision
```
and in her environment: `reward_function(obs, action, info)` returns `reward_model.reward(...)` (optionally plus a
weighted hand-written term). The folder stores `feature_schema`, so loading fails if the features change.
Phase 4 will implement `load_reward_model`; today the contract only fixes its input.
