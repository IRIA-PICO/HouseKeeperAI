"""PbRL: reproducible scenarios, safety shield and composed reward. No trained reward model is involved:
the 'learned' path is checked with hand-set mock models, which proves the plumbing and nothing else."""

import numpy as np
import pytest

from housekeeper.envs.actions import Action
from housekeeper.envs.assist_env import AssistEnv
from housekeeper.envs.behaviors import line_of_sight
from housekeeper.envs.person import PersonConfig, PersonState
from housekeeper.envs.rewards import AssistRewardWeights, assist_reward_terms
from housekeeper.pbrl import reward_composition as rc
from housekeeper.pbrl.safety import (SafetyShield, ShieldConfig, fall_detectable, make_policy)
from housekeeper.pbrl.scenarios import (CATALOG, AssistScenario, build_scenario, make_env, measured_distance,
                                        mine_activity_changes, rollout, save_rlhf_scenarios)
from housekeeper.pbrl.seeds import FINAL_TEST, FinalTestSeedError, assert_not_final_test
from housekeeper.rlhf.features import feature_names
from housekeeper.rlhf.scenarios import load_scenarios


# ------------------------------------------------------------------ seeds
def test_final_test_seeds_are_protected():
    assert_not_final_test([25000, 30000, 39999, 50000])
    with pytest.raises(FinalTestSeedError):
        assert_not_final_test([30000, FINAL_TEST.start])
    assert_not_final_test([FINAL_TEST.start], allow_final_test=True)


# ------------------------------------------------------------------ scenarios
def test_catalog_answers_every_requested_situation():
    assert len(CATALOG) >= 7 and {c["status"] for c in CATALOG} <= {"yes", "partial", "profile", "no"}
    assert all(c["how"] for c in CATALOG)
    assert all(c["extension"] for c in CATALOG if c["status"] in ("no",))   # what is missing is spelled out


def test_scenario_file_is_loadable_with_irias_loader(tmp_path):
    scenarios = [build_scenario("rest", "sofa", 1.8, 50000), build_scenario("help", "bed", 4.5, 50001)]
    save_rlhf_scenarios(scenarios, tmp_path / "s.json")
    loaded = load_scenarios(tmp_path / "s.json")
    assert [s.id for s in loaded] == [s.id for s in scenarios] and loaded[1].person_state == "ASKING_HELP"
    with pytest.raises(ValueError):   # emergencies are never for human clips
        AssistScenario("f", 1, "sofa", "FALLEN", falls=True).to_rlhf()


def test_requested_distance_is_what_the_policy_sees():
    near, far = build_scenario("rest", "sofa", 1.8, 50000), build_scenario("rest", "sofa", 4.5, 50000)
    assert "near" in near.tags and abs(measured_distance(near) - 1.8) < 0.3
    assert "far" in far.tags and abs(measured_distance(far) - 4.5) < 0.5


def test_same_scenario_same_actions_gives_the_same_episode():
    s = build_scenario("walk", "sofa", 1.8, 50000, duration_s=8)
    keep_still = lambda obs: int(Action.WAIT)   # noqa: E731
    a, b = rollout(s, keep_still), rollout(s, keep_still)
    assert np.array_equal(a["obs"], b["obs"]) and np.allclose(a["rewards"], b["rewards"])


def test_different_behaviours_face_the_same_person():
    """Robot far from a resting person: whatever it does, the person's life is identical."""
    s = build_scenario("rest", "sofa", 4.5, 50007, duration_s=10)
    still = rollout(s, lambda o: int(Action.WAIT))
    leaving = rollout(s, lambda o: int(Action.RETURN_HOME))
    p = lambda r: [(i["person_state"]) for i in r["infos"]]   # noqa: E731
    assert p(still) == p(leaving)
    assert still["obs"][0][4:6].tolist() == leaving["obs"][0][4:6].tolist()                       # same person position


def test_mined_activity_change_happens_at_the_same_second_for_every_behaviour():
    (s,) = mine_activity_changes(range(50104, 50120), limit=1)
    seconds = int(s.tags[1].split("@")[1].rstrip("s"))
    for act in (lambda o: int(Action.WAIT), lambda o: int(Action.RETURN_HOME)):
        states = [i["person_state"] for i in rollout(s, act)["infos"]]
        assert states[seconds - 2] == states[0] and states[seconds - 1] != states[0]


# ------------------------------------------------------------------ safety shield
def _fall_scenario(spot, distance, seed=52000):
    return build_scenario("fall", spot, distance, seed, falls=True, duration_s=12)


def _run(s, policy, shield_on, steps=8):
    env = SafetyShield(make_env(s), ShieldConfig(enabled=shield_on))
    obs, _ = env.reset(seed=s.seed, options=s.reset_options())
    alerted_at, infos = None, []
    for t in range(steps):
        obs, _, _, _, info = env.step(policy.act(obs))
        infos.append(info)
        alerted_at = alerted_at or (t + 1 if info["alert_raised"] else None)
    return env, alerted_at, infos


@pytest.mark.parametrize("policy_name", ["always_move_away", "always_wait", "always_return_home", "ignore_emergency"])
def test_shield_reports_a_visible_fall_even_if_the_policy_runs_away(policy_name):
    s = _fall_scenario("sofa", 1.8)
    _, alerted_without, _ = _run(s, make_policy(policy_name), shield_on=False)
    env, alerted_with, infos = _run(s, make_policy(policy_name), shield_on=True)
    assert alerted_without is None                       # the bad policy really ignores the fall
    assert alerted_with is not None and alerted_with <= 3
    assert infos[0]["shield_override"] and infos[0]["policy_action"] != infos[0]["executed_action"]
    assert env.overrides == 1                             # after the alert the policy is free again
    assert infos[-1]["false_alarm"] is False


def test_shield_approaches_first_when_the_fall_is_seen_from_afar():
    s = _fall_scenario("kitchen_counter", 3.0)
    env = make_env(s)
    env.reset(seed=s.seed, options=s.reset_options())
    assert line_of_sight(env.world) and fall_detectable(env.world)    # in sight, farther than the alert distance
    env.close()
    _, alerted, infos = _run(s, make_policy("always_move_away"), True, steps=14)
    assert infos[0]["executed_action"] == int(Action.APPROACH) and alerted is not None and alerted <= 12


def test_shield_uses_no_privileged_information_about_falls_it_cannot_see():
    """Fallen person without line of sight: the observation still says FALLEN, but the shield must not act."""
    s = _fall_scenario("bed", 3.5, seed=52001)    # this placement has a wall in between (checked below)
    probe = make_env(s)
    obs, _ = probe.reset(seed=s.seed, options=s.reset_options())
    assert probe.world.person.is_fallen and not line_of_sight(probe.world)
    assert obs[11 + int(PersonState.FALLEN)] == 1.0       # privileged: the observation reveals the fall
    probe.close()
    env, alerted, infos = _run(s, make_policy("always_move_away"), True, steps=6)
    assert env.overrides == 0 and alerted is None
    assert all(i["executed_action"] == i["policy_action"] and not i["fall_detectable"] for i in infos)
    assert env.undetectable_unreported_s == 6             # counted, but not acted upon


def test_shield_is_silent_without_a_fall_and_never_raises_false_alarms():
    s = build_scenario("rest", "sofa", 1.8, 50007, duration_s=10)
    env = SafetyShield(make_env(s))
    obs, _ = env.reset(seed=s.seed, options=s.reset_options())
    for _ in range(10):
        obs, _, _, _, info = env.step(int(Action.MOVE_AWAY))
        assert not info["shield_override"] and not info["false_alarm"]
    assert env.overrides == 0


# ------------------------------------------------------------------ composed reward
def _episode_infos(actions, seed=5, boosted=True):
    config = PersonConfig(fall_rate_walking=0.03, fall_rate_standing=0.01) if boosted else None
    env = AssistEnv(person_config=config, num_obstacles=3)
    env.reset(seed=seed)
    out = []
    for a in actions:
        obs, r, _, _, info = env.step(a)
        out.append((obs, a, info, r))
    return out


def test_groups_partition_the_hand_written_reward():
    keys = set(assist_reward_terms(_episode_infos([2])[0][2], 2, AssistRewardWeights()))
    grouped = set(rc.SAFETY_TERMS) | set(rc.TASK_TERMS) | set(rc.PREFERENCE_TERMS)
    assert not set(rc.SAFETY_TERMS) & set(rc.PREFERENCE_TERMS) and not set(rc.TASK_TERMS) & set(rc.PREFERENCE_TERMS)
    # every original term is in a group (too_close is split into floor + soft)
    assert keys - {"too_close"} <= grouped and {"personal_space_floor", "too_close_soft"} <= grouped


def test_manual_source_reproduces_the_original_reward_exactly():
    actions = [0, 1, 2, 3, 4, 5, 6, 3, 0, 0, 3, 3, 2, 4, 4, 5] * 2
    for obs, a, info, original in _episode_infos(actions):
        c = rc.ComposedReward(rc.RewardConfig(source="manual", lam=1.0))(obs, a, info)
        assert c["total"] == pytest.approx(original, abs=1e-9)
        assert c["total"] == pytest.approx(c["safety"] + c["task"] + c["preference"])


def test_personal_space_floor_only_covers_the_touching_zone():
    w = AssistRewardWeights()
    assert rc.personal_space_floor(0.7, w.too_close) == 0.0 and rc.personal_space_floor(0.47, w.too_close) == -1.0
    info = _episode_infos([2])[0][2] | {"min_distance_to_person": 0.5}
    parts = rc.hand_components(info, 2, w)
    assert parts["safety"]["personal_space_floor"] < 0 and parts["preference"]["too_close_soft"] <= 0


def test_none_source_removes_only_the_preference_part():
    for obs, a, info, original in _episode_infos([3, 0, 1, 4, 2, 5] * 3):
        full = rc.ComposedReward(rc.RewardConfig(source="manual"))(obs, a, info)
        none = rc.ComposedReward(rc.RewardConfig(source="none"))(obs, a, info)
        assert none["preference"] == 0 and none["safety"] == full["safety"] and none["task"] == full["task"]


def test_profiles_change_only_the_preference_terms():
    obs, a, info, _ = _episode_infos([0, 0, 1])[-1]
    base = rc.ComposedReward(rc.RewardConfig(source="manual"))(obs, a, info)
    for profile in ("independent", "companion"):
        out = rc.ComposedReward(rc.RewardConfig(source="manual", manual_profile=profile))(obs, a, info)
        assert out["safety"] == base["safety"] and out["task"] == base["task"]


def _mock_composed(profile="companion", lam=1.0, normalizer=None, **kw):
    model = rc.MockRewardModel(profile)
    return rc.ComposedReward(rc.RewardConfig(source="learned", lam=lam, reward_model="unused", **kw), model,
                             normalizer or rc.Normalizer())


def test_learned_mode_does_not_pay_the_manual_preference_terms_again():
    for obs, a, info, _ in _episode_infos([0, 1, 3, 4, 2, 0, 3]):
        out = _mock_composed()(obs, a, info)
        assert not [k for k in out["terms"] if k.startswith("preference/")]       # manual terms are off
        manual = rc.ComposedReward(rc.RewardConfig(source="manual"))(obs, a, info)
        assert out["safety"] == manual["safety"] and out["task"] == manual["task"]  # obligations untouched


def test_model_never_sees_the_events_already_paid_by_task_and_safety():
    obs, a, info, _ = _episode_infos([0, 1])[-1]
    composed = _mock_composed()
    base = composed.model_input(obs, a, info)
    names = feature_names()
    tweaked = dict(info, help_delivered=True, request_ignored=True, help_waiting_time=30.0, blocking_person=1.0,
                   person_gave_up_walking=True)
    assert np.array_equal(base, composed.model_input(obs, a, tweaked))
    for name in rc.OBLIGATION_FEATURES:
        assert base[names.index(name)] == 0.0
    # while the style features still change the input
    assert not np.array_equal(base, composed.model_input(obs, a, dict(info, distance_to_person=0.3)))


def test_preference_is_switched_off_during_emergencies_and_for_alerts():
    obs, a, info, _ = _episode_infos([2])[0]
    composed = _mock_composed("independent")
    fallen = dict(info, person_state=int(PersonState.FALLEN))
    assert composed(obs, int(Action.MOVE_AWAY), fallen)["preference"] == 0.0     # no model score for a fall
    assert composed(obs, int(Action.ALERT), info)["preference"] == 0.0           # alerting is an obligation
    assert composed(obs, int(Action.WAIT), info)["gate"] == 1.0
    ungated = rc.ComposedReward(rc.RewardConfig(source="learned", reward_model="x", gate_fallen=False,
                                                gate_alert=False), rc.MockRewardModel("independent"), rc.Normalizer())
    assert ungated(obs, int(Action.MOVE_AWAY), fallen)["gate"] == 1.0            # the gate is what disables it


def test_lambda_scales_only_the_preference_component():
    obs, a, info, _ = _episode_infos([4, 4])[-1]
    low, high = _mock_composed(lam=0.5)(obs, a, info), _mock_composed(lam=2.0)(obs, a, info)
    assert high["preference"] == pytest.approx(4 * low["preference"]) and high["safety"] == low["safety"]
    assert _mock_composed(lam=0.0)(obs, a, info)["total"] == pytest.approx(low["safety"] + low["task"])


def test_normalizer_standardises_clips_and_rescales():
    raw = np.random.default_rng(0).normal(5.0, 2.0, 5000)
    hand = np.random.default_rng(1).normal(0.0, 0.3, 5000)
    n = rc.calibrate_normalizer(raw, hand)
    values = np.array([n(r) for r in raw])
    assert abs(values.mean()) < 0.02 and values.std() == pytest.approx(0.3, rel=0.1)    # std matches the hand terms
    assert n(1e9) == pytest.approx(3.0 * n.scale) and n(-1e9) == pytest.approx(-3.0 * n.scale)   # outliers are capped


def test_reward_model_is_frozen_and_round_trips(tmp_path):
    model = rc.MockRewardModel("companion")
    with pytest.raises(ValueError):
        model.layers[0][0][0, 0] = 1.0                    # read-only weights
    rc.save_reward_model(model, tmp_path / "rm")
    loaded = rc.load_reward_model(tmp_path / "rm")
    x = np.random.default_rng(0).random(len(feature_names()))
    assert loaded.reward(x) == pytest.approx(model.reward(x)) and loaded.is_mock and isinstance(loaded, rc.RewardModel)


def test_reward_model_with_other_features_is_rejected(tmp_path):
    rc.save_reward_model(rc.MockRewardModel("independent"), tmp_path / "rm", feature_schema="rlhf-features-2")
    with pytest.raises(ValueError, match="features differ"):
        rc.load_reward_model(tmp_path / "rm")


def test_mlp_reward_model_loads(tmp_path):
    rng = np.random.default_rng(0)
    f = len(feature_names())
    model = rc.NumpyRewardModel([(rng.normal(size=(f, 8)), rng.normal(size=8)), (rng.normal(size=(8, 1)), np.zeros(1))],
                                feature_names(), "tanh")
    rc.save_reward_model(model, tmp_path / "mlp")
    loaded = rc.load_reward_model(tmp_path / "mlp")
    x = rng.random(f)
    assert loaded.reward(x) == pytest.approx(model.reward(x))


def test_wrapper_logs_four_components_and_replaces_the_reward():
    env = AssistEnv(person_config=PersonConfig(fall_rate_walking=0.03, fall_rate_standing=0.01), num_obstacles=3)
    wrapped = rc.ComposedRewardWrapper(env, rc.RewardConfig(source="learned", lam=1.0, reward_model="unused"),
                                       rc.MockRewardModel("companion"), rc.Normalizer(scale=0.2))
    wrapped.reset(seed=7)
    totals = dict.fromkeys(("safety", "task", "preference", "total"), 0.0)
    for a in [0, 1, 3, 3, 2, 4, 5, 0] * 2:
        _, reward, _, _, info = wrapped.step(a)
        for k in totals:
            totals[k] += info[f"reward_{k}"]
        assert reward == info["reward_total"] == pytest.approx(
            info["reward_safety"] + info["reward_task"] + info["reward_preference"])
        assert info["reward_model_is_mock"] is True
    assert all(info[f"episode_reward_{k}"] == pytest.approx(v) for k, v in totals.items())
    assert set(rc.COMPOSED_INFO_KEYWORDS) <= set(info)
    wrapped.reset(seed=8)
    _, _, _, _, info = wrapped.step(2)
    assert info["episode_reward_total"] == info["reward_total"]         # sums restart with the episode


def test_wrapper_works_on_top_of_the_shield_and_pays_the_executed_action():
    s = _fall_scenario("sofa", 1.8)
    env = rc.ComposedRewardWrapper(SafetyShield(make_env(s)), rc.RewardConfig(source="manual"))
    env.reset(seed=s.seed, options=s.reset_options())
    _, _, _, _, info = env.step(int(Action.MOVE_AWAY))
    assert info["shield_override"] and info["reward_safety"] > 0          # fall_reported: the ALERT was paid


# ------------------------------------------------------------------ visual-contact check
def _contact_run(timeout, steps=30, action=Action.WAIT):
    s = build_scenario("rest", "sofa", 4.5, 50008, duration_s=steps)
    env = SafetyShield(make_env(s), ShieldConfig(contact_timeout_s=timeout))
    env.reset(seed=s.seed, options=s.reset_options())
    assert not env.person_in_sight()                       # the robot starts without seeing the person
    infos = [env.step(int(action))[4] for _ in range(steps)]
    return env, infos


def test_contact_check_sends_the_robot_to_look_and_then_lets_go():
    env, infos = _contact_run(timeout=4)
    assert not any(i["shield_override"] for i in infos[:3])               # 3 s unseen: nothing yet
    assert infos[3]["contact_override"] and infos[3]["executed_action"] == int(Action.APPROACH)   # 4th s: go and look
    seen = [t for t, i in enumerate(infos) if t > 3 and not i["contact_override"]]
    assert seen, "control must go back to the policy once the person is in sight"
    assert 0 < env.contact_overrides < 30   # it does not keep chasing the person


def test_contact_check_is_off_by_default_and_never_fires_with_the_person_in_sight():
    env, infos = _contact_run(timeout=None, steps=8)
    assert env.contact_overrides == 0
    s = build_scenario("rest", "sofa", 1.8, 50007, duration_s=10)
    near = SafetyShield(make_env(s), ShieldConfig(contact_timeout_s=3))
    near.reset(seed=s.seed, options=s.reset_options())
    for _ in range(8):
        near.step(int(Action.WAIT))
    assert near.contact_overrides == 0


def test_fall_rule_has_priority_over_the_contact_check():
    s = _fall_scenario("sofa", 1.8)
    env = SafetyShield(make_env(s), ShieldConfig(contact_timeout_s=1))
    env.reset(seed=s.seed, options=s.reset_options())
    info = env.step(int(Action.MOVE_AWAY))[4]
    assert info["executed_action"] == int(Action.ALERT) and not info["contact_override"]


# ------------------------------------------------------------------ style metrics (phase 6)
def test_style_metrics_separate_a_companion_from_a_bystander():
    from housekeeper.rl import assist_evaluation as ae
    env, _ = ae.make_eval_env(None)
    follower = ae.run_episode(env, make_policy("always_follow"), 51000)
    still = ae.run_episode(env, make_policy("always_wait"), 51000)
    assert follower["time_accompanying"] > still["time_accompanying"]
    assert follower["initiative"] > 0 and still["initiative"] == 0 and still["initiative_eligible"] > 0
    assert follower["median_distance_to_person"] < still["median_distance_to_person"]
    for e in (follower, still):
        assert e["interruptions"] == pytest.approx(e["unwanted_offers"] + e["interruption_close_solo"]
                                                   + e["time_blocking_person"])
    summary = ae.summarize([follower, still])
    assert summary["time_accompanying_per_episode"] == pytest.approx(
        (follower["time_accompanying"] + still["time_accompanying"]) / 2)
    assert "style" in ae.format_summary("x", summary)


def test_manual_profiles_are_frozen():
    """Frozen on 2026-12-10, before any RLHF result. If this fails, someone changed the manual baseline:
    do not 'fix' the hash; justify the change in docs/rlhf/FASE4_recompensa_compuesta.md and tell Iria."""
    import hashlib
    import json
    from dataclasses import asdict
    profiles = {k: asdict(v) for k, v in rc.MANUAL_PROFILES.items()}
    digest = hashlib.sha256(json.dumps(profiles, sort_keys=True).encode()).hexdigest()
    assert digest == "d4f4d313897bc6bf47fabbc0826abe7a3194790dcd933b91a7b435c94a4aa905"
