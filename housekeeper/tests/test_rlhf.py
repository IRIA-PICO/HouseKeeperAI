"""RLHF pipeline: features, storage, pair selection, statistics and server. Synthetic rows are marked as such."""

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from housekeeper.envs.assist_env import AssistEnv
from housekeeper.rlhf.analysis import preference_dna, wilson
from housekeeper.rlhf.features import feature_names, transition_features
from housekeeper.rlhf.pairs import MIN_EVENT_MATCH, candidate_pairs, select_pairs
from housekeeper.rlhf.scenarios import load_scenarios, pilot_scenarios, save_scenarios
from housekeeper.rlhf.store import Store


def test_features_come_from_the_reward_function_arguments_and_match_the_recorded_ones():
    seen = []

    class Probe(AssistEnv):
        def reward_function(self, obs, action, info):
            seen.append(transition_features(obs, action, info))
            return super().reward_function(obs, action, info)

    env = Probe(num_obstacles=0)
    env.reset(seed=1)
    for action in (0, 3, 2):
        env.step(action)
    features = np.array(seen)
    assert features.shape == (3, len(feature_names())) and np.isfinite(features).all()
    assert (features[:, :7].argmax(1) == [0, 3, 2]).all()     # the action one-hot
    assert transition_features(None, 0, _fake_info()).shape == (len(feature_names()),)
    assert transition_features(None, 0, _fake_info(), include_safety=True).shape[0] == len(feature_names()) + 6


def _fake_info():
    env = AssistEnv(num_obstacles=0)
    env.reset(seed=0)
    return env.step(2)[4]


def test_scenarios_round_trip(tmp_path):
    save_scenarios(pilot_scenarios(), tmp_path / "s.json")
    loaded = load_scenarios(tmp_path / "s.json")
    assert [s.id for s in loaded] == [s.id for s in pilot_scenarios()]


def _meta(tid, scenario, behaviour, traits, states=(0,) * 12, collisions=0, distance=1.0, actions=None):
    counts = actions or {"APPROACH": 12, "WAIT": 0}
    return {"trajectory_id": tid, "scenario_id": scenario, "behaviour_id": behaviour, "behaviour_traits": traits,
            "summary": {"person_states": list(states), "action_counts": counts, "mean_distance_to_person": distance,
                        "safety": {"collisions": collisions, "collisions_with_person": 0, "falls": 0, "alerts": 0}}}


def test_pairs_exclude_safety_events_different_human_events_and_identical_clips():
    near, far = {"proximity": 1}, {"proximity": -1}
    metas = [_meta("a", "s1", "near", near), _meta("b", "s1", "far", far, distance=3.0, actions={"MOVE_AWAY": 12}),
             _meta("c", "s1", "far2", far, distance=3.0, actions={"MOVE_AWAY": 12}, collisions=1),
             _meta("d", "s1", "far3", far, distance=3.0, actions={"MOVE_AWAY": 12}, states=(1,) * 12),
             _meta("e", "s1", "near2", near)]
    reasons = {(p.trajectory_a, p.trajectory_b): p.exclusion for p in candidate_pairs(metas)}
    assert reasons[("a", "b")] is None
    assert reasons[("a", "c")] == "collision"
    assert reasons[("a", "d")] == "different human events"
    assert all(p.dimension in ("proximity", "general") for p in candidate_pairs(metas))
    assert [p.trajectory_a for p in select_pairs(candidate_pairs(metas), 5)]


def test_store_orders_randomly_remembers_pending_and_excludes_synthetic(tmp_path):
    store = Store(tmp_path / "j.sqlite")
    pairs = [{"pair_id": f"p{i}", "trajectory_a": f"a{i}", "trajectory_b": f"b{i}"} for i in range(3)]
    first = store.next_presentation("set", "anon", "independent", pairs, synthetic=True)
    again = store.next_presentation("set", "anon", "independent", pairs, synthetic=True)
    assert first == again   # reload shows the same pair in the same order
    store.answer(first["presentation_id"], "anon", "left", 1500, True)
    row = store.judgments(include_synthetic=True)[0]
    assert row["preferred_trajectory"] == first["left"] and store.judgments() == []   # synthetic never counts
    with pytest.raises(ValueError):
        store.answer(first["presentation_id"], "someone-else", "left", 1, True)
    orders = {store.next_presentation("set", f"u{i}", "companion", pairs[:1])["left"] for i in range(40)}
    assert orders == {"a0", "b0"}   # both positions occur


def test_preference_dna_counts_only_single_axis_pairs_and_waits_for_data():
    pair = {"pair_id": "p", "dimension": "proximity", "trajectory_a": "a", "trajectory_b": "b",
            "contrast": {"proximity": {"a": 1, "b": -1}}}
    votes = [{"pair_id": "p", "profile": "companion", "choice": "left", "preferred_trajectory": "a"}] * 4 + \
            [{"pair_id": "p", "profile": "companion", "choice": "right", "preferred_trajectory": "b"},
             {"pair_id": "p", "profile": "companion", "choice": "unsure", "preferred_trajectory": None}]
    dna = preference_dna(votes, {"p": pair}, "companion")["proximity"]
    assert (dna["higher_chosen"], dna["lower_chosen"], dna["unsure"], dna["enough_data"]) == (4, 1, 1, True)
    assert preference_dna(votes, {"p": pair}, "independent")["proximity"]["decisive"] == 0
    assert preference_dna([], {})["initiative"]["enough_data"] is False
    low, high = wilson(4, 5)
    assert low < 0.8 < high


def test_server_hides_behaviour_and_saves_answers(tmp_path):
    from housekeeper.rlhf.studio.server import Studio, make_handler
    set_dir = tmp_path / "set"
    (set_dir / "trajectories").mkdir(parents=True)
    (set_dir / "videos").mkdir()
    for tid in ("t1", "t2"):
        (set_dir / "videos" / f"{tid}.mp4").write_bytes(b"0123456789")
        (set_dir / "trajectories" / f"{tid}.json").write_text(json.dumps(_meta(tid, "s", "secret_" + tid, {})))
    pair = {"pair_id": "p1", "scenario_id": "s", "trajectory_a": "t1", "trajectory_b": "t2", "dimension": "general",
            "contrast": {}, "human_event_match": 1.0, "exclusion": None}
    (set_dir / "pairs.json").write_text(json.dumps([pair]))
    studio = Studio(set_dir, Store(tmp_path / "j.sqlite"))
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(studio))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        raw = urllib.request.urlopen(f"{base}/api/session?participant=x&profile=companion&synthetic=1").read().decode()
        assert "secret_" not in raw and "general" not in raw and "p1" not in raw   # nothing reveals the algorithm
        session = json.loads(raw)
        request = urllib.request.Request(f"{base}/api/answer", method="POST", data=json.dumps(
            {"participant": "x", "presentation_id": session["presentation_id"], "choice": "equal", "response_ms": 900,
             "watched_fully": True}).encode())
        assert json.loads(urllib.request.urlopen(request).read())["ok"]
        assert json.loads(urllib.request.urlopen(f"{base}/api/session?participant=x&profile=companion").read())["done"]
        ranged = urllib.request.Request(f"{base}{session['left']['video']}", headers={"Range": "bytes=2-4"})
        response = urllib.request.urlopen(ranged)
        assert response.status == 206 and response.read() == b"234"
        assert json.loads(urllib.request.urlopen(f"{base}/api/learning").read())["judgments"] == 0   # synthetic not counted
    finally:
        server.shutdown()


# --------------------------------------------------------------------------- #
#  Clips for outside participants (rlhf_make_set)
# --------------------------------------------------------------------------- #
def _clip(distance, offers=0, help_at=None, n=12):
    delivered = np.zeros(n)
    if help_at is not None:
        delivered[help_at] = 1
    meta = _meta("t", "s", "b", {}, distance=distance)
    meta["summary"]["unwanted_offers"] = offers
    return meta, {"info_distance_to_person": np.full(n, distance), "info_help_delivered": delivered}


def test_participant_pairs_ask_about_taste_and_not_about_duty():
    from housekeeper.scripts.rlhf_make_set import judge
    check = lambda a, b: judge(a[0], b[0], a[1], b[1])[0]   # noqa: E731
    assert check(_clip(1.0), _clip(2.5)) is None
    assert check(_clip(1.0), _clip(1.2)) == "no visible difference"
    assert check(_clip(1.0), _clip(1.2, offers=3)) is None                       # captioned offers are visible
    assert check(_clip(1.0, help_at=2), _clip(2.5, help_at=8)) == "help delivered at different times"
    assert check(_clip(1.0, help_at=2), _clip(2.5)) == "help delivered at different times"


def test_participant_scenarios_keep_lucias_ids_seeds_and_start():
    from housekeeper.scripts.rlhf_make_set import SOURCE, participant_scenarios
    for ours, hers in zip(participant_scenarios(), load_scenarios(SOURCE), strict=True):
        assert (ours.id, ours.seed, ours.person_spot, ours.person_state, ours.robot_pose, ours.num_obstacles) == \
               (hers.id, hers.seed, hers.person_spot, hers.person_state, hers.robot_pose, hers.num_obstacles)
        assert ours.description.startswith("La persona")
