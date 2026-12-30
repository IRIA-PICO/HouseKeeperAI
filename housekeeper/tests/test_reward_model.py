"""Bradley-Terry reward models: vote filtering, splits, ties, export to Lucia's format. All votes here are synthetic."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from housekeeper.pbrl import reward_composition as rc
from housekeeper.rlhf import reward_model as rm
from housekeeper.rlhf.features import feature_names

torch.set_num_threads(1)
ROOT = Path("data/rlhf")


@pytest.fixture(scope="module")
def pilot():
    pairs, clips = rm.load_pairs(ROOT, ["pilot"]), rm.Clips(ROOT)
    votes = rm.simulate_votes(pairs, clips, "independent", participants=8)
    return pairs, clips, votes


@pytest.fixture(scope="module")
def data(pilot):
    pairs, clips, votes = pilot
    return rm.build_dataset(rm.select_votes(votes, "independent", synthetic=True)[0], pairs, clips, "independent")


def _real(vote, **changes):
    return {**vote, "synthetic": 0, "vote_type": "real", **changes}


def test_only_confirmed_real_votes_are_used(pilot):
    v = [x for x in pilot[2] if x["choice"] == "left"]
    old = {k: x for k, x in _real(v[4]).items() if k not in ("vote_type", "session_complete")}   # the first 17 votes
    rows = [_real(v[0]), v[1], _real(v[2], vote_type="test"), _real(v[3], choice="unsure"), old,
            _real(v[5], watched_fully=0), _real(v[6], profile="companion"), _real(v[0], answered_at=1e9)]
    kept, dropped = rm.select_votes(rows, "independent")
    assert len(kept) == 1 and dropped == {
        "synthetic": 1, "test vote": 1, "unsure": 1, "origin not confirmed (no vote_type)": 1, "clips not watched": 1,
        "other profile": 1, "repeated by the same participant": 1}
    fast, bot = _real(v[1], response_ms=1100), _real(v[2], participant="bot")
    assert rm.select_votes([fast, bot], "independent", exclude=("bot",)) == (
        [], {"answered before the clips could end": 1, "participant excluded by hand": 1})
    assert rm.select_votes([_real(v[0])], "independent", synthetic=True)[0] == []     # and never the other way round


def test_votes_on_excluded_pairs_are_dropped(pilot):
    pairs, clips, votes = pilot
    key = next(iter(pairs))
    marked = {**pairs, key: {**pairs[key], "exclusion": "collision"}}
    kept, n = rm.drop_excluded(votes, marked)
    assert n == sum(v["pair_id"] == key[1] for v in votes) > 0 and len(kept) == len(votes) - n
    assert key[1] not in {v["pair_id"] for v in rm.simulate_votes(marked, clips, "independent", participants=5)}


def test_csv_round_trip(pilot, tmp_path):
    rm.write_votes(pilot[2], tmp_path / "v.csv")
    kept, _ = rm.select_votes(rm.read_votes([tmp_path / "v.csv"]), "independent", synthetic=True)
    assert len(kept) == sum(v["choice"] != "unsure" for v in pilot[2])


def test_target_does_not_depend_on_the_side_and_ties_are_half(pilot):
    pairs, clips, _ = pilot
    key, p = next(iter(pairs.items()))
    a, b = p["trajectory_a"], p["trajectory_b"]
    vote = lambda l, r, c: {"set_name": key[0], "pair_id": key[1], "left_trajectory": l, "right_trajectory": r, "choice": c}
    d = rm.build_dataset([vote(a, b, "left"), vote(b, a, "right"), vote(a, b, "right"), vote(b, a, "equal")],
                         pairs, clips, "independent")
    assert d.target.tolist() == [1.0, 1.0, 0.0, 0.5]


def test_splits_share_no_scenario_or_clip(data, tmp_path):
    parts = {s: data.take(data.split == s) for s in rm.SPLITS}
    assert all(len(p) for p in parts.values())
    for s, t in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not set(parts[s].scenario) & set(parts[t].scenario)
        clips = [{(c[0], x) for c in parts[k].clip_ids for x in c[1:]} for k in (s, t)]
        assert not clips[0] & clips[1]
    for name, split in (("one", "train"), ("two", "test")):      # the same scenario with another split in a new set
        (tmp_path / name).mkdir()
        (tmp_path / name / "pairs.json").write_text(json.dumps(
            [{"pair_id": name, "scenario_id": "s", "trajectory_a": "a", "trajectory_b": "b", "split": split}]))
    with pytest.raises(ValueError, match="two splits"):
        rm.load_pairs(tmp_path, ["one", "two"])


def test_loss_is_bradley_terry_and_grouping_votes_changes_nothing(data):
    ra, rb = torch.tensor([1.0]), torch.tensor([0.0])
    one = torch.ones(1)
    assert float(rm.bt_loss(ra, rb, one, one)) == pytest.approx(np.log(1 + np.exp(-1)))
    tie = [float(rm.bt_loss(torch.tensor([g]), rb, 0.5 * one, one)) for g in (-1.0, 0.0, 1.0)]
    assert tie[1] < tie[0] == pytest.approx(tie[2])
    model, _ = rm.fit_linear(data, 0.03)
    xa, xb, ma, mb, target, votes = rm._tensors(data, rm.Scaler.fit(data))
    w = torch.tensor(model.layers[0][0].copy())
    grouped = float(rm.bt_loss((((xa @ w)[..., 0]) * ma).sum(1), (((xb @ w)[..., 0]) * mb).sum(1), target, votes))
    # the exported model only adds a constant per decision, which cancels in ungated pairs of equal length
    assert (data.ma == data.mb).all()
    assert grouped == pytest.approx(rm.score(rm.pair_logits(model, data), data)["log_loss"])


def test_learned_reward_recovers_the_known_one_on_unseen_scenarios(pilot):
    votes = rm.simulate_votes(*pilot[:2], "independent", participants=20)       # about 200 training votes
    data = rm.build_dataset(rm.select_votes(votes, "independent", synthetic=True)[0], *pilot[:2], "independent")
    train, test = data.take(data.split == "train"), data.take(data.split == "test")
    x = np.concatenate([test.xa, test.xb]).reshape(-1, len(feature_names()))
    truth = rm.predict_steps(rc.MockRewardModel("independent"), x)
    for model, _ in (rm.fit_linear(train, 0.1), rm.fit_mlp(train, 0.1, seeds=2, epochs=150)):
        assert np.corrcoef(truth, rm.predict_steps(model, x))[0, 1] > 0.8


@pytest.mark.parametrize("kind", ["linear", "mlp"])
def test_export_loads_in_the_composed_reward(data, tmp_path, kind):
    model, details = rm.fit_linear(data, 0.03) if kind == "linear" else rm.fit_mlp(data, 0.03, seeds=2, epochs=20)
    scores = {**details, **{s: {"votes": 0} for s in rm.SPLITS}}
    report = {"models": {"linear": scores, "mlp": scores}, "selected": kind, "status": "preliminary"}
    out = rm.save_models({"linear": model, "mlp": model}, report, tmp_path, "independent", synthetic=True)
    loaded = rc.load_reward_model(out)
    assert loaded.is_mock and loaded.info["kind"] == kind and loaded.info["profile"] == "independent"
    x = data.xa[0]
    assert np.allclose([loaded.reward(v) for v in x], rm.predict_steps(model, x))
    config = rc.RewardConfig(source="learned", reward_model=str(out))
    with pytest.raises(FileNotFoundError):                    # a retrained model needs a new normalizer
        rc.ComposedReward(config)
    rc.Normalizer().save(out / "normalizer.json")
    assert rc.ComposedReward(config).is_mock
    rm.save_models({"linear": model, "mlp": model}, report, tmp_path, "independent", synthetic=True)
    assert not (out / "normalizer.json").exists()


def test_features_never_seen_in_the_clips_have_no_effect(data):
    x = data.xa[0].copy()
    never = [feature_names().index(n) for n in ("person_state_FALLEN", *rc.OBLIGATION_FEATURES)]
    for model, _ in (rm.fit_linear(data, 0.03), rm.fit_mlp(data, 0.03, seeds=2, epochs=20)):
        before = rm.predict_steps(model, x)
        x2 = x.copy()
        x2[:, never] = 1.0
        assert np.allclose(before, rm.predict_steps(model, x2))
