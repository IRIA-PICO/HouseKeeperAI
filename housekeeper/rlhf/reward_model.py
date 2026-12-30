"""Reward models learned from human comparisons (PyTorch + Bradley-Terry), one per profile.

    r(x_t)            reward of one decision, x_t = transition_features(obs, action, info)
    R(clip)           sum of r over the decisions of the clip
    P(A preferred)    sigmoid(R(A) - R(B))            Bradley-Terry
    loss              cross-entropy with target 1 (A), 0 (B) or 0.5 (tie: "equal")  + L2

Two models: `linear` (r = w.z, convex, readable) and `mlp` (one small tanh layer, mean of several seeds).
What the model sees in training is what it sees in PPO (pbrl/reward_composition.py): the obligation features are 0
and the decisions where the reward is gated (ALERT, person fallen) do not count.

Real and synthetic votes never mix: a training run accepts one kind only, and a model trained on synthetic votes is
saved with is_mock = true. Vote format: docs/rlhf/MODELOS_RECOMPENSA.md. Entry point: scripts/train_reward_models.py.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from housekeeper.envs.actions import Action
from housekeeper.envs.person import PersonState
from housekeeper.envs.rewards import AssistRewardWeights
from housekeeper.pbrl.reward_composition import (MANUAL_PROFILES, OBLIGATION_FEATURES, MockRewardModel,
                                                 NumpyRewardModel, hand_components, save_reward_model)
from housekeeper.rlhf.analysis import wilson
from housekeeper.rlhf.features import feature_names
from housekeeper.rlhf.store import CHOICES, PROFILES

SPLITS = ("train", "val", "test")
L2_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)   # the strong end matters: real votes disagree
MIN_STD = 0.05               # a feature that hardly varies must not be blown up by the standardisation
MIN_RESPONSE_MS = 10_000     # a clip lasts 12 s: a faster answer did not watch it, whatever watched_fully says
MLP_MARGIN = 0.01            # validation log-loss the MLP must gain over the linear model to be chosen
# Below these numbers of decisive votes the model is saved as "preliminary".
MIN_TRAIN, MIN_TEST = 100, 30


# ------------------------------------------------------------------ votes
def read_votes(paths) -> list[dict]:
    rows = []
    for path in paths:
        with open(path, newline="", encoding="utf-8-sig") as f:
            rows += list(csv.DictReader(f))
    return rows


def _flag(row: dict, name: str, default: str = "0") -> bool:
    return str(row.get(name) or default).strip().lower() in ("1", "1.0", "true")


def select_votes(rows: list[dict], profile: str, synthetic: bool = False,
                 exclude: tuple[str, ...] = ()) -> tuple[list[dict], dict]:
    """Votes that can train the model of `profile`, and how many were discarded for each reason.
    `exclude`: participants left out by hand (for example an automated session recorded as real)."""
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}")
    kept, dropped, seen = [], Counter(), set()
    for row in sorted(rows, key=lambda r: float(r["answered_at"])):
        if row["choice"] not in CHOICES:
            raise ValueError(f"unknown choice {row['choice']!r}")
        key = (row["set_name"], row["pair_id"], row["participant"])
        reason = None
        if row["profile"] != profile:
            reason = "other profile"
        elif _flag(row, "synthetic") != synthetic:
            reason = "human vote in a synthetic run" if synthetic else "synthetic"
        elif not synthetic and row.get("vote_type") != "real":
            reason = "test vote" if row.get("vote_type") == "test" else "origin not confirmed (no vote_type)"
        elif row["participant"] in exclude:
            reason = "participant excluded by hand"
        elif row.get("response_ms") and float(row["response_ms"]) < MIN_RESPONSE_MS:
            reason = "answered before the clips could end"
        elif row["choice"] == "unsure":
            reason = "unsure"
        elif not _flag(row, "watched_fully"):
            reason = "clips not watched"
        elif key in seen:
            reason = "repeated by the same participant"
        if reason:
            dropped[reason] += 1
            continue
        seen.add(key)
        kept.append(row)
    return kept, dict(dropped)


# ------------------------------------------------------------------ clips and pairs
def load_pairs(root: Path, set_names) -> dict[tuple[str, str], dict]:
    """Every pair of the sets. Fails if a scenario or a clip appears in two splits (that would leak)."""
    pairs, scenario_split, clip_split = {}, {}, {}
    for name in sorted(set(set_names)):
        for p in json.loads((Path(root) / name / "pairs.json").read_text(encoding="utf-8")):
            if p["split"] not in SPLITS:
                raise ValueError(f"{name}/{p['pair_id']}: split must be one of {SPLITS}, got {p['split']!r}")
            if scenario_split.setdefault(p["scenario_id"], p["split"]) != p["split"]:
                raise ValueError(f"scenario {p['scenario_id']} is in two splits")
            for t in (p["trajectory_a"], p["trajectory_b"]):
                if clip_split.setdefault((name, t), p["split"]) != p["split"]:
                    raise ValueError(f"trajectory {t} is in two splits")
            pairs[name, p["pair_id"]] = p
    return pairs


@dataclass
class Clip:
    x: np.ndarray            # (T, F) features with the obligation columns at 0
    counts: np.ndarray       # (T,) 1, or 0 where PPO would switch the learned reward off
    manual: dict             # {profile: return of the hand-written preference terms}


class Clips:
    """Loads each trajectory once."""

    def __init__(self, root: Path):
        self.root, self._cache = Path(root), {}

    def __call__(self, set_name: str, trajectory_id: str) -> Clip:
        key = (set_name, trajectory_id)
        if key not in self._cache:
            with np.load(self.root / set_name / "trajectories" / f"{trajectory_id}.npz") as data:
                arrays = dict(data)
            meta = json.loads((self.root / set_name / "trajectories" / f"{trajectory_id}.json").read_text("utf-8"))
            if meta["feature_names"] != feature_names():
                raise ValueError(f"{trajectory_id}: recorded with other features than the environment's")
            x = arrays["features"].astype(np.float64)
            x[:, [feature_names().index(n) for n in OBLIGATION_FEATURES]] = 0.0
            actions, states = arrays["actions"], arrays["info_person_state"]
            counts = ((actions != int(Action.ALERT)) & (states != int(PersonState.FALLEN))).astype(np.float64)
            # clips are recorded with falls disabled, so fall_ignored is not stored: it is always 0
            infos = [{"fall_ignored": 0.0, **{k[5:]: v[t] for k, v in arrays.items() if k.startswith("info_")}}
                     for t in range(len(x))]
            manual = {p: float(sum(c * sum(hand_components(i, int(a), AssistRewardWeights(),
                                                           MANUAL_PROFILES[p])["preference"].values())
                                   for i, a, c in zip(infos, actions, counts))) for p in PROFILES}
            self._cache[key] = Clip(x, counts, manual)
        return self._cache[key]


@dataclass
class Dataset:
    """One row per vote. target = 1 if A was preferred, 0 if B, 0.5 for a tie."""
    xa: np.ndarray           # (N, T, F)
    xb: np.ndarray
    ma: np.ndarray           # (N, T)
    mb: np.ndarray
    target: np.ndarray       # (N,)
    manual: np.ndarray       # (N,) hand-written preference return of A minus B
    split: np.ndarray
    scenario: np.ndarray
    pair: np.ndarray
    clip_ids: list           # (set, trajectory a, trajectory b)

    def __len__(self):
        return len(self.target)

    def take(self, keep) -> "Dataset":
        keep = np.flatnonzero(keep)
        return Dataset(*(getattr(self, k)[keep] for k in ("xa", "xb", "ma", "mb", "target", "manual", "split",
                                                          "scenario", "pair")), [self.clip_ids[i] for i in keep])


def drop_excluded(votes: list[dict], pairs: dict) -> tuple[list[dict], int]:
    """Votes on pairs that pairs.json excludes (collision, no visible difference...) do not train the model."""
    kept = [v for v in votes if not pairs.get((v["set_name"], v["pair_id"]), {}).get("exclusion")]
    return kept, len(votes) - len(kept)


def build_dataset(votes: list[dict], pairs: dict, clips: Clips, profile: str) -> Dataset:
    if not votes:
        raise ValueError(f"no usable votes for the {profile} model")
    rows = []
    for v in votes:
        name, pair = v["set_name"], pairs.get((v["set_name"], v["pair_id"]))
        if pair is None:
            raise ValueError(f"vote on unknown pair {v['set_name']}/{v['pair_id']}")
        a, b = pair["trajectory_a"], pair["trajectory_b"]
        if {v["left_trajectory"], v["right_trajectory"]} != {a, b}:
            raise ValueError(f"{v['pair_id']}: the clips of the vote are not those of the pair")
        chosen = {"left": v["left_trajectory"], "right": v["right_trajectory"]}.get(v["choice"])
        if chosen and v.get("preferred_trajectory") and v["preferred_trajectory"] != chosen:
            raise ValueError(f"{v['pair_id']}: preferred_trajectory contradicts choice")
        ca, cb = clips(name, a), clips(name, b)
        if len(ca.x) != len(cb.x):
            raise ValueError(f"{v['pair_id']}: clips of different length cannot be compared by their sum")
        rows.append((ca, cb, 0.5 if chosen is None else float(chosen == a), pair, (name, a, b)))
    longest = max(len(r[0].x) for r in rows)
    pad = lambda z: np.pad(z, [(0, longest - len(z))] + [(0, 0)] * (z.ndim - 1))   # noqa: E731
    return Dataset(np.stack([pad(r[0].x) for r in rows]), np.stack([pad(r[1].x) for r in rows]),
                   np.stack([pad(r[0].counts) for r in rows]), np.stack([pad(r[1].counts) for r in rows]),
                   np.array([r[2] for r in rows]), np.array([r[0].manual[profile] - r[1].manual[profile] for r in rows]),
                   np.array([r[3]["split"] for r in rows]), np.array([r[3]["scenario_id"] for r in rows]),
                   np.array([r[3]["pair_id"] for r in rows]), [r[4] for r in rows])


# ------------------------------------------------------------------ models
@dataclass
class Scaler:
    mean: np.ndarray
    std: np.ndarray
    active: np.ndarray       # features that vary in the training clips; the others get weight 0

    @staticmethod
    def fit(data: Dataset) -> "Scaler":
        clips = {}
        for i, (name, a, b) in enumerate(data.clip_ids):   # each clip once, however many votes it has
            clips[name, a], clips[name, b] = data.xa[i][data.ma[i] > 0], data.xb[i][data.mb[i] > 0]
        x = np.concatenate(list(clips.values()))
        active = x.std(0) > 1e-6
        return Scaler(np.where(active, x.mean(0), 0.0), np.where(active, np.maximum(x.std(0), MIN_STD), 1.0), active)

    def __call__(self, x: np.ndarray) -> torch.Tensor:
        return torch.tensor((x - self.mean) / self.std * self.active, dtype=torch.float64)


def bt_loss(ra: torch.Tensor, rb: torch.Tensor, target: torch.Tensor, votes: torch.Tensor) -> torch.Tensor:
    """Bradley-Terry cross-entropy per vote; a tie is the target 0.5 (its minimum is at equal returns)."""
    return (F.binary_cross_entropy_with_logits(ra - rb, target, reduction="none") * votes).sum() / votes.sum()


def _tensors(data: Dataset, scaler: Scaler):
    """One row per pair with its mean target and number of votes. The loss is linear in the target, so this is
    exactly the per-vote loss, only faster."""
    t = lambda z: torch.tensor(z, dtype=torch.float64)   # noqa: E731
    votes = {}
    for i, key in enumerate(data.clip_ids):
        votes.setdefault(key, []).append(i)
    first = [v[0] for v in votes.values()]
    return (scaler(data.xa[first]), scaler(data.xb[first]), t(data.ma[first]), t(data.mb[first]),
            t([data.target[v].mean() for v in votes.values()]), t([float(len(v)) for v in votes.values()]))


def _returns(net, xa, xb, ma, mb):
    return (net(xa).squeeze(-1) * ma).sum(1), (net(xb).squeeze(-1) * mb).sum(1)


def _numpy_model(layers, scaler: Scaler, data: Dataset) -> NumpyRewardModel:
    """Lucia's frozen format, with the output bias set so that the mean reward on the training clips is 0."""
    layers = [(np.array(w), np.array(b)) for w, b in layers]
    raw = NumpyRewardModel(layers, feature_names(), "tanh", input_mean=scaler.mean, input_std=scaler.std)
    x, m = np.concatenate([data.xa, data.xb]), np.concatenate([data.ma, data.mb])
    layers[-1] = (layers[-1][0], layers[-1][1] - predict_steps(raw, x)[m > 0].mean())
    return NumpyRewardModel(layers, feature_names(), "tanh", input_mean=scaler.mean, input_std=scaler.std)


def fit_linear(train: Dataset, l2: float) -> tuple[NumpyRewardModel, dict]:
    scaler = Scaler.fit(train)
    batch = _tensors(train, scaler)
    w = torch.zeros((len(feature_names()), 1), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([w], max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = bt_loss(*_returns(lambda x: x @ w, *batch[:4]), *batch[4:]) + l2 * (w ** 2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return _numpy_model([(w.detach().numpy(), np.zeros(1))], scaler, train), {"l2": l2}


def fit_mlp(train: Dataset, l2: float, val: Dataset | None = None, hidden: int = 16, seeds: int = 5,
            epochs: int = 400, patience: int = 60, lr: float = 0.01) -> tuple[NumpyRewardModel, dict]:
    """Mean of `seeds` small networks. The mean is itself one MLP (hidden layers side by side), so it is exported
    exactly in the agreed format. With `val`, each network keeps its best epoch on validation."""
    scaler = Scaler.fit(train)
    batch = _tensors(train, scaler)
    val_batch = _tensors(val, scaler) if val is not None else None
    members, curves, stops = [], [], []
    for seed in range(seeds):
        gen = torch.Generator().manual_seed(seed)
        n = len(feature_names())
        params = [torch.randn((n, hidden), generator=gen, dtype=torch.float64) * math.sqrt(1 / n),
                  torch.zeros(hidden, dtype=torch.float64),
                  torch.randn((hidden, 1), generator=gen, dtype=torch.float64) * 0.1 * math.sqrt(1 / hidden)]
        params[0] *= torch.tensor(scaler.active[:, None])       # unseen features never contribute
        for p in params:
            p.requires_grad_(True)
        net = lambda x: torch.tanh(x @ params[0] + params[1]) @ params[2]   # noqa: E731
        optimizer = torch.optim.Adam(params, lr=lr)
        best, best_params, since, curve = math.inf, None, 0, []
        for epoch in range(epochs):
            optimizer.zero_grad()
            loss = bt_loss(*_returns(net, *batch[:4]), *batch[4:])
            (loss + l2 * ((params[0] ** 2).sum() + (params[2] ** 2).sum())).backward()
            optimizer.step()
            with torch.no_grad():
                held = float(bt_loss(*_returns(net, *val_batch[:4]), *val_batch[4:])) if val_batch else None
            curve.append((float(loss.detach()), held))
            if held is None:
                continue
            if held < best - 1e-5:
                best, best_params, since, stop = held, [p.detach().clone() for p in params], 0, epoch + 1
            else:
                since += 1
                if since >= patience:
                    break
        members.append([p.numpy() for p in (best_params or [p.detach() for p in params])])
        curves.append(curve)
        stops.append(stop if best_params else epochs)
    layers = [(np.concatenate([m[0] for m in members], 1), np.concatenate([m[1] for m in members])),
              (np.concatenate([m[2] for m in members], 0) / seeds, np.zeros(1))]
    # how much the networks disagree on the pairs: where it is high the model is guessing
    singles = [NumpyRewardModel([(m[0], m[1]), (m[2], np.zeros(1))], feature_names(), "tanh", input_mean=scaler.mean,
                                input_std=scaler.std) for m in members]
    data = val if val is not None else train
    spread = float(np.std([1 / (1 + np.exp(-pair_logits(s, data))) for s in singles], axis=0).mean())
    return _numpy_model(layers, scaler, train), {"l2": l2, "hidden": hidden, "seeds": seeds, "epochs_kept": stops,
                                                 "seed_disagreement": spread, "curves": curves}


# ------------------------------------------------------------------ evaluation
def predict_steps(model: NumpyRewardModel, x: np.ndarray) -> np.ndarray:
    """model.reward for an array (..., F) at once."""
    if model.input_mean is not None:
        x = (x - model.input_mean) / np.maximum(model.input_std, 1e-8)
    for i, (w, b) in enumerate(model.layers):
        x = x @ w + b
        if i < len(model.layers) - 1:
            x = np.tanh(x) if model.activation == "tanh" else np.maximum(x, 0.0)
    return x[..., 0]


def pair_logits(model: NumpyRewardModel, data: Dataset) -> np.ndarray:
    return (predict_steps(model, data.xa) * data.ma).sum(1) - (predict_steps(model, data.xb) * data.mb).sum(1)


def score(logits: np.ndarray, data: Dataset) -> dict:
    """Accuracy on the votes that chose a clip; log-loss on all of them, ties included (ln 2 = guessing)."""
    if not len(data):
        return {"votes": 0}
    decisive = data.target != 0.5
    hits = int(((logits > 0) == (data.target > 0.5))[decisive].sum())
    n = int(decisive.sum())
    loss = float(np.mean(np.logaddexp(0, logits) - data.target * logits))
    return {"votes": len(data), "decisive": n, "ties": int((~decisive).sum()), "pairs": len(set(data.pair)),
            "scenarios": len(set(data.scenario)), "accuracy": hits / n if n else None,
            "accuracy_ci95": list(wilson(hits, n)) if n else None, "log_loss": loss}


def _pick_l2(fit, train, val):
    if not len(val):
        raise ValueError("no votes in the validation scenarios: they are needed to choose the regularisation")
    tried = [(score(pair_logits((m := fit(l2))[0], val), val)["log_loss"], l2, m) for l2 in L2_GRID]
    best = min(tried, key=lambda t: (round(t[0], 4), -t[1]))    # equal loss: prefer the stronger regularisation
    return best[2][0], {**best[2][1], "l2_grid": {str(l2): loss for loss, l2, _ in tried}}


def cross_validate(data: Dataset, kind: str, l2: float) -> dict:
    """Leave one scenario out over ALL scenarios with the chosen l2. Less noisy than one small test split, but not a
    clean test: l2 was chosen with some of these scenarios. No early stopping, so the MLP can look worse here."""
    logits = np.zeros(len(data))
    for s in sorted(set(data.scenario)):
        rest, held = data.take(data.scenario != s), data.scenario == s
        model = fit_linear(rest, l2)[0] if kind == "linear" else fit_mlp(rest, l2, seeds=2, epochs=100)[0]
        logits[held] = pair_logits(model, data.take(held))
    return score(logits, data)


def train_profile(data: Dataset) -> tuple[dict[str, NumpyRewardModel], dict]:
    """Fits both models on train, chooses l2 (and the epoch) on val, and reports test once."""
    parts = {s: data.take(data.split == s) for s in SPLITS}
    if not (parts["train"].target != 0.5).any():
        raise ValueError("no decisive votes in the training scenarios")
    train, val = parts["train"], parts["val"]
    models, report = {}, {"models": {}}
    for kind, fit in (("linear", lambda l2: fit_linear(train, l2)), ("mlp", lambda l2: fit_mlp(train, l2, val))):
        models[kind], details = _pick_l2(fit, train, val)
        report["models"][kind] = {**details, **{s: score(pair_logits(models[kind], parts[s]), parts[s]) for s in SPLITS}}
        if len(set(data.scenario)) > 2:
            report["models"][kind]["leave_one_scenario_out"] = cross_validate(data, kind, details["l2"])
    losses = {k: report["models"][k]["val"]["log_loss"] for k in models}
    report["selected"] = "mlp" if losses["mlp"] < losses["linear"] - MLP_MARGIN else "linear"
    report["manual_profile"] = {s: {k: v for k, v in score(parts[s].manual, parts[s]).items() if k != "log_loss"}
                                for s in SPLITS}      # Lucia's hand-written profile: same question, no training
    report["guessing_log_loss"] = math.log(2)
    n_train, n_test = (int((parts[s].target != 0.5).sum()) for s in ("train", "test"))
    report["status"] = "ok" if n_train >= MIN_TRAIN and n_test >= MIN_TEST else "preliminary"
    names = np.array(feature_names())
    report["never_seen_features"] = [n for n in names[~Scaler.fit(train).active] if n not in OBLIGATION_FEATURES]
    linear = models["linear"]
    report["linear_weights"] = dict(zip(names.tolist(), linear.layers[0][0][:, 0].tolist()))
    pred = 1 / (1 + np.exp(-pair_logits(models[report["selected"]], data)))
    report["pairs"] = [{"pair_id": p, "scenario": str(data.scenario[i][0]), "split": str(data.split[i][0]),
                        "votes": int(i.sum()), "share_a": float(data.target[i].mean()), "predicted_a": float(pred[i][0])}
                       for p in sorted(set(data.pair)) for i in [data.pair == p]]
    return models, report


def save_models(models: dict, report: dict, out: Path, profile: str, synthetic: bool, **provenance) -> Path:
    """<out>/reward_<profile>_linear, _mlp, and reward_<profile> = the selected one (the folder PPO loads)."""
    for name, kind in (("_linear", "linear"), ("_mlp", "mlp"), ("", report["selected"])):
        folder = Path(out) / f"reward_{profile}{name}"
        (folder / "normalizer.json").unlink(missing_ok=True)    # calibrated for the previous weights
        m, r = models[kind], report["models"][kind]
        model = NumpyRewardModel(m.layers, m.feature_names, m.activation, is_mock=synthetic, input_mean=m.input_mean,
                                 input_std=m.input_std)
        save_reward_model(model, folder, profile=profile, masked_features=list(OBLIGATION_FEATURES),
                          trained_on="SYNTHETIC votes: pipeline check, not preferences" if synthetic else "human votes",
                          status="synthetic" if synthetic else report["status"], l2=r["l2"],
                          metrics={s: r[s] for s in SPLITS}, **provenance)
    return Path(out) / f"reward_{profile}"


def model_hash(folder: Path) -> str:
    with np.load(Path(folder) / "weights.npz") as arrays:
        return hashlib.sha256(b"".join(arrays[k].tobytes() for k in sorted(arrays.files))).hexdigest()


# ------------------------------------------------------------------ synthetic votes (pipeline check only)
def simulate_votes(pairs: dict, clips: Clips, profile: str, participants: int = 20, per_person: int = 15,
                   seed: int = 0) -> list[dict]:
    """Votes of simulated people who follow a KNOWN reward (the mock model of the profile). Marked synthetic=1."""
    rng = np.random.default_rng(seed)
    truth = MockRewardModel(profile)
    ids = sorted(k for k, p in pairs.items() if not p.get("exclusion"))
    gap = {}
    for key in ids:
        a, b = (clips(key[0], pairs[key][t]) for t in ("trajectory_a", "trajectory_b"))
        gap[key] = float((predict_steps(truth, a.x) * a.counts).sum() - (predict_steps(truth, b.x) * b.counts).sum())
    scale = 2.0 / np.std(list(gap.values()))
    rows = []
    for person in range(participants):
        for key in [ids[i] for i in rng.permutation(len(ids))[:per_person]]:
            p, logit = pairs[key], scale * gap[key]
            sides = [p["trajectory_a"], p["trajectory_b"]]
            a_left = rng.random() < 0.5
            left, right = sides if a_left else sides[::-1]
            if rng.random() < 0.03:
                choice = "unsure"
            elif abs(logit) < 0.5 and rng.random() < 0.6:
                choice = "equal"
            else:
                choice = "left" if (rng.random() < 1 / (1 + np.exp(-logit))) == a_left else "right"
            rows.append({"judgment_id": len(rows) + 1, "presentation_id": len(rows) + 1, "set_name": key[0],
                         "participant": f"sim_{profile}_{person}", "profile": profile, "pair_id": key[1],
                         "left_trajectory": left, "right_trajectory": right, "choice": choice,
                         "preferred_trajectory": {"left": left, "right": right}.get(choice, ""), "response_ms": 13000,
                         "watched_fully": 1, "answered_at": float(len(rows)), "synthetic": 1, "vote_type": "test",
                         "session_complete": 1})
    return rows


def write_votes(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
