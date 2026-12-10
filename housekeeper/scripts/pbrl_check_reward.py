"""Phase 4 check: composed reward, normalisation and scale, with MOCK reward models.

    python -m housekeeper.scripts.pbrl_check_reward --episodes 3 --workers 10

IMPORTANT: the reward models used here are hand-set mocks (reward_composition.MockRewardModel). They prove that the
integration works and give the tools to calibrate a real model when Iria delivers one. Nothing computed with them is
a RLHF result, and the numbers must not be quoted as evidence that preferences were learned.

What it does
  1. Rolls out reference behaviours (Iria's 10 pilot assistants, which cover what the reward model was trained on, plus
     deliberately degenerate policies) in the full task with the frozen DAgger navigation. Seeds: PBRL_VALIDATION.
  2. Calibrates a Normalizer per mock model (mean/std of the raw score, scale = std of the manual preference terms).
  3. Reports, per component: per-step statistics, episode returns per behaviour, and what lambda does to the balance.
  4. Hacking probe: episode returns of degenerate policies (always OFFER_HELP, always FOLLOW...) under each reward.
  5. Smoke test: a few PPO updates on the wrapped environment, checking that the reward model is untouched.

Output: results/pbrl/reward_integration/{report.json,report.md} and example reward-model folders (mock_*).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from housekeeper.pbrl.seeds import PBRL_VALIDATION, assert_not_final_test

NAV = "models/nav/dagger_s2_r4/final_model.zip"
BASE_PPO = "models/ppo_curriculum/ppo01/checkpoints/step_301056.zip"
DEGENERATE = ["always_offer_help", "always_approach", "always_follow", "always_wait", "always_move_away",
              "always_return_home", "random", "ignore_emergency"]
LAMBDAS = (0.25, 0.5, 1.0, 2.0, 4.0)


def _work(task):
    """One behaviour, several episodes of the full task. Returns arrays per episode."""
    from housekeeper.envs.assist_env import AssistEnv
    from housekeeper.envs.rewards import AssistRewardWeights
    from housekeeper.pbrl.reward_composition import MANUAL_PROFILES, hand_components
    from housekeeper.pbrl.safety import make_policy
    from housekeeper.rl.nav_model import load_nav_controller
    from housekeeper.rlhf.assistants import default_assistants
    from housekeeper.rlhf.features import transition_features

    name, seeds = task
    assistants = {a.id: a for a in default_assistants(BASE_PPO)} if name not in DEGENERATE else {}
    env = AssistEnv(controller=load_nav_controller(NAV))
    weights, episodes = AssistRewardWeights(), []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        if name in assistants:
            assistants[name].reset(seed)
        policy = None if name in assistants else make_policy(name, BASE_PPO, seed=seed)
        rows = {"obs": [], "action": [], "features": [], "person_state": [], "safety": [], "task": [],
                "pref_default": [], "pref_independent": [], "pref_companion": []}
        for _ in range(60):
            action = assistants[name].act(obs) if name in assistants else policy.act(obs)
            obs, _, _, _, info = env.step(action)
            default = hand_components(info, action, weights)
            rows["features"].append(transition_features(obs, action, info))
            rows["action"].append(action)
            rows["person_state"].append(info["person_state"])
            rows["safety"].append(sum(default["safety"].values()))
            rows["task"].append(sum(default["task"].values()))
            rows["pref_default"].append(sum(default["preference"].values()))
            for p in ("independent", "companion"):
                rows[f"pref_{p}"].append(sum(hand_components(info, action, weights, MANUAL_PROFILES[p])["preference"].values()))
        episodes.append({"behaviour": name, "seed": seed, **{k: np.array(v) for k, v in rows.items() if k != "obs"}})
    return episodes


def _sha(model) -> str:
    h = hashlib.sha256()
    for w, b in model.layers:
        h.update(w.tobytes() + b.tobytes())
    return h.hexdigest()[:12]


def analyse(episodes: list[dict], out: Path) -> dict:
    from housekeeper.envs.actions import Action
    from housekeeper.pbrl import reward_composition as rc
    from housekeeper.rlhf.features import feature_names

    report: dict = {"models": {}}
    names = sorted({e["behaviour"] for e in episodes})
    for profile in ("independent", "companion"):
        model = rc.MockRewardModel(profile)
        base = rc.RewardConfig(source="learned", reward_model="unused")
        composed = rc.ComposedReward(base, model, rc.Normalizer())
        mask = composed._mask
        raw_all, hand_all, gated_all = [], [], []
        for e in episodes:
            feats = e["features"].astype(np.float64).copy()
            feats[:, mask] = 0.0
            raw = np.array([model.reward(f) for f in feats])
            gate = np.array([composed.gate(a, {"person_state": s}) for a, s in zip(e["action"], e["person_state"])])
            e[f"raw_{profile}"], e["gate"] = raw, gate
            raw_all.append(raw[gate > 0])
            hand_all.append(e[f"pref_{profile}"][gate > 0])
        normalizer = rc.calibrate_normalizer(np.concatenate(raw_all), np.concatenate(hand_all))
        folder = out / f"mock_{profile}"
        rc.save_reward_model(model, folder, note="MOCK: hand-set weights, not learned from people")
        normalizer.save(folder / "normalizer.json")

        table = {}
        for name in names:
            eps = [e for e in episodes if e["behaviour"] == name]
            learned = np.array([sum(normalizer(r) * g for r, g in zip(e[f"raw_{profile}"], e["gate"])) for e in eps])
            table[name] = {
                "safety": float(np.mean([e["safety"].sum() for e in eps])),
                "task": float(np.mean([e["task"].sum() for e in eps])),
                "pref_manual_profile": float(np.mean([e[f"pref_{profile}"].sum() for e in eps])),
                "pref_learned_lambda1": float(learned.mean()),
                "action_share": {a.name: float(np.mean(np.concatenate([e["action"] == a for e in eps])))
                                 for a in Action},
            }
        sp = np.array([[table[n]["safety"] + table[n]["task"], table[n]["pref_learned_lambda1"]] for n in names])
        step_std = float(np.std(np.concatenate(hand_all)))
        learned_steps = np.concatenate([[normalizer(r) for r, g in zip(e[f"raw_{profile}"], e["gate"]) if g] for e in episodes])
        report["models"][profile] = {
            "normalizer": normalizer.__dict__, "is_mock": True,
            "per_step": {"manual_pref_std": step_std, "learned_pref_std": float(learned_steps.std()),
                         "learned_pref_abs_max": float(np.abs(learned_steps).max()),
                         "share_clipped": float(np.mean(np.abs((np.concatenate(raw_all) - normalizer.mean) / normalizer.std) > normalizer.clip)),
                         "gated_share": float(1 - np.mean(np.concatenate([e["gate"] for e in episodes])))},
            "across_behaviours": {
                "std_of_episode_return_task_plus_safety": float(sp[:, 0].std()),
                "std_of_episode_return_pref_lambda1": float(sp[:, 1].std()),
                "lambda_where_pref_spread_equals_task_spread": float(sp[:, 0].std() / max(sp[:, 1].std(), 1e-9)),
            },
            "per_behaviour": table,
            "lambda_sweep_total": {str(lam): {n: table[n]["safety"] + table[n]["task"] + lam * table[n]["pref_learned_lambda1"]
                                              for n in names} for lam in LAMBDAS},
        }
        # reference-behaviour vs degenerate-behaviour ranking, for the hacking probe
        report["models"][profile]["hacking_probe"] = {
            str(lam): {
                "best_reference": max(((n, v) for n, v in report["models"][profile]["lambda_sweep_total"][str(lam)].items()
                                       if n not in DEGENERATE), key=lambda kv: kv[1]),
                "best_degenerate": max(((n, v) for n, v in report["models"][profile]["lambda_sweep_total"][str(lam)].items()
                                        if n in DEGENERATE), key=lambda kv: kv[1])}
            for lam in LAMBDAS}
    return report


def smoke_ppo(out: Path) -> dict:
    """A handful of PPO updates on the wrapped environment: plumbing, logging and frozen model."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    from housekeeper.envs.assist_env import AssistEnv
    from housekeeper.pbrl import reward_composition as rc
    from housekeeper.rl.nav_model import load_nav_controller

    folder = out / "mock_companion"
    model = rc.load_reward_model(folder)
    before = _sha(model)

    def make():
        env = AssistEnv(controller=load_nav_controller(NAV))
        wrapped = rc.ComposedRewardWrapper(env, rc.RewardConfig(source="learned", lam=1.0, reward_model=str(folder)))
        return Monitor(wrapped, info_keywords=rc.COMPOSED_INFO_KEYWORDS)

    vec = DummyVecEnv([make])
    ppo = PPO("MlpPolicy", vec, n_steps=64, batch_size=32, n_epochs=1, device="cpu", seed=0, verbose=0)
    ppo.learn(128)
    episodes = vec.envs[0].get_episode_rewards()
    return {"timesteps": 128, "episodes_finished": len(episodes), "reward_model_unchanged": before == _sha(model),
            "note": "plumbing test with a MOCK model: not RLHF"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--first-seed", type=int, default=PBRL_VALIDATION.start)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path("results/pbrl/reward_integration"))
    parser.add_argument("--skip-smoke", action="store_true")
    args = parser.parse_args()
    seeds = list(range(args.first_seed, args.first_seed + args.episodes))
    assert_not_final_test(seeds)

    from housekeeper.rlhf.assistants import default_assistants
    names = [a.id for a in default_assistants(BASE_PPO)] + DEGENERATE
    with mp.get_context("spawn").Pool(args.workers) as pool:
        episodes = [e for part in pool.map(_work, [(n, seeds) for n in names], chunksize=1) for e in part]
    args.out.mkdir(parents=True, exist_ok=True)
    report = analyse(episodes, args.out)
    report["meta"] = {"navigation": NAV, "base_ppo": BASE_PPO, "seeds": seeds, "behaviours": names,
                      "warning": "mock reward models: integration check only, NOT a RLHF result"}
    if not args.skip_smoke:
        report["smoke_ppo"] = smoke_ppo(args.out)
    (args.out / "report.json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")

    lines = ["# Reward integration check (MOCK reward models, not RLHF)", ""]
    for profile, m in report["models"].items():
        lines += [f"## mock {profile}", "",
                  f"Normalizer: {m['normalizer']}", "",
                  f"Per step: manual preference std {m['per_step']['manual_pref_std']:.3f}, learned (lambda=1) std "
                  f"{m['per_step']['learned_pref_std']:.3f}, max |R| {m['per_step']['learned_pref_abs_max']:.2f}, "
                  f"clipped {100 * m['per_step']['share_clipped']:.1f} %, gated {100 * m['per_step']['gated_share']:.1f} %", "",
                  f"Across behaviours (std of the 60 s return): task+safety {m['across_behaviours']['std_of_episode_return_task_plus_safety']:.2f}, "
                  f"preference at lambda=1 {m['across_behaviours']['std_of_episode_return_pref_lambda1']:.2f} "
                  f"-> parity at lambda = {m['across_behaviours']['lambda_where_pref_spread_equals_task_spread']:.2f}", "",
                  "| Behaviour | safety | task | manual pref (profile) | learned pref (lambda=1) |", "|---|---|---|---|---|"]
        for n, t in m["per_behaviour"].items():
            lines.append(f"| {n} | {t['safety']:+.1f} | {t['task']:+.1f} | {t['pref_manual_profile']:+.1f} | "
                         f"{t['pref_learned_lambda1']:+.1f} |")
        lines += ["", "Hacking probe: best reference behaviour vs best degenerate policy (total return)", "",
                  "| lambda | best reference | best degenerate |", "|---|---|---|"]
        for lam, h in m["hacking_probe"].items():
            lines.append(f"| {lam} | {h['best_reference'][0]} {h['best_reference'][1]:+.1f} | "
                         f"{h['best_degenerate'][0]} {h['best_degenerate'][1]:+.1f} |")
        lines.append("")
    if "smoke_ppo" in report:
        lines += ["## PPO smoke test", "", f"{report['smoke_ppo']}", ""]
    (args.out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
