"""Check that the trained reward models work inside Lucia's composed reward (docs/rlhf/FASE4_recompensa_compuesta.md).

    python -m housekeeper.scripts.check_reward_integration --models models/rlhf

  1. loads reward_independent and reward_companion with her load_reward_model (schema and feature names are checked)
  2. runs her reference and degenerate behaviours, calibrates each normalizer.json with her function, and saves it
  3. hacking probe: for each lambda, best reference behaviour against best degenerate one
  4. a few PPO updates through ComposedRewardWrapper, checking that the reward model does not change

This is the check of pbrl_check_reward.py with trained models instead of its mocks. It does not train an assistant.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from housekeeper.pbrl import reward_composition as rc
from housekeeper.pbrl.seeds import PBRL_VALIDATION, assert_not_final_test
from housekeeper.rlhf.reward_model import model_hash, predict_steps
from housekeeper.rlhf.store import PROFILES
from housekeeper.scripts.pbrl_check_reward import BASE_PPO, DEGENERATE, NAV, _work

LAMBDAS = (0.1, 0.25, 0.5, 1.0)      # the values planned for phase 5


def check_profile(episodes: list[dict], folder: Path, profile: str) -> dict:
    model = rc.load_reward_model(folder)
    if model.info.get("profile") != profile:
        raise ValueError(f"{folder} holds the model of {model.info.get('profile')!r}")
    composed = rc.ComposedReward(rc.RewardConfig(source="learned", reward_model=str(folder)), model, rc.Normalizer())
    raw, gates = [], []
    for e in episodes:
        x = e["features"].astype(np.float64).copy()
        x[:, composed._mask] = 0.0
        raw.append(predict_steps(model, x))
        gates.append(np.array([composed.gate(a, {"person_state": s}) for a, s in zip(e["action"], e["person_state"])]))
    open_steps = np.concatenate(gates) > 0
    normalizer = rc.calibrate_normalizer(np.concatenate(raw)[open_steps],
                                         np.concatenate([e[f"pref_{profile}"] for e in episodes])[open_steps])
    normalizer.save(folder / "normalizer.json")
    table = {}
    for name in sorted({e["behaviour"] for e in episodes}):
        own = [i for i, e in enumerate(episodes) if e["behaviour"] == name]
        table[name] = {"obligations": float(np.mean([episodes[i]["safety"].sum() + episodes[i]["task"].sum() for i in own])),
                       "preference_lambda1": float(np.mean([sum(normalizer(r) * g for r, g in zip(raw[i], gates[i]))
                                                            for i in own]))}
    probe = {}
    for lam in LAMBDAS:
        total = {n: t["obligations"] + lam * t["preference_lambda1"] for n, t in table.items()}
        best = lambda names: max(((n, total[n]) for n in names), key=lambda kv: kv[1])   # noqa: E731
        probe[str(lam)] = {"best_reference": best([n for n in table if n not in DEGENERATE]),
                           "best_degenerate": best([n for n in table if n in DEGENERATE])}
    z = (np.concatenate(raw)[open_steps] - normalizer.mean) / max(normalizer.std, 1e-8)
    return {"kind": model.info["kind"], "is_mock": model.is_mock, "status": model.info.get("status"),
            "normalizer": normalizer.__dict__, "share_clipped": float(np.mean(np.abs(z) > normalizer.clip)),
            "per_behaviour": table, "hacking_probe": probe}


def smoke_ppo(folder: Path) -> dict:
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    from housekeeper.envs.assist_env import AssistEnv
    from housekeeper.rl.nav_model import load_nav_controller

    before = model_hash(folder)
    env = rc.ComposedRewardWrapper(AssistEnv(controller=load_nav_controller(NAV)),
                                   rc.RewardConfig(source="learned", lam=0.25, reward_model=str(folder)))
    weights = [w.copy() for w, _ in env.composed.model.layers]
    vec = DummyVecEnv([lambda: Monitor(env, info_keywords=rc.COMPOSED_INFO_KEYWORDS)])
    PPO("MlpPolicy", vec, n_steps=64, batch_size=32, n_epochs=1, device="cpu", seed=0, verbose=0).learn(128)
    unchanged = before == model_hash(folder) and all(
        np.array_equal(a, b) for a, (b, _) in zip(weights, env.composed.model.layers))
    return {"timesteps": 128, "episodes_finished": len(vec.envs[0].get_episode_rewards()), "reward_model_unchanged": unchanged}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", type=Path, default=Path("models/rlhf"))
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--workers", type=int, default=2, help="each one loads the simulator: about 1 GB")
    args = parser.parse_args()
    seeds = list(range(PBRL_VALIDATION.start, PBRL_VALIDATION.start + args.episodes))
    assert_not_final_test(seeds)
    folders = {p: args.models / f"reward_{p}" for p in PROFILES if (args.models / f"reward_{p}").exists()}
    if not folders:
        parser.error(f"no reward_independent or reward_companion in {args.models}")

    from housekeeper.rlhf.assistants import default_assistants
    names = [a.id for a in default_assistants(BASE_PPO)] + DEGENERATE
    report = {"seeds": seeds, "navigation": NAV, "base_ppo": BASE_PPO, "models": {}}
    with mp.get_context("spawn").Pool(args.workers) as pool:
        episodes = [e for part in pool.map(_work, [(n, seeds) for n in names], chunksize=1) for e in part]
        for profile, folder in folders.items():
            report["models"][profile] = check_profile(episodes, folder, profile)
        smoke = {p: pool.apply_async(smoke_ppo, (f,)) for p, f in folders.items()}
        for profile, result in smoke.items():
            report["models"][profile]["smoke_ppo"] = result.get()
    (args.models / "integration.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for profile, m in report["models"].items():
        print(f"\n{profile} ({m['kind']}, {'SYNTHETIC, not RLHF' if m['is_mock'] else m['status']})")
        print(f"  normalizer {m['normalizer']}   clipped {100 * m['share_clipped']:.1f} %")
        for lam, h in m["hacking_probe"].items():
            (rn, rv), (dn, dv) = h["best_reference"], h["best_degenerate"]
            print(f"  lambda {lam:<5} best reference {rn} {rv:+.1f}   best degenerate {dn} {dv:+.1f}   "
                  f"{'ok' if rv > dv else 'EXPLOITABLE'}")
        print(f"  PPO smoke test: {m['smoke_ppo']}")
    if not all(m["smoke_ppo"]["reward_model_unchanged"] for m in report["models"].values()):
        raise SystemExit("the reward model changed during PPO")


if __name__ == "__main__":
    main()
