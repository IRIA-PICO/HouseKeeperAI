"""Copy the two shared navigation controllers into models/nav/ with their metadata.

    python -m housekeeper.scripts.package_nav_models

Creates (never overwrites a model that exists):
    models/nav/dagger_s2_r4/    DAgger, student bcppo_s2, round 4         <- main reference
    models/nav/dagger_ppo_s2/   the same plus PPO fine-tuning in AssistEnv <- experimental alternative
each with final_model.zip, controller.json (read by housekeeper.rl.nav_model), train_config.json and
results.json. The previous models are untouched.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

DIAG = Path("results/diagnostics")
HIGH_MODEL = "models/ppo_curriculum/ppo01/latest.zip"

COMMON = {
    "observation_dim": 24,
    "action_dim": 2,
    "observation": ("NavEnv observation, built by housekeeper.envs.nav_env.build_nav_observation: "
                    "16 LiDAR beams / 4 m, goal distance / 6, cos and sin of the bearing, v, w, bumper, "
                    "previous action (2)"),
    "action": "[v, w] in [-1, 1]^2, scaled by housekeeper.envs.nav_env.action_to_velocity (max 0.6 m/s)",
    "lookahead": 0.4,
    "lookahead_note": ("metres along the A* path where AssistEnv places the waypoint. MUST be 0.4: with 1.0 "
                       "the model drives differently from what was validated"),
    "network": "SB3 PPO, MlpPolicy [64, 64], no VecNormalize, deterministic=True when driving",
    "ignores_is_final": True,
    "evaluated_with": f"Lucia's frozen assistive PPO ({HIGH_MODEL}), lookahead 0.4, no gate or speed cap",
    "final_test_used": False,
}

MODELS = {
    "dagger_s2_r4": {
        "source": "runs/dagger_s2_20261209-225640/round_04/model.zip",
        "train_config": "runs/dagger_s2_20261209-225640/config.json",
        "role": "main reference",
        "provenance": ("behaviour cloning + PPO in NavEnv (bcppo_s2) -> 4 DAgger rounds in AssistEnv, "
                       "expert = ScriptedController, student drives with lookahead 0.4, 60 episodes per "
                       "round, weighted aggregate (pre-collision x3, hard states x2) + 12,793 NavEnv demos"),
        "evals": {"3M": "assist_conf_dagger_s2_r4_*", "1M": "assist_dagger_s2_r4_20261210-001738",
                  "6M": "assist_fin_daggers2_6M_*"},
    },
    "dagger_ppo_s2": {
        "source": "runs/navppo_s2_20261210-094645/step_0102880/model.zip",
        "train_config": "runs/navppo_s2_20261210-094645/config.json",
        "role": "experimental alternative",
        "provenance": ("dagger_s2_r4 + ~103k steps of PPO inside AssistEnv with Lucia's assistive PPO frozen "
                       "(only the navigation net trains; lr 3e-5, clip 0.1, log_std -2.0, 20k critic warm-up)"),
        "evals": {"3M": "assist_fin_navppo_3M_*", "1M": "assist_fin_navppo_1M_*", "6M": "assist_fin_navppo_6M_*"},
    },
}
SCRIPTED = {"3M": "assist_conf_scripted_*", "6M": "assist_fin_scripted_6M_*"}
SEEDS = {"1M": "1_000_000+ (100 episodes)", "3M": "3_000_000+ (100 episodes)", "6M": "6_000_000+ (200 episodes)"}


def summary_of(pattern: str) -> dict:
    folder = sorted(DIAG.glob(pattern))[-1]
    d = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    return {"folder": folder.as_posix(), "episodes": d["episodes"],
            "collisions_per_episode": d["collisions_per_episode"], "collisions_per_100m": d["collisions_per_100m"],
            "episodes_with_collision": d["episodes_with_collision"], "person_collisions": d["person_collisions"],
            "stuck_events_2s": d["stuck_events_2s"], "metres_driven": d["metres_driven"],
            "help": f"{d['help']['delivered']}/{d['help']['requests']}",
            "falls_alerted": f"{d['falls']['alerted']}/{d['falls']['total']}"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    for name, spec in MODELS.items():
        out = Path("models/nav") / name
        if (out / "final_model.zip").exists():
            print(f"{out} already exists, left as it is")
            continue
        out.mkdir(parents=True)
        shutil.copy2(spec["source"], out / "final_model.zip")
        # the training configs hold absolute paths of this machine: store them relative to the repo
        root = str(Path.cwd())
        text = Path(spec["train_config"]).read_text(encoding="utf-8")
        text = text.replace((root + "\\").replace("\\", "\\\\"), "").replace(root.replace("\\", "\\\\") + "\\\\", "")
        (out / "train_config.json").write_text(text, encoding="utf-8")
        results = {"seeds": SEEDS,
                   "this_model": {k: summary_of(p) for k, p in spec["evals"].items()},
                   "scripted_controller_same_seeds": {k: summary_of(p) for k, p in SCRIPTED.items()}}
        (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        config = {**COMMON, "name": name, "role": spec["role"], "provenance": spec["provenance"],
                  "source_file": spec["source"], "sha256": sha256(out / "final_model.zip"),
                  "high_level_model_used_in_training_and_eval": HIGH_MODEL,
                  "high_level_sha256": sha256(Path(HIGH_MODEL))}
        (out / "controller.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        print(f"created {out}")


if __name__ == "__main__":
    main()
