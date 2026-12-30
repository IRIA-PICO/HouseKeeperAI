"""Train the Independent and Companion reward models from the exported votes.

    python -m housekeeper.scripts.train_reward_models --votes export.csv              real votes -> models/rlhf/
    python -m housekeeper.scripts.train_reward_models --synthetic                     pipeline check -> runs/rlhf_synthetic/

Vote format, what is discarded and how to read the results: docs/rlhf/MODELOS_RECOMPENSA.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from housekeeper.rlhf import reward_model as rm
from housekeeper.rlhf.store import PROFILES


def _line(name: str, s: dict) -> str:
    if not s["votes"]:
        return f"    {name:<24} no votes"
    acc = "   -" if s["accuracy"] is None else f"{100 * s['accuracy']:3.0f} % [{100 * s['accuracy_ci95'][0]:.0f}, {100 * s['accuracy_ci95'][1]:.0f}]"
    loss = f"   log-loss {s['log_loss']:.3f}" if "log_loss" in s else ""
    return f"    {name:<24} {s['votes']:4d} votes ({s['ties']} ties), {s['pairs']} pairs   accuracy {acc}{loss}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--votes", type=Path, nargs="+", help="CSV files exported by the voting app")
    parser.add_argument("--synthetic", action="store_true", help="simulate voters to check the pipeline (not RLHF)")
    parser.add_argument("--data", type=Path, default=Path("data/rlhf"), help="folder with the clip sets")
    parser.add_argument("--sets", nargs="+", default=["participants_v1"], help="clip sets of the synthetic check")
    parser.add_argument("--exclude-participants", nargs="+", default=[], help="sessions known not to be real people")
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(PROFILES))
    parser.add_argument("--out", type=Path, help="default: models/rlhf, or runs/rlhf_synthetic with --synthetic")
    args = parser.parse_args()
    if bool(args.votes) == args.synthetic:
        parser.error("give either --votes or --synthetic")
    out = args.out or Path("runs/rlhf_synthetic" if args.synthetic else "models/rlhf")
    if args.synthetic and "models" in out.parts:
        parser.error("synthetic models must stay out of models/")
    torch.set_num_threads(1)      # tiny matrices: more threads only make it slower
    clips = rm.Clips(args.data)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None

    trained = 0
    for profile in args.profiles:
        if args.synthetic:
            pairs = rm.load_pairs(args.data, args.sets)
            path = out / f"votes_{profile}.csv"
            rm.write_votes(rm.simulate_votes(pairs, clips, profile), path)
            files = [path]
        else:
            files = args.votes
        rows = rm.read_votes(files)
        votes, dropped = rm.select_votes(rows, profile, args.synthetic, tuple(args.exclude_participants))
        pairs = rm.load_pairs(args.data, {v["set_name"] for v in votes})
        votes, excluded = rm.drop_excluded(votes, pairs)
        if excluded:
            dropped["excluded pair"] = excluded
        print(f"\n{profile.upper()}: {len(votes)} usable votes of {len(rows)}; discarded: {dropped or 'none'}")
        if not votes:
            print("    nothing to train")
            continue
        data = rm.build_dataset(votes, pairs, clips, profile)
        try:
            models, report = rm.train_profile(data)
        except ValueError as error:
            print(f"    cannot train yet: {error}")
            continue
        report.update(profile=profile, excluded_participants=args.exclude_participants, synthetic=args.synthetic, discarded=dropped,
                      participants=len({v["participant"] for v in votes}),
                      votes_incomplete_sessions=sum(not rm._flag(v, "session_complete", "1") for v in votes))
        if args.synthetic:      # the true reward is known: does the learned one agree on unseen scenarios?
            test = data.take(data.split == "test")
            x = np.concatenate([test.xa, test.xb]).reshape(-1, test.xa.shape[-1])
            truth = rm.predict_steps(rm.MockRewardModel(profile), x)
            report["correlation_with_true_reward_on_test"] = {
                k: float(np.corrcoef(truth, rm.predict_steps(m, x))[0, 1]) for k, m in models.items()}
        folder = rm.save_models(models, report, out, profile, args.synthetic,
                                votes_sha256=[hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files],
                                git_commit=commit, trained_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
        (out / f"report_{profile}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        for kind, r in report["models"].items():
            print(f"  {kind} (l2 {r['l2']})" + ("   <- selected" if kind == report["selected"] else ""))
            for part in (*rm.SPLITS, "leave_one_scenario_out"):
                if part in r:
                    print(_line(part, r[part]))
        print("  manual profile (Lucia's hand-written terms, no training)")
        print(_line("test", report["manual_profile"]["test"]))
        if args.synthetic:
            print(f"  correlation with the true reward on test: {report['correlation_with_true_reward_on_test']}")
        print(f"  status: {'SYNTHETIC, not RLHF' if args.synthetic else report['status']}   saved in {folder}")
        trained += 1
    if trained:
        print(f"\nFigures: python -m housekeeper.scripts.plot_reward_models {out}   (needs matplotlib)")


if __name__ == "__main__":
    main()
