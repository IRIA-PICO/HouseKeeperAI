"""Seed registry: which seeds are used for what, and a guard that protects the final test.

Every number below is a range of `env.reset(seed=...)`. Keeping them in ONE place is how we make sure that
(a) a policy is never tuned on the seeds it is finally judged on and (b) the final test is used once.

    range                purpose                                         status
    ---------------------------------------------------------------------------------------------------
    25000-25199          model selection (assistive PPO, steps 1-2)      used
    26000-26199          original vs adapted comparison (step 4)         used
    30000-39999          tuning: periodic evaluation DURING training     in use
    40000-49999          FINAL TEST (reserved, one single evaluation)    NEVER touched until the end
    50000-50999          scenario bank for preference clips (Iria)       new
    51000-51199          PbRL validation: lambda sweeps, checkpoints     new
    52000-52099          safety checks (shield tests)                    new

PPO training does not use fixed seeds (each worker draws its own); the ranges above are only for evaluation
and for the scenarios that humans see.
"""

from __future__ import annotations

from collections.abc import Iterable

FINAL_TEST = range(40_000, 50_000)
TUNING = range(30_000, 40_000)
PREFERENCE_SCENARIOS = range(50_000, 51_000)
PBRL_VALIDATION = range(51_000, 51_200)
SAFETY_CHECKS = range(52_000, 52_100)


class FinalTestSeedError(RuntimeError):
    """Raised when code tries to use a reserved final-test seed without saying so explicitly."""


def assert_not_final_test(seeds: Iterable[int], allow_final_test: bool = False) -> None:
    """Call this at the top of every evaluation script that accepts seeds from the command line.

    The final test is allowed only with the explicit flag `allow_final_test=True`, which the final
    evaluation script sets after printing a warning. Everything else (tuning, lambda sweeps,
    checkpoint selection) must stay out of 40000-49999.
    """
    used = [int(s) for s in seeds if int(s) in FINAL_TEST]
    if used and not allow_final_test:
        raise FinalTestSeedError(
            f"{len(used)} seeds in the reserved final-test range 40000-49999 (first: {used[0]}). "
            "Choose seeds from housekeeper/pbrl/seeds.py or pass allow_final_test=True ON PURPOSE.")
