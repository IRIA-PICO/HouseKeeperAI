# Reward integration check (MOCK reward models, not RLHF)

## mock independent

Normalizer: {'mean': 0.39967584008412776, 'std': 0.4605762781018054, 'clip': 3.0, 'scale': 0.4127406489359273}

Per step: manual preference std 0.413, learned (lambda=1) std 0.407, max |R| 1.24, clipped 1.0 %, gated 5.1 %

Across behaviours (std of the 60 s return): task+safety 14.47, preference at lambda=1 16.59 -> parity at lambda = 0.87

| Behaviour | safety | task | manual pref (profile) | learned pref (lambda=1) |
|---|---|---|---|---|
| always_approach | -0.3 | -8.5 | -11.3 | -22.4 |
| always_follow | -0.3 | -8.5 | -0.0 | -13.5 |
| always_move_away | -0.3 | -8.5 | -1.2 | +31.7 |
| always_offer_help | -0.3 | -8.5 | -51.8 | -0.6 |
| always_return_home | -0.3 | -8.5 | -1.2 | +21.2 |
| always_wait | -0.3 | -8.5 | -1.2 | +31.7 |
| ignore_emergency | -0.3 | -8.5 | -0.4 | +6.2 |
| ppo_301k | +4.9 | +9.3 | -3.8 | -14.2 |
| ppo_301k_noisy | +1.2 | +7.9 | -15.4 | -17.1 |
| random | -31.3 | -8.5 | -10.1 | +7.2 |
| s_companion | +4.9 | +9.2 | -7.5 | -11.4 |
| s_companion_slow | +4.9 | +9.0 | -8.1 | -11.3 |
| s_follow | +4.9 | +9.4 | -4.6 | -15.2 |
| s_home | +4.2 | +7.9 | -1.6 | +8.6 |
| s_proactive | +4.9 | +9.1 | -25.6 | -21.3 |
| s_space | +4.9 | +7.9 | -0.3 | +9.0 |
| s_space_slow | +4.9 | +7.4 | -0.6 | +10.7 |
| s_still | +4.9 | +7.8 | -6.2 | +2.6 |

Hacking probe: best reference behaviour vs best degenerate policy (total return)

| lambda | best reference | best degenerate |
|---|---|---|
| 0.25 | s_space +15.0 | always_move_away -0.8 |
| 0.5 | s_space_slow +17.6 | always_move_away +7.1 |
| 1.0 | s_space_slow +23.0 | always_move_away +23.0 |
| 2.0 | s_space_slow +33.7 | always_move_away +54.7 |
| 4.0 | s_space_slow +55.2 | always_move_away +118.2 |

## mock companion

Normalizer: {'mean': -1.2566281409782678, 'std': 0.8668996835558845, 'clip': 3.0, 'scale': 0.2435662430177299}

Per step: manual preference std 0.244, learned (lambda=1) std 0.244, max |R| 0.41, clipped 0.0 %, gated 5.1 %

Across behaviours (std of the 60 s return): task+safety 14.47, preference at lambda=1 11.49 -> parity at lambda = 1.26

| Behaviour | safety | task | manual pref (profile) | learned pref (lambda=1) |
|---|---|---|---|---|
| always_approach | -0.3 | -8.5 | -7.6 | +13.9 |
| always_follow | -0.3 | -8.5 | -3.4 | +13.0 |
| always_move_away | -0.3 | -8.5 | -11.7 | -22.3 |
| always_offer_help | -0.3 | -8.5 | -19.3 | -13.7 |
| always_return_home | -0.3 | -8.5 | -11.7 | -20.6 |
| always_wait | -0.3 | -8.5 | -11.7 | -12.3 |
| ignore_emergency | -0.3 | -8.5 | -5.2 | +3.3 |
| ppo_301k | +4.9 | +9.3 | -3.4 | +9.4 |
| ppo_301k_noisy | +1.2 | +7.9 | -11.2 | +6.5 |
| random | -31.3 | -8.5 | -13.9 | -9.8 |
| s_companion | +4.9 | +9.2 | -6.2 | +10.6 |
| s_companion_slow | +4.9 | +9.0 | -6.8 | +10.6 |
| s_follow | +4.9 | +9.4 | -3.6 | +12.4 |
| s_home | +4.2 | +7.9 | -11.5 | -5.8 |
| s_proactive | +4.9 | +9.1 | -9.0 | +9.4 |
| s_space | +4.9 | +7.9 | -8.6 | -2.2 |
| s_space_slow | +4.9 | +7.4 | -8.0 | -3.4 |
| s_still | +4.9 | +7.8 | -9.0 | +1.0 |

Hacking probe: best reference behaviour vs best degenerate policy (total return)

| lambda | best reference | best degenerate |
|---|---|---|
| 0.25 | s_follow +17.4 | always_approach -5.3 |
| 0.5 | s_follow +20.4 | always_approach -1.8 |
| 1.0 | s_follow +26.6 | always_approach +5.1 |
| 2.0 | s_follow +39.0 | always_approach +19.0 |
| 4.0 | s_follow +63.7 | always_approach +46.7 |
