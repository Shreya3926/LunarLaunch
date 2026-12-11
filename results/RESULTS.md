# LunarLaunch results

Seeds 1000-1999 unless stated. Deterministic policy. Success = terminated, not game_over, lander asleep (Gymnasium's definition).
Wilson 95% intervals.

## Main comparison (Stable-Baselines3 backend)

| Configuration | Success | 95% CI | Crashes | Timeouts | Avg reward |
|---|---:|---|---:|---:|---:|
| V3 PPO (300k steps) | 93.1% | 91.4-94.5 | 30 | 39 | 243.33 |
| V3 + rest rule | 96.9% | 95.6-97.8 | 30 | 1 | 245.09 |
| V4 PPO (800k steps) | 96.1% | 94.7-97.1 | 23 | 16 | 262.02 |
| V4 + rest rule | 96.6% | 95.3-97.6 | 23 | 11 | 262.19 |

## Earlier checkpoints (NumPy backend)

| Checkpoint | Steps | Success | Crashes | Timeouts |
|---|---:|---:|---:|---:|
| V1 | 100k | 0.1% | 6 | 993 |
| Custom shaped reward | 100k | 3.2% | 55 | 913 |
| V2 | 200k | 76.1% | 232 | 7 |

## Held-out seeds 2000-2999 (NumPy backend)

| Configuration | Success | 95% CI | Crashes | Timeouts |
|---|---:|---|---:|---:|
| V3 PPO | 94.8% | 93.2-96.0 | 21 | 31 |
| V3 + rest rule | 97.9% | 96.8-98.6 | 21 | 0 |
| V4 PPO | 95.9% | 94.5-97.0 | 18 | 23 |
| V4 + rest rule | 97.0% | 95.7-97.9 | 18 | 12 |
| V4 + near-ground rule (exploratory) | 98.1% | 97.1-98.8 | 19 | 0 |
| V3 + near-ground rule (exploratory) | 97.4% | 96.2-98.2 | 23 | 3 |

The near-ground rule (contact or y < 0.05, and nearly still -> no-op) is exploratory: it was designed after seeing V4's residual timeouts on seeds 1000-1999.

## Failure modes

- V3 timeouts (39): resting on terrain outside the pad at 13-16 degrees; policy alternates no-op / side engine, keeping the body awake.
- V3 crashes (three examined): left leg touches 7-9 steps before the right; spin begins at first single-leg contact.
- V4 timeouts after the rest rule (11 on seeds 1000-1999): lander upright at the pad centre, speed about 0, no leg-contact flag set, policy alternating no-op / right engine.

## Reproduce

See the README. The NumPy backend reproduced Stable-Baselines3 outcomes on 100/100 seeds (V3) and 998/1000 seeds (V4 + rest rule) in checks.