"""One evaluation script for every model: same seeds, same success definition, CIs.

Examples
  python src/evaluate_models.py
  python src/evaluate_models.py --models ppo_lunar_lander_v3_original --rule rest
  python src/evaluate_models.py --backend numpy                # no PyTorch needed

Success = terminated, not game_over, lander asleep (Gymnasium's definition).
Outcomes: SUCCESS / CRASH / TIMEOUT. Saves to results/eval_results_run.csv by default.
"""
import argparse, math
from pathlib import Path

import numpy as np, pandas as pd, gymnasium as gym
from landing_rules import rest_action
from project_paths import resolve_model_path, resolve_output_path

DEFAULT = ["ppo_lunar_lander", "ppo_lunar_lander_custom",
           "ppo_lunar_lander_v2", "ppo_lunar_lander_v3_original",
           "ppo_lunar_lander_v4"]


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def load(name, backend):
    model_path = resolve_model_path(name)
    if backend == "numpy":
        from np_policy import NumpyPPO
        zip_path = (
            model_path
            if model_path.suffix.lower() == ".zip"
            else Path(str(model_path) + ".zip")
        )
        m = NumpyPPO(str(zip_path))
        return lambda obs: m.act(obs.astype(np.float32))
    from stable_baselines3 import PPO
    m = PPO.load(str(model_path))
    return lambda obs: int(m.predict(obs, deterministic=True)[0])


def run_episode(env, policy, seed, rule):
    obs, _ = env.reset(seed=seed)
    base = env.unwrapped
    done, total, steps = False, 0.0, 0
    while not done:
        a = policy(obs)
        if rule == "rest" and rest_action(obs) == 0:
            a = 0
        obs, r, te, tr, _ = env.step(a)
        total += r; steps += 1; done = te or tr
    if te and not base.game_over and not base.lander.awake:
        outcome = "SUCCESS"
    elif base.game_over:
        outcome = "CRASH"
    else:
        outcome = "TIMEOUT"
    return outcome, total, steps, obs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DEFAULT)
    ap.add_argument("--start", type=int, default=1000)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--rule", choices=["none", "rest"], default="none")
    ap.add_argument("--backend", choices=["sb3", "numpy"], default="sb3")
    ap.add_argument("--out", default="eval_results_run.csv")
    args = ap.parse_args()

    output_path = resolve_output_path(args.out)
    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing evaluation file: {output_path}"
        )

    env = gym.make("LunarLander-v3")
    rows, summary = [], []
    for name in args.models:
        policy = load(name, args.backend)
        res = [run_episode(env, policy, s, args.rule) for s in range(args.start, args.start + args.n)]
        for s, (o, R, t, obs) in zip(range(args.start, args.start + args.n), res):
            rows.append(dict(model=name, rule=args.rule, seed=s, outcome=o, reward=R, steps=t,
                             final_x=float(obs[0]), final_angle_deg=math.degrees(float(obs[4]))))
        k = sum(r[0] == "SUCCESS" for r in res)
        lo, hi = wilson(k, args.n)
        summary.append(dict(model=name, rule=args.rule, success_pct=100 * k / args.n,
                            ci95_lo=100 * lo, ci95_hi=100 * hi,
                            crashes=sum(r[0] == "CRASH" for r in res),
                            timeouts=sum(r[0] == "TIMEOUT" for r in res),
                            avg_reward=float(np.mean([r[1] for r in res]))))
        print(summary[-1], flush=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(pd.DataFrame(summary).round(1).to_string(index=False))