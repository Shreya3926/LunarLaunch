
import gymnasium as gym
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from _paths import ROOT_DIR, model_path

# Load our best model
model = PPO.load(str(model_path("ppo_lunar_lander_v3_original")))
output_path = ROOT_DIR / "results" / "evaluation_v3_archive_run.csv"
if output_path.exists():
    raise FileExistsError(
        f"Refusing to overwrite existing evaluation file: {output_path}"
    )

# Evaluation settings
EPISODES = 100
SEEDS = [1000 + i for i in range(EPISODES)]

env = gym.make("LunarLander-v3")

results = []

for episode, seed in enumerate(SEEDS, start=1):

    obs, info = env.reset(seed=seed)

    terminated = False
    truncated = False
    total_reward = 0
    steps = 0

    while not (terminated or truncated):

        action, _ = model.predict(
            obs,
            deterministic=True
        )

        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        steps += 1

    base = env.unwrapped

    success = (
        terminated
        and not base.game_over
        and not base.lander.awake
    )

    if success:
        outcome = "SUCCESS"
    elif base.game_over:
        outcome = "CRASH"
    else:
        outcome = "TIMEOUT"

    results.append({
        "episode": episode,
        "seed": seed,
        "outcome": outcome,
        "reward": total_reward,
        "steps": steps,
        "x": float(obs[0]),
        "y": float(obs[1]),
        "vx": float(obs[2]),
        "vy": float(obs[3]),
        "angle": float(obs[4]),
        "angular_velocity": float(obs[5]),
        "left_leg": int(obs[6]),
        "right_leg": int(obs[7])
    })

    print(
        f"Episode {episode:3}/{EPISODES} | "
        f"{outcome:7} | "
        f"Reward: {total_reward:8.2f}"
    )

env.close()

# Save results
df = pd.DataFrame(results)
df.to_csv(output_path, index=False)

# Summary
successes = (df["outcome"] == "SUCCESS").sum()
crashes = (df["outcome"] == "CRASH").sum()
timeouts = (df["outcome"] == "TIMEOUT").sum()

print("\n========== FINAL EVALUATION ==========")
print("Successful landings:", successes)
print("Crashes:", crashes)
print("Timeouts:", timeouts)
print("Average reward:", round(df["reward"].mean(), 2))
print("Best reward:", round(df["reward"].max(), 2))
print("Worst reward:", round(df["reward"].min(), 2))
print("Success rate:", round(successes / EPISODES * 100, 2), "%")

print("\nResults saved to", output_path)
