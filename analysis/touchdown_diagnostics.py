
import gymnasium as gym
import csv
import math
from pathlib import Path
from stable_baselines3 import PPO

# Load our best trained model. We are NOT training or modifying it.
ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT_DIR / "models" / "ppo_lunar_lander_v3_original"
OUTPUT_PATH = ROOT_DIR / "results" / "touchdown_diagnostics_run.csv"
EPISODES = 100

if OUTPUT_PATH.exists():
    raise FileExistsError(
        f"Refusing to overwrite existing diagnostics: {OUTPUT_PATH}"
    )

model = PPO.load(str(MODEL_PATH))
env = gym.make("LunarLander-v3")

results = []

for episode in range(EPISODES):
    seed = 1000 + episode
    obs, info = env.reset(seed=seed)

    terminated = False
    truncated = False
    total_reward = 0
    steps = 0

    # Stores the first moment both legs touch the ground.
    touchdown = None

    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)

        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        steps += 1

        # Capture the first observation where BOTH legs are touching.
        if touchdown is None and obs[6] >= 0.5 and obs[7] >= 0.5:
            touchdown = {
                "touchdown_x": float(obs[0]),
                "touchdown_y": float(obs[1]),
                "touchdown_vx": float(obs[2]),
                "touchdown_vy": float(obs[3]),
                "touchdown_angle_rad": float(obs[4]),
                "touchdown_angle_deg": math.degrees(float(obs[4])),
                "touchdown_angular_velocity": float(obs[5]),
                "touchdown_step": steps
            }

    base = env.unwrapped

    if terminated and not base.game_over and not base.lander.awake:
        outcome = "SUCCESS"
    elif base.game_over:
        outcome = "CRASH"
    else:
        outcome = "TIMEOUT"

    row = {
        "episode": episode + 1,
        "seed": seed,
        "outcome": outcome,
        "reward": round(total_reward, 2),
        "steps": steps,
        "had_both_leg_contact": touchdown is not None,
        "final_x": float(obs[0]),
        "final_y": float(obs[1]),
        "final_vx": float(obs[2]),
        "final_vy": float(obs[3]),
        "final_angle_deg": math.degrees(float(obs[4]))
    }

    # If both legs never touched, leave touchdown fields blank.
    if touchdown is not None:
        row.update(touchdown)
    else:
        row.update({
            "touchdown_x": "",
            "touchdown_y": "",
            "touchdown_vx": "",
            "touchdown_vy": "",
            "touchdown_angle_rad": "",
            "touchdown_angle_deg": "",
            "touchdown_angular_velocity": "",
            "touchdown_step": ""
        })

    results.append(row)

    print(
        f"Episode {episode + 1:3}/{EPISODES} | "
        f"{outcome:7} | "
        f"Reward: {total_reward:8.2f} | "
        f"Both-leg contact: {touchdown is not None}"
    )

env.close()

# Save all episode data.
with open(OUTPUT_PATH, "x", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

# Print a quick summary.
successes = sum(r["outcome"] == "SUCCESS" for r in results)
crashes = sum(r["outcome"] == "CRASH" for r in results)
timeouts = sum(r["outcome"] == "TIMEOUT" for r in results)
contacts = sum(r["had_both_leg_contact"] for r in results)

print("\n========== TOUCHDOWN DIAGNOSTICS ==========")
print("Successful landings:", successes)
print("Crashes:", crashes)
print("Timeouts:", timeouts)
print("Episodes with both-leg contact:", contacts)
print("Saved to", OUTPUT_PATH)