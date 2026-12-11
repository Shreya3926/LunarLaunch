
import gymnasium as gym
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from stable_baselines3 import PPO

# -----------------------------------------
# 1. Configuration
# -----------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT_DIR / "models" / "ppo_lunar_lander_v3_original"
OUTPUT_DIR = ROOT_DIR / "analysis" / "failure_analysis_rerun"

# Exact seeds from our previous 100-episode evaluation.
FAILURE_SEEDS = {
    1020: "CRASH",    # Episode 21
    1042: "TIMEOUT",  # Episode 43
    1051: "TIMEOUT",  # Episode 52
    1065: "TIMEOUT",  # Episode 66
    1069: "TIMEOUT",  # Episode 70
    1070: "CRASH",    # Episode 71
    1071: "TIMEOUT",  # Episode 72
    1094: "CRASH",    # Episode 95
    1096: "TIMEOUT"   # Episode 97
}

OUTPUT_DIR.mkdir(exist_ok=True)

# Load the preserved model.
model = PPO.load(str(MODEL_PATH))
env = gym.make("LunarLander-v3")

all_trajectories = []

# -----------------------------------------
# 2. Replay each failed episode
# -----------------------------------------

for seed, expected_outcome in FAILURE_SEEDS.items():

    obs, info = env.reset(seed=seed)

    terminated = False
    truncated = False
    steps = 0
    touchdown_step = None

    trajectory = []

    while not (terminated or truncated):

        action, _ = model.predict(obs, deterministic=True)
        action = int(action)

        next_obs, reward, terminated, truncated, info = env.step(action)

        steps += 1

        # Detect first both-leg contact.
        if (
            touchdown_step is None
            and next_obs[6] >= 0.5
            and next_obs[7] >= 0.5
        ):
            touchdown_step = steps

        trajectory.append({
            "seed": seed,
            "step": steps,
            "action": action,
            "reward": float(reward),
            "x": float(next_obs[0]),
            "y": float(next_obs[1]),
            "vx": float(next_obs[2]),
            "vy": float(next_obs[3]),
            "angle": float(next_obs[4]),
            "angular_velocity": float(next_obs[5]),
            "left_leg": int(next_obs[6]),
            "right_leg": int(next_obs[7]),
            "both_legs_contact": int(
                next_obs[6] >= 0.5 and next_obs[7] >= 0.5
            )
        })

        obs = next_obs

    base = env.unwrapped

    if terminated and not base.game_over and not base.lander.awake:
        actual_outcome = "SUCCESS"
    elif base.game_over:
        actual_outcome = "CRASH"
    else:
        actual_outcome = "TIMEOUT"

    print(
        f"Seed {seed} | Expected: {expected_outcome} | "
        f"Actual: {actual_outcome} | "
        f"Steps: {steps} | "
        f"Touchdown: {touchdown_step}"
    )

    if actual_outcome != expected_outcome:
        print("  WARNING: Outcome differs from previous evaluation.")

    all_trajectories.extend(trajectory)

    # -----------------------------------------
    # 3. Create a plot for this episode
    # -----------------------------------------

    df = pd.DataFrame(trajectory)

    fig, axes = plt.subplots(
        5, 1,
        figsize=(12, 13),
        sharex=True
    )

    fig.suptitle(
        f"Failure Analysis | Seed {seed} | {actual_outcome}",
        fontsize=15
    )

    # Plot 1: Position
    axes[0].plot(df["step"], df["x"], label="Horizontal position")
    axes[0].axhline(0.2, linestyle="--", label="Pad boundary")
    axes[0].axhline(-0.2, linestyle="--")
    axes[0].set_ylabel("X position")
    axes[0].legend()
    axes[0].grid(True)

    # Plot 2: Horizontal and vertical velocity
    axes[1].plot(df["step"], df["vx"], label="Horizontal velocity")
    axes[1].plot(df["step"], df["vy"], label="Vertical velocity")
    axes[1].set_ylabel("Velocity")
    axes[1].legend()
    axes[1].grid(True)

    # Plot 3: Angle
    axes[2].plot(df["step"], np.degrees(df["angle"]))
    axes[2].set_ylabel("Angle (degrees)")
    axes[2].grid(True)

    # Plot 4: Angular velocity
    axes[3].plot(df["step"], df["angular_velocity"])
    axes[3].set_ylabel("Angular velocity")
    axes[3].grid(True)

    # Plot 5: Actions
    axes[4].step(
        df["step"],
        df["action"],
        where="post"
    )
    axes[4].set_ylabel("Action")
    axes[4].set_xlabel("Simulation step")
    axes[4].set_yticks([0, 1, 2, 3])
    axes[4].set_yticklabels([
        "Do nothing",
        "Left engine",
        "Main engine",
        "Right engine"
    ])
    axes[4].grid(True)

    # Mark first both-leg contact on every plot.
    if touchdown_step is not None:
        for ax in axes:
            ax.axvline(
                touchdown_step,
                color="red",
                linestyle="--",
                label="First both-leg contact"
            )

    plt.tight_layout()

    filename = OUTPUT_DIR / f"episode_seed_{seed}.png"
    plt.savefig(filename, dpi=150)
    plt.close()

    # -----------------------------------------
    # 4. Inspect final 100 actions
    # -----------------------------------------

    last_100 = df.tail(100)

    action_counts = last_100["action"].value_counts().to_dict()

    print("  Last 100 actions:", {
        action: action_counts.get(action, 0)
        for action in range(4)
    })

# -----------------------------------------
# 5. Save complete trajectory data
# -----------------------------------------

env.close()

full_df = pd.DataFrame(all_trajectories)

full_df.to_csv(
    OUTPUT_DIR / "all_failure_trajectories.csv",
    index=False
)

print("\n========== ANALYSIS COMPLETE ==========")
print("Episodes analysed:", len(FAILURE_SEEDS))
print("Trajectory records:", len(full_df))
print("Output folder:", OUTPUT_DIR)
print("Full data: all_failure_trajectories.csv")
print("Individual episode plots: 9 PNG files")
