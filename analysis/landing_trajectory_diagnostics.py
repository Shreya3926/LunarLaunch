
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

root_dir = Path(__file__).resolve().parents[1]
model = PPO.load(str(root_dir / "models" / "ppo_lunar_lander_v3_original"))
env = gym.make("LunarLander-v3")

for episode in range(100):

    obs, info = env.reset(seed=1000 + episode)

    terminated = False
    truncated = False
    first_contact = None
    total_reward = 0

    while not (terminated or truncated):

        action, _ = model.predict(obs, deterministic=True)

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        # Record first simultaneous contact of both legs
        if obs[6] == 1 and obs[7] == 1 and first_contact is None:
            first_contact = obs.copy()

    base = env.unwrapped

    success = (
        terminated
        and not base.game_over
        and not base.lander.awake
    )

    if not success:

        print(f"\n{'=' * 45}")
        print("Episode:", episode + 1)
        print("Outcome:", "CRASH" if base.game_over else "TIMEOUT")
        print("Total reward:", round(total_reward, 2))

        if first_contact is not None:
            print("\nFirst both-leg contact:")
            print("X:", round(float(first_contact[0]), 3))
            print("Y:", round(float(first_contact[1]), 3))
            print("VX:", round(float(first_contact[2]), 3))
            print("VY:", round(float(first_contact[3]), 3))
            print("Angle:", round(float(first_contact[4]), 3))
            print("Angular velocity:", round(float(first_contact[5]), 3))
        else:
            print("\nBoth legs never contacted simultaneously.")

        print("\nFinal state:")
        print("X:", round(float(obs[0]), 3))
        print("Angle:", round(float(obs[4]), 3))

env.close()
