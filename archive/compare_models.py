
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

from _paths import model_path

# Load both trained models
models = {
    "PPO v2 (Original Reward)": PPO.load(str(model_path("ppo_lunar_lander_v2"))),
    "PPO Custom (Shaped Reward)": PPO.load(str(model_path("ppo_lunar_lander_custom")))
}

# Evaluate both in the ORIGINAL environment
EPISODES = 50

for model_name, model in models.items():

    env = gym.make("LunarLander-v3")

    rewards = []
    successful_landings = 0
    crashes = 0
    time_limits = 0

    print(f"\nEvaluating: {model_name}")

    for episode in range(EPISODES):

        observation, info = env.reset(seed=1000 + episode)

        total_reward = 0
        terminated = False
        truncated = False

        while not (terminated or truncated):

            action, _ = model.predict(
                observation,
                deterministic=True
            )

            observation, reward, terminated, truncated, info = (
                env.step(action)
            )

            total_reward += reward

        rewards.append(total_reward)

        # Inspect the underlying LunarLander state
        base_env = env.unwrapped

        if terminated and not base_env.game_over and not base_env.lander.awake:
            successful_landings += 1
        elif terminated and base_env.game_over:
            crashes += 1
        elif truncated:
            time_limits += 1

    print("\nResults:")
    print("Average reward:", round(np.mean(rewards), 2))
    print("Best reward:", round(np.max(rewards), 2))
    print("Worst reward:", round(np.min(rewards), 2))
    print("Successful landings:", successful_landings)
    print("Crashes:", crashes)
    print("Time limits:", time_limits)
    print(
        "Landing success rate:",
        round(successful_landings / EPISODES * 100, 2),
        "%"
    )

    env.close()
