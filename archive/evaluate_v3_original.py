
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

from _paths import model_path

model = PPO.load(str(model_path("ppo_lunar_lander_v3_original")))

env = gym.make("LunarLander-v3")

EPISODES = 100

rewards = []
successes = 0
crashes = 0
timeouts = 0

for episode in range(EPISODES):

    obs, info = env.reset(seed=1000 + episode)

    terminated = False
    truncated = False
    total_reward = 0

    while not (terminated or truncated):

        action, _ = model.predict(obs, deterministic=True)

        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += reward

    rewards.append(total_reward)

    base = env.unwrapped

    if terminated and not base.game_over and not base.lander.awake:
        successes += 1
    elif terminated and base.game_over:
        crashes += 1
    elif truncated:
        timeouts += 1

print("\n--- V3 ORIGINAL RESULTS ---")
print("Average reward:", round(np.mean(rewards), 2))
print("Best reward:", round(np.max(rewards), 2))
print("Worst reward:", round(np.min(rewards), 2))
print("Successful landings:", successes)
print("Crashes:", crashes)
print("Timeouts:", timeouts)
print("Success rate:", round(successes / EPISODES * 100, 2), "%")

env.close()
