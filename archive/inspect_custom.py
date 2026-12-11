
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

from _paths import model_path

model = PPO.load(str(model_path("ppo_lunar_lander_custom")))
env = gym.make("LunarLander-v3")

for episode in range(3):

    obs, info = env.reset(seed=2000 + episode)

    total_reward = 0
    steps = 0
    terminated = False
    truncated = False

    while not (terminated or truncated):

        action, _ = model.predict(obs, deterministic=True)

        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        steps += 1

    print(f"\nEpisode {episode + 1}")
    print("Steps:", steps)
    print("Original reward:", round(total_reward, 2))
    print("Final observation:", np.round(obs, 3))
    print("Terminated:", terminated)
    print("Truncated:", truncated)
    print("Game over:", env.unwrapped.game_over)
    print("Lander awake:", env.unwrapped.lander.awake)

env.close()
