
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO
import numpy as np

root_dir = Path(__file__).resolve().parents[1]
model = PPO.load(str(root_dir / "models" / "ppo_lunar_lander_v3_original"))
env = gym.make("LunarLander-v3")

for episode in range(100):

    obs, info = env.reset(seed=1000 + episode)

    terminated = False
    truncated = False
    total_reward = 0

    while not (terminated or truncated):

        action, _ = model.predict(obs, deterministic=True)

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        total_reward += reward

    base = env.unwrapped

    success = (
        terminated
        and not base.game_over
        and not base.lander.awake
    )

    if not success:
        print(f"\nEpisode: {episode + 1}")
        print("Reward:", round(total_reward, 2))
        print("Terminated:", terminated)
        print("Truncated:", truncated)
        print("Game over:", base.game_over)
        print("Lander awake:", base.lander.awake)
        print("Final observation:", np.round(obs, 3))

env.close()
