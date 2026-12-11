
import gymnasium as gym
from _paths import add_src_to_path

add_src_to_path()

from custom_env import RewardWrapper

env = RewardWrapper(gym.make("LunarLander-v3"))

observation, info = env.reset(seed=42)

total_reward = 0
step_count = 0

terminated = False
truncated = False

while not (terminated or truncated):

    action = env.action_space.sample()

    observation, reward, terminated, truncated, info = (
        env.step(action)
    )

    total_reward += reward
    step_count += 1

    print(f"Step: {step_count}, Reward: {reward:.3f}")

print("\nEpisode finished!")
print("Steps:", step_count)
print("Total modified reward:", total_reward)

env.close()
