
import gymnasium as gym
from _paths import add_src_to_path

add_src_to_path()

from custom_env import RewardWrapper

# Same environment settings and same seed
original_env = gym.make("LunarLander-v3")
custom_env = RewardWrapper(gym.make("LunarLander-v3"))

original_obs, _ = original_env.reset(seed=42)
custom_obs, _ = custom_env.reset(seed=42)

actions = [0, 2, 1, 3, 0]

print("Step | Original Reward | Custom Reward | Difference")
print("-" * 60)

for step, action in enumerate(actions, start=1):

    _, original_reward, original_term, original_trunc, _ = (
        original_env.step(action)
    )

    _, custom_reward, custom_term, custom_trunc, _ = (
        custom_env.step(action)
    )

    difference = custom_reward - original_reward

    print(
        f"{step:4} | "
        f"{original_reward:15.3f} | "
        f"{custom_reward:13.3f} | "
        f"{difference:10.3f}"
    )

    if original_term or original_trunc:
        break

original_env.close()
custom_env.close()
