
import gymnasium as gym
import numpy as np

from _paths import add_src_to_path

add_src_to_path()

from custom_env import RewardWrapper


# Original environment
original_env = gym.make("LunarLander-v3")

# Environment with our wrapper
wrapped_env = RewardWrapper(
    gym.make("LunarLander-v3")
)

# Start both environments with the same seed
original_obs, _ = original_env.reset(seed=42)
wrapped_obs, _ = wrapped_env.reset(seed=42)

print("Initial observations match:",
      np.allclose(original_obs, wrapped_obs))

# Apply the same actions to both environments
actions = [0, 2, 1, 3, 0]

for action in actions:

    original_result = original_env.step(action)
    wrapped_result = wrapped_env.step(action)

    original_obs, original_reward, original_term, original_trunc, _ = original_result
    wrapped_obs, wrapped_reward, wrapped_term, wrapped_trunc, _ = wrapped_result

    assert np.allclose(original_obs, wrapped_obs)
    assert original_reward == wrapped_reward
    assert original_term == wrapped_term
    assert original_trunc == wrapped_trunc

print("All tests passed!")
print("Our wrapper preserves original behaviour.")

original_env.close()
wrapped_env.close()
