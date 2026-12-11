import gymnasium as gym
from _paths import add_src_to_path

add_src_to_path()

from custom_env import calculate_potential

env = gym.make("LunarLander-v3")

observation, info = env.reset(seed=42)

potential = calculate_potential(observation)

print("Observation:", observation)
print("Potential:", potential)

env.close()