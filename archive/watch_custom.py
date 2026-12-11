
import gymnasium as gym
from stable_baselines3 import PPO

from _paths import model_path

model = PPO.load(str(model_path("ppo_lunar_lander_custom")))

env = gym.make(
    "LunarLander-v3",
    render_mode="human"
)

observation, info = env.reset(seed=2002)

terminated = False
truncated = False
total_reward = 0

while not (terminated or truncated):

    action, _ = model.predict(
        observation,
        deterministic=True
    )

    observation, reward, terminated, truncated, info = (
        env.step(action)
    )

    total_reward += reward

print("Episode finished!")
print("Total reward:", round(total_reward, 2))
print("Terminated:", terminated)
print("Truncated:", truncated)

env.close()
