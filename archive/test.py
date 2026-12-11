
import gymnasium as gym
from stable_baselines3 import PPO

from _paths import model_path

# Load our trained AI
model = PPO.load(str(model_path("ppo_lunar_lander")))

# Create the simulation with visuals
env = gym.make(
    "LunarLander-v3",
    render_mode="human"
)

# Start a fresh episode
observation, info = env.reset()

total_reward = 0
terminated = False
truncated = False

print("Our trained AI is attempting to land!")

while not (terminated or truncated):

    # Let the AI choose an action
    action, _states = model.predict(
        observation,
        deterministic=True
    )

    # Perform the action
    observation, reward, terminated, truncated, info = env.step(action)

    total_reward += reward

print("\nEpisode finished!")
print("Total reward:", round(total_reward, 2))

env.close()
