
import gymnasium as gym
from stable_baselines3 import PPO

# Load the improved model
from _paths import model_path

model = PPO.load(str(model_path("ppo_lunar_lander_v2")))

env = gym.make("LunarLander-v3")

episodes = 10
scores = []

for episode in range(episodes):

    observation, info = env.reset()

    total_reward = 0
    terminated = False
    truncated = False

    while not (terminated or truncated):

        action, _states = model.predict(
            observation,
            deterministic=True
        )

        observation, reward, terminated, truncated, info = env.step(action)

        total_reward += reward

    scores.append(total_reward)

    print(f"Episode {episode + 1}: {total_reward:.2f}")

print("\n----- PPO V2 EVALUATION -----")
print("Average reward:", round(sum(scores) / len(scores), 2))
print("Best reward:", round(max(scores), 2))
print("Worst reward:", round(min(scores), 2))

env.close()
