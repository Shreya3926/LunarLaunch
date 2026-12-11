
import gymnasium as gym
from stable_baselines3 import PPO

from _paths import model_path

model = PPO.load(str(model_path("ppo_lunar_lander_v2")))

env = gym.make("LunarLander-v3")

episodes = 50
scores = []
successes = 0

for episode in range(episodes):

    observation, info = env.reset()

    total_reward = 0
    terminated = False
    truncated = False

    while not (terminated or truncated):

        action, _ = model.predict(
            observation,
            deterministic=True
        )

        observation, reward, terminated, truncated, info = env.step(action)

        total_reward += reward

    scores.append(total_reward)

    # Gymnasium LunarLander gives +100 for each leg
    # that makes contact, and +100 for a successful landing.
    # A successful landing has a terminal reward of +100.
    if terminated and total_reward >= 200:
        successes += 1

    print(f"Episode {episode + 1}: {total_reward:.2f}")

print("\n----- SUCCESS EVALUATION -----")
print("Average reward:", round(sum(scores) / episodes, 2))
print("Successful landings:", successes, "/", episodes)
print("Success rate:", round(successes / episodes * 100, 2), "%")

env.close()
