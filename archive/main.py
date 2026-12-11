
import gymnasium as gym

env = gym.make("LunarLander-v3")

episodes = 10
scores = []

for episode in range(episodes):

    observation, info = env.reset()

    total_reward = 0
    terminated = False
    truncated = False

    while not (terminated or truncated):

        action = env.action_space.sample()

        observation, reward, terminated, truncated, info = env.step(action)

        total_reward += reward

    scores.append(total_reward)

    print(f"Episode {episode + 1}: {total_reward:.2f}")

print("\n----- RESULTS -----")
print("Average reward:", round(sum(scores) / len(scores), 2))
print("Best reward:", round(max(scores), 2))
print("Worst reward:", round(min(scores), 2))

env.close()
