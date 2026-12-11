
import gymnasium as gym

env = gym.make("LunarLander-v3")

observation, info = env.reset()

terminated = False
truncated = False

while not (terminated or truncated):

    action = env.action_space.sample()

    observation, reward, terminated, truncated, info = env.step(action)

print("Final observation:", observation)
print("Terminated:", terminated)
print("Truncated:", truncated)
print("Info:", info)

env.close()
