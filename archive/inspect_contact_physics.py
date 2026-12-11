
import gymnasium as gym
from stable_baselines3 import PPO

from _paths import model_path

model = PPO.load(str(model_path("ppo_lunar_lander_v3_original")))
env = gym.make("LunarLander-v3")

obs, info = env.reset(seed=1066)

terminated = False
truncated = False
step = 0
first_contact = None

while not (terminated or truncated):

    action, _ = model.predict(obs, deterministic=True)

    obs, reward, terminated, truncated, info = env.step(action)
    step += 1

    if obs[6] == 1 and obs[7] == 1 and first_contact is None:
        first_contact = (step, obs.copy())

base = env.unwrapped

print("\n--- EPISODE SUMMARY ---")
print("Steps:", step)
print("First contact:", first_contact[0] if first_contact else "None")
print("First contact state:", first_contact[1] if first_contact else "None")
print("Final observation:", obs)
print("Terminated:", terminated)
print("Truncated:", truncated)
print("Game over:", base.game_over)
print("Lander awake:", base.lander.awake)

env.close()
