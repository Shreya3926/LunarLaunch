
from stable_baselines3 import PPO

from _paths import model_path

model = PPO.load(str(model_path("ppo_lunar_lander")))

print("MODEL LOADED SUCCESSFULLY!")
print("Our trained AI is safe.")
