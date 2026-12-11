
import gymnasium as gym
from stable_baselines3 import PPO

from project_paths import MODEL_DIR, ensure_new_checkpoint, resolve_model_path


model_path = MODEL_DIR / "ppo_lunar_lander_v3_original"
ensure_new_checkpoint(model_path)

# Load our best existing model
model = PPO.load(str(resolve_model_path("ppo_lunar_lander_v2")))

# Create original LunarLander environment
env = gym.make("LunarLander-v3")

# Attach the environment
model.set_env(env)

# Continue training
model.learn(
    total_timesteps=100_000,
    reset_num_timesteps=False
)

# Save separately
model.save(str(model_path))

env.close()

print("PPO V3 Original training complete!")
