
import gymnasium as gym
from stable_baselines3 import PPO

from project_paths import MODEL_DIR, ensure_new_checkpoint, resolve_model_path


model_path = MODEL_DIR / "ppo_lunar_lander_v2"
ensure_new_checkpoint(model_path)

# Load our existing trained model
model = PPO.load(str(resolve_model_path("ppo_lunar_lander")))

# Create the environment
env = gym.make("LunarLander-v3")

# Connect the existing model to the environment
model.set_env(env)

print("Continuing PPO training...")

# Train for another 100,000 timesteps
model.learn(
    total_timesteps=100_000,
    reset_num_timesteps=False
)

# Save the improved model
model.save(str(model_path))

print("Training complete!")
print("New model saved as ppo_lunar_lander_v2.zip")

env.close()
