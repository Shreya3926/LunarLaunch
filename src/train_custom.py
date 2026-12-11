
import gymnasium as gym
from stable_baselines3 import PPO
from custom_env import RewardWrapper

from project_paths import MODEL_DIR, ensure_new_checkpoint


model_path = MODEL_DIR / "ppo_lunar_lander_custom"
ensure_new_checkpoint(model_path)

# Create environment with custom reward
base_env = gym.make("LunarLander-v3")
env = RewardWrapper(base_env)

# Create PPO model
model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=0.0003,
    n_steps=2048,
    batch_size=64,
    gamma=0.99
)

# Train
model.learn(total_timesteps=100_000)

# Save separately
model.save(str(model_path))

env.close()

print("Custom reward training complete!")
