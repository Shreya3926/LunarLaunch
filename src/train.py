
import gymnasium as gym
from stable_baselines3 import PPO

from project_paths import MODEL_DIR, ensure_new_checkpoint


model_path = MODEL_DIR / "ppo_lunar_lander"
ensure_new_checkpoint(model_path)

# Create the Lunar Lander environment
env = gym.make("LunarLander-v3")

# Create our PPO learning agent
model = PPO(
    "MlpPolicy",
    env,
    verbose=1
)

# Train the agent
print("Training started!")

model.learn(total_timesteps=100_000)

# Save the trained model
model.save(str(model_path))

print("Training complete!")
print("Model saved successfully.")

env.close()
