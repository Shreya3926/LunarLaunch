"""ONE controlled experiment: continue V3 for more steps with IDENTICAL settings.

V1->V2->V3 (100k steps each, default PPO, single env) went 0.1% -> 76% -> 93% success,
so the cheapest controlled test is 'does more of the same training help?'
Nothing else changes: same reward, same hyperparameters, original environment.

  python src/train_v4.py --steps 500000
Then:  python src/evaluate_models.py --models ppo_lunar_lander_v3_original ppo_lunar_lander_v4
Training uses unseeded envs; evaluation uses fixed seeds 1000-1999.
"""
import argparse
import gymnasium as gym
from stable_baselines3 import PPO

from project_paths import ensure_new_checkpoint, resolve_model_path

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="ppo_lunar_lander_v3_original")
ap.add_argument("--out", default="ppo_lunar_lander_v4")
ap.add_argument("--steps", type=int, default=500_000)
args = ap.parse_args()

base_path = resolve_model_path(args.base)
output_path = resolve_model_path(args.out)
ensure_new_checkpoint(output_path)

model = PPO.load(str(base_path))
model.set_env(gym.make("LunarLander-v3"))
model.learn(total_timesteps=args.steps, reset_num_timesteps=False)
model.save(str(output_path))
print("saved", output_path)