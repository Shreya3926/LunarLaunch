
import gymnasium as gym
from stable_baselines3 import PPO

from _paths import model_path

model = PPO.load(str(model_path("ppo_lunar_lander_v2")))

env = gym.make("LunarLander-v3")

episodes = 50
scores = []
successful_landings = 0
crashes = 0
other_endings = 0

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

    # Inspect final contact and movement state
    left_leg = observation[6]
    right_leg = observation[7]

    horizontal_velocity = observation[2]
    vertical_velocity = observation[3]
    angle = observation[4]
    angular_velocity = observation[5]

    # Approximate successful landing criteria
    stable = (
        left_leg == 1
        and right_leg == 1
        and abs(horizontal_velocity) < 0.5
        and abs(vertical_velocity) < 0.5
        and abs(angle) < 0.2
        and abs(angular_velocity) < 0.5
    )

    if stable and terminated:
        successful_landings += 1
        result = "SUCCESS"
    elif terminated and total_reward <= -100:
        crashes += 1
        result = "CRASH"
    else:
        other_endings += 1
        result = "OTHER"

    print(
        f"Episode {episode + 1}: "
        f"{total_reward:.2f} | {result}"
    )

print("\n----- LANDING EVALUATION -----")
print("Successful landings:", successful_landings)
print("Crashes:", crashes)
print("Other endings:", other_endings)
print("Average reward:", round(sum(scores) / episodes, 2))

env.close()
