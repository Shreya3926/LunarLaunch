
import gymnasium as gym
import gymnasium.envs.box2d.lunar_lander as ll

env = gym.make("LunarLander-v3")
base = env.unwrapped

# Reset first: this generates the landing-pad geometry
obs, info = env.reset(seed=42)

# World dimensions
world_width = ll.VIEWPORT_W / ll.SCALE

# Actual landing-pad boundaries
x1 = base.helipad_x1
x2 = base.helipad_x2

# Convert world coordinates to observation coordinates
normalized_x1 = (x1 - world_width / 2) / (world_width / 2)
normalized_x2 = (x2 - world_width / 2) / (world_width / 2)

print("Landing pad geometry")
print("--------------------")
print("World left boundary:", x1)
print("World right boundary:", x2)
print("World width:", world_width)

print("\nNormalized boundaries")
print("--------------------")
print("Left:", normalized_x1)
print("Right:", normalized_x2)

print("\nLanding pad centre:", (normalized_x1 + normalized_x2) / 2)
print("Initial observation x:", obs[0])

env.close()
