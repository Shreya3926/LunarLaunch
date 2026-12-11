
import inspect
from gymnasium.envs.box2d.lunar_lander import LunarLander

print("----- ORIGINAL LUNAR LANDER STEP FUNCTION -----")

print(inspect.getsource(LunarLander.step))
