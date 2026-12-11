
import inspect
from gymnasium.envs.box2d.lunar_lander import LunarLander

source = inspect.getsource(LunarLander)

keywords = [
    "helipad",
    "HELIPAD",
    "LEG_DOWN",
    "SCALE",
    "VIEWPORT_W",
    "game_over"
]

for keyword in keywords:

    print(f"\n{'=' * 20} {keyword} {'=' * 20}")

    for line_number, line in enumerate(source.splitlines(), start=1):

        if keyword.lower() in line.lower():
            print(f"{line_number}: {line.strip()}")

