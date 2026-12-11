"""Post-contact stillness rule for LunarLander.

Diagnostic finding: when V3 comes to rest on the terrain it often keeps firing
engines (dithering 0/3 or 0/1). Engine impulses keep the Box2D body awake, so the
episode never terminates and runs to the 1000-step limit.

Rule: if any leg touches the ground and the lander is nearly still, force no-op.
This is a hand-written landing rule layered on top of the learned policy -
report it as 'PPO + rest rule', not as a pure-RL result.
"""
import gymnasium as gym


def rest_action(obs, v_tol=0.1, w_tol=0.1):
    """Return 0 (no-op) if the lander is in contact and nearly still, else None."""
    in_contact = obs[6] >= 0.5 or obs[7] >= 0.5
    still = abs(obs[2]) < v_tol and abs(obs[3]) < v_tol and abs(obs[5]) < w_tol
    return 0 if (in_contact and still) else None


class RestOverride(gym.ActionWrapper):
    """Gymnasium wrapper applying rest_action to every step."""

    def __init__(self, env, **tol):
        super().__init__(env)
        self.tol = tol
        self._obs = None

    def reset(self, **kw):
        self._obs, info = self.env.reset(**kw)
        return self._obs, info

    def step(self, action):
        override = rest_action(self._obs, **self.tol) if self._obs is not None else None
        obs, r, te, tr, info = self.env.step(0 if override == 0 else action)
        self._obs = obs
        return obs, r, te, tr, info