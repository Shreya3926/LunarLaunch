
import gymnasium as gym


def calculate_potential(observation):
    x = observation[0]
    vx = observation[2]
    vy = observation[3]
    angle = observation[4]

    potential = -(
        1.0 * abs(x)
        + 0.5 * abs(vx)
        + 0.5 * abs(vy)
        + 0.5 * abs(angle)
    )

    return potential


class RewardWrapper(gym.Wrapper):

    def __init__(self, env, gamma=0.99):
        super().__init__(env)
        self.gamma = gamma
        self.previous_potential = 0

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)

        self.previous_potential = calculate_potential(observation)

        return observation, info

    def step(self, action):

        observation, reward, terminated, truncated, info = (
            self.env.step(action)
        )

        current_potential = calculate_potential(observation)

        if terminated:
            next_potential = 0
        else:
            next_potential = current_potential

        shaping_reward = (
            self.gamma * next_potential
            - self.previous_potential
        )

        modified_reward = reward + shaping_reward

        self.previous_potential = current_potential

        return (
            observation,
            modified_reward,
            terminated,
            truncated,
            info
        )
