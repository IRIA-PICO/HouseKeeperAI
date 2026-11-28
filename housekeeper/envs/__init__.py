"""Simulation world and Gymnasium environments.

Importing this package registers the environments, so that you can write:
    import gymnasium as gym
    import housekeeper.envs
    env = gym.make("HK01Nav-v0")     # low level: reach a point
    env = gym.make("HK01Assist-v0")  # high level: assist the person
"""

from gymnasium.envs.registration import register

# Episode time limits are handled inside the environments (truncated=True).
register(id="HK01Nav-v0", entry_point="housekeeper.envs.nav_env:NavEnv")
register(id="HK01Assist-v0", entry_point="housekeeper.envs.assist_env:AssistEnv")
