from gymnasium.envs.registration import register


register(
    id="LunarLanderContinuous-v3-my",
    entry_point="LunarLander.lunar_lander:LunarLander",
    kwargs={"continuous": True},
    max_episode_steps=1000,
    reward_threshold=200,
)

register(
    id="Walker2d-v5-my",
    entry_point="Walker2d.walker2d_v5_my:Walker2dEnv",
    max_episode_steps=1000,
)
