from collections import namedtuple
from typing import Optional

import gymnasium as gym
import numpy as np
import torch
from torch import nn, no_grad, optim
from torch.distributions import Normal
from torch.nn import functional as F
import csv
import os
import matplotlib.pyplot as plt
from my_env import *
from utils import *
from DRL_utils import *
import time as t
from LunarLander.Continuous.PPO_PAIRED.ppo_paired_eval_runner import ppo_paired


def to_torch(func):
    def convert_and_execute(cls, *args, **kwargs):
        args = [torch.as_tensor(arg).float() for arg in args]
        kwargs = {key: torch.as_tensor(arg).float() for key, arg in kwargs.items()}
        return func(cls, *args, **kwargs)

    return convert_and_execute



class ActorCritic(nn.Module):
    def __init__(self):
        super(ActorCritic, self).__init__()

        self.sync = nn.Sequential(
            nn.Linear(8, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU()
        )
        self.actor_mean = nn.Linear(64, 2)
        self.actor_std = nn.Sequential(
            nn.Linear(64, 2),
            nn.Softplus()
        )
        self.critic = nn.Linear(64, 1)

    def forward(self, state: torch.Tensor):
        latent = self.sync(state)
        return self.actor_mean(latent), self.actor_std(latent), self.critic(latent)

    def load_net(self, save_file, name):
        path = save_file + "ac" + name + ".pth"
        self.load_state_dict(torch.load(path, map_location='cuda', weights_only=True))

    def save_net(self, save_file, name):
        torch.save(self.state_dict(), f"{save_file}/ac" + name + ".pth")

    @to_torch
    def evaluate(self, state: torch.Tensor, action: Optional[torch.Tensor] = None):
        actor_mean, actor_std, value = self(state)
        distribution = Normal(loc=actor_mean, scale=actor_std)

        if action is None:
            action = distribution.rsample()
            log_prob = distribution.log_prob(action)
            return value, action, log_prob

        log_prob = distribution.log_prob(action)
        entropy = distribution.entropy()
        return value, log_prob, entropy

    @no_grad()
    @to_torch
    def select_action(self, state: torch.Tensor):
        latent = self.sync(state)
        return self.actor_mean(latent)

    @no_grad()
    @to_torch
    def estimate(self, state: torch.Tensor):
        latent = self.sync(state)
        return self.critic(latent)


if __name__ == "__main__":
    save_file_all = "./result/"
    name = "8"
    save_file = save_file_all + name + "/"

    mode = "train"
    # mode = "test"

    # test_show = "show"
    test_show = "no_show"

    num_test = 100
    step_max = 300
    num_iterations1 = 800
    eval_epi1 = 10

    args = {
        "MAIN_ENGINE_POWER_range": np.array([8., 24.]),
        "SIDE_ENGINE_POWER_range": np.array([0.4, 1.5]),
        # "MAIN_ENGINE_POWER_range": np.array([10., 18.]),
        # "SIDE_ENGINE_POWER_range": np.array([0.4, 1.]),
        "INITIAL_RANDOM": 1500.0
    }

    if mode == "train":
        policy, policy_env, acc_rewards, acc_reward_evals = ppo_paired(
            gamma=0.99,
            lambda_gae=0.95,
            clip_range=0.2,
            c_vf=1,
            c_entropy=0.01,
            horizon=2048,
            num_iterations=num_iterations1,
            batch_size=64,
            args=args,
            step_max=step_max,
            env_train_epi=100,  # 存多少个数训一次
            batch_size_env=16,  # 训练的一个小batch的size
            env_train_times=2,  # 训练中全buffer rollout的次数
            eval_epi = eval_epi1,
            eval_times = 100,
        )

        if not os.path.exists(save_file):
            os.mkdir(save_file)

        policy.save_net(save_file, name)
        policy_env.save_net(save_file, "env"+name)
        with open('{}/reward.csv'.format(save_file), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(acc_rewards)
        with open('{}/acc_reward_evals.csv'.format(save_file), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(acc_reward_evals)

        fig = plt.figure()
        plot_list = acc_rewards
        # plot_list = [x for x in plot_list if abs(x) <= 1e3]
        plot_list = average_every_n(plot_list, 10, keep_len=True)
        episodes_list = list(range(len(plot_list)))
        plt.plot(episodes_list, plot_list)
        fig_name = "Rewards"
        plt.xlabel("Episodes")
        plt.ylabel(fig_name)
        fig_path = save_file + "/" + fig_name + name + ".png"
        fig.savefig(fig_path)

        fig = plt.figure()
        plot_list = acc_reward_evals
        # plot_list = [x for x in plot_list if abs(x) <= 1e3]
        # plot_list = average_every_n(plot_list, 10, keep_len=True)
        episodes_list = list(range(0, len(plot_list) * eval_epi1, eval_epi1))
        plt.plot(episodes_list, plot_list)
        fig_name = "reward_eval"
        plt.xlabel("Episodes")
        plt.ylabel(fig_name)
        fig_path = save_file + "/" + fig_name + name + ".png"
        fig.savefig(fig_path)
    else:
        policy = ActorCritic()
        policy.load_net(save_file, name)
        policy.eval()
        gmm_model = GMM_model()
        gmm_model.load_model(load_file=save_file, name=name)

        if test_show == "show":
            render_mode = "human"
        else:
            render_mode = None
        env = gym.make("LunarLanderContinuous-v3-my",
                       MAIN_ENGINE_POWER_range = args["MAIN_ENGINE_POWER_range"],
                       SIDE_ENGINE_POWER_range = args["SIDE_ENGINE_POWER_range"],
                       INITIAL_RANDOM = args["INITIAL_RANDOM"],
                       render_mode=render_mode)

        rewards = []
        for ii in range(num_test):
            env_create_info = None
            state = env.reset(options={"env_create_info": env_create_info})
            state = state[0]
            done = False
            i_step = 0
            reward_epi = 0
            while not done:
                if test_show == "show":
                    env.render()
                action = policy.select_action(state)
                state, reward, done, _, _ = env.step(action.numpy())
                reward_epi += reward
                i_step += 1
                if done:
                    reward_epi -= (i_step / step_max) * 50
                elif i_step == step_max:
                    done = True
                    reward_epi -= 100

                if done:
                    print(reward_epi, f"time up: {i_step==step_max}")
                    rewards.append(reward_epi)
                    break

        print(f"avg reward: {np.mean(np.array(rewards))}")
        env.close()
