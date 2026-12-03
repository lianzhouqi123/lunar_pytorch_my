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


class ActorCritic_env(nn.Module):
    def __init__(self, seed=None):
        super(ActorCritic_env, self).__init__()
        self.obs_dim = 16
        self.act_dim = 4
        self.sync = nn.Sequential(
            nn.Linear(self.obs_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU()
        )
        self.actor_mean = nn.Sequential(
            nn.Linear(64, self.act_dim),
            nn.Sigmoid()
        )
        self.actor_std = nn.Sequential(
            nn.Linear(64, self.act_dim),
            nn.Softplus()
        )
        self.critic = nn.Linear(64, 1)

        if seed is not None:
            torch.manual_seed(seed)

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


def cross_test(args, test_mode, test_show, result_file, test_file, name, name_test, step_max, num_test):
    policy = ActorCritic()
    policy.load_net(result_file, name)
    policy.eval()

    if test_mode == "AEG":
        gmm_model = GMM_model()
        gmm_model.load_model(load_file=test_file, name=name_test)
    elif test_mode == "PAIRED":
        policy_env = ActorCritic_env()
        policy_env.load_net(test_file, "env" + name_test)
        policy_env.eval()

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
    successes = []
    for ii in range(num_test):
        if test_mode == "AEG":
            env_create_info = gmm_model.sample(1)
        elif test_mode == "PAIRED":
            env_create_info, _, _, _, _ = make_env(policy_env)
        else:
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
            state, reward, done, _, success_dic = env.step(action.numpy())
            success = success_dic["success"]
            reward_epi += reward
            i_step += 1
            if done:
                reward_epi -= (i_step / step_max) * 20
            elif i_step == step_max:
                done = True
                reward_epi -= 80

            if done:
                print(f"epi: {ii+1}, reward: {reward_epi}, success: {success}, time up: {i_step==step_max}")
                rewards.append(reward_epi)
                successes.append(success)
                break

    print(f"avg reward: {np.mean(np.array(rewards))}, success rate: {np.mean(np.array(successes) * 100)}%")
    env.close()

    return rewards, successes

def make_env(policy_env):
    obs = np.random.uniform(-1, 1, [1, policy_env.obs_dim]).astype(np.float32)
    obs = np.expand_dims(obs, axis=0)

    # 计算robot动作
    with torch.no_grad():
        value, action, log_prob = policy_env.evaluate(obs)

    env_info_norm = action.reshape([1, policy_env.act_dim]).cpu().detach().numpy()
    env_info_norm = np.clip(env_info_norm, -1, 1)

    return env_info_norm, obs, action, log_prob, value