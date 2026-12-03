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
import time
from datetime import datetime
import matplotlib.pyplot as plt
from my_env import *
from utils import *
from DRL_utils import *
import time as t
from multiprocessing import Lock, Value, Array, Queue, Process, queues
import io
import math as m

lock = Lock()


class ReplayBuffer:
    def __init__(self, state_dim: int, action_dim: int, capacity: int, device=torch.device("cpu")):
        # 使用torch.tensor替代numpy数组存储数据
        self.states = torch.zeros((capacity, state_dim), dtype=torch.float32, device=device)
        self.actions = torch.zeros((capacity, action_dim), dtype=torch.float32, device=device)
        self.rewards = torch.zeros((capacity,), dtype=torch.float32, device=device)
        self.next_states = torch.zeros((capacity, state_dim), dtype=torch.float32, device=device)
        self.dones = torch.zeros((capacity,), dtype=torch.float32, device=device)  # 使用float存储布尔值更常见

        self.capacity = capacity
        self._ptr = 0
        self._len = 0
        self.device = device

    def append(self, state: torch.Tensor, action: torch.Tensor, reward, next_state: torch.Tensor, done: torch.Tensor):
        # 将numpy数组转换为torch.tensor并放入指定设备
        self.states[self._ptr] = state.to(self.device).to(torch.float32)
        self.actions[self._ptr] = action.to(self.device).to(torch.float32)
        self.rewards[self._ptr] = reward.to(self.device).to(torch.float32)
        self.next_states[self._ptr] = next_state.to(self.device).to(torch.float32)
        self.dones[self._ptr] = done.to(self.device).to(torch.float32)

        self._ptr = (self._ptr + 1) % self.capacity
        self._len = min(self._len + 1, self.capacity)

    def sample(self, batch_size: int):
        idxs = np.random.randint(0, self._len, size=batch_size)

        # 直接返回张量，无需再转换
        return (
            self.states[idxs],
            self.actions[idxs],
            self.rewards[idxs],
            self.next_states[idxs],
            self.dones[idxs]
        )

    def __len__(self):
        return self._len


class UtilsMixin:
    def polyak_averaging(self: nn.Module, source: nn.Module, tau: float):
        for p_self, p_src in zip(self.parameters(), source.parameters()):
            p_self.data.copy_(p_src.data * tau + p_self.data * (1 - tau))


class Critic(nn.Module, UtilsMixin):
    def __init__(self, state_dim: int, action_dim: int, device):
        super(Critic, self).__init__()

        self._q1 = nn.Sequential(
            nn.Linear(state_dim + action_dim, 400),
            nn.ReLU(),
            nn.Linear(400, 400),
            nn.ReLU(),
            nn.Linear(400, 1)
        ).to(dtype=torch.float32)

        self._q2 = nn.Sequential(
            nn.Linear(state_dim + action_dim, 400),
            nn.ReLU(),
            nn.Linear(400, 400),
            nn.ReLU(),
            nn.Linear(400, 1)
        ).to(dtype=torch.float32)

        self.device = device
        self.to(device)

    def forward(self, state: torch.Tensor, action: torch.Tensor):
        cat = torch.cat([state, action], dim=-1)
        return self._q1(cat).flatten(), self._q2(cat).flatten()

    def q1(self, state: torch.Tensor, action: torch.Tensor):
        cat = torch.cat([state, action], dim=-1)
        return self._q1(cat).flatten()


class Actor(nn.Module, UtilsMixin):
    def __init__(self, state_dim: int, action_dim: int, action_high: torch.Tensor, device):
        super(Actor, self).__init__()

        self.mu = nn.Sequential(
            nn.Linear(state_dim, 300),
            nn.ReLU(),
            nn.Linear(300, 300),
            nn.ReLU(),
            nn.Linear(300, action_dim),
            nn.Tanh()
        ).to(dtype=torch.float32)
        self.action_high = action_high.to(torch.float32).to(device)
        self.device = device
        self.to(device)

    def forward(self, state: torch.Tensor):
        state.to(self.device)
        return self.action_high * self.mu(state)

    def load_net(self, save_file, name):
        path = save_file + "actor" + name + ".pth"
        self.load_state_dict(torch.load(path, map_location='cuda', weights_only=True))

    def save_net(self, save_file, name):
        torch.save(self.state_dict(), f"{save_file}/actor" + name + ".pth")

class Critic_env(nn.Module, UtilsMixin):
    def __init__(self, state_dim: int, action_dim: int, device):
        super(Critic_env, self).__init__()

        self._q1 = nn.Sequential(
            nn.Linear(state_dim + action_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        ).to(dtype=torch.float32)

        self._q2 = nn.Sequential(
            nn.Linear(state_dim + action_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        ).to(dtype=torch.float32)

        self.device = device
        self.to(device)

    def forward(self, state: torch.Tensor, action: torch.Tensor):
        cat = torch.cat([state, action], dim=-1)
        return self._q1(cat).flatten(), self._q2(cat).flatten()

    def q1(self, state: torch.Tensor, action: torch.Tensor):
        cat = torch.cat([state, action], dim=-1)
        return self._q1(cat).flatten()


class Actor_env(nn.Module, UtilsMixin):
    def __init__(self, state_dim: int, action_dim: int, action_high: torch.Tensor, device):
        super(Actor_env, self).__init__()

        self.mu = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Tanh()
        ).to(dtype=torch.float32)
        self.action_high = action_high.to(torch.float32).to(device)
        self.device = device
        self.to(device)

    def forward(self, state: torch.Tensor):
        state.to(self.device)
        return self.action_high * self.mu(state)

    def load_net(self, save_file, name):
        path = save_file + "actor_env" + name + ".pth"
        self.load_state_dict(torch.load(path, map_location='cuda', weights_only=True))

    def save_net(self, save_file, name):
        torch.save(self.state_dict(), f"{save_file}/actor_env" + name + ".pth")


def twin_delayed_deep_deterministic_policy_gradient(
    gamma: float = 0.99,
    tau: float = 0.005,
    exploration_noise: float = 0.1,
    policy_noise: float = 0.2,
    noise_clip: float = 0.5,
    num_timesteps: int = 1000000,
    batch_size: int = 256,
    start_timestep: int = 25000,
    update_frequency: int = 2,
    batch_size_env = 32,
    update_frequency_env: int = 1,
    start_timestep_env = 1000,
    device = torch.device("cpu"),
    max_episode_steps = 1000,
    args = None,
    eval_timestep_lim=10000,
    eval_times=100,
):
    formatted_now_time = datetime.now().strftime("%Y年%m月%d日 %H时%M分%S秒")
    print("开始时间: {}".format(formatted_now_time))
    env = gym.make("Walker2d-v5-my", max_episode_steps=max_episode_steps)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    envinfo_dim = env.unwrapped.env_create_info_size

    action_low = env.action_space.low
    action_low_tensor = torch.as_tensor(action_low).to(device)
    action_high = env.action_space.high
    action_high_tensor = torch.as_tensor(action_high).to(device)

    random_actor_dim = 32
    envinfo_low_tensor = torch.tensor(-1, dtype=torch.float32, device=device)
    envinfo_high_tensor = torch.tensor(1, dtype=torch.float32, device=device)

    # 主策略
    critic = Critic(state_dim=state_dim, action_dim=action_dim, device=device)
    actor = Actor(state_dim=state_dim, action_dim=action_dim, action_high=action_high_tensor, device=device)

    target_critic = Critic(state_dim=state_dim, action_dim=action_dim, device=device)
    target_critic.load_state_dict(critic.state_dict())
    target_critic.eval()
    target_actor = Actor(state_dim=state_dim, action_dim=action_dim, action_high=action_high_tensor, device=device)
    target_actor.load_state_dict(actor.state_dict())
    target_actor.eval()

    replay_buffer = ReplayBuffer(state_dim=state_dim, action_dim=action_dim, capacity=100000, device=device)

    critic_optimizer = optim.Adam(critic.parameters(), lr=3e-4)
    actor_optimizer = optim.Adam(actor.parameters(), lr=3e-4)

    # adv
    critic_adv = Critic(state_dim=state_dim, action_dim=action_dim, device=device)
    actor_adv = Actor(state_dim=state_dim, action_dim=action_dim, action_high=action_high_tensor, device=device)

    target_critic_adv = Critic(state_dim=state_dim, action_dim=action_dim, device=device)
    target_critic_adv.load_state_dict(critic_adv.state_dict())
    target_critic_adv.eval()
    target_actor_adv = Actor(state_dim=state_dim, action_dim=action_dim, action_high=action_high_tensor, device=device)
    target_actor_adv.load_state_dict(actor_adv.state_dict())
    target_actor_adv.eval()

    replay_buffer_adv = ReplayBuffer(state_dim=state_dim, action_dim=action_dim, capacity=100000, device=device)

    critic_optimizer_adv = optim.Adam(critic_adv.parameters(), lr=3e-4)
    actor_optimizer_adv = optim.Adam(actor_adv.parameters(), lr=3e-4)

    # env
    critic_env = Critic_env(state_dim=random_actor_dim, action_dim=envinfo_dim, device=device)
    actor_env = Actor_env(state_dim=random_actor_dim, action_dim=envinfo_dim, action_high=envinfo_high_tensor, device=device)

    target_critic_env = Critic_env(state_dim=random_actor_dim, action_dim=envinfo_dim, device=device)
    target_critic_env.load_state_dict(critic_env.state_dict())
    target_critic_env.eval()
    target_actor_env = Actor_env(state_dim=random_actor_dim, action_dim=envinfo_dim, action_high=envinfo_high_tensor, device=device)
    target_actor_env.load_state_dict(actor_env.state_dict())
    target_actor_env.eval()

    replay_buffer_env = ReplayBuffer(state_dim=random_actor_dim, action_dim=envinfo_dim, capacity=2000, device=device)

    critic_optimizer_env = optim.Adam(critic_env.parameters(), lr=3e-4)
    actor_optimizer_env = optim.Adam(actor_env.parameters(), lr=3e-4)

    total_timesteps = 0
    total_timesteps_adv = 0
    eval_timesteps = 0
    episode = 0
    acc_rewards = []
    acc_reward_timesteps = []
    acc_reward_evals = []
    acc_reward_eval_timesteps = []
    while total_timesteps < num_timesteps:
        t_start = time.time()

        # 从actor_env采样env
        with no_grad():
            random_state_env = torch.rand(random_actor_dim, dtype=torch.float32, device=device) * 2 - 1
            action_env = torch.clamp(actor_env(random_state_env), -1, 1)
            envinfo = action_env.cpu().detach().numpy().reshape([-1])

        state = env.reset(options={"env_create_info": envinfo, "use_random_range":True})
        state = torch.tensor(state[0], dtype=torch.float32).to(device)
        acc_reward = 0
        i_step = 0
        reward_all = []
        while 1:
            next_state, reward, done = rollout_one_step(env, actor, replay_buffer, state, start_timestep, exploration_noise,
                             action_dim, action_low_tensor, action_high_tensor, device)
            acc_reward += reward
            reward_all.append(reward)
            total_timesteps += 1
            eval_timesteps += 1
            i_step += 1

            # 防止环境done失效
            if i_step == max_episode_steps:
                done = True

            if done:
                break
            state = next_state

            if len(replay_buffer) < start_timestep:
                continue

            # 训练
            train_agent(actor, critic, target_actor, target_critic, actor_optimizer, critic_optimizer, replay_buffer,
                        gamma, tau, batch_size, policy_noise, action_dim, noise_clip, update_frequency,
                        action_low_tensor, action_high_tensor, total_timesteps, device)

        acc_reward_timesteps.append(total_timesteps)
        acc_rewards.append(acc_reward)
        # 用于计算regret
        reward_long_all = []
        reward_long = 0
        for ii in range(i_step - 1, -1, -1):
            reward_long = gamma * reward_long + reward_all[ii]
            reward_long_all.append(reward_long)
        arg_reward_long = sum(reward_long_all) / len(reward_long_all)

        # adv
        state_adv = env.reset(options={"env_create_info": envinfo, "use_random_range":True})
        state_adv = torch.tensor(state_adv[0], dtype=torch.float32).to(device)
        i_step = 0
        reward_all = []
        while 1:
            next_state_adv, reward, done = rollout_one_step(env, actor_adv, replay_buffer_adv, state_adv,
                                                      start_timestep, exploration_noise,
                                                  action_dim, action_low_tensor, action_high_tensor, device)
            reward_all.append(reward)
            total_timesteps_adv += 1
            i_step += 1

            # 防止环境done失效
            if i_step == max_episode_steps:
                done = True

            if done:
                break
            state_adv = next_state_adv

            if len(replay_buffer_adv) < start_timestep:
                continue

            # 训练
            train_agent(actor_adv, critic_adv, target_actor_adv, target_critic_adv, actor_optimizer_adv,
                        critic_optimizer_adv, replay_buffer_adv,
                        gamma, tau, batch_size, policy_noise, action_dim, noise_clip, update_frequency,
                        action_low_tensor, action_high_tensor, total_timesteps_adv, device)

        # 用于计算regret
        reward_long_all = []
        reward_long = 0
        for ii in range(i_step - 1, -1, -1):
            reward_long = gamma * reward_long + reward_all[ii]
            reward_long_all.append(reward_long)
        max_reward_long_adv = max(reward_long_all)
        # regret
        regret = max(max_reward_long_adv - arg_reward_long, 0)

        replay_buffer_env.append(
            state=random_state_env,
            action=action_env,
            reward=torch.tensor(regret).to(device),
            next_state=random_state_env,  # 无用，占位
            done=torch.tensor(True).to(device)
        )

        if episode > start_timestep_env:
            train_agent(actor_env, critic_env, target_actor_env, target_critic_env, actor_optimizer_env,
                        critic_optimizer_env, replay_buffer_env, gamma, tau, batch_size_env, policy_noise,
                        envinfo_dim, noise_clip, update_frequency_env,
                        envinfo_low_tensor, envinfo_high_tensor, episode, device)

        # eval
        if eval_timesteps > eval_timestep_lim:
            acc_reward_eval_epi = []
            for jj in range(eval_times):
                acc_reward_eval = 0
                state_eval = env.reset(options={"env_create_info": None})
                state_eval = torch.tensor(state_eval[0], dtype=torch.float32).to(device)
                done_eval = False
                i_step = 0
                while not done_eval:
                    with no_grad():
                        noise_eval = torch.normal(mean=0.0, std=exploration_noise, size=(action_dim,), device=device)
                        action_eval = torch.clamp(actor(state_eval) + noise_eval, action_low_tensor, action_high_tensor)
                    next_state_eval, reward_eval, done_eval, _, _ = env.step(action_eval.cpu().detach().numpy())
                    next_state_eval = torch.tensor(next_state_eval, dtype=torch.float32).to(device)

                    state_eval = next_state_eval
                    acc_reward_eval += reward_eval

                    i_step += 1

                    # 防止环境done失效
                    if i_step == max_episode_steps:
                        done_eval = True

                    if done_eval:
                        break

                acc_reward_eval_epi.append(acc_reward_eval)

            acc_reward_evals.append(np.mean(np.array(acc_reward_eval_epi)))
            acc_reward_eval_timesteps.append(total_timesteps)
            eval_timesteps = 0

        if episode % 10 == 0:
            log_epi(t_start, episode, total_timesteps, np.mean(acc_rewards[-100:]), regret)

        episode += 1

    env.close()
    formatted_now_time = datetime.now().strftime("%Y年%m月%d日 %H时%M分%S秒")
    print("结束时间: {}".format(formatted_now_time))

    return target_actor, target_actor_env, acc_rewards, acc_reward_timesteps, acc_reward_evals, acc_reward_eval_timesteps

def log_epi(t_start, episode, total_timesteps, reward_epi, regret):
    episode = int(episode)
    t_end = time.time()
    t_epi = t_end - t_start
    print("回合{}，总步长{}，奖励：{:.4f}，regret：{:.3f}，单步时间：{:.3f}s"
          .format(episode, total_timesteps, reward_epi, regret, t_epi))

def rollout_one_step(env, actor, replay_buffer, state, start_timestep, exploration_noise,
                     action_dim, action_low_tensor, action_high_tensor, device):
    if len(replay_buffer) > start_timestep:
        with no_grad():
            noise = torch.normal(mean=0.0, std=exploration_noise, size=(action_dim,), device=device)
            action = torch.clamp(actor(state) + noise, action_low_tensor, action_high_tensor)
    else:
        action = torch.tensor(env.action_space.sample()).to(device)

    next_state, reward, done, _, _ = env.step(action.cpu().detach().numpy())
    next_state = torch.tensor(next_state, dtype=torch.float32).to(device)
    replay_buffer.append(
        state=state,
        action=action,
        reward=torch.tensor(reward).to(device),
        next_state=next_state,
        done=torch.tensor(done).to(device)
    )

    return next_state, reward, done

def train_agent(actor, critic, target_actor, target_critic, actor_optimizer, critic_optimizer, replay_buffer,
                gamma, tau, batch_size, policy_noise, action_dim, noise_clip, update_frequency,
                action_low_tensor, action_high_tensor, total_timesteps, device):
    # 训练agent
    states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)

    q1, q2 = critic(states, actions)

    with no_grad():
        noise = torch.clamp(
            torch.normal(mean=0, std=policy_noise, size=(action_dim,)),
            -noise_clip,
            noise_clip
        ).to(device)
        next_actions = torch.clamp(
            target_actor(next_states) + noise,
            min=action_low_tensor,
            max=action_high_tensor
        )
        next_q1, next_q2 = target_critic(next_states, next_actions)
    td_target = rewards + gamma * (1 - dones) * torch.min(next_q1, next_q2)

    critic_loss = F.mse_loss(q1, td_target) + F.mse_loss(q2, td_target)

    critic_optimizer.zero_grad()
    critic_loss.backward()
    critic_optimizer.step()

    if total_timesteps % update_frequency == 0:
        actor_loss = -critic.q1(states, actor(states)).mean()

        actor_optimizer.zero_grad()
        actor_loss.backward()
        actor_optimizer.step()

        target_critic.polyak_averaging(critic, tau=tau)
        target_actor.polyak_averaging(actor, tau=tau)

def train_env_agent(actor, critic, target_actor, target_critic, actor_optimizer, critic_optimizer, replay_buffer,
                gamma, tau, batch_size, policy_noise, action_dim, noise_clip, update_frequency,
                action_low_tensor, action_high_tensor, total_timesteps, device):
    # 训练agent
    states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)

    q1, q2 = critic(states, actions)

    with no_grad():
        noise = torch.clamp(
            torch.normal(mean=0, std=policy_noise, size=(action_dim,)),
            -noise_clip,
            noise_clip
        ).to(device)
        next_actions = torch.clamp(
            target_actor(next_states) + noise,
            min=action_low_tensor,
            max=action_high_tensor
        )
        next_q1, next_q2 = target_critic(next_states, next_actions)
    td_target = rewards + gamma * (1 - dones) * torch.min(next_q1, next_q2)

    critic_loss = F.mse_loss(q1, td_target) + F.mse_loss(q2, td_target)

    critic_optimizer.zero_grad()
    critic_loss.backward()
    critic_optimizer.step()

    if total_timesteps % update_frequency == 0:
        actor_loss = -critic.q1(states, actor(states)).mean()

        actor_optimizer.zero_grad()
        actor_loss.backward()
        actor_optimizer.step()

        target_critic.polyak_averaging(critic, tau=tau)
        target_actor.polyak_averaging(actor, tau=tau)