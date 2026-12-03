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
    def __init__(self, state_dim: int, action_dim: int, action_high: torch.Tensor, device, seed=None):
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

        if seed is not None:
            torch.manual_seed(seed)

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


def td3_afl(
    gamma: float = 0.99,
    tau: float = 0.005,
    exploration_noise: float = 0.1,
    policy_noise: float = 0.2,
    noise_clip: float = 0.5,
    num_timesteps: int = 1000000,
    batch_size: int = 256,
    start_timestep: int = 25000,
    update_frequency: int = 2,
    update_sfl_epi=500,
    sfl_env_num=1000,
    sfl_env_times=10,
    sfl_env_save_num=250,
    sfl_explore_rate=0.5,
    device = torch.device("cpu"),
    max_episode_steps = 1000,
    args = None,
    eval_timestep_lim=10000,
    eval_times=100,
    threading_eval = 10,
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

    actor_queue = Queue()
    eval_queue = Queue()
    env_info_queue = Queue()
    threads = []
    finish_flag = Array('i', threading_eval)
    for kk in range(threading_eval):
        finish_flag[kk] = 1  # 初始为停
    stop_flag = Array('i', threading_eval)
    for kk in range(threading_eval):
        stop_flag[kk] = 0
    eval_flag = Array('i', threading_eval)
    for kk in range(threading_eval):
        eval_flag[kk] = 0

    # 获取policy的参数
    policy_para_actor = get_nn_para(actor)

    # 创建子进程
    for kk in range(threading_eval):
        seed = np.random.randint(0, 2 ** 32 - 1)
        seed_policy = np.random.randint(0, 2 ** 32 - 1)
        thread = Process(target=rollout,
                         args=(actor_queue, env_info_queue, eval_queue, max_episode_steps,
                               finish_flag, stop_flag, torch.device("cpu"), exploration_noise, kk, seed, seed_policy))
        threads.append(thread)
        actor_queue.put(policy_para_actor)

        thread.start()

    buffer_env = {"env": np.array([]).reshape([-1, 4]),
                  "learnability": np.array([]).reshape([-1])}

    total_timesteps = 0
    eval_timesteps = 0
    episode = 0
    acc_rewards = []
    acc_reward_timesteps = []
    acc_reward_evals = []
    acc_reward_eval_timesteps = []
    while total_timesteps < num_timesteps:
        t_start = time.time()

        # 下一次循环的环境
        if buffer_env["env"].size <= 0 or np.random.rand() < sfl_explore_rate:
            # buffer_env 未被更新，无法从中取元素
            envinfo = None
        else:
            # 从 buffer_env 中取环境
            assert buffer_env["env"].shape[0] == sfl_env_save_num  # 检测 buffer_env 中元素个数是否满足要求
            index = np.random.choice(np.arange(sfl_env_save_num)).reshape([])
            envinfo = buffer_env["env"][index]

        state = env.reset(options={"env_create_info": envinfo, "use_random_range": True})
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

        # sfl
        if episode % update_sfl_epi == 0 and len(replay_buffer) > start_timestep:
            t_sfl_start = time.time()
            print("开始sfl")
            policy_para_actor = get_nn_para(actor)
            # 清空buffer_env
            buffer_env = {"env": np.array([]).reshape([-1, envinfo_dim]),
                          "learnability": np.array([]).reshape([-1])}
            for jj in range(sfl_env_num):
                eval_terminate_epi_each_thrd = np.zeros([1])
                env_info_update_sfl = np.random.rand(1, envinfo_dim)  # 初始化环境
                for _ in range(m.ceil(sfl_env_times / threading_eval)):
                    for kk in range(threading_eval):
                        env_info_queue.put(env_info_update_sfl[0])
                        actor_queue.put(policy_para_actor)
                    for kk in range(threading_eval):
                        with lock:
                            finish_flag[kk] = 0  # 开始进程

                    # 等待子进程
                    while 1:
                        if not all([finish_flag[kk] == 1 for kk in range(threading_eval)]):
                            time.sleep(0.1)
                        else:
                            break

                    for kk in range(threading_eval):
                        eval_info = eval_queue.get()
                        success = eval_info[0]
                        if success:
                            eval_terminate_epi_each_thrd[0] += 1

                t_sfl_ii = time.time()
                print("sfl第{}个环境，共{}个环境，已经历时间{:.4f}s".format(jj+1, sfl_env_num, t_sfl_ii - t_sfl_start))

                # 每个环境均测试完 计算learnability
                env_success_rate_update_sfl = eval_terminate_epi_each_thrd / sfl_env_times
                env_learnability = env_success_rate_update_sfl * (1 - env_success_rate_update_sfl)
                env_learnability = env_learnability.reshape([-1])
                # 存入buffer
                buffer_env["env"] = np.vstack((buffer_env["env"], env_info_update_sfl))
                buffer_env["learnability"] = np.hstack((buffer_env["learnability"], env_learnability))

            # 全部测试完，排序，仅留下靠前的
            index_big_to_small = np.argsort(-buffer_env["learnability"])  # argsort是从小到大排，所以加了负号
            buffer_env["env"] = buffer_env["env"][index_big_to_small[:sfl_env_save_num]]
            buffer_env["learnability"] = buffer_env["learnability"][index_big_to_small[:sfl_env_save_num]]

            t_sfl_end = time.time()
            print("sfl共用时{:.4f}s".format(t_sfl_end - t_sfl_start))

        # log
        if episode % 10 == 0:
            if buffer_env["learnability"].size > 0:
                log_epi(t_start, episode, total_timesteps, np.mean(acc_rewards[-100:]), buffer_env["learnability"][-1])
            else:
                log_epi(t_start, episode, total_timesteps, np.mean(acc_rewards[-100:]), min_save_learnability=0)

        episode += 1

    env.close()

    # 结束进程
    with lock:
        for kk in range(threading_eval):
            stop_flag[kk] = 1
            finish_flag[kk] = 0

    # 等待所有子进程发送信息完毕
    while 1:
        if not all([finish_flag[kk] == 2 for kk in range(threading_eval)]):
            time.sleep(0.1)
        else:
            break
    while 1:
        try:
            garbage = eval_queue.get_nowait()
        except queues.Empty:
            break
    # 确保清除所有内存后，再关闭子进程
    with lock:
        for kk in range(threading_eval):
            stop_flag[kk] = 2
    for kk in range(threading_eval):
        threads[kk].join()
        threads[kk].close()

    formatted_now_time = datetime.now().strftime("%Y年%m月%d日 %H时%M分%S秒")
    print("结束时间: {}".format(formatted_now_time))

    return target_actor, acc_rewards, acc_reward_timesteps, acc_reward_evals, acc_reward_eval_timesteps

def log_epi(t_start, episode, total_timesteps, reward_epi, min_save_learnability):
    episode = int(episode)
    t_end = time.time()
    t_epi = t_end - t_start
    print("回合{}，总步长{}，奖励：{:.4f}，存入最小学习性：{:.3f}，单步时间：{:.3f}s"
          .format(episode, total_timesteps, reward_epi, min_save_learnability, t_epi))

def load_nn_para(policy, ac_queue):
    para = io.BytesIO(ac_queue.get())
    para.seek(0)
    policy.load_state_dict(torch.load(para, map_location="cpu", weights_only=True))

    return policy

def get_nn_para(network):
    param_stream = io.BytesIO()
    param_stream.seek(0)
    torch.save(network.state_dict(), param_stream)
    param_stream.seek(0)
    network_para = param_stream.getvalue()

    return network_para

def rollout(actor_queue, env_info_queue, eval_queue, max_episode_steps,
            finish_flag, stop_flag, device, exploration_noise,
            kk, seed, seed_policy):
    np.random.seed(seed)
    env = gym.make("Walker2d-v5-my", max_episode_steps=max_episode_steps)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    action_low = env.action_space.low
    action_low_tensor = torch.as_tensor(action_low).to(device)
    action_high = env.action_space.high
    action_high_tensor = torch.as_tensor(action_high).to(device)

    actor = Actor(state_dim=state_dim, action_dim=action_dim, action_high=action_high_tensor,
                  device=device, seed=seed_policy)
    actor.eval()

    # 初始为停
    while 1:
        if finish_flag[kk] == 1:
            time.sleep(0.1)
        else:
            break

    while 1:
        # if kk == 0:
        #     t_rollout_start = time.time()
        #     print("开始rollout")
        actor = load_nn_para(actor, actor_queue)

        # 初始化环境
        env_create_info_norm = env_info_queue.get()

        # 测试
        state = env.reset(options={"env_create_info": env_create_info_norm})
        state = torch.tensor(state[0], dtype=torch.float32).to(device)
        i_step = 0
        while 1:
            with no_grad():
                noise = torch.normal(mean=0.0, std=exploration_noise, size=(action_dim,), device=device)
                action = torch.clamp(actor(state) + noise, action_low_tensor, action_high_tensor)

            next_state, reward, done, _, success_dic = env.step(action.cpu().detach().numpy())
            success = success_dic["success"]

            next_state = torch.tensor(next_state, dtype=torch.float32).to(device)
            i_step += 1

            # 防止环境done失效
            if i_step == max_episode_steps:
                done = True

            if done:
                break
            state = next_state

        # if kk == 0:
        #     t_rollout_end = time.time()
        #     print("结束rollout， 用时{:.4f}s".format(t_rollout_end - t_rollout_start))

        # 传到主线程
        eval_info = [success, kk]
        eval_queue.put(eval_info)

        # 结束
        finish_flag[kk] = 1
        while 1:
            if finish_flag[kk] == 1:
                time.sleep(0.1)
            else:
                break

        if stop_flag[kk] == 1:
            finish_flag[kk] = 2
            env.close()
            # 清除queue多余的数据
            while 1:
                try:
                    garbage = actor_queue.get_nowait()
                except queues.Empty:
                    break
            while 1:
                try:
                    garbage = env_info_queue.get_nowait()
                except queues.Empty:
                    break
            # 等待数据被接收，接收到关闭指令再关闭
            while 1:
                if stop_flag[kk] == 2:
                    break
                else:
                    time.sleep(0.1)
            break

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