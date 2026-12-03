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
from multiprocessing import Lock, Value, Array, Queue, Process, queues
import io
import math as m

lock = Lock()


def to_torch(func):
    def convert_and_execute(cls, *args, **kwargs):
        args = [torch.as_tensor(arg).float() for arg in args]
        kwargs = {key: torch.as_tensor(arg).float() for key, arg in kwargs.items()}
        return func(cls, *args, **kwargs)

    return convert_and_execute

def _t2n(x):
    return x.cpu().detach().numpy()


class RolloutBuffer:
    def __init__(self):
        self.buffer = []
        self.fields = namedtuple("fields", ["state", "value", "action", "log_prob", "reward", "done"])

    def append(self, **kwargs):
        self.buffer.append(self.fields(**{
            key: np.array(arg) for key, arg in kwargs.items()
        }))

    def calc_advantage_and_target(self, gamma: float, lambda_gae: float, next_value: np.ndarray):
        advantage, advantages = 0, []
        target, targets = next_value, []
        reward_long, reward_longs = 0., []
        dones = []
        for record in self.buffer[::-1]:
            delta = record.reward + gamma * (1 - record.done) * next_value - record.value
            advantage = delta + gamma * lambda_gae * (1 - record.done) * advantage
            reward_long = gamma * reward_long * (1 - record.done) + record.reward
            advantages.append(advantage)
            reward_longs.append(reward_long)
            dones.append(record.done)

            target = record.reward + gamma * (1 - record.done) * target
            targets.append(target)

            next_value = record.value

        self.fields = namedtuple(
            "fields",
            ["state", "value", "action", "log_prob", "reward", "done", "advantage", "target"]
        )
        self.buffer = self.fields(*map(np.array, [*zip(*self.buffer), advantages[::-1], targets[::-1]]))

        return reward_longs, dones

    def rollout(self, batch_size: int, num_epochs: int = 1):
        """
        生成批次数据

        参数:
            batch_size: 每个批次的大小
            num_epochs: 迭代的轮数，默认为1
        """
        # 获取数据总量
        data_length = len(self.buffer[0])

        # 重复num_epochs次
        for _ in range(num_epochs):
            # 每次迭代都重新打乱索引
            indices = np.random.permutation(data_length)
            start_idx = 0
            while start_idx < data_length - 1:
                # 生成当前批次的索引
                end_idx = min(start_idx + batch_size, data_length)
                batch_indices = indices[start_idx:end_idx]

                # 生成当前批次数据
                yield self.fields(*[_field[batch_indices] for _field in self.buffer])

                start_idx = end_idx

    def reset(self):
        self.__init__()


class ActorCritic(nn.Module):
    def __init__(self, seed=None):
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


def ppo_paired(
        gamma: float = 0.99,
        lambda_gae: float = 0.95,
        clip_range: float = 0.2,
        c_vf: float = 1,
        c_entropy: float = 0.01,
        horizon: int = 2048,
        num_iterations: int = 100,
        batch_size: int = 64,
        step_max: int = 300,
        args = None,
        env_train_epi = 100,  # 存多少个数训一次
        batch_size_env = 16,  # 训练的一个小batch的size
        env_train_times = 2,  # 训练中全buffer rollout的次数
        eval_epi=100,
        eval_times=100,
        threading_eval = 10,
):
    # env = gym.make("LunarLanderContinuous-v3", render_mode="human")
    env = gym.make("LunarLanderContinuous-v3-my",
                   MAIN_ENGINE_POWER_range = args["MAIN_ENGINE_POWER_range"],
                   SIDE_ENGINE_POWER_range = args["SIDE_ENGINE_POWER_range"],
                   INITIAL_RANDOM = args["INITIAL_RANDOM"],)

    policy = ActorCritic()
    policy_adv = ActorCritic()
    policy_env = ActorCritic_env()

    optimizer = optim.Adam(policy.parameters(), lr=5e-4)
    optimizer_adv = optim.Adam(policy_adv.parameters(), lr=5e-4)
    optimizer_env = optim.Adam(policy_env.parameters(), lr=5e-4)

    rollout_buffer = RolloutBuffer()
    rollout_buffer_adv = RolloutBuffer()
    rollout_buffer_env = RolloutBuffer()

    acc_rewards = []
    acc_reward_evals = []

    # ac_queue = Queue()
    # eval_queue = Queue()
    # env_info_queue = Queue()
    # threads = []
    # finish_flag = Array('i', threading_eval)
    # for kk in range(threading_eval):
    #     finish_flag[kk] = 1  # 初始为停
    # stop_flag = Array('i', threading_eval)
    # for kk in range(threading_eval):
    #     stop_flag[kk] = 0
    # eval_flag = Array('i', threading_eval)
    # for kk in range(threading_eval):
    #     eval_flag[kk] = 0
    #
    # # 获取policy的参数
    # policy_para_actor = get_nn_para(policy)
    #
    # # 创建子进程
    # for kk in range(threading_eval):
    #     seed = np.random.randint(0, 2 ** 32 - 1)
    #     seed_policy = np.random.randint(0, 2 ** 32 - 1)
    #     thread = Process(target=rollout,
    #                      args=(args, ac_queue, env_info_queue, eval_queue, step_max,
    #                            finish_flag, stop_flag, kk, seed, seed_policy))
    #     threads.append(thread)
    #     ac_queue.put(policy_para_actor)
    #
    #     thread.start()

    i_env = 0
    regret = 0
    for iteration in range(num_iterations):
        t_start = t.time()
        i_policy = 0
        while i_policy < horizon:
            # 下一次循环的环境
            env_create_info, obs_env, action_env, log_prob_env, value_env = make_env(policy_env)
            i_env += 1

            state = env.reset(options={"env_create_info": env_create_info})
            state = state[0]
            done = False
            acc_reward = 0
            reward_all = []
            i_step = 0
            while not done:
                with torch.no_grad():
                    value, action, log_prob = policy.evaluate(state)
                next_state, reward, done, _, _ = env.step(action.numpy())
                i_step += 1
                if done:
                    reward -= (i_step/step_max) * 20
                elif i_step == step_max:
                    done = True
                    reward -= 80

                rollout_buffer.append(
                    state=state,
                    value=value,
                    action=action,
                    log_prob=log_prob,
                    reward=reward / 100,
                    done=done
                )
                i_policy += 1
                reward_all.append(reward)

                state = next_state
                acc_reward += reward

            acc_rewards.append(acc_reward)
            # 用于计算regret
            reward_long_all = []
            reward_long = 0
            for ii in range(i_step - 1, -1, -1):
                reward_long = gamma * reward_long + reward_all[ii]
                reward_long_all.append(reward_long)
            arg_reward_long = sum(reward_long_all) / len(reward_long_all)

            #adv
            state_adv = env.reset(options={"env_create_info": env_create_info})
            state_adv = state_adv[0]
            done = False
            reward_all = []
            i_step = 0
            while not done:
                with torch.no_grad():
                    value, action, log_prob = policy_adv.evaluate(state_adv)
                next_state, reward, done, _, _ = env.step(action.numpy())
                i_step += 1
                if done:
                    reward -= (i_step / step_max) * 20
                elif i_step == step_max:
                    done = True
                    reward -= 80

                rollout_buffer_adv.append(
                    state=state_adv,
                    value=value,
                    action=action,
                    log_prob=log_prob,
                    reward=reward / 100,
                    done=done
                )
                reward_all.append(reward)

                state_adv = next_state

            # 用于计算regret
            reward_long_all = []
            reward_long = 0
            for ii in range(i_step - 1, -1, -1):
                reward_long = gamma * reward_long + reward_all[ii]
                reward_long_all.append(reward_long)
            max_reward_long_adv = max(reward_long_all)
            # regret
            regret = max(max_reward_long_adv - arg_reward_long, 0)
            # 存环境buffer
            rollout_buffer_env.append(
                state=obs_env,
                value=value_env,
                action=action_env,
                log_prob=log_prob_env,
                reward=regret,
                done=True
            )

        # 训练agent
        next_value = policy.estimate(state).numpy()
        _, _ = rollout_buffer.calc_advantage_and_target(
            gamma=gamma,
            lambda_gae=lambda_gae,
            next_value=next_value
        )
        train_agent(policy, optimizer, rollout_buffer, batch_size, clip_range, c_vf, c_entropy)

        if len(rollout_buffer_adv.buffer) >= horizon // 2:
            next_value_adv = policy_adv.estimate(state_adv).numpy()
            _, _ = rollout_buffer_adv.calc_advantage_and_target(
                gamma=gamma,
                lambda_gae=lambda_gae,
                next_value=next_value_adv
            )
            train_agent(policy_adv, optimizer_adv, rollout_buffer_adv, batch_size, clip_range, c_vf, c_entropy)

        if i_env >= env_train_epi:
            _, _ = rollout_buffer_env.calc_advantage_and_target(
                gamma=gamma,
                lambda_gae=lambda_gae,
                next_value=np.array([0.])
            )
            # print(rollout_buffer_env.buffer[0])
            train_agent(policy_env, optimizer_env, rollout_buffer_env, batch_size_env,
                        clip_range, c_vf, c_entropy, env_train_times)
            i_env = 0

        #eval
        if iteration % eval_epi == -1 % eval_epi:
            acc_reward_eval_epi = []
            for jj in range(eval_times):
                acc_reward_eval = 0
                state_eval = env.reset(options={"env_create_info": None})
                state_eval = state_eval[0]
                for kk in range(step_max):
                    with torch.no_grad():
                        _, action_eval, _ = policy.evaluate(state_eval)
                    next_state_eval, reward_eval, done_eval, _, _ = env.step(action_eval.numpy())
                    if done_eval:
                        reward_eval -= ((kk + 1) / step_max) * 20
                    elif kk == step_max - 1:
                        done_eval = True
                        reward_eval -= 80

                    state_eval = next_state_eval
                    acc_reward_eval += reward_eval

                    if done_eval:
                        break

                acc_reward_eval_epi.append(acc_reward_eval)

            acc_reward_evals.append(np.mean(np.array(acc_reward_eval_epi)))

        if iteration % 10 == 0:
            log_epi(t_start, iteration, np.mean(acc_rewards[-100:]), regret)

    env.close()

    # # 结束进程
    # with lock:
    #     for kk in range(threading_eval):
    #         stop_flag[kk] = 1
    #         finish_flag[kk] = 0
    #
    # # 等待所有子进程发送信息完毕
    # while 1:
    #     if not all([finish_flag[kk] == 2 for kk in range(threading_eval)]):
    #         t.sleep(0.1)
    #     else:
    #         break
    # while 1:
    #     try:
    #         garbage = eval_queue.get_nowait()
    #     except queues.Empty:
    #         break
    # # 确保清除所有内存后，再关闭子进程
    # with lock:
    #     for kk in range(threading_eval):
    #         stop_flag[kk] = 2
    # for kk in range(threading_eval):
    #     threads[kk].join()
    #     threads[kk].close()

    return policy, policy_env, acc_rewards, acc_reward_evals

def log_epi(t_start, episode, reward_epi, regret):
    episode = int(episode)
    t_end = t.time()
    t_epi = t_end - t_start
    print("回合{}，奖励：{:.4f}，regret：{:.3f}，单步时间：{:.3f}s"
          .format(episode, reward_epi, regret, t_epi))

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

def rollout(args, ac_queue, env_info_queue, eval_queue, step_max,
            finish_flag, stop_flag,
            kk, seed, seed_policy):
    np.random.seed(seed)
    policy = ActorCritic(seed=seed_policy)
    env = gym.make("LunarLanderContinuous-v3-my",
                   MAIN_ENGINE_POWER_range=args["MAIN_ENGINE_POWER_range"],
                   SIDE_ENGINE_POWER_range=args["SIDE_ENGINE_POWER_range"],
                   INITIAL_RANDOM=args["INITIAL_RANDOM"], )

    # 初始为停
    while 1:
        if finish_flag[kk] == 1:
            t.sleep(0.1)
        else:
            break

    while 1:
        policy = load_nn_para(policy, ac_queue)
        policy.eval()

        # 初始化环境
        env_create_info_norm = env_info_queue.get()

        # 测试
        success = False
        state_eval = env.reset(options={"env_create_info": env_create_info_norm})
        state_eval = state_eval[0]
        for _ in range(step_max):
            with torch.no_grad():
                _, action_eval, _ = policy.evaluate(state_eval)
            next_state_eval, reward_eval, done_eval, _, success_dic = env.step(action_eval.numpy())
            success = success_dic["success"]

            state_eval = next_state_eval

            if done_eval:
                break

        # 传到主线程
        eval_info = [success, kk]
        eval_queue.put(eval_info)

        # 结束
        finish_flag[kk] = 1
        while 1:
            if finish_flag[kk] == 1:
                t.sleep(0.1)
            else:
                break

        if stop_flag[kk] == 1:
            finish_flag[kk] = 2
            env.close()
            # 清除queue多余的数据
            while 1:
                try:
                    garbage = ac_queue.get_nowait()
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
                    t.sleep(0.1)
            break

def make_env(policy_env):
    obs = np.random.uniform(-1, 1, [1, policy_env.obs_dim]).astype(np.float32)
    obs = np.expand_dims(obs, axis=0)

    # 计算robot动作
    with torch.no_grad():
        value, action, log_prob = policy_env.evaluate(obs)

    env_info_norm = action.reshape([1, policy_env.act_dim]).cpu().detach().numpy()
    env_info_norm = np.clip(env_info_norm, -1, 1)

    return env_info_norm, obs, action, log_prob, value

def train_agent(policy, optimizer, rollout_buffer, batch_size, clip_range, c_vf, c_entropy, rollout_times=1):
    # 训练agent
    for batch in rollout_buffer.rollout(batch_size, rollout_times):
        values, log_probs, entropy = policy.evaluate(batch.state, batch.action)

        old_log_probs = torch.as_tensor(batch.log_prob).float()
        ratio = torch.exp(log_probs - old_log_probs)

        advantages = torch.as_tensor(batch.advantage).float()
        if advantages.numel() <= 1:
            raise 1
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        clip_loss = torch.min(
            advantages * ratio,
            advantages * torch.clip(ratio, 1 - clip_range, 1 + clip_range)
        ).mean()

        targets = torch.as_tensor(batch.target).flatten().float()
        value_loss = F.mse_loss(values.flatten(), targets)

        entropy = entropy.mean()
        loss = -(clip_loss - c_vf * value_loss + c_entropy * entropy)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    rollout_buffer.reset()