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


def to_torch(func):
    def convert_and_execute(cls, *args, **kwargs):
        args = [torch.as_tensor(arg).float() for arg in args]
        kwargs = {key: torch.as_tensor(arg).float() for key, arg in kwargs.items()}
        return func(cls, *args, **kwargs)

    return convert_and_execute


class RolloutBuffer:
    def __init__(self):
        self.buffer = []
        self.fields = namedtuple("fields", ["state", "value", "action", "log_prob", "reward", "done"])

    def append(self, **kwargs):
        self.buffer.append(self.fields(**{
            key: np.array(arg) if type(arg) != torch.Tensor else arg.detach().numpy() for key, arg in kwargs.items()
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

    def rollout(self, batch_size: int):
        indices = np.random.permutation(len(self.buffer[0]))
        start_idx = 0
        while start_idx < len(self.buffer[0]):
            yield self.fields(*[_field[indices[start_idx:start_idx + batch_size]] for _field in self.buffer])
            start_idx += batch_size

    def reset(self):
        self.__init__()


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

def ppo_afl(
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
        update_sfl_epi=500,
        sfl_env_num=1000,
        sfl_env_times=10,
        sfl_env_save_num=250,
        eval_epi=100,
        eval_times=100,
):
    # env = gym.make("LunarLanderContinuous-v3", render_mode="human")
    env = gym.make("LunarLanderContinuous-v3-my",
                   MAIN_ENGINE_POWER_range = args["MAIN_ENGINE_POWER_range"],
                   SIDE_ENGINE_POWER_range = args["SIDE_ENGINE_POWER_range"],
                   INITIAL_RANDOM = args["INITIAL_RANDOM"],)

    rollout_buffer = RolloutBuffer()
    policy = ActorCritic()

    optimizer = optim.Adam(policy.parameters(), lr=5e-4)

    env_create_info = None
    state = env.reset(options={"env_create_info": env_create_info})

    buffer_env = {"env": np.array([]).reshape([-1, 4]),
                  "learnability": np.array([]).reshape([-1])}

    state = state[0]
    acc_reward = 0
    acc_rewards = []
    acc_reward_evals = []

    i_step = 0
    for iteration in range(num_iterations):
        t_start = t.time()
        for _ in range(horizon):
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

            state = next_state
            acc_reward += reward

            if done:
                # 下一次循环的环境
                if buffer_env["env"].size <= 0:
                    # buffer_env 未被更新，无法从中取元素
                    env_create_info = None
                else:
                    # 从 buffer_env 中取环境
                    assert buffer_env["env"].shape[0] == sfl_env_save_num  # 检测 buffer_env 中元素个数是否满足要求
                    index = np.random.choice(np.arange(sfl_env_save_num)).reshape([])
                    env_create_info = buffer_env["env"][index]

                state = env.reset(options={"env_create_info": env_create_info})
                state = state[0]
                acc_rewards.append(acc_reward)
                acc_reward = 0
                i_step = 0

        next_value = policy.estimate(state).numpy()
        _, _ = rollout_buffer.calc_advantage_and_target(
            gamma=gamma,
            lambda_gae=lambda_gae,
            next_value=next_value
        )

        # 训练agent
        for batch in rollout_buffer.rollout(batch_size):
            values, log_probs, entropy = policy.evaluate(batch.state, batch.action)

            old_log_probs = torch.as_tensor(batch.log_prob).float()
            ratio = torch.exp(log_probs - old_log_probs)

            advantages = torch.as_tensor(batch.advantage).float()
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

        # sfl
        if iteration % update_sfl_epi == 0 and iteration > 0:
            # 清空buffer_env
            buffer_env = {"env": np.array([]).reshape([-1, 4]),
                          "learnability": np.array([]).reshape([-1])}
            for jj in range(sfl_env_num):
                eval_terminate_epi_each_thrd = np.zeros([1])
                env_info_update_sfl = np.random.rand(1, 4)  # 初始化环境
                for ij in range(sfl_env_times):  # 每个环境测试多次
                    env_create_info_norm = env_info_update_sfl[0]
                    # 测试
                    success = False
                    state_eval = env.reset(options={"env_create_info": env_create_info_norm})
                    state_eval = state_eval[0]
                    for kk in range(step_max):
                        with torch.no_grad():
                            _, action_eval, _ = policy.evaluate(state_eval)
                        next_state_eval, reward_eval, done_eval, _, success_dic = env.step(action_eval.numpy())
                        success = success_dic["success"]

                        state_eval = next_state_eval

                        if done_eval:
                            break

                    if success:
                        eval_terminate_epi_each_thrd[0] += 1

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

        if iteration % 10 == 0:
            if buffer_env["learnability"].size > 0:
                log_epi(t_start, iteration, np.mean(acc_rewards[-100:]), buffer_env["learnability"][-1])
            else:
                log_epi(t_start, iteration, np.mean(acc_rewards[-100:]), min_save_learnability=0)

    env.close()

    return policy, acc_rewards, acc_reward_evals

def log_epi(t_start, episode, reward_epi, min_save_learnability):
    episode = int(episode)
    t_end = t.time()
    t_epi = t_end - t_start
    print("回合{}，奖励：{:.4f}，存入最小学习性：{:.3f}，单步时间：{:.3f}s"
          .format(episode, reward_epi, min_save_learnability, t_epi))

if __name__ == "__main__":
    save_file_all = "./result/"
    name = "1"
    save_file = save_file_all + name + "/"

    mode = "train"
    # mode = "test"

    # test_show = "show"
    test_show = "no_show"

    num_test = 100
    step_max = 300
    num_iterations1 = 500
    eval_epi1 = 20

    args = {
        # "MAIN_ENGINE_POWER_range": np.array([8., 20.]),
        "MAIN_ENGINE_POWER_range": np.array([10., 18.]),
        "SIDE_ENGINE_POWER_range": np.array([0.4, 1.]),
        "INITIAL_RANDOM": 1500.0
    }

    if mode == "train":
        policy, acc_rewards, acc_reward_evals = ppo_afl(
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
            update_sfl_epi=50,
            sfl_env_num=200,
            sfl_env_times=10,
            sfl_env_save_num=50,
            eval_epi = eval_epi1,
            eval_times = 100,
        )

        if not os.path.exists(save_file):
            os.mkdir(save_file)

        policy.save_net(save_file, name)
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
