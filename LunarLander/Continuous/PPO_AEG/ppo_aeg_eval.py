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


def ppo_aeg(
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
        half_DR=0.3,
        half_timestep=400,
        decay_halftime_DR=5,  # 回合数半衰期
        decay_rate_time=0.5,  # 半衰期时剩的量
        buffer_save_1epi_max=20,
        reward_long_max_epi=200,
        pre_train_epoch=50000,
        explore_rate=0.4,
        good_sample_low_rate_start=0.7,
        good_sample_low_rate_end=-0.1,
        good_sample_high_rate_start=1.0,
        good_sample_high_rate_end=0.2,
        n_components_range=range(15, 16),
        n_fit_gmm=20,
        change_n_components=200000,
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

    gmm_model = GMM_model()
    buffer_gmm = Buffer_gmm4(env.unwrapped.env_create_info_size, half_DR, half_timestep,
                             decay_halftime_DR, decay_rate_time,
                             buffer_save_1epi_max)
    buffer_reward_long = Buffer_reward_long(reward_long_max_epi)

    env_create_info = None
    env_create_info_from = "UEG"
    reward_long_median = buffer_reward_long.data_median
    state = env.reset(options={"env_create_info": env_create_info})
    env_create_info = env.unwrapped.get_env_create_info()

    state = state[0]
    acc_reward = 0
    acc_rewards = []
    acc_reward_evals = []
    DRs = []
    env_from_GMMs = []
    i_step = 0
    for iteration in range(num_iterations):
        # 更新采样难度
        good_sample_low_rate = ((good_sample_low_rate_end - good_sample_low_rate_start)
                                     / num_iterations * (iteration - num_iterations) + good_sample_low_rate_end)
        good_sample_high_rate = ((good_sample_high_rate_end - good_sample_high_rate_start)
                                      / num_iterations * (iteration - num_iterations) + good_sample_high_rate_end)

        if good_sample_low_rate < -1e-3:
            good_sample_low_rate = -1e-3
        if good_sample_high_rate < 0.3:
            good_sample_high_rate = 0.3

        buffer_gmm_epi = {"data": [],
                      "difficult_rate": [], }
        gmm_data_list = []
        gmm_data_from = []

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

            gmm_data_list.append(env_create_info)  # 每时刻的环境信息
            gmm_data_from.append(env_create_info_from)  # 环境是如何得到的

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
                if iteration >= pre_train_epoch + 1 and np.random.random() > explore_rate:
                    env_create_info = gmm_model.sample(1)
                    env_create_info_from = "GMM"
                else:
                    env_create_info = None
                    env_create_info_from = "UEG"
                state = env.reset(options={"env_create_info": env_create_info})
                env_create_info = env.unwrapped.get_env_create_info()
                state = state[0]
                acc_rewards.append(acc_reward)
                acc_reward = 0
                i_step = 0

        next_value = policy.estimate(state).numpy()
        reward_longs, dones = rollout_buffer.calc_advantage_and_target(
            gamma=gamma,
            lambda_gae=lambda_gae,
            next_value=next_value
        )

        # 计算gmm label
        good_point = 0
        bad_point = 0
        for jj in range(len(reward_longs)):
            if reward_longs[jj] > reward_long_median:
                good_point += 1
            else:
                bad_point += 1
            if dones[jj] and good_point + bad_point > 0:
                buffer_gmm_epi["data"].append(gmm_data_list[jj])  # 环境信息与done的jj对应
                buffer_gmm_epi["difficult_rate"].append(good_point / (good_point + bad_point))
                DRs.append(good_point / (good_point + bad_point))
                if gmm_data_from[jj] == "GMM":
                    env_from_GMMs.append(True)
                else:
                    env_from_GMMs.append(False)
                good_point = 0
                bad_point = 0

        if len(buffer_gmm_epi["data"]) > 0:
            buffer_gmm_epi["data"] = np.vstack(buffer_gmm_epi["data"])
            buffer_gmm_epi["difficult_rate"] = np.array(buffer_gmm_epi["difficult_rate"]).reshape([-1, 1])
        else:
            buffer_gmm_epi["data"] = np.array([[]])
            buffer_gmm_epi["difficult_rate"] = np.array([[]])

        # 放入buffer
        buffer_gmm.insert([buffer_gmm_epi])  # list是为了适配多线程模式
        buffer_gmm.forget(good_sample_low_rate, good_sample_high_rate)
        # 更新gmm
        if iteration == pre_train_epoch:
            _, lowest_aic = gmm_model.get_n_components_from_buffer(n_components_range, buffer_gmm, criterion="bic")
            print("更新GMM分布数量为：{}, bic={}\n".format(gmm_model.n_components, lowest_aic))
        elif iteration > pre_train_epoch:
            if iteration % change_n_components == 0:
                _, lowest_aic = gmm_model.get_n_components_from_buffer(n_components_range, buffer_gmm, criterion="bic")
                print("更新GMM分布数量为：{}, bic={}\n".format(gmm_model.n_components, lowest_aic))
            if iteration % n_fit_gmm == 0:
                gmm_model.fit_from_buffer(buffer_gmm)

        # 更新 reward_long 参数
        buffer_reward_long.insert([reward_longs])  # list是为了适配多线程模式
        reward_long_median = buffer_reward_long.data_median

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


        if iteration % 10 == 0:
            log_text = f"iteration: {iteration}\n"
            if len(acc_rewards) > 0:
                log_text += f"avg. reward: {np.mean(acc_rewards[-100:])}\n"
            else:
                log_text += f"avg. reward: {np.nan}\n"

            DR_array = np.array(DRs)[env_from_GMMs]
            if DR_array.size > 0:
                log_text += f"avg. DR: {np.mean(DR_array[-100:])}\n"
            else:
                log_text += f"avg. DR: {np.nan}\n"

            log_text += f"high_DR:{good_sample_high_rate}, low_DR:{good_sample_low_rate}, "\
                        f"GMM_buffer_size: {buffer_gmm.data_num}\n"

            print(log_text)

    env.close()

    return policy, gmm_model, acc_rewards, DRs, env_from_GMMs, acc_reward_evals


if __name__ == "__main__":
    save_file_all = "./result/"
    name = "8"
    save_file = save_file_all + name + "/"

    mode = "train"
    mode = "test"

    test_mode = "UEG"
    # test_mode = "GMM"
    test_show = "show"
    # test_show = "no_show"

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
        policy, gmm_model, acc_rewards, DRs, env_from_GMMs, acc_reward_evals = ppo_aeg(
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
            half_DR=0.2,
            half_timestep=100,
            decay_halftime_DR=10,
            decay_rate_time=0.5,
            buffer_save_1epi_max=20,
            reward_long_max_epi=100,
            pre_train_epoch=40,
            explore_rate=0.5,
            good_sample_low_rate_start=0.7,
            good_sample_low_rate_end=-0.9,
            good_sample_high_rate_start=1.0,
            good_sample_high_rate_end=-0.6,
            n_components_range=range(12, 13),
            n_fit_gmm=20,
            change_n_components=40000,
            eval_epi=eval_epi1,
            eval_times=100,
        )

        if not os.path.exists(save_file):
            os.mkdir(save_file)

        policy.save_net(save_file, name)
        gmm_model.save_model(save_file, name)
        with open('{}/reward.csv'.format(save_file), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(acc_rewards)
        with open('{}/DR.csv'.format(save_file), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(DRs)
        with open('{}/Env_from_GMM.csv'.format(save_file), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(env_from_GMMs)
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
        plot_list = np.array(DRs)[env_from_GMMs]
        # plot_list = [x for x in plot_list if abs(x) <= 1e3]
        plot_list = average_every_n(plot_list, 10, keep_len=True)
        episodes_list = list(range(len(plot_list)))
        plt.plot(episodes_list, plot_list)
        fig_name = "DRs"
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
            if test_mode == "GMM":
                env_create_info = gmm_model.sample(1)
                MAIN_ENGINE_POWER, SIDE_ENGINE_POWER, initial_forcex, initial_forcey = (
                    env.unwrapped.info2env(env_create_info))
                print(f"MAIN_ENGINE_POWER={MAIN_ENGINE_POWER}, SIDE_ENGINE_POWER={SIDE_ENGINE_POWER}, "
                      f"initial_forcex={initial_forcex}, initial_forcey={initial_forcey}")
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
