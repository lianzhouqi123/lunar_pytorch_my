import gymnasium as gym
import numpy as np
import torch
from torch import nn, no_grad
import csv
import os
import matplotlib.pyplot as plt
from my_env import *
from utils import *
from Walker2d.TD3_PAIRED.td3_paired_eval_timestep_runner import twin_delayed_deep_deterministic_policy_gradient


class UtilsMixin:
    def polyak_averaging(self: nn.Module, source: nn.Module, tau: float):
        for p_self, p_src in zip(self.parameters(), source.parameters()):
            p_self.data.copy_(p_src.data * tau + p_self.data * (1 - tau))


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


if __name__ == "__main__":
    save_file_all = "./result/"
    name = "8"
    save_file = save_file_all + name + "/"

    mode = "train"
    # mode = "test"

    test_show = "show"
    test_show = "no_show"

    num_test = 100
    num_timestep1 = 1000000
    eval_timestep1 = 2500
    eval_times1 = 100
    max_episode_steps = 350

    exploration_noise = 0.1
    args = {}

    if mode == "train":
        policy, policy_env, acc_rewards, acc_reward_timesteps, acc_reward_evals, acc_reward_eval_timesteps \
            = twin_delayed_deep_deterministic_policy_gradient(
            gamma=0.99,
            tau=0.005,
            exploration_noise=exploration_noise,
            policy_noise=0.2,
            noise_clip=0.5,
            num_timesteps=num_timestep1,
            batch_size=256,
            start_timestep=25000,
            update_frequency=2,
            batch_size_env=32,  # env每次采样大小
            update_frequency_env=1,  # env每几回合更新一次
            start_timestep_env=1500,  # 多少个回合再开始训env
            device = torch.device("cuda"),
            max_episode_steps=max_episode_steps,
            args=None,
            eval_timestep_lim=eval_timestep1,
            eval_times=eval_times1,
        )

        if not os.path.exists(save_file):
            os.mkdir(save_file)

        policy.save_net(save_file, name)
        policy_env.save_net(save_file, "env"+name)
        with open('{}/reward.csv'.format(save_file), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(acc_rewards)
        with open('{}/acc_reward_timesteps.csv'.format(save_file), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(acc_reward_timesteps)
        with open('{}/acc_reward_evals.csv'.format(save_file), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(acc_reward_evals)
        with open('{}/acc_reward_eval_timesteps.csv'.format(save_file), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(acc_reward_eval_timesteps)

        fig = plt.figure()
        plot_list = acc_rewards
        # plot_list = [x for x in plot_list if abs(x) <= 1e3]
        plot_list = average_every_n(plot_list, 10, keep_len=True)
        episodes_list = acc_reward_timesteps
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
        episodes_list = acc_reward_eval_timesteps
        plt.plot(episodes_list, plot_list)
        fig_name = "reward_eval"
        plt.xlabel("Episodes")
        plt.ylabel(fig_name)
        fig_path = save_file + "/" + fig_name + name + ".png"
        fig.savefig(fig_path)
    else:
        if test_show == "show":
            render_mode = "human"
        else:
            render_mode = None

        device = torch.device("cpu")
        env = gym.make("Walker2d-v5-my", max_episode_steps=max_episode_steps, render_mode=render_mode)
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]
        action_low = env.action_space.low
        action_low_tensor = torch.as_tensor(action_low).to(device)
        action_high = env.action_space.high
        action_high_tensor = torch.as_tensor(action_high).to(device)

        actor = Actor(state_dim=state_dim, action_dim=action_dim, action_high=action_high_tensor, device=device)
        actor.load_net(save_file, name)
        actor.eval()

        rewards = []
        for ii in range(num_test):
            state = env.reset()
            state = torch.tensor(state[0], dtype=torch.float32).to(device)
            i_step = 0
            reward_epi = 0
            while 1:
                if test_show == "show":
                    env.render()
                with no_grad():
                    noise = torch.normal(mean=0.0, std=exploration_noise, size=(action_dim,), device=device)
                    action = torch.clamp(actor(state) + noise, action_low_tensor, action_high_tensor)
                next_state, reward, done, _, _ = env.step(action.cpu().detach().numpy())
                next_state = torch.tensor(next_state, dtype=torch.float32).to(device)
                reward_epi += reward
                i_step += 1

                # 防止环境done失效
                if i_step == max_episode_steps:
                    done = True

                if done:
                    print(reward_epi, f"time up: {i_step==max_episode_steps}")
                    rewards.append(reward_epi)
                    break

                state = next_state

        print(f"avg reward: {np.mean(np.array(rewards))}")
        env.close()
