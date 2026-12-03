import gymnasium as gym
import numpy as np
import torch
from torch import nn, no_grad, optim
from torch.nn import functional as F
import csv
import os
import time
from datetime import datetime
import matplotlib.pyplot as plt
from my_env import *
from utils import *
from DRL_utils import *
from collections import deque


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
    device = torch.device("cpu"),
    max_episode_steps = 1000,
    args = None,
    half_DR=0.3,
    half_timestep=400,
    decay_halftime_DR=5,  # 回合数半衰期
    decay_rate_time=0.5,  # 半衰期时剩的量
    buffer_save_1epi_max=20,
    reward_long_max_epi=200,
    pre_train_timestep=50000000,
    explore_rate=0.4,
    good_sample_low_rate_start=0.7,
    good_sample_low_rate_end=-0.1,
    good_sample_high_rate_start=1.0,
    good_sample_high_rate_end=0.2,
    n_components_range=range(15, 16),
    n_fit_gmm=20,
    change_n_components=200000,
    eval_timestep_lim=10000,
    eval_times=100,
):
    formatted_now_time = datetime.now().strftime("%Y年%m月%d日 %H时%M分%S秒")
    print("开始时间: {}".format(formatted_now_time))
    env = gym.make("Walker2d-v5-my", max_episode_steps=max_episode_steps)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    action_low = env.action_space.low
    action_low_tensor = torch.as_tensor(action_low).to(device)
    action_high = env.action_space.high
    action_high_tensor = torch.as_tensor(action_high).to(device)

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

    gmm_model = GMM_model()
    buffer_gmm = Buffer_gmm4(env.unwrapped.env_create_info_size, half_DR, half_timestep,
                             decay_halftime_DR, decay_rate_time,
                             buffer_save_1epi_max)
    buffer_reward_long = Buffer_reward_long(reward_long_max_epi)

    reward_long_median = buffer_reward_long.data_median

    total_timesteps = 0
    eval_timesteps = 0
    episode = 0
    init_gmm_flag = False
    acc_rewards = []
    acc_reward_timesteps = []
    acc_reward_evals = []
    acc_reward_eval_timesteps = []
    DRs = []
    DRs_timestep = []
    env_from_GMMs = []
    while total_timesteps < num_timesteps:
        t_start = time.time()
        # 更新采样难度
        good_sample_low_rate = ((good_sample_low_rate_end - good_sample_low_rate_start)
                                / num_timesteps * (total_timesteps - num_timesteps) + good_sample_low_rate_end)
        good_sample_high_rate = ((good_sample_high_rate_end - good_sample_high_rate_start)
                                 / num_timesteps * (total_timesteps - num_timesteps) + good_sample_high_rate_end)

        if good_sample_low_rate < -1e-3:
            good_sample_low_rate = -1e-3
        if good_sample_high_rate < 0.2:
            good_sample_high_rate = 0.2

        buffer_gmm_epi = {"data": [],
                          "difficult_rate": [], }
        gmm_data_list = []

        if total_timesteps > pre_train_timestep and np.random.random() > explore_rate:
            env_create_info = gmm_model.sample(1)
            env_from_GMMs.append(True)
        else:
            env_create_info = None
            env_from_GMMs.append(False)

        state = env.reset(options={"env_create_info": env_create_info})
        state = torch.tensor(state[0], dtype=torch.float32).to(device)
        acc_reward = 0
        rewards_epi = []
        i_step = 0
        while 1:
            if len(replay_buffer) > start_timestep:
                with no_grad():
                    noise = torch.normal(mean=0.0, std=exploration_noise, size=(action_dim,), device=device)
                    action = torch.clamp(actor(state) + noise, action_low_tensor, action_high_tensor)
            else:
                action = torch.tensor(env.action_space.sample()).to(device)

            env_info_extend = env.unwrapped.get_envinfo_now()
            gmm_data_list.append(env_info_extend)  # 每时刻的环境信息

            next_state, reward, done, _, _ = env.step(action.cpu().detach().numpy())
            next_state = torch.tensor(next_state, dtype=torch.float32).to(device)
            replay_buffer.append(
                state=state,
                action=action,
                reward=torch.tensor(reward).to(device),
                next_state=next_state,
                done=torch.tensor(done).to(device)
            )
            rewards_epi.append(reward)
            acc_reward += reward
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

        acc_rewards.append(acc_reward)
        acc_reward_timesteps.append(total_timesteps)

        # 计算reward_long
        reward_long = 0
        reward_longs = deque([])
        for ii in range(len(rewards_epi) - 1, -1, -1):
            reward_long = gamma * reward_long + rewards_epi[ii]  # 由于是一条轨迹，所以去掉了(1 - done)
            reward_longs.appendleft(reward_long)

        # 计算gmm label
        good_point = 0
        bad_point = 0
        # 由于是起点，所以倒序
        for jj in range(len(reward_longs)-1, -1, -1):
            if reward_longs[jj] > reward_long_median:
                good_point += 1
            else:
                bad_point += 1
            if good_point + bad_point > 20 and gmm_data_list[jj] is not None:
                buffer_gmm_epi["data"].append(gmm_data_list[jj])  # 环境信息与done的jj对应
                buffer_gmm_epi["difficult_rate"].append(good_point / (good_point + bad_point))

            # 这个环境的难度
            if jj == 0:
                DRs.append(good_point / (good_point + bad_point))
                DRs_timestep.append(total_timesteps)

        if len(buffer_gmm_epi["data"]) > 0:
            buffer_gmm_epi["data"] = np.vstack(buffer_gmm_epi["data"])
            buffer_gmm_epi["difficult_rate"] = np.array(buffer_gmm_epi["difficult_rate"]).reshape([-1, 1])
        else:
            buffer_gmm_epi["data"] = np.array([]).reshape([0, env.unwrapped.env_create_info_size])
            buffer_gmm_epi["difficult_rate"] = np.array([]).reshape([0, 1])

        # 放入buffer
        buffer_gmm.insert([buffer_gmm_epi])  # list是为了适配多线程模式
        buffer_gmm.forget(good_sample_low_rate, good_sample_high_rate)
        # 更新gmm
        if total_timesteps > pre_train_timestep:
            if not init_gmm_flag:
                _, lowest_aic = gmm_model.get_n_components_from_buffer(n_components_range, buffer_gmm, criterion="bic")
                print("更新GMM分布数量为：{}, bic={}\n".format(gmm_model.n_components, lowest_aic))
                init_gmm_flag = True
            if episode % change_n_components == 0:
                _, lowest_aic = gmm_model.get_n_components_from_buffer(n_components_range, buffer_gmm, criterion="bic")
                print("更新GMM分布数量为：{}, bic={}\n".format(gmm_model.n_components, lowest_aic))
            if episode % n_fit_gmm == 0:
                gmm_model.fit_from_buffer(buffer_gmm)

        # 更新 reward_long 参数
        buffer_reward_long.insert([reward_longs])  # list是为了适配多线程模式
        reward_long_median = buffer_reward_long.data_median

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
            log_text = ""
            DR_array = np.array(DRs)[env_from_GMMs]
            if DR_array.size > 0:
                log_text += "avg. DR: {:.3f}, ".format(np.mean(DR_array[-100:]))
            else:
                log_text += f"avg. DR: {np.nan}, "

            log_text += ("high_DR:{:.2f}, low_DR:{:.2f}, GMM_buffer_size: {:d}"
                         .format(good_sample_high_rate, good_sample_low_rate, buffer_gmm.data_num))

            log_epi(t_start, episode, total_timesteps, np.mean(acc_rewards[-100:]), log_text)

        episode += 1

    env.close()
    formatted_now_time = datetime.now().strftime("%Y年%m月%d日 %H时%M分%S秒")
    print("结束时间: {}".format(formatted_now_time))

    return (target_actor, gmm_model, acc_rewards, acc_reward_timesteps,
            DRs, DRs_timestep, env_from_GMMs, acc_reward_evals, acc_reward_eval_timesteps)

def log_epi(t_start, episode, total_timesteps, reward_epi, log_text):
    episode = int(episode)
    t_end = time.time()
    t_epi = t_end - t_start
    print("回合{}，步长{}，奖励：{:.4f}，单步时间：{:.3f}s, "
          .format(episode, total_timesteps, reward_epi, t_epi) + log_text)


if __name__ == "__main__":
    save_file_all = "./result/"
    name = "10"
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
        (policy, gmm_model, acc_rewards, acc_reward_timesteps, DRs, DRs_timestep,
         env_from_GMMs, acc_reward_evals, acc_reward_eval_timesteps) \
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
            device = torch.device("cuda"),
            max_episode_steps=max_episode_steps,
            args=None,
            half_DR=0.2,
            half_timestep=250,
            decay_halftime_DR=10,
            decay_rate_time=0.5,
            buffer_save_1epi_max=20,
            reward_long_max_epi=1000,
            pre_train_timestep=30000,
            explore_rate=0.5,
            good_sample_low_rate_start=0.6,
            good_sample_low_rate_end=-0.1,
            good_sample_high_rate_start=0.9,
            good_sample_high_rate_end=0.2,
            n_components_range=range(50, 51),
            n_fit_gmm=40,
            change_n_components=40000,
            eval_timestep_lim=eval_timestep1,
            eval_times=eval_times1,
        )

        if not os.path.exists(save_file):
            os.mkdir(save_file)

        policy.save_net(save_file, name)
        gmm_model.save_model(save_file, name)
        with open('{}/reward.csv'.format(save_file), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(acc_rewards)
        with open('{}/acc_reward_timesteps.csv'.format(save_file), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(acc_reward_timesteps)
        with open('{}/DR.csv'.format(save_file), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(DRs)
        with open('{}/DRs_timestep.csv'.format(save_file), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(DRs_timestep)
        with open('{}/Env_from_GMM.csv'.format(save_file), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(env_from_GMMs)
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
        plot_list = np.array(DRs)[env_from_GMMs]
        # plot_list = [x for x in plot_list if abs(x) <= 1e3]
        plot_list = average_every_n(plot_list, 10, keep_len=True)
        episodes_list = np.array(DRs_timestep)[env_from_GMMs]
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
