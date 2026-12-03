import pandas as pd
import matplotlib.pyplot as plt
from utils import *
from datetime import datetime
import numpy as np


# my_color_map = np.array([
#     [0.894, 0.792, 0.851],  # 淡粉色
#     [0.741, 0.882, 0.796],  # 淡绿色
#     [0.796, 0.824, 0.945],  # 淡蓝色
#     [0.988, 0.867, 0.714],  # 淡橙色
#     [0.831, 0.796, 0.945],  # 淡紫色
#     [0.992, 0.859, 0.933],  # 淡玫瑰色
#     [0.792, 0.945, 0.906],  # 淡青绿色
#     [0.945, 0.886, 0.792],  # 淡米色
#     [0.867, 0.867, 0.867],  # 淡灰色
#     [0.824, 0.945, 0.792]   # 淡黄绿色
# ])


my_color_map = np.array([
    [1.0, 0.0, 0.0],  # 红色
    [0.0, 1.0, 0.0],  # 绿色
    [0.0, 0.0, 1.0],  # 蓝色
    # [1.0, 1.0, 0.0],  # 黄色
    [1.0, 0.0, 1.0],  # 粉红色
    [0.0, 1.0, 1.0],  # 青色
    [0.5, 0.0, 0.0],  # 深红色
    [0.0, 0.5, 0.0],  # 深绿色
    [0.0, 0.0, 0.5],  # 深蓝色
])
alpha = 0.8


def plot_reward_eval_return(load_file_list, label_list, if_save, show_mode, fix_axis=False):
    save_file = f"../fig/eval_walker2d/"

    reward_list_all = []
    reward_timestep_list_all = []
    for ii in range(len(load_file_list)):
        load_file = load_file_list[ii]
        try:
            df1 = pd.read_csv('{}/acc_reward_evals.csv'.format(load_file), header=None)
            df2 = pd.read_csv('{}/acc_reward_eval_timesteps.csv'.format(load_file), header=None)
            reward_list_ii = df1.values.reshape(-1)
            reward_timestep_list_ii = df2.values.reshape(-1)
        except:
            reward_list_ii = []
            reward_timestep_list_ii = []
        reward_list_all.append(reward_list_ii)
        reward_timestep_list_all.append(reward_timestep_list_ii)

    # 图片设置
    plt.rcParams["text.usetex"] = True
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 6.5
    fig, ax = plt.subplots(figsize=(88 / 25.4, 50 / 25.4), dpi=1200)
    fig.subplots_adjust(left=0.16, right=0.85, bottom=0.18, top=0.98)

    # 遍历图形的四个边框，并分别设置它们的线宽
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)

    lines = []
    for ii in range(len(reward_list_all)):
        reward_list = reward_list_all[ii]
        # reward_list = [x for x in reward_list if abs(x) <= 5.5e3]
        robot_list_average = average_every_n(reward_list, 7, keep_len=True)
        # if label_list[ii] == "AEG":
        #     trick_option = "up"
        # else:
        #     trick_option = "down"
        #
        # baseline_type = "mean"
        # # baseline_type = "median"
        #
        # robot_list_average = average_every_n_trick(reward_list, 5, baseline_type=baseline_type,
        #                                            trick_option=trick_option, trick_times=2, keep_len=True)

        reward_timestep_list_ii = reward_timestep_list_all[ii]
        episodes_robot_list = reward_timestep_list_ii

        line_ii, = ax.plot(episodes_robot_list, robot_list_average, linewidth=0.5,
                           color=list(my_color_map[ii]) + [alpha], label=label_list[ii])
        lines.append(line_ii)

    plt.legend(lines, [lines[ii].get_label() for ii in range(len(lines))], loc="lower right", frameon=False)
    # plt.legend(lines, [lines[ii].get_label() for ii in range(len(lines))], bbox_to_anchor=(1.0, 0.1),
    #            loc="lower right", frameon=False)

    if fix_axis:
        ax.set_xlim(0, 4000)
        ax.set_xticks([0, 1000, 2000, 3000, 4000])
        # ax.set_ylim(-5000, 1000)
        # ax.set_yticks([-5000, -4000, -3000, -2000, -1000, 0, 1000])
        ax.set_ylim(-1500, 500)
        ax.set_yticks([-1500, -1000, -500, 0, 500])
    ax.set_xlabel(r"Timesteps")
    ax.set_ylabel(r"Evaluation Return")

    if save_file is not None and if_save:
        # 文件名
        log_time = datetime.now()
        formatted_log_time = log_time.strftime("%Y-%m-%d %H-%M-%S")
        fig_file_name = save_file + f"eval_return" + "【" + formatted_log_time + "】.png"
        plt.savefig(fig_file_name, transparent=True, dpi=1200)

    if show_mode == "show":
        plt.show()

    return fig

if __name__ == "__main__":
    load_file_list1 = [
        "./TD3/result/7/",
        "./TD3_PAIRED/result/8/",
        "./TD3_AFL/result/5/",
        "./TD3_AEG/result/9/",
    ]
    label_list1 = [
        "UEG",
        "PAIRED",
        "SFL",
        "AEG",
    ]

    if_save1 = True
    # if_save1 = False

    show_mode1 = "no_show"
    # show_mode1 = "show"

    plot_reward_eval_return(load_file_list1, label_list1, if_save1, show_mode1, fix_axis=False)