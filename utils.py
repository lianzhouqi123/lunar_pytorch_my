import math as m

import numpy as np


def average_every_n(plot_list, n, keep_len=False):
    if len(plot_list) <= n:
        averages = plot_list
    else:
        if not keep_len:
            averages = [sum(plot_list[i:i + n]) / len(plot_list[i:i + n]) for i in range(0, len(plot_list), n)]
        else:
            if n % 2 == 0:
                n += 1
            averages_start = [sum(plot_list[0: int(i + (n + 1) / 2)]) / (i + (n + 1) / 2)
                              for i in range(int((n - 1) / 2))]

            averages_mid = [sum(plot_list[i - int((n - 1) / 2): i + int((n + 1) / 2)]) / n
                            for i in range(int((n - 1) / 2), len(plot_list) - int((n - 1) / 2))]

            averages_end = [sum(plot_list[i - int((n - 1) / 2):]) / len(plot_list[i - int((n - 1) / 2):])
                            for i in range(len(plot_list) - int((n - 1) / 2), len(plot_list))]

            averages = averages_start + averages_mid + averages_end

    return averages

def average_every_n_trick(plot_list, n, baseline_type="mean",trick_option=None, trick_times=1, keep_len=False):
    if len(plot_list) <= n:
        averages = plot_list
    else:
        averages = []
        if not keep_len:
            averages = [sum(plot_list[i:i + n]) / len(plot_list[i:i + n]) for i in range(0, len(plot_list), n)]
        else:
            plot_list = np.array(plot_list)
            if n % 2 == 0:
                n += 1
            for ii in range(plot_list.shape[0]):
                if ii < int((n - 1) / 2):
                    array = plot_list[0: int(ii + (n + 1) / 2)]
                elif ii < len(plot_list) - int((n - 1) / 2):
                    array = plot_list[ii - int((n - 1) / 2): ii + int((n + 1) / 2)]
                else:
                    array = plot_list[ii - int((n - 1) / 2):]

                if baseline_type == "mean":
                    baseline_ = np.mean(array)
                elif baseline_type == "median":
                    baseline_ = np.median(array)
                else:
                    raise "baseline_type is not available"

                if trick_option == "up":
                    trick_array = array[array > baseline_]
                elif trick_option == "down":
                    trick_array = array[array < baseline_]
                else:
                    if trick_option is not None:
                        raise "trick_option is not available"
                    trick_array = np.array([])
                average = ((sum(array) + trick_times * sum(trick_array))
                           /(array.shape[0] + trick_times * trick_array.shape[0]))
                averages.append(average)

    return averages

def std_every_n(plot_list, n, keep_len=False):
    if len(plot_list) <= n:
        std_list = plot_list
    else:
        std_list = []
        if not keep_len:
            for i in range(0, len(plot_list), n):
                cal_list = plot_list[i:i + n]
                mean = sum(cal_list) / len(cal_list)
                var = sum((x - mean) ** 2 for x in cal_list) / len(cal_list)
                std = m.sqrt(var)
                std_list.append(std)
        else:
            if n % 2 == 0:
                n += 1

            for i in range(int((n - 1) / 2)):
                cal_list = plot_list[0: int(i + (n + 1) / 2)]
                mean = sum(cal_list) / len(cal_list)
                var = sum((x - mean) ** 2 for x in cal_list) / len(cal_list)
                std = m.sqrt(var)
                std_list.append(std)

            for i in range(int((n - 1) / 2), len(plot_list) - int((n - 1) / 2)):
                cal_list = plot_list[i - int((n - 1) / 2): i + int((n + 1) / 2)]
                mean = sum(cal_list) / len(cal_list)
                var = sum((x - mean) ** 2 for x in cal_list) / len(cal_list)
                std = m.sqrt(var)
                std_list.append(std)

            for i in range(len(plot_list) - int((n - 1) / 2), len(plot_list)):
                cal_list = plot_list[i - int((n - 1) / 2):]
                mean = sum(cal_list) / len(cal_list)
                var = sum((x - mean) ** 2 for x in cal_list) / len(cal_list)
                std = m.sqrt(var)
                std_list.append(std)

    return std_list
