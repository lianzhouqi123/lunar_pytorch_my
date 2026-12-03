from LunarLander.Continuous.cross_test.cross_test_runner import cross_test
import numpy as np

# 待测试的策略
result_method_dic = "../PPO/result/"
# result_method_dic = "../PPO_AEG/result/"
# result_method_dic = "../PPO_AFL/result/"
# result_method_dic = "../PPO_PAIRED/result/"
name = "7"

# 测试的环境
test_mode = "UEG"
# test_mode = "AEG"
# test_mode = "PAIRED"
name_test = "6"

test_show = "show"
test_show = "no_show"

num_test = 1000
step_max = 300

args = {
    # "MAIN_ENGINE_POWER_range": np.array([8., 20.]),
    "MAIN_ENGINE_POWER_range": np.array([10., 18.]),
    "SIDE_ENGINE_POWER_range": np.array([0.4, 1.]),
    "INITIAL_RANDOM": 1500.0
}

result_file = result_method_dic + name + "/"
if test_mode == "AEG":
    test_file = "../PPO_AEG/result/" + name_test + "/"
elif test_mode == "PAIRED":
    test_file = "../PPO_PAIRED/result/" + name_test + "/"
else:
    test_file = None
rewards, successes = cross_test(args, test_mode, test_show, result_file, test_file, name, name_test, step_max, num_test)
