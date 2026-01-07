# test.py
from simulate import sun_simulate
import random

# 构造建筑字典
building_coordinates = [(random.randint(0, 200), random.randint(0, 200)) for _ in range(5)]
building_dict = {
    "coords": building_coordinates,
    "plot": [[0,0],[0,10],[10,10],[10,0]]
}

# 调用模拟函数
sun_result = sun_simulate(building_dict)

# 打印前5个状态
# print("前5个数据点:")
# for i in range(5):
#     print(f"数据点{i+1}:")
#     print(f"坐标: {sun_result["simulate_point"][i]}")
#     print(f"时间: {sun_result["time"][i]}")
#     print("-" * 10)

print(sun_result)