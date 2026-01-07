import socket
import random

HOST = 'localhost'
PORT_STATE = 50007  # 接收状态的端口
PORT_REWARD = 50008 # 接收奖励的端口

print("Python 强化学习服务器启动...")

# 初始化简单的"策略"
def simple_policy(state):
    """简单策略：根据状态返回动作"""
    state_value = float(state[0]) if state else 0
    if state_value < 0.5:
        return 1  # 动作1
    else:
        return 2  # 动作2

# 训练循环
for episode in range(10):  # 10个训练周期
    print(f"\n=== 训练周期 {episode + 1} ===")
    
    # 端口1：接收状态并返回动作
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s1:
        s1.bind((HOST, PORT_STATE))
        s1.listen()
        print("等待 Grasshopper 发送状态...")
        
        conn1, addr1 = s1.accept()
        with conn1:
            # 接收状态数据
            state_data = conn1.recv(1024).decode()
            state_values = [float(x) for x in state_data.split(',')]
            print(f"收到状态: {state_values}")
            
            # 使用策略决定动作
            action = simple_policy(state_values)
            print(f"选择动作: {action}")
            
            # 发送动作回 Grasshopper
            conn1.send(str(action).encode())
    
    # 端口2：接收奖励
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s2:
        s2.bind((HOST, PORT_REWARD))
        s2.listen()
        print("等待 Grasshopper 发送奖励...")
        
        conn2, addr2 = s2.accept()
        with conn2:
            # 接收奖励数据
            reward_data = conn2.recv(1024).decode()
            reward = float(reward_data)
            print(f"收到奖励: {reward}")
            
            # 这里可以添加模型更新逻辑
            print("更新模型...")

print("\n训练完成!")