import socket
import random

HOST = 'localhost'
PORT_STATE = 50007  # 发送pos的端口
PORT_REWARD = 50008 # 接收sun的端口

print("Python 服务器启动 - 简单数据交换模式...")

# 训练循环
for episode in range(50):  # 10个通信周期
    print(f"\n=== 通信周期 {episode + 1} ===")
    
    # 端口1：发送随机pos到发送状态组件
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s1:
        s1.bind((HOST, PORT_STATE))
        s1.listen()
        print("等待 Grasshopper 连接以发送pos...")
        
        conn1, addr1 = s1.accept()
        with conn1:
            # 生成随机pos并发送
            pos = random.uniform(0, 10)  # 生成0-10之间的随机浮点数
            print(f"生成随机pos: {pos:.3f}")
            
            # 发送pos到发送状态组件
            conn1.send(str(pos).encode())
            print("pos已发送")
    
    # 端口2：从执行动作组件接收sun
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s2:
        s2.bind((HOST, PORT_REWARD))
        s2.listen()
        print("等待 Grasshopper 发送sun...")
        
        conn2, addr2 = s2.accept()
        with conn2:
            # 接收sun数据
            sun_data = conn2.recv(1024).decode()
            sun = float(sun_data)
            print(f"收到sun: {sun:.3f}")

print("\n通信完成!")