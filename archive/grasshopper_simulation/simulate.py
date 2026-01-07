# simulate.py
import socket
import json
import struct
import random

HOST = 'localhost'
PORT_STATE = 50007  # 发送 pos 的端口
PORT_REWARD = 50008 # 接收 sun 的端口

def send_json(conn, data):
    """发送 JSON 数据"""
    msg_bytes = json.dumps(data).encode('utf-8')
    length = len(msg_bytes)
    conn.sendall(struct.pack("!Q", length))
    conn.sendall(msg_bytes)

def recv_json(conn):
    """接收 JSON 数据"""
    header = conn.recv(8)
    if len(header) < 8:
        raise ConnectionError("连接断开或数据不足")
    (length,) = struct.unpack("!Q", header)

    chunks = []
    bytes_recd = 0
    while bytes_recd < length:
        chunk = conn.recv(min(4096, length - bytes_recd))
        if not chunk:
            raise ConnectionError("连接提前关闭")
        chunks.append(chunk)
        bytes_recd += len(chunk)
    return json.loads(b''.join(chunks).decode('utf-8'))

def sun_simulate(building_dict):
    """
    封装 GH 通信逻辑
    输入:
        building_dict: dict，包含建筑信息
    输出:
        sun_result: dict，包含 GH 返回的 sun 和矩阵等信息
    """
    # --- 创建 socket ---
    s1 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s1.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s1.bind((HOST, PORT_STATE))
    s1.listen()

    s2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s2.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s2.bind((HOST, PORT_REWARD))
    s2.listen()

    try:
        # 1️⃣ PORT_STATE: 发送 pos
        print("等待 Grasshopper 连接以发送 pos...")
        conn1, addr1 = s1.accept()
        with conn1:
            pos_value = random.uniform(0, 10)  # 可以用 building_dict 来生成 pos，也可随机
            data_to_send = building_dict.copy()
            data_to_send['pos'] = pos_value
            send_json(conn1, data_to_send)
            print(f"pos 已发送: {pos_value:.3f}")

        # 2️⃣ PORT_REWARD: 接收 sun
        print("等待 Grasshopper 发送 sun...")
        conn2, addr2 = s2.accept()
        with conn2:
            sun_result = recv_json(conn2)
            # Show actual data received
            num_points = len(sun_result.get('simulate_point', []))
            num_times = len(sun_result.get('time', []))
            print(f"收到数据: {num_points} 个采样点, {num_times} 个时间值")

    finally:
        s1.close()
        s2.close()

    return sun_result
