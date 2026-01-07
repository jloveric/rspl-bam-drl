# save_ray_directions.py
import numpy as np
import os

def save_ray_directions(city_name):
    # 使用相对路径读取数据文件
    # 数据文件位于当前脚本同级目录的ray_directions文件夹中
    data_file_path = f"./ray_directions/{city_name}.txt"

    # 检查文件是否存在
    if not os.path.exists(data_file_path):
        print(f"错误: 找不到数据文件 {data_file_path}")
        print(f"当前工作目录: {os.getcwd()}")
        return

    print(f"从文件读取数据: {data_file_path}")

    # 从文件读取数据
    with open(data_file_path, 'r') as f:
        file_content = f.read()

    # 解析数据
    rays = []
    lines = file_content.strip().split('\n')
    for line in lines:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        # 去掉花括号，分割逗号
        line = line.strip('{}')
        values = [float(v.strip()) for v in line.split(',')]
        if len(values) == 3:
            rays.append(values)
        else:
            print(f"警告: 跳过格式不正确的行: {line}")

    # 转换为numpy数组
    rays_array = np.array(rays, dtype=np.float32)
    print(f"射线方向数据形状: {rays_array.shape}")
    print(f"读取到 {len(rays_array)} 条射线方向")

    # 创建输出目录（如果不存在）
    output_dir = "./ray_directions"
    os.makedirs(output_dir, exist_ok=True)

    # 保存为.npy文件（推荐）
    save_path = os.path.join(output_dir, f"{city_name}.npy")
    np.save(save_path, rays_array)
    print(f"已保存到: {save_path}")

if __name__ == "__main__":
    save_ray_directions("beijing")