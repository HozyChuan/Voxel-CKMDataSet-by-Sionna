import gc
import os
import glob
import tensorflow as tf
from sionna.rt import load_scene, Transmitter, Receiver, Antenna, AntennaArray
import numpy as np
import matplotlib.pyplot as plt
import locale

# 环境变量优化：启用 CUDA 异步分配器减少内存碎片导致的 OOM
os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
try:
    locale.setlocale(locale.LC_ALL, 'zh_CN.UTF-8')
except locale.Error:
    pass

print("=" * 80)
print("3D体素批量生成与归一化预处理(RTX 4090)")
print("=" * 80)

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"检测到 GPU: {gpus}")
else:
    print("未检测到 GPU，程序将以 CPU 模式运行。")

# =========================================================================
# 1. 目录路径配置
# =========================================================================
if os.name == "nt":
    SCENE_BASE_DIR = r"D:\3DCKM_Data\scene_US"
    DATASET_BASE_DIR = r"D:\3DCKM_Data\Dataset_US"
else:
    SCENE_BASE_DIR = r"/root/autodl-tmp/3DCKM_Data/scene_US"
    DATASET_BASE_DIR = r"/root/autodl-tmp/3DCKM_Data/Dataset_US"

os.makedirs(DATASET_BASE_DIR, exist_ok=True)

# =========================================================================
# 2. 参数配置
# =========================================================================
coverage_size = 128
spacing = 2
voxel_size = 64
MIN_DB, MAX_DB, NUM_SPARSE = -250.0, -50.0, 200

# =========================================================================
# 3. 主循环
# =========================================================================
place_names = [d for d in os.listdir(SCENE_BASE_DIR) if os.path.isdir(os.path.join(SCENE_BASE_DIR, d))]
print(f"\n 扫描到 {len(place_names)} 个场景目录")

for place_name in place_names:
    print(f"\n{'=' * 80}\n开始处理场景: {place_name}\n{'=' * 80}")

    place_dir = os.path.join(SCENE_BASE_DIR, place_name)
    xml_files = glob.glob(os.path.join(place_dir, "*.xml"))
    if not xml_files: continue

    scene = load_scene(xml_files[0])
    scene.frequency = 3.5e9

    # 标准天线阵列初始化
    antenna = Antenna("iso", "V")
    my_array = AntennaArray(antenna, positions=[[0.0, 0.0, 0.0]])

    try:
        scene.tx_array = my_array
        scene.rx_array = my_array
    except AttributeError:
        pass

    tx_positions = [
        [30, 30, 30], [30, -30, 30], [-30, 30, 30], [-30, -30, 30],
    ]

    for tx_idx, tx_pos in enumerate(tx_positions):
        tx_name = f"tx_{tx_idx}"
        print(f"\n--- 处理 TX_{tx_idx} | 位置: {tx_pos} ---")

        tx = Transmitter(tx_name, tx_pos, [0.0, 0.0, 0.0], color=[1, 0, 0])
        try:
            tx.array = my_array
        except AttributeError:
            pass
        scene.add(tx)

        output_dir = os.path.join(DATASET_BASE_DIR, place_name, f"TX_{tx_idx}")
        os.makedirs(output_dir, exist_ok=True)

        half_r = (voxel_size - 1) * spacing / 2
        start_x = tx_pos[0] - half_r
        start_y = tx_pos[1] - half_r
        start_z = 0.0

        voxel_grid = np.full((voxel_size, voxel_size, voxel_size), -250.0, dtype=np.float32)

        x_linspace = np.arange(voxel_size) * spacing + start_x
        y_linspace = np.arange(voxel_size) * spacing + start_y
        X_grid, Y_grid = np.meshgrid(x_linspace, y_linspace, indexing='ij')
        X_flat, Y_flat = X_grid.flatten(), Y_grid.flatten()

        # =================================================================
        # 防止OOM，只构建 1024 个常驻接收机
        # =================================================================
        chunk_size = 1024
        num_chunks = int(np.ceil(len(X_flat) / chunk_size))

        rx_pool_names = []
        print(f"    初始化 {chunk_size} 接收机对象池...")
        for i in range(chunk_size):
            name = f"rx_pool_{i}"
            # 初始位置无所谓，一会都会被覆盖
            rx = Receiver(name, position=[0.0, 0.0, 0.0])
            try:
                rx.array = my_array
            except AttributeError:
                pass
            scene.add(rx)
            rx_pool_names.append(name)

        for z_idx in range(voxel_size):
            current_height = start_z + z_idx * spacing
            layer_gains = np.full(len(X_flat), -250.0, dtype=np.float32)

            for c in range(num_chunks):
                idx_start = c * chunk_size
                idx_end = min((c + 1) * chunk_size, len(X_flat))
                current_batch_size = idx_end - idx_start

                # 1. 将对象池中的接收机移到当前批次的坐标
                for i in range(current_batch_size):
                    global_idx = idx_start + i
                    scene.get(rx_pool_names[i]).position = [float(X_flat[global_idx]), float(Y_flat[global_idx]),
                                                            float(current_height)]

                # 把没用到的池子对象丢到地下 1000 米，防止干扰计算。本例中 4096 能被 1024 整除，基本不会触发。
                for i in range(current_batch_size, chunk_size):
                    scene.get(rx_pool_names[i]).position = [0.0, 0.0, -1000.0]

                # 2.1024爆24GB显存
                paths = None
                try:
                    paths = scene.compute_paths(max_depth=3, diffraction=True)
                    a, tau = paths.cir(num_paths=10)

                    if a is not None and tf.size(a) > 0:
                        a_reshaped = tf.reshape(a, [chunk_size, -1])
                        # 只取真正有用的 current_batch_size 部分
                        gain_sum = tf.reduce_sum(a_reshaped[:current_batch_size], axis=-1)
                        gain_abs = tf.abs(gain_sum)

                        gain_db = tf.where(
                            gain_abs > 0,
                            20.0 * tf.math.log(gain_abs) / tf.math.log(10.0),
                            tf.constant(-250.0, dtype=gain_abs.dtype)
                        ).numpy()

                        layer_gains[idx_start:idx_end] = gain_db

                except Exception as e:
                    err_str = str(e)
                    if "No paths" not in err_str and "empty" not in err_str.lower():
                        print(f"        [警告] 层 {z_idx} 批次 {c} 计算异常: {err_str}")

                if paths is not None:
                    del paths

                # 每计算完一个chunk，清理一次TensorFlow计算图中的冗余张量
                gc.collect()

            voxel_grid[:, :, z_idx] = layer_gains.reshape((voxel_size, voxel_size))
            if z_idx % 10 == 0 or z_idx == voxel_size - 1:
                print(f"    高度层 {z_idx} ({current_height}m) 完成")

        # 算完所有64层后，销毁对象池
        for name in rx_pool_names:
            scene.remove(name)

        scene.remove(tx_name)
        tf.keras.backend.clear_session()
        gc.collect()

        # ---------------------------------------------------------
        # AI 数据后处理
        # ---------------------------------------------------------
        # 保存真实的物理 dB 值 (包含 -250.0 空气点)
        np.save(os.path.join(output_dir, f"voxel_{tx_idx}_raw.npy"), voxel_grid)
        # 执行归一化并保存为模型训练 Ground Truth
        valid_mask = voxel_grid > -250.0
        normalized_grid = np.zeros_like(voxel_grid)
        clipped_grid = np.clip(voxel_grid, MIN_DB, MAX_DB)
        normalized_grid[valid_mask] = (clipped_grid[valid_mask] - MIN_DB) / (MAX_DB - MIN_DB)
        np.save(os.path.join(output_dir, f"voxel_{tx_idx}.npy"), normalized_grid)

        # 随机采样200个点
        # valid_coords = np.argwhere(valid_mask)
        # if len(valid_coords) > NUM_SPARSE:
        #     selected_indices = np.random.choice(len(valid_coords), NUM_SPARSE, replace=False)
        # else:
        #     selected_indices = np.arange(len(valid_coords))
        #
        # sampled_coords = valid_coords[selected_indices]
        # sampled_signals = normalized_grid[sampled_coords[:, 0], sampled_coords[:, 1], sampled_coords[:, 2]]
        #
        # sparse_voxel = np.zeros_like(normalized_grid)
        # mask_3d = np.zeros_like(normalized_grid)
        # sparse_voxel[sampled_coords[:, 0], sampled_coords[:, 1], sampled_coords[:, 2]] = sampled_signals
        # mask_3d[sampled_coords[:, 0], sampled_coords[:, 1], sampled_coords[:, 2]] = 1.0
        #
        # np.save(os.path.join(output_dir, f"voxel_{tx_idx}_sparse.npy"), sparse_voxel)
        # np.save(os.path.join(output_dir, f"mask_{tx_idx}.npy"), mask_3d)
        #
        #
        # def build_plane_condition(dim1_coords, dim2_coords, signals, res=64):
        #     plane = np.zeros((2, res, res), dtype=np.float32)
        #     counts = np.zeros((res, res), dtype=np.float32)
        #     np.add.at(plane[0], (dim1_coords, dim2_coords), signals)
        #     np.add.at(counts, (dim1_coords, dim2_coords), 1.0)
        #     valid = counts > 0
        #     plane[0, valid] /= counts[valid]
        #     plane[1, valid] = 1.0
        #     return plane
        #
        #
        # C_xy = build_plane_condition(sampled_coords[:, 0], sampled_coords[:, 1], sampled_signals, voxel_size)
        # C_xz = build_plane_condition(sampled_coords[:, 0], sampled_coords[:, 2], sampled_signals, voxel_size)
        # C_yz = build_plane_condition(sampled_coords[:, 1], sampled_coords[:, 2], sampled_signals, voxel_size)
        #
        # condition_C = np.concatenate([C_xy, C_xz, C_yz], axis=2)
        # np.save(os.path.join(output_dir, f"condition_C_{tx_idx}.npy"), condition_C)

    del scene
    tf.keras.backend.clear_session()
    gc.collect()

print("\n所有城市场景的3D体素生成与预处理全部完成！")