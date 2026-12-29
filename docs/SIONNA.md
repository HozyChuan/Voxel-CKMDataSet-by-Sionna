# Sionna RT 实战 | 从一条传播路径到三维信道知识地图

做三维信道知识地图（CKM）时，我习惯先问一个小问题：**已知发射机和接收机的位置，仿真得到的第一条路径要走多久？** 如果连这个数都对不上，直接生成几十万个体素，最后很难判断问题出在场景、射线追踪，还是数组索引。

下面先用 Sionna 自带的慕尼黑场景算一条链路，再把同一套检查方法用到 Blender 导出的场景，最后读懂本仓库的 [三维体素生成脚本](../Sionna_Batch_Process.py)。第 1～4 节可以在同一个 Python 会话里顺序执行，不需要准备地图文件。

![慕尼黑场景中离地 1.5 米的覆盖图，建筑物遮挡了部分测量平面](munich.png)

*图 1　用第 4 节代码渲染的慕尼黑街区。彩色区域是 1.5 m 高的测量平面，灰色屋顶属于三维场景。读具体数值时请查看线性增益数组。*

## 1. 把运行环境固定下来

本教程和仓库脚本使用 **Sionna 0.19.2** 的 TensorFlow 接口。下面是本次在 Windows CPU 上跑通示例的版本组合。建议单独建一个环境，避免混入其他版本的 RT 接口。

```bash
conda create -n sionna019 python=3.11 -y
conda activate sionna019
python -m pip install sionna==0.19.2 tensorflow==2.15.0 numpy==1.25.2 mitsuba==3.5.2
python -m pip check
```

CPU 模式需要 LLVM。Windows 下可以从 [LLVM 官方发布页](https://github.com/llvm/llvm-project/releases) 安装对应架构的版本，确认 LLVM 的 `bin` 目录在当前终端的 `PATH` 中。`clang --version` 只能说明终端找到了编译器，下面的场景加载才是更直接的检查。

```python
import sionna
import numpy as np
import matplotlib.pyplot as plt
from sionna.rt import load_scene, PlanarArray, Transmitter, Receiver, Camera

print(sionna.__version__)
scene = load_scene(sionna.rt.scene.munich)
print(scene.size.numpy(), list(scene.objects)[:3])
```

如果在 Notebook 中仍然看到其他版本，用 `import sys` 和 `print(sys.executable)` 核对当前内核。切换内核后重启会话，再从头运行。

## 2. 用收发距离检查时延

位置单位为米，频率单位为 Hz。发射端使用单极化天线，接收端使用交叉极化天线。两边都是 1 × 1 阵列，接收端仍会有两个极化端口。

```python
scene.frequency = 2.14e9
scene.synthetic_array = True

def array(pattern, pol):
    return PlanarArray(num_rows=1, num_cols=1, vertical_spacing=0.5,
                       horizontal_spacing=0.5, pattern=pattern, polarization=pol)

scene.tx_array = array("tr38901", "V")
scene.rx_array = array("dipole", "cross")
tx = Transmitter("tx", position=[8.5, 21, 27])
rx = Receiver("rx", position=[45, 90, 1.5])
scene.add(tx)
scene.add(rx)
tx.look_at(rx)

paths = scene.compute_paths(max_depth=3, num_samples=100_000)
paths.normalize_delays = False
t = paths.tau[0, 0, 0].numpy()
valid = np.flatnonzero(t >= 0)
if not valid.size:
    raise RuntimeError("No valid path. Check TX/RX placement and scene scale.")
i = valid[np.argmin(t[valid])]
d = np.linalg.norm(tx.position.numpy() - rx.position.numpy())
print(f"Distance: {d:.2f} m, d/c: {d / 299792458 * 1e9:.2f} ns")
print(f"First arrival: {t[i] * 1e9:.2f} ns, type: {paths.types[0, i].numpy()}")
print("Departure azimuth (rad):", paths.phi_t[0, 0, 0, i].numpy())
print("Arrival azimuth (rad):", paths.phi_r[0, 0, 0, i].numpy())
```

本次运行找到 11 条路径，最早到达的是直射路径，时延为 **273.92 ns**，与距离除以光速的结果一致。更换环境后路径数量可能变化。若建筑挡住了直射路径，最早到达的信号可能绕了路，时延自然会更长。

- **为什么首径是 0 ns？** 默认归一化会把最早到达的路径当作时间原点。比较绝对飞行时间时，先关掉 `normalize_delays`。负时延标记无效项，筛选后再取最小值。
- **为什么不直接取第 5 条？** 路径数随位置改变，数组也未必按时延排列。上面先找到有效路径，再按时延选择。
- **怎样只看直射？** 在这个没有 RIS 的示例中，用 `scene.compute_paths(max_depth=0, los=True, reflection=False, diffraction=False, scattering=False, ris=False)`。深度 1 已允许一次交互。`num_samples` 控制候选射线的采样量，不等于返回路径数。

`paths.types` 中 0、1、2、3 分别表示直射、反射、绕射和散射。`phi_t / phi_r` 是出发和到达方位角，`theta_t / theta_r` 是天顶角，均以弧度表示。若需要仰角，可用 π/2 减去天顶角。

## 3. 画出信道冲激响应

为收发端设置速度，观察 14 个采样时刻的复系数。这里的 15 kHz 是时间采样频率，速度向量依次对应 x、y、z 方向，单位为 m/s。`apply_doppler` 沿已有路径更新相位。若移动后遮挡关系发生变化，需要更新位置并重新追踪。

```python
print("Before:", paths.a.shape)
paths.apply_doppler(sampling_frequency=15_000, num_time_steps=14,
                    tx_velocities=[3., 0., 0.], rx_velocities=[0., 7., 0.])
a, tau = paths.cir()
print("After:", a.shape, tau.shape)
ns = tau[0, 0, 0].numpy() * 1e9
amp = np.abs(a[0, 0, 0, 0, 0, :, 0].numpy())
ok = ns >= 0
plt.figure(figsize=(8, 3))
plt.stem(ns[ok], amp[ok])
plt.xlabel("Absolute delay (ns)")
plt.ylabel("|a|, first RX port")
plt.tight_layout()
plt.show()
```

| 本次输出 | 各维含义 |
| --- | --- |
| `a.shape = (1, 1, 2, 1, 1, 11, 14)` | 批次、接收机、接收端口、发射机、发射端口、路径、时间 |
| `tau.shape = (1, 1, 1, 11)` | 合成阵列模式下为批次、接收机、发射机、路径 |

图中每根竖线对应一条有效路径。这里只画了第一个接收端口在第一个时刻的幅度。试着把第三个索引从 0 改为 1，就能比较另一极化端口。横轴是否从 0 开始和纵轴是否按峰值缩放是两个独立的选择。

## 4. 从一个接收点扩展到一张覆盖图

在高度 1.5 m 处取 200 m × 200 m 的水平面，每个格子边长 5 m。先检查数组形状和有效格数，再看渲染图。

```python
cm = scene.coverage_map(cm_center=[0, 0, 1.5], cm_orientation=[0, 0, 0],
                        cm_size=[200, 200], cm_cell_size=[5, 5],
                        max_depth=3, diffraction=True, num_samples=100_000)
g = cm.path_gain[0].numpy()
print(g.shape, (g > 0).sum())
g_db = np.full_like(g, np.nan)
g_db[g > 0] = 10 * np.log10(g[g > 0])
plt.imshow(g_db, origin="lower", extent=[-100, 100, -100, 100])
plt.colorbar(label="Path gain (dB)")
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.show()

scene.add(Camera("bird", position=[0, -0.1, 300], look_at=[0, 0, 1.5]))
scene.render_to_file(camera="bird", coverage_map=cm, filename="munich.png",
                     resolution=[640, 480], num_samples=8)
```

结果应为 `(40, 40)`。测量高度由 `cm_center[2]` 决定，调整相机高度只会改变视角。`coverage_map` 的采样量影响覆盖估计，`render_to_file` 的采样量影响图片噪声。遇到零值格子，先增加前者并对比两次结果，再判断是否与遮挡有关。

在支持交互控件的 Jupyter 环境中，还可以执行 `scene.preview(paths=paths)` 检查反射点。重复添加同名相机或设备前，先用 `scene.remove("bird")` 等语句移除旧对象，或从第 1 节重新加载场景。

## 5. 把 Blender 里的街区导入 Sionna

### 从地图到 XML

1. 在 Blender 中启用 [Blosm](https://github.com/vvoovv/blosm/wiki/Documentation) 和 [Mitsuba Blender 插件](https://github.com/mitsuba-renderer/mitsuba-blender)。在 Blosm 面板点击 **Select**，用 **Show selection rectangle** 框出区域，复制边界后回到 Blender，点击 **Paste → Import** 导入建筑。
2. 核对单位和原点。用一段已知长度的道路检查比例，添加覆盖整个测量范围的地面。远处建筑在视图中消失时，可把视图裁剪终点调到 10000 m。裁剪距离不会扩大实际网格。
3. 给地面新建材质，命名为 `itu_concrete`。检查墙面和屋顶是否共用材质。若只想修改一栋楼，先复制共享的材质数据块。每个物体应有唯一名称。
4. 在 **文件 → 导出 → Mitsuba** 中选择 Y 向前、Z 向上，勾选 **Export IDs**。将 XML 和它引用的 `meshes/` 等资源一起保留。场景太暗可以调整世界光照，电波反射特性需要通过无线电材质设置。

![Blender 地面材质名称设置为 itu_concrete](concrete.png)

*图 2　材质名用于匹配 Sionna 中的无线电材质。只改变表面颜色无法指定介电常数。*

### 先检查网格路径和材质

下面开始一个新的场景。假定工作目录下有 `scenes/campus/scene.xml`，请按自己的导出文件名修改。加载新场景后，原来的收发机和相机需要重新添加，坐标也要重新选取。

```python
from pathlib import Path
from sionna.rt import load_scene

xml = Path("scenes/campus/scene.xml")
assert xml.is_file(), xml.resolve()
scene = load_scene(str(xml))
scene.frequency = 3.5e9
print("Objects:", len(scene.objects))
print("Center and size (m):", scene.center.numpy(), scene.size.numpy())
missing = sorted({obj.radio_material.name for obj in scene.objects.values()
                  if obj.radio_material.is_placeholder})
print("Unresolved materials:", missing)
```

一次校园场景导入时，XML 能打开，程序却在读取中文名的 `.ply` 文件时报错。我先核对了 XML 中的相对路径，确认网格文件确实存在。随后在 Windows 上重新启动 Python，在 `load_scene` 之前执行了下面两行，成功读入 117 个对象，未解析材质列表为空。

```python
import locale
locale.setlocale(locale.LC_ALL, "zh_CN.UTF-8")
```

区域设置依赖系统。如果遇到 `unsupported locale setting`，可以先把 Blender 物体改为英文或数字名称，再导出整套场景，避免只改文件名导致 XML 引用失效。文件本身缺失时，需要补齐资源。

若 `missing` 不为空，先检查拼写。确实需要自定义材质时，可以给选定物体赋值。下列参数仅用于演示，实际仿真应根据频率和材料数据选择。

```python
from sionna.rt import RadioMaterial

print(list(scene.objects)[:5])
# 示例选第一个物体，实际使用时改为需要修改的对象名
name = next(iter(scene.objects))
scene.add(RadioMaterial("wall_demo", relative_permittivity=2.0, conductivity=5.0))
scene.get(name).radio_material = "wall_demo"
print(scene.get(name).radio_material.name)
```

## 6. 从高度切片到三维 CKM

### 先画两层，检查坐标

在早期的切片实验里，我把 4 个基站放在平面坐标 (±50, ±50) m 处，基站高度均为 30 m。接收机间距为 2 m，在 20 m 和 30 m 两个高度逐行采样。下面是同一个基站对应的两张灰度图。

| 接收高度 20 m | 接收高度 30 m |
| :---: | :---: |
| ![基站 0 在 20 米高度的切片](h20.png) | ![基站 0 在 30 米高度的切片](h30.png) |

*图 3　两张图来自早期切片实验。灰度图适合检查空间结构，定量比较需要保留原始 dB 数据和统一的映射区间。*

一个容易忽略的细节是**采样点数和间隔数相差 1**。宽 400 m 的区域，间距 2 m，如果两端都采样，就需要 201 个点。假设每个基站各取一张以自己为中心、宽 300 m 的图，最靠右的基站位于 x = 50 m，它的右边界刚好是 200 m。只生成宽 300 m 的全局数据就会丢掉右侧 50 m。换基站后出现规则的黑边时，先算一遍这个范围。

### 运行仓库的批处理脚本

[`Sionna_Batch_Process.py`](../Sionna_Batch_Process.py) 直接围绕各基站生成三维体素。它使用 3.5 GHz、单端口垂直极化全向天线，开启绕射，最大交互深度为 3。下面以一个场景为例。

```text
scenes/
└── campus/
    ├── scene.xml
    └── meshes/
        └── ...
```

1. 在脚本中找到按操作系统配置路径的代码块，把 `SCENE_BASE_DIR` 改为 `scenes` 的实际路径，把 `DATASET_BASE_DIR` 指向一个新的输出目录。脚本扫描一级子目录，每个目录只读取找到的第一个 XML。建议一个子目录只放一套场景。
2. 检查 `tx_positions`。默认 x、y 各取 ±30 m，z 为 30 m。确认基站位于场景内且没有埋在建筑中。若地面不在 z = 0，还要调整 `start_z`。
3. 第一次可以在脚本副本里只保留一个基站，改为 `voxel_size = 8`、`chunk_size = 64`。先检查输出，再恢复默认的 64 和 1024。小网格只用于排查流程，覆盖范围会随之缩小。
4. 在脚本所在目录运行以下命令。再次运行相同配置会写入同名文件，比较不同实验时请使用不同的输出目录。

```bash
python Sionna_Batch_Process.py
```

默认每个基站生成 64 × 64 × 64 个采样点。数组顺序为 `[x, y, z]`，间距 2 m。水平方向首末采样点相距 126 m，分别在基站两侧 63 m 处。高度从 0 到 126 m，索引 10 对应 20 m。想改覆盖范围，需要检查 `voxel_size` 和 `spacing`，单改 `coverage_size` 不会改变脚本实际生成的坐标。

### 读回数据，验证一张水平切片

以下假设输出根目录为 `dataset`，已按默认尺寸运行。每个基站目录下，`voxel_0_raw.npy` 保存 dB 值，`voxel_0.npy` 保存训练用的归一化值。

```python
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

folder = Path("dataset/campus/TX_0")
raw = np.load(folder / "voxel_0_raw.npy")
norm = np.load(folder / "voxel_0.npy")
assert raw.shape == norm.shape == (64, 64, 64)
assert np.isfinite(raw).all() and np.isfinite(norm).all()
expected = (np.clip(raw, -250, -50) + 250) / 200
np.testing.assert_allclose(norm, expected, atol=1e-6)
print("Fraction above floor:", np.mean(raw > -250))

z = 10
layer = np.ma.masked_less_equal(raw[:, :, z], -250)
plt.imshow(layer.T, origin="lower", vmin=-150, vmax=-50, cmap="viridis")
plt.xlabel("x index")
plt.ylabel("y index")
plt.title(f"TX 0, z = {z * 2} m")
plt.colorbar(label="Coherent gain (dB)")
plt.show()
```

这里转置是为了让 x 轴向右、y 轴向上。脚本用 −250 dB 初始化体素，未获得有效结果或批次计算异常都可能留下这个值。若某层全为最低值，先查日志和设备位置。不能只靠这个数值判断该点是否位于建筑内部。

### 为什么覆盖图与体素切片的数值不同？

第 4 节的 `path_gain` 是网格上的线性功率增益，转成 dB 使用 `10 * log10(g)`。仓库脚本调用 `paths.cir(num_paths=10)`，在单端口、单时间步下把最多 10 条路径的复系数相加，再计算 `20 * log10(abs(sum(a)))`。两条幅度相近、相位相反的路径可能相互抵消。比较结果前要统一频率、天线、空间采样方式和增益定义。

如果还要构建到达角、出发角或时延地图，请在逐批计算时把角度和时延按同一条有效路径的索引保存。当前脚本只输出增益数据，无法从单个增益值还原多径信息。

## 参考资料

- [Sionna 0.19.2 安装信息](https://pypi.org/project/sionna/0.19.2/)
- NVIDIA Sionna v0.19.2 源码中的 [Scene](https://github.com/NVlabs/sionna/blob/v0.19.2/sionna/rt/scene.py) 与 [Paths](https://github.com/NVlabs/sionna/blob/v0.19.2/sionna/rt/paths.py)
- [CKMImageNet 论文](https://arxiv.org/abs/2504.09849)，可进一步了解多类信道知识地图的数据组织方法。
