"""
内置极简 3D 多无人机交互走廊合成器（零外部数据下载，新手 3 秒生成训练/测试数据！）

每个场景包含 N=3 架无人机，在 3D 低空交叉走廊飞行，包含 3 种真实多模态交互分支：
  - Mode 0: UAV-0 优先加速通过，UAV-1 减速礼让，UAV-2 保持编队跟驰
  - Mode 1: UAV-1 优先通过，UAV-0 减速礼让，UAV-2 侧向微调
  - Mode 2: UAV-0 向上爬升、UAV-1 向下避让实现垂直高度错层
并自动生成训练期特权配对符号矩阵 G_signed（模拟离线 LLM 关系教师，推理阶段严格不可见！）。
"""
import numpy as np


def generate_toy_3d_uav_dataset(n_scenes: int = 240, T: int = 12, H: int = 15, dt: float = 0.2, seed: int = 42):
    rng = np.random.default_rng(seed)
    N = 3
    hist_list, fut_list, g_signed_list, los_list = [], [], [], []
    t_hist = np.arange(-T + 1, 1) * dt  # [-2.2 .. 0.0]
    t_fut = np.arange(1, H + 1) * dt    # [0.2 .. 3.0]
    R_h, R_v = 0.60, 0.78

    for _ in range(n_scenes):
        # 初始靠近交汇点的历史运动（相似历史对应不同未来交互分支 -> 真实多模态！）
        v0 = rng.uniform(0.7, 1.0)
        z_base = rng.uniform(1.5, 2.5)
        jitter = rng.normal(0.0, 0.03, size=(N, T, 3))

        # UAV 0 沿 +X，UAV 1 沿 +Y，UAV 2 在 UAV 0 后方跟驰
        p0_h = np.stack([v0 * t_hist, np.zeros(T), np.full(T, z_base)], axis=-1)
        p1_h = np.stack([np.zeros(T), v0 * t_hist, np.full(T, z_base)], axis=-1)
        p2_h = np.stack([v0 * t_hist - 1.1, np.full(T, 0.15), np.full(T, z_base)], axis=-1)
        hist = np.stack([p0_h, p1_h, p2_h], axis=0) + jitter

        # 随机采样真实交互分支（含 15% 双方均不让行的危险冲突分支！）
        branch = rng.choice([0, 1, 2, 3], p=[0.35, 0.35, 0.15, 0.15])
        exec_noise = rng.normal(0.0, 0.04, size=(N, H, 3))
        if branch == 0:  # UAV 0 优先、UAV 1 减速礼让
            f0 = np.stack([1.25 * v0 * t_fut, np.zeros(H), np.full(H, z_base)], axis=-1)
            f1 = np.stack([np.zeros(H), 0.35 * v0 * t_fut, np.full(H, z_base)], axis=-1)
            f2 = np.stack([1.20 * v0 * t_fut - 1.1, np.full(H, 0.15), np.full(H, z_base)], axis=-1)
            g_sign = np.array([[0.0, -0.8, +0.8], [-0.8, 0.0, -0.3], [+0.8, -0.3, 0.0]])
        elif branch == 1:  # UAV 1 优先、UAV 0 减速礼让
            f0 = np.stack([0.35 * v0 * t_fut, np.zeros(H), np.full(H, z_base)], axis=-1)
            f1 = np.stack([np.zeros(H), 1.25 * v0 * t_fut, np.full(H, z_base)], axis=-1)
            f2 = np.stack([0.40 * v0 * t_fut - 1.1, np.full(H, 0.15), np.full(H, z_base)], axis=-1)
            g_sign = np.array([[0.0, -0.8, +0.8], [-0.8, 0.0, -0.3], [+0.8, -0.3, 0.0]])
        elif branch == 2:  # 垂直高度错层（UAV 0 爬升 + UAV 1 下降）
            f0 = np.stack([v0 * t_fut, np.zeros(H), z_base + 0.35 * t_fut], axis=-1)
            f1 = np.stack([np.zeros(H), v0 * t_fut, z_base - 0.35 * t_fut], axis=-1)
            f2 = np.stack([v0 * t_fut - 1.1, np.full(H, 0.15), z_base + 0.25 * t_fut], axis=-1)
            g_sign = np.array([[0.0, -0.6, +0.7], [-0.6, 0.0, -0.2], [+0.7, -0.2, 0.0]])
        else:  # 15% 低概率安全关键分支：双方维持原速逼近，产生安全间隔不足！
            f0 = np.stack([0.95 * v0 * t_fut, np.zeros(H), np.full(H, z_base)], axis=-1)
            f1 = np.stack([np.zeros(H), 0.95 * v0 * t_fut, np.full(H, z_base)], axis=-1)
            f2 = np.stack([0.95 * v0 * t_fut - 1.1, np.full(H, 0.15), np.full(H, z_base)], axis=-1)
            g_sign = np.array([[0.0, +0.9, +0.8], [+0.9, 0.0, +0.4], [+0.8, +0.4, 0.0]])

        fut = np.stack([f0, f1, f2], axis=0) + exec_noise
        # 计算真实未来是否存在各向异性冲突 (d_w < 1.0)
        diff = fut[:, None, :, :] - fut[None, :, :, :]
        dw = np.sqrt((diff[..., 0] ** 2 + diff[..., 1] ** 2) / (R_h ** 2) + (diff[..., 2] ** 2) / (R_v ** 2) + 1e-12)
        dw = np.where(np.eye(N, dtype=bool)[:, :, None], 999.0, dw)
        has_los = float(dw.min() < 1.0)

        hist_list.append(hist.astype(np.float32))
        fut_list.append(fut.astype(np.float32))
        g_signed_list.append(g_sign.astype(np.float32))
        los_list.append(has_los)

    return {
        "hist": np.stack(hist_list),        # [S, N, T, 3]
        "fut": np.stack(fut_list),          # [S, N, H, 3]
        "g_signed": np.stack(g_signed_list),# [S, N, N] (仅训练期特权教师可见!)
        "los": np.array(los_list, dtype=np.float32),
        "R_h": R_h,
        "R_v": R_v,
    }
