"""
第 2 课（纯 NumPy，3 秒跑通）：
三维重力对齐坐标系（Gravity-Aligned Frame） + 无人机各向异性安全椭球（Downwash-Aware LoS）

运行方式：
    python tutorials/lesson02_gravity_frame_and_3d_los.py

本课带你亲手理解无人机 3D 运动建模的两大航空物理特色：
  1. 为什么只绕 Z 轴旋转航向角（保持 Z 轴始终垂直重力），而不做任意 3D SE(3) 旋转？
  2. 为什么多旋翼无人机不能用球形安全距离，而必须用垂直拉长的各向异性安全椭球（R_v = 1.3 R_h）？
"""
import numpy as np


def world_to_gravity_aligned_local(traj_world: np.ndarray):
    """
    将单架无人机的世界坐标三维轨迹 [T, 3] 变换到“当前位置为原点、水平航向朝 +X、重力 Z 轴不变”的局部坐标系。
    """
    p0 = traj_world[-1].copy()  # 当前时刻位置 [3]
    rel = traj_world - p0[None, :]  # 平移至原点
    # 用最近 3 步平均水平速度估计当前航向角 yaw0
    v_xy = traj_world[-1, :2] - traj_world[-4, :2]
    yaw0 = float(np.arctan2(v_xy[1], v_xy[0])) if np.linalg.norm(v_xy) > 1e-4 else 0.0
    c, s = np.cos(-yaw0), np.sin(-yaw0)
    x_loc = c * rel[:, 0] - s * rel[:, 1]
    y_loc = s * rel[:, 0] + c * rel[:, 1]
    z_loc = rel[:, 2]  # 关键：重力轴 Z 保持原样，绝不随意旋转！
    return np.stack([x_loc, y_loc, z_loc], axis=-1), p0, yaw0


def local_to_world_displacement(disp_local: np.ndarray, yaw0: float) -> np.ndarray:
    """将模型预测的局部 3D 位移 [H, 3] 精确旋回世界坐标系。"""
    c, s = np.cos(yaw0), np.sin(yaw0)
    x_w = c * disp_local[:, 0] - s * disp_local[:, 1]
    y_w = s * disp_local[:, 0] + c * disp_local[:, 1]
    z_w = disp_local[:, 2]
    return np.stack([x_w, y_w, z_w], axis=-1)


def anisotropic_3d_distance(pos_a: np.ndarray, pos_b: np.ndarray, R_h: float, R_v: float) -> np.ndarray:
    """
    计算两架无人机未来 H 步的归一化三维各向异性安全距离 d_w(t)：
        d_w = sqrt( ((dx^2 + dy^2) / R_h^2) + (dz^2 / R_v^2) )
    当 d_w < 1.0 时，表示进入下洗流敏感的 3D 安全椭球内部（Loss of Separation, LoS）。
    """
    diff = pos_a - pos_b
    horiz = (diff[:, 0] ** 2 + diff[:, 1] ** 2) / (R_h ** 2)
    vert = (diff[:, 2] ** 2) / (R_v ** 2)
    return np.sqrt(horiz + vert + 1e-12)


def demo():
    print("=" * 68)
    print("Lesson 02: 重力对齐局部坐标系与无人机各向异性三维安全椭球")
    print("=" * 68)

    # 1. 验证重力对齐坐标变换的精确可逆性（旋转不变性检查）
    t = np.linspace(0, 2.0, 21)
    # 假设一架无人机沿东北方向 45° 爬升飞行
    theta = np.deg2rad(45.0)
    traj_w = np.stack([1.2 * t * np.cos(theta), 1.2 * t * np.sin(theta), 0.3 * t], axis=-1)
    traj_loc, p0, yaw0 = world_to_gravity_aligned_local(traj_w)
    reconstructed = local_to_world_displacement(traj_loc, yaw0) + p0[None, :]
    err = np.max(np.abs(reconstructed - traj_w))
    print(f"\n[1. 重力对齐局部坐标系检查]")
    print(f"  原始航向角 yaw0 = {np.rad2deg(yaw0):.1f} deg")
    print(f"  局部坐标系末速度方向 (dx, dy, dz) = {np.round(traj_loc[-1] - traj_loc[-2], 4)}  (水平已严格对齐 +X 轴!)")
    print(f"  逆变换重建最大误差 = {err:.2e} m  (精确可逆!)")

    # 2. 演示同样 0.58m 欧氏距离下，水平错开 vs 垂直上下叠加（下洗流危险）的差异
    R_h, R_v = 0.50, 0.65  # 与 UAMTra2Flow 真实物理尺度一致 (R_v = 1.3 * R_h)
    p_ref = np.zeros((10, 3))
    p_side = np.tile(np.array([[0.58, 0.0, 0.0]]), (10, 1))   # 水平相距 0.58m
    p_above = np.tile(np.array([[0.0, 0.0, 0.58]]), (10, 1))  # 垂直正上方 0.58m（处于下洗流区！）

    dw_side = anisotropic_3d_distance(p_ref, p_side, R_h, R_v)[0]
    dw_above = anisotropic_3d_distance(p_ref, p_above, R_h, R_v)[0]

    print(f"\n[2. 各向异性安全椭球对比 (R_h={R_h}m, R_v={R_v}m)]")
    print(f"  情况 A（水平错开 0.58m）：欧氏距离=0.58m -> 各向异性 d_w = {dw_side:.3f} (>= 1.0 -> 安全!)")
    print(f"  情况 B（正上方   0.58m）：欧氏距离=0.58m -> 各向异性 d_w = {dw_above:.3f} (<  1.0 -> 触发下洗流冲突预警!)")
    print("\n结论：各向异性安全椭球准确刻画了四旋翼无人机“怕上下叠加、不怕等距侧向错开”的三维物理安全特性。")
    print("=" * 68)


if __name__ == "__main__":
    demo()
