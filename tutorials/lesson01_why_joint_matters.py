"""
第 1 课（纯 NumPy，3 秒跑通）：
为什么“单机预测 100% 准确”，多无人机冲突概率依然会算错？

运行方式：
    python tutorials/lesson01_why_joint_matters.py

本课用两个最小数学反例 + 10,000 次蒙特卡洛模拟，直观展示：
  P(Y_1, Y_2 | X)  与  P(Y_1 | X) * P(Y_2 | X)  的本质差异！
"""
import numpy as np


def simulate_crossing_counterexample(n_mc: int = 20000, seed: int = 42):
    rng = np.random.default_rng(seed)
    print("=" * 68)
    print("Lesson 01: 为什么必须做 Scene-Level Joint Prediction（场景级联合预测）？")
    print("=" * 68)

    # ------------------------------------------------------------------
    # 反例 A：交叉路口“礼让互锁”场景（独立预测严重高估虚假冲突！）
    # ------------------------------------------------------------------
    # 真实世界只有 2 种联合未来（各 50% 概率）：
    #   Mode 1: UAV-A 先高速通过 (x_A=+1.0), UAV-B 减速等待 (x_B=-1.0) -> 间距 2.0m (安全!)
    #   Mode 2: UAV-A 减速等待 (x_A=-1.0), UAV-B 先高速通过 (x_B=+1.0) -> 间距 2.0m (安全!)
    # 安全阈值 R = 0.8m；真实冲突条件：|x_A - x_B| < 0.8m
    R_safe = 0.8
    sigma_exec = 0.15  # 很小的飞行执行微扰

    # 1) 真实联合分布采样（A 和 B 共享同一个场景模式 k）
    mode_joint = rng.integers(0, 2, size=n_mc)  # 0 or 1
    mu_A_joint = np.where(mode_joint == 0, +1.0, -1.0)
    mu_B_joint = np.where(mode_joint == 0, -1.0, +1.0)
    yA_joint = mu_A_joint + rng.normal(0, sigma_exec, size=n_mc)
    yB_joint = mu_B_joint + rng.normal(0, sigma_exec, size=n_mc)
    p_conflict_true = np.mean(np.abs(yA_joint - yB_joint) < R_safe)

    # 2) 完美边缘独立预测（A 的边缘分布 100% 正确，B 的边缘分布也 100% 正确，但各自独立采样！）
    mode_A = rng.integers(0, 2, size=n_mc)
    mode_B = rng.integers(0, 2, size=n_mc)  # 独立！没有共享场景模式！
    yA_marg = np.where(mode_A == 0, +1.0, -1.0) + rng.normal(0, sigma_exec, size=n_mc)
    yB_marg = np.where(mode_B == 0, +1.0, -1.0) + rng.normal(0, sigma_exec, size=n_mc)
    p_conflict_indep = np.mean(np.abs(yA_marg - yB_marg) < R_safe)

    # 验证单机边缘分布（均值与标准差）完全一致！
    print("\n[反例 A：交叉路口互相礼让场景]")
    print(f"  单机 A 边缘均值/标准差: 联合={yA_joint.mean():+.3f}/{yA_joint.std():.3f}  vs  独立={yA_marg.mean():+.3f}/{yA_marg.std():.3f}  (完全一致!)")
    print(f"  单机 B 边缘均值/标准差: 联合={yB_joint.mean():+.3f}/{yB_joint.std():.3f}  vs  独立={yB_marg.mean():+.3f}/{yB_marg.std():.3f}  (完全一致!)")
    print(f"  >>> 真实联合冲突概率 P_joint(C) = {p_conflict_true*100:6.2f}%  (几乎零冲突!)")
    print(f"  >>> 独立边缘冲突概率 P_indep(C) = {p_conflict_indep*100:6.2f}%  (凭空捏造了 ~50% 的虚假撞机警报!)")

    # ------------------------------------------------------------------
    # 反例 B：同向编队“正相关漂移 vs 负相关逼近”（相同单机高斯方差，截然不同的风险！）
    # ------------------------------------------------------------------
    # 两机当前相距 d0 = 1.0m，安全阈值 R_safe = 0.65m，每架机自身位置不确定性 sigma = 0.25m
    d0, sig = 1.0, 0.25
    R_b = 0.65
    print("\n[反例 B：单机高斯分布完全相同 (sigma=0.25m)，仅改变跨机相关系数 rho]")
    for label, rho in [
        ("正相关编队协同 (rho = +0.85, 同向漂移)", +0.85),
        ("独立预测假设   (rho =  0.00, 忽略耦合)", 0.00),
        ("负相关对向逼近 (rho = -0.85, 危险收拢)", -0.85),
    ]:
        cov = np.array([[sig**2, rho * sig**2], [rho * sig**2, sig**2]])
        eps = rng.multivariate_normal([0.0, 0.0], cov, size=n_mc)
        dist = np.abs((d0 + eps[:, 1]) - eps[:, 0])
        p_c = np.mean(dist < R_b)
        print(f"  {label:40s} -> 冲突概率 P(d < {R_b}m) = {p_c*100:6.2f}%")

    print("\n结论：")
    print("  1. 只优化单机 ADE 或单机边缘分布，永远无法区分 +0.85(几乎安全) 与 -0.85(高度危险)！")
    print("  2. RelCop-TSF 的核心使命：用预训练 TSFM 学好单机边缘，再用语义引导的关系 Copula 精准刻画跨机相关性 rho！")
    print("=" * 68)


if __name__ == "__main__":
    simulate_crossing_counterexample()
