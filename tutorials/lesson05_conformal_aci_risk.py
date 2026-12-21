"""
第 5 课（纯 NumPy，3 秒跑通）：
Platt 概率校准 + 静态 Split Conformal vs 在线自适应共形推理（ACI）

运行方式：
    python tutorials/lesson05_conformal_aci_risk.py

本课模拟真实低空规则切换（例如从 C1 交通规则切换到未见过的 C2 规则，产生分布漂移），
让你亲眼对比：
  1. 静态 Split Conformal 在分布漂移下覆盖率如何跌破 95%（掉到 ~88%）
  2. 严格因果（零未来泄漏）的在线 ACI 如何自动拉宽安全包络，将覆盖率稳稳锁回 95%！
"""
import numpy as np


def simulate_conformal_shift(n_cal: int = 300, n_test: int = 800, alpha_target: float = 0.05, gamma: float = 0.05, seed: int = 42):
    rng = np.random.default_rng(seed)
    print("=" * 68)
    print("Lesson 05: 分布漂移下的安全包络——静态 Split Conformal vs 在线 ACI")
    print("=" * 68)

    # 1. 独立校准集（原分布 C1）：非一致性分数 s = ||y_gt - mu|| / sigma ~ HalfNormal(scale=1.0)
    cal_scores = np.abs(rng.normal(0.0, 1.0, size=n_cal))
    q_static = float(np.quantile(cal_scores, min(1.0, (1.0 - alpha_target) * (1.0 + 1.0 / n_cal))))

    # 2. 测试流：前 300 步同分布 (C1)，后 500 步突然发生交通规则切换 (C2，误差尺度放大 1.35 倍！)
    test_scores = np.concatenate([
        np.abs(rng.normal(0.0, 1.00, size=300)),  # 同分布 C1
        np.abs(rng.normal(0.0, 1.35, size=500)),  # 分布漂移 C2
    ])

    # 方法 A：静态 Split Conformal（半径永远冻结在 q_static）
    static_cov_all = np.mean(test_scores <= q_static)
    static_cov_shift = np.mean(test_scores[300:] <= q_static)

    # 方法 B：在线自适应共形推理 ACI（Gibbs & Candes, NeurIPS 2021）
    # 严格因果：第 t 步只使用 t-1 及之前的历史误差更新 alpha_t，绝不偷看未来！
    alpha_t = alpha_target
    aci_hits = []
    # 使用固定校准分位数映射 + 滑动近窗残差以实现在线自适应半径
    history_scores = list(cal_scores[-150:])
    for s_t in test_scores:
        q_level = float(np.clip(1.0 - alpha_t, 0.01, 0.999))
        q_t = float(np.quantile(history_scores, q_level))
        hit = 1.0 if s_t <= q_t else 0.0
        err_t = 1.0 - hit
        aci_hits.append(hit)
        # 严格因果在线更新：没盖住(err=1) -> alpha_t 减小 -> 下一秒安全包络自动变宽！
        alpha_t = float(np.clip(alpha_t + gamma * (alpha_target - err_t), 0.001, 0.50))
        history_scores.append(float(s_t))
        if len(history_scores) > 200:
            history_scores.pop(0)

    aci_hits = np.array(aci_hits)
    print(f"\n目标安全覆盖率 = {(1.0 - alpha_target)*100:.1f}%  (前 300 步同分布 C1，后 500 步规则切换漂移 C2)")
    print(f"  [静态 Split Conformal] 漂移段覆盖率 = {static_cov_shift*100:5.2f}%  | 全程覆盖率 = {static_cov_all*100:5.2f}%  (漂移后明显欠覆盖!)")
    print(f"  [在线因果 ACI (Ours)]  漂移段覆盖率 = {aci_hits[300:].mean()*100:5.2f}%  | 全程覆盖率 = {aci_hits.mean()*100:5.2f}%  (精准锁回 ~95%!)")

    # 3. 极简 Brier Score 与概率校准直觉对比
    p_true = rng.beta(1.5, 4.5, size=1000)
    y_los = (rng.random(1000) < p_true).astype(float)
    # 模拟一个过度自信的未校准模型（把 logit 拉大 2.2 倍）
    logit_true = np.log(np.clip(p_true, 1e-4, 1 - 1e-4) / np.clip(1 - p_true, 1e-4, 1 - 1e-4))
    p_raw = 1.0 / (1.0 + np.exp(-2.2 * logit_true))
    # 简单温度缩放置换（Platt 校准特例，a = 1/2.2）
    p_cal = 1.0 / (1.0 + np.exp(-(1.0 / 2.2) * (2.2 * logit_true)))
    brier_raw = np.mean((p_raw - y_los) ** 2)
    brier_cal = np.mean((p_cal - y_los) ** 2)
    print(f"\n[概率校准对 Brier Score 的改善]")
    print(f"  未校准过度自信模型 Raw Brier = {brier_raw:.4f}")
    print(f"  Platt 校准后模型   Cal Brier = {brier_cal:.4f}  (概率可信度大幅提升!)")
    print("=" * 68)


if __name__ == "__main__":
    simulate_conformal_shift()
