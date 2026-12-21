"""
第 4 课（PyTorch）：
亲手实现创新点 2——Sinkhorn 最优传输平衡 + 幅度不变符号耦合对齐 + Stage-2 余弦退火蒸馏！

运行方式：
    python tutorials/lesson04_annealed_semantic_kd.py

本课演示 RelCop-TSF 语义蒸馏中三个最容易踩坑、也最核心的数学技巧：
  1. Sinkhorn 最优传输如何把坍缩到 Mode 0 的后验拉回均匀负载均衡（防止多模式坍缩）；
  2. 为什么必须对齐耦合因子 U 的“纯方向余弦相似度”而非带幅度的协方差（避免 ρ -> 0 坍缩）；
  3. 余弦退火日程 η_KD(e) 在 Stage-2 如何前期引导、后期平滑归零消除教师尾段噪声。
"""
import math
import torch
import torch.nn.functional as F


def sinkhorn_balanced_posterior(scores: torch.Tensor, eps: float = 0.35, n_iters: int = 5) -> torch.Tensor:
    """
    scores: [B, K] 每个场景在 K 个模式下的匹配得分。
    输出 q: [B, K]，行和为 1 且列边际趋近 1/K（强制 batch 内 K 个交互模式负载均衡）。
    """
    log_q = scores / eps
    log_q = log_q - log_q.max(dim=-1, keepdim=True).values
    B, K = scores.shape
    for _ in range(n_iters):
        log_q = log_q - torch.logsumexp(log_q, dim=-1, keepdim=True)  # 行归一化
        log_q = log_q - torch.logsumexp(log_q, dim=0, keepdim=True) + math.log(B / K)  # 列均衡
    log_q = log_q - torch.logsumexp(log_q, dim=-1, keepdim=True)
    return torch.exp(log_q)


def factor_cosine_coupling(U: torch.Tensor) -> torch.Tensor:
    """
    幅度不变的跨机因子方向余弦 R_cos[b, i, j] ∈ [-1, +1]：
      U: [B, N, D, r_c] -> 展平为 [B, N, D*r_c] 后求 L2 单位向量内积。
      优点：缩放 U 的幅度不会改变 R_cos，彻底杜绝优化器走捷径把耦合幅度压缩到 0！
    """
    B, N, D, r_c = U.shape
    u_flat = F.normalize(U.reshape(B, N, D * r_c), p=2, dim=-1, eps=1e-6)
    return torch.bmm(u_flat, u_flat.transpose(1, 2))  # [B, N, N]


def cosine_kd_weight(epoch: int, stage1_end: int = 14, anneal_end: int = 50, min_scale: float = 0.0) -> float:
    """Stage-1 保持 1.0 全量语义预热；Stage-2 在 [stage1_end, anneal_end] 间按余弦退火归零。"""
    if epoch <= stage1_end:
        return 1.0
    prog = min(1.0, float(epoch - stage1_end) / float(max(1, anneal_end - stage1_end)))
    return min_scale + (1.0 - min_scale) * 0.5 * (1.0 + math.cos(math.pi * prog))


def demo():
    torch.manual_seed(42)
    print("=" * 70)
    print("Lesson 04: Sinkhorn OT 均衡 + 符号余弦耦合对齐 + 余弦退火蒸馏")
    print("=" * 70)

    # 1. 对比普通 Hard/Softmax 分配 vs Sinkhorn 最优传输均衡
    B, K = 32, 6
    # 故意制造严重偏置的初始得分（Mode 0 得分比其他模式高一大截，极易坍缩！）
    scores = torch.randn(B, K) * 0.4
    scores[:, 0] += 2.5

    q_hard = F.one_hot(scores.argmax(dim=-1), num_classes=K).float()
    q_ot = sinkhorn_balanced_posterior(scores, eps=0.35, n_iters=5)
    print("\n[1. 多模式负载均衡对比（理想各模式占比 ≈ 16.7%）]")
    print("  普通硬蒸馏各模式占比 (%):", [round(x * 100, 1) for x in q_hard.mean(dim=0).tolist()])
    print("  Sinkhorn OT 各模式占比(%):", [round(x * 100, 1) for x in q_ot.mean(dim=0).tolist()])

    # 2. 演示幅度不变的配对符号余弦蒸馏（优化 U 匹配教师正/负协同矩阵 G_signed）
    # 假设 3 架无人机：UAV 0 与 1 同向跟驰 (+0.8)，UAV 0 与 2 对向礼让 (-0.8)
    G_signed = torch.tensor([[[0.0, +0.8, -0.8], [+0.8, 0.0, -0.3], [-0.8, -0.3, 0.0]]])
    U_param = torch.nn.Parameter(torch.randn(1, 3, 12, 4) * 0.2)
    opt = torch.optim.Adam([U_param], lr=0.1)
    mask_offdiag = ~torch.eye(3, dtype=torch.bool).unsqueeze(0)
    for _ in range(80):
        R_cos = factor_cosine_coupling(U_param)
        loss_dep = ((R_cos - G_signed) ** 2)[mask_offdiag].mean()
        opt.zero_grad()
        loss_dep.backward()
        opt.step()
    R_final = factor_cosine_coupling(U_param).detach()[0]
    print("\n[2. 配对级有向符号耦合蒸馏结果（学生跨机因子余弦 vs LLM 教师目标）]")
    print(f"  Pair (0,1) 同向跟驰: 教师=+0.80 -> 学生学得 {R_final[0,1]:+.3f}")
    print(f"  Pair (0,2) 对向礼让: 教师=-0.80 -> 学生学得 {R_final[0,2]:+.3f}")
    print(f"  Pair (1,2) 弱负交互: 教师=-0.30 -> 学生学得 {R_final[1,2]:+.3f}")

    # 3. 展示 Stage-2 余弦退火日程（UAM 早停于 Ep 22 享受 ~89% 蒸馏；MILUV 收敛于 Ep 67 已无偏归零）
    print("\n[3. Stage-2 余弦蒸馏退火权重 η_KD(e)]")
    for ep in [1, 14, 22, 32, 42, 50, 70]:
        print(f"  Epoch {ep:2d}: η_KD = {cosine_kd_weight(ep):.3f}")
    print("=" * 70)


if __name__ == "__main__":
    demo()
