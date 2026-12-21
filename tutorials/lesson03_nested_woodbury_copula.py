"""
第 3 课（PyTorch）：
亲手实现创新点 1——正交嵌套低秩关系 Copula + 两级 Woodbury 闭式精确似然！

运行方式：
    python tutorials/lesson03_nested_woodbury_copula.py

本课将验证：
  Σ = blkdiag(D_i + W_i W_i^T) + U U^T
  使用两级嵌套 Woodbury 恒等式计算对数概率 log p(y)，
  与直接拼出完整 (3NH x 3NH) 稠密协方差矩阵调用 MultivariateNormal 的精确数值误差 < 1e-5！
"""
import math
import time
import torch
from torch.distributions import MultivariateNormal


def exact_nested_woodbury_log_prob(
    y: torch.Tensor,      # [B, N, D]  (这里 D = 3*H)
    mu: torch.Tensor,     # [B, N, D]
    sigma: torch.Tensor,  # [B, N, D]  对角标准差 D_i^{1/2}
    W: torch.Tensor,      # [B, N, D, r_t] 单机时序平滑因子
    U: torch.Tensor,      # [B, N, D, r_c] 跨机交互耦合因子
) -> torch.Tensor:
    """两级嵌套 Woodbury + 矩阵行列式引理（O(N*D*(r_t^2 + r_c^2))，绝不构造稠密矩阵！）"""
    B, N, D, r_t = W.shape
    r_c = U.shape[-1]
    device, dtype = y.device, y.dtype
    delta = y - mu  # [B, N, D]
    inv_var = 1.0 / (sigma ** 2).clamp(min=1e-6)  # [B, N, D]

    # ---------- 第 1 级 Woodbury：对每架机 i 求 A_i = D_i + W_i W_i^T 的逆与对数行列式 ----------
    # M_i = I_{r_t} + W_i^T D_i^{-1} W_i   -> [B, N, r_t, r_t]
    W_scaled = W * inv_var.unsqueeze(-1)  # [B, N, D, r_t]
    eye_rt = torch.eye(r_t, device=device, dtype=dtype).view(1, 1, r_t, r_t)
    M_t = eye_rt + torch.einsum("bndr,bnds->bnrs", W, W_scaled)
    L_t = torch.linalg.cholesky(M_t)  # [B, N, r_t, r_t]
    logdet_A = (2.0 * torch.log(sigma).sum(dim=-1) + 2.0 * torch.diagonal(L_t, dim1=-2, dim2=-1).log().sum(dim=-1)).sum(dim=-1)

    def apply_A_inv(vec: torch.Tensor) -> torch.Tensor:
        # vec: [B, N, D, C] -> 计算 A_i^{-1} vec_i
        d_inv_v = vec * inv_var.unsqueeze(-1)
        wt_v = torch.einsum("bndr,bndc->bnrc", W, d_inv_v)
        sol = torch.cholesky_solve(wt_v, L_t)
        return d_inv_v - torch.einsum("bndr,bnrc->bndc", W_scaled, sol)

    # ---------- 第 2 级 Woodbury：对整场 Σ = A + U U^T 求逆与对数行列式 ----------
    A_inv_U = apply_A_inv(U)  # [B, N, D, r_c]
    A_inv_delta = apply_A_inv(delta.unsqueeze(-1)).squeeze(-1)  # [B, N, D]

    eye_rc = torch.eye(r_c, device=device, dtype=dtype).view(1, r_c, r_c)
    M_c = eye_rc + torch.einsum("bndr,bnds->brs", U, A_inv_U)  # [B, r_c, r_c]
    L_c = torch.linalg.cholesky(M_c)
    logdet_Sigma = logdet_A + 2.0 * torch.diagonal(L_c, dim1=-2, dim2=-1).log().sum(dim=-1)

    ut_Ainv_d = torch.einsum("bndr,bnd->br", U, A_inv_delta).unsqueeze(-1)  # [B, r_c, 1]
    sol_c = torch.cholesky_solve(ut_Ainv_d, L_c).squeeze(-1)  # [B, r_c]
    quad = (delta * A_inv_delta).sum(dim=(-1, -2)) - (ut_Ainv_d.squeeze(-1) * sol_c).sum(dim=-1)

    total_dim = N * D
    return -0.5 * (total_dim * math.log(2.0 * math.pi) + logdet_Sigma + quad)


def naive_dense_log_prob(y, mu, sigma, W, U) -> torch.Tensor:
    """朴素法：直接构造完整 (ND x ND) 稠密协方差矩阵并调用 MultivariateNormal（用于校验精度！）"""
    B, N, D, _ = W.shape
    M = N * D
    out = []
    for b in range(B):
        Sigma = torch.zeros((M, M), dtype=y.dtype, device=y.device)
        for i in range(N):
            sl = slice(i * D, (i + 1) * D)
            Sigma[sl, sl] = torch.diag(sigma[b, i] ** 2) + W[b, i] @ W[b, i].T
        U_flat = U[b].reshape(M, -1)
        Sigma = Sigma + U_flat @ U_flat.T
        dist = MultivariateNormal(loc=mu[b].reshape(M), covariance_matrix=Sigma)
        out.append(dist.log_prob(y[b].reshape(M)))
    return torch.stack(out)


def demo():
    torch.manual_seed(42)
    print("=" * 70)
    print("Lesson 03: 正交嵌套低秩 Copula + 两级 Woodbury 精确性与加速验证")
    print("=" * 70)

    # 模拟 8 架无人机、未来 H=30 步、每步 3 维 -> 每场景总维度 M = 8 * 90 = 720 维！
    B, N, H, r_t, r_c = 4, 8, 30, 4, 4
    D = H * 3
    y = torch.randn(B, N, D, dtype=torch.float64)
    mu = torch.randn(B, N, D, dtype=torch.float64)
    sigma = torch.rand(B, N, D, dtype=torch.float64) * 0.3 + 0.1
    W = torch.randn(B, N, D, r_t, dtype=torch.float64) * 0.15
    U = torch.randn(B, N, D, r_c, dtype=torch.float64) * 0.15

    t0 = time.perf_counter()
    lp_woodbury = exact_nested_woodbury_log_prob(y, mu, sigma, W, U)
    t_wood = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    lp_dense = naive_dense_log_prob(y, mu, sigma, W, U)
    t_dense = (time.perf_counter() - t1) * 1000.0

    max_err = (lp_woodbury - lp_dense).abs().max().item()
    print(f"场景规模: B={B}, N={N}架无人机, H={H}步 -> 单场景联合维度 M = {N*D} 维 (r_t={r_t}, r_c={r_c})")
    print(f"  两级 Woodbury log_prob : {lp_woodbury.tolist()[:2]} ...  耗时 {t_wood:.2f} ms")
    print(f"  稠密矩阵 Cholesky 基准 : {lp_dense.tolist()[:2]} ...  耗时 {t_dense:.2f} ms")
    print(f"  >>> 最大绝对误差 = {max_err:.3e}  (数学 100% 精确等价!)")
    print(f"  >>> 速度提升     = {t_dense / max(t_wood, 1e-3):.1f}x")
    assert max_err < 1e-6
    print("=" * 70)


if __name__ == "__main__":
    demo()
