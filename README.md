# RelCop-TSF-UAV-Starter 🚁✨

> **面向小白新手的「低空安全多无人机轨迹预测与冲突风险评估」一站式学习与代码上手仓库**  
> 配套目标期刊：*Accident Analysis & Prevention (AAP)* 特刊 — *Safety Challenges and Innovations in the Low-Altitude Economy*（截稿：2027-03-31）

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](#快速上手5-分钟跑通)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](#快速上手5-分钟跑通)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🎯 这个仓库帮你解决什么痛点？

刚接触 **多智能体轨迹预测（Multi-Agent Trajectory Prediction）**、**时间序列基础模型（TSFM）**、**语义知识蒸馏（Semantic KD）** 和 **低空无人机冲突风险评估（UAV Conflict Risk Assessment）** 的同学，最容易被三座大山劝退：
1. **文献太杂**：横跨机器学习顶会（NeurIPS / ICML / ICLR / CVPR）与航空交通安全期刊（AAP / RA-L / IJRR），不知道先读哪篇；
2. **数学太抽象**：看到“联合分布分解”、“正交嵌套低秩 Copula”、“两级 Woodbury 闭式似然”、“Sinkhorn 最优传输”、“在线自适应共形预测（ACI）”直接懵圈；
3. **代码太重**：一上来就要下几百 MB 真实飞行数据集 + 8 张 A100 跑大模型，笔记本根本跑不动。

本新手仓库专门把整套研究 **拆成 4 份中文保姆级文档 + 5 节循序渐进的可运行代码课 + 1 个 200 行极简教学版 `RelCop-TSF`**：
- ✅ **零门槛上手**：第 1、2、5 课只需 `numpy`（普通笔记本 3 秒跑通，无需 GPU、无需下载大型数据集）；
- ✅ **直击核心公式**：第 3、4 课与 `mini_relcop/` 用极简 PyTorch 代码手把手带你把每一个公式变成张量运算；
- ✅ **全脉络文献地图**：60 篇已核验顶会/顶刊 BibTeX + 6 大技术分支导读 + 必读 Top-12 精读清单；
- ✅ **写论文直接可用**：附带 16 页双栏 AAP 特刊逐节写作蓝图与审稿人高频质疑反击话术。

---

## 🧭 核心方法一图看懂（`RelCop-TSF`）

```mermaid
flowchart LR
    X["多无人机 3D 历史轨迹\nX ∈ R^(N×T×3)"] --> G["Step 1: 重力对齐局部 3D 坐标\n消除航向偏差 + 保留垂直重力轴"]
    G --> TSF["Step 2: 预训练时序基础模型\nChronos-3-Base (LoRA 微调)\n提供单机连续运动先验"]
    TSF --> COP["Step 3: 创新点 1\n空间门控正交嵌套低秩 Copula\nΣ = blkdiag(D_i + W_i W_i^T) + U U^T\n输出 K=6 个场景级联合未来分支"]
    TEA["训练期特权语义教师\nQwen2.5-7B (推理期完全移除!)"] -. "创新点 2: 余弦退火配对语义蒸馏\nSinkhorn OT 平衡 + 符号耦合对齐" .-> COP
    COP --> RISK["Step 4: 创新点 3\n三维各向异性安全椭球解析积分\n+ Platt/Beta 校准 + 在线共形 ACI"]
    RISK --> OUT["输出: 联合多模态轨迹 {(Ŷ_k, π_k)}\n与校准冲突概率 P(C_ij | X) + 95% 安全包络"]
```

---

## 📂 仓库目录与 7 天通关路线

| 学习天数 | 阅读文档 / 运行代码 | 你将彻底搞懂什么？ |
| :---: | :--- | :--- |
| **Day 1** | [`docs/01_AAP_Special_Issue_Roadmap.md`](docs/01_AAP_Special_Issue_Roadmap.md) | 整篇特刊论文的立项逻辑、双真实数据集筛选（UAMTra2Flow + MILUV）、从 v1 到 v13 的真实迭代避坑全记录 |
| **Day 2** | [`docs/02_Literature_Taxonomy_60Papers.md`](docs/02_Literature_Taxonomy_60Papers.md) + [`docs/references.bib`](docs/references.bib) | 60 篇核心文献的 6 条演进脉络、为什么对比这 10 个模型、如何快速精读 Top-12 论文 |
| **Day 3** | [`docs/03_Math_Intuition_For_Beginners.md`](docs/03_Math_Intuition_For_Beginners.md) + `lesson01` & `lesson02` | 用数字反例看懂“单机预测很准但冲突概率错 2 倍”；理解三维重力对齐坐标与各向异性安全椭球 |
| **Day 4** | `tutorials/lesson03_nested_woodbury_copula.py` | 亲手验证正交嵌套低秩 Copula 与两级 Woodbury 闭式似然（误差 `< 1e-5`，速度提升数倍） |
| **Day 5** | `tutorials/lesson04_annealed_semantic_kd.py` + `lesson05_conformal_aci_risk.py` | 跑通 Sinkhorn OT 平衡 + Stage-2 余弦退火蒸馏，亲眼看 ACI 在规则突变下把覆盖率拉回 95% |
| **Day 6** | `mini_relcop/minimal_relcop_tsf.py` | 30 秒在内置 3D 合成多机走廊上跑完一个 200 行极简版 `RelCop-TSF` 训练→评测闭环 |
| **Day 7** | [`docs/04_Paper_Writing_Playbook.md`](docs/04_Paper_Writing_Playbook.md) | 照着 12 页正文 + 4 页附录逐节写作蓝图和审稿人 10 问反击清单，高效起草 AAP 论文 |

---

## 🚀 快速上手（5 分钟跑通）

### 1. 克隆项目与安装轻量依赖
```bash
git clone https://github.com/smallopen123/RelCop-TSF-UAV-Starter.git
cd RelCop-TSF-UAV-Starter

# 仅需 numpy + matplotlib 即可跑通第 1、2、5 课；安装 torch 后可跑全部 5 课与教学版模型
pip install -r requirements.txt
```

### 2. 一键运行全部新手教程
```bash
python tutorials/run_all_lessons.py
```

也可以逐课单独体验：
```bash
# 纯 NumPy（任何电脑 3 秒运行）
python tutorials/lesson01_why_joint_matters.py
python tutorials/lesson02_gravity_frame_and_3d_los.py
python tutorials/lesson05_conformal_aci_risk.py

# PyTorch 核心机制实战（CPU/GPU 均可）
python tutorials/lesson03_nested_woodbury_copula.py
python tutorials/lesson04_annealed_semantic_kd.py

# 30 秒端到端极简版 RelCop-TSF 训练演示
python -m mini_relcop.minimal_relcop_tsf
```

---

## 📊 真实双数据集核心基准速览（100% 统一 80 轮早停 × 5 种子）

> 以下为主实验在两套真实公开多无人机三维实飞数据集（**UAMTra2Flow** 2–8 机、**MILUV-3UAV** 3 机）上对比 2022–2026 八大流派基线的实测亮点（唯一主角：`RelCop-TSF (Chronos-3-Base)`）：

| 数据集 | 核心对比亮点（5 种子均值，配对 $t$ 检验） |
| :--- | :--- |
| **UAMTra2Flow** (2–8 架真机) | **9 / 11 项指标第一**：`ADE 0.3215`、`minJADE 0.2818`（相对 `AutoBot-3D` / `FJMP-3D` / `TrajAirNet` / `SingularTrajectory-3D` / `MoFlow-3D` 均 $p \le 0.0043$），冲突预警 **`AUPRC 60.94%`**（领先全部外部基线 `+10.6% ~ +14.1%`） |
| **MILUV-3UAV** (3 架真机) | **11 / 11 全项第一**：`ADE 0.2061`（较最强基线 `MoFlow-3D 0.2549` 降低 `-19.1%`）、`PDE 0.1540`、`CalBrier 0.0493`、冲突预警 **`AUPRC 88.39%`**、5% 误报召回率 **`83.1%`**（相对全部 9 基线均 $p \le 0.007$） |
| **零样本跨机队/跨规则** | 未见过的 8 机密集机队 **11 / 11 全第一**（`AUPRC 76.39%`）；跨交通规则 **9 / 11 第一**，在线共形覆盖率稳定锁定 **`94.7%–95.3%`** |

---

## 📜 开源协议与致谢

本项目采用 [MIT License](LICENSE) 开源，供低空安全、多智能体预测与时间序列基础模型方向的学习者免费学习与二次开发。配套的 60 篇完整参考文献 BibTeX 可直接从 [`docs/references.bib`](docs/references.bib) 导入 Overleaf 使用。
