# 02｜60 篇核心参考文献脉络全景图与精读指南

> 完整可直接导入 Overleaf 的 BibTeX 文件见 [`docs/references.bib`](references.bib)。  
> 全部 60 篇文献均已核验真实出处（覆盖 NeurIPS、ICML、ICLR、CVPR、ICCV、ICRA、IROS、Science Robotics、IJRR、TPAMI、JASA、AAP 等顶会顶刊）。

---

## 一、六大技术演进脉络（写 Related Work 直接按这 6 条线展开）

```mermaid
flowchart TB
    ROOT["低空多无人机联合轨迹预测与冲突风险评估\n(60 篇核心文献)"]
    ROOT --> L1["脉络 1：多无人机实飞数据与 3D 物理先验\n(6 篇: UAMTra2Flow, MILUV, Science Robotics, Downwash...)"]
    ROOT --> L2["脉络 2：多智能体联合轨迹预测演进\n(16 篇: Social-LSTM → AutoBot → TrajAirNet → FJMP → SingularTrajectory → MoFlow)"]
    ROOT --> L3["脉络 3：时间序列基础模型 TSFM 演进\n(11 篇: Chronos → TimesFM → Moirai → MOMENT → Timer-XL → TiRex → Chronos-2/3)"]
    ROOT --> L4["脉络 4：多变量 Copula 联合依赖建模\n(3 篇: Low-Rank Gaussian Copula → TACTiS → TACTiS-2)"]
    ROOT --> L5["脉络 5：特权语义蒸馏、LoRA 与最优传输\n(9 篇: KD → LUPI → RKD → Sinkhorn → MMKD CVPR'25 → Risk-Aware KD AEI'26)"]
    ROOT --> L6["脉络 6：航空冲突风险、概率校准与共形预测\n(15 篇: Paielli → UTM → AAP'25/26 → Variogram → Platt → Split CP → ACI)"]
```

---

## 二、按脉络逐类梳理（每篇一句话抓核心）

### 脉络 1：低空多无人机实飞公开数据集与三维空气动力学（6 篇）
- **实飞主数据集**：
  - `zhou2025uamtra2flow` (arXiv 2025/2026)：**UAMTra2Flow**，2–8 架真机低空交通走廊实验，支持跨机队与跨规则测试。
  - `shalaby2025miluv` (IJRR 2026)：**MILUV**，真实 3 架无人机室内高频动捕协同轨迹，定位精度毫米级。
  - `zhou2022swarm` (Science Robotics 2022)：野外微小型无人机集群实飞代表作（补充背景）。
- **三维物理分离与下洗流**：
  - `preiss2017downwash` (IROS 2017)：**必引！** 从流体力学证明四旋翼下洗流导致垂直安全间隔必须大于水平安全间隔（$R_v > R_h$），是本论文**各向异性三维安全椭球**的物理根基。
  - `prevot2016utm` (AIAA 2016) & `bauranov2021uam` (Prog. Aerosp. Sci. 2021)：UTM 与城市低空空域（UAM）管理架构综述。

### 脉络 2：多智能体联合轨迹预测演进（2016 → 2025，16 篇）
- **早期交互建模**：`alahi2016sociallstm` (CVPR 2016)、`salzmann2020trajectronpp` (ECCV 2020) — 奠定社交池化与动力学约束基础。
- **场景级联合预测（Scene-Level Joint）**：
  - `yuan2021agentformer` (ICCV 2021)：时空联合智能体感知 Transformer。
  - `ngiam2022scenetransformer` (ICLR 2022) & `girgis2022autobot` (ICLR 2022, **本文核心对比基线 `AutoBot-3D`**)：用潜在场景模式变量输出 $K$ 个场景级联合轨迹。
  - `sun2022m2i` (CVPR 2022) & `rowe2023fjmp` (CVPR 2023, **本文核心对比基线 `FJMP-3D`**)：通过学习有向交互图（Influencer → Reactor DAG）解决联合场景冲突。
  - `shi2022mtr` (NeurIPS 2022)、`zhou2023qcnet` (CVPR 2023)、`seff2023motionlm` (ICCV 2023)：全局意图锚点、以查询为中心的旋转不变表示与自回归语言化预测。
- **原生 3D 航空与协同不确定性**：
  - `patrikar2022trajairnet` (ICRA 2022, **本文核心对比基线 `TrajAirNet`**)：TCN + GAT + CVAE + 3D 运动学积分，低空三维多飞行器专用基准。
  - `tang2023collaborative` (TPAMI 2023)、`zhu2023ipcc` (CVPR 2023)、`steiner2024mapformer` (IV 2024)：探索多智能体协同协方差与增量相关性。
  - `weng2023jointmetrics` (ICCV 2023)：**必读！** 论证为何独立边缘指标掩盖交互矛盾，确立场景级联合评价标准（Joint ADE / minJADE）。
- **2024–2025 生成式新范式（扩散 & 流匹配）**：
  - `bae2024singulartrajectory` (CVPR 2024, **本文核心对比基线 `SingularTrajectory-3D`**)：SVD 奇异值轨迹基底空间条件扩散。
  - `fu2025moflow` (CVPR 2025, **本文核心对比基线 `MoFlow-3D`**)：条件流匹配（Conditional Flow Matching）+ IMLE 联合多模态生成。

### 脉络 3：时间序列基础模型 TSFM 演进（2024 → 2026，11 篇）
- **第一代通用 TSFM**：`ansari2024chronos` (TMLR 2024)、`das2024timesfm` (ICML 2024)、`woo2024moirai` (ICML 2024)、`goswami2024moment` (ICML 2024)。
- **长上下文与稀疏扩展**：`liu2025timerxl` (ICLR 2025)、`shi2025timemoe` (ICLR 2025)。
- **2025–2026 多变量与非 Transformer 前沿底座（本文实测底座家族）**：
  - `ansari2025chronos2` (arXiv 2025)：**Chronos-2**，引入 Group Attention 支持多变量与协变量。
  - `amazon2026chronos3` / `amazon2026chronos3base` (2026)：**Chronos-3-Small / Base**，103 分位数编码器组注意力，其中 **`Chronos-3-Base`** 为本文唯一锁定主角底座。
  - `auer2025tirex` (NeurIPS 2025)：**TiRex**，基于 xLSTM 架构的非 Transformer 时序大模型。
  - `google2026timesfm3` (2026)：**TimesFM-3.0**，原生多变量注意力 Decoder-Only 时序大模型。
  - `hu2022lora` (ICLR 2022)：低秩微调（LoRA），让我们仅微调 4.68M 参数即可高效适配 478M 时序大模型。

### 脉络 4：多变量 Copula 概率依赖建模（3 篇）
- `salinas2019copula` (NeurIPS 2019)：低秩高斯 Copula 过程，首次用低秩协方差高效刻画高维时序联合依赖。
- `drouin2022tactis` (ICML 2022) & `ashok2024tactis2` (ICLR 2024, **本文核心对比基线 `AttCopula-3D / TACTiS-2`**)：将边缘分布与注意力 Copula 分离学习；本文进一步将其发展为**空间门控正交嵌套低秩关系 Copula**，同时保持单机平滑与跨机交互解耦。

### 脉络 5：特权语义知识蒸馏与最优传输（9 篇）
- **理论奠基**：`hinton2015distilling` (KD)、`vapnik2015lupi` (JMLR 2015, 特权信息学习 LUPI)、`lopezpaz2016unifying` (ICLR 2016, 统一蒸馏与 LUPI)、`park2019rkd` (CVPR 2019, 关系知识蒸馏 RKD)。
- **关键算法工具**：`cuturi2013sinkhorn` (NeurIPS 2013, Sinkhorn 熵正则最优传输 — 防止我们多模式软后验坍缩)；`qwen2024qwen25` (`Qwen2.5-7B` 开源大语言模型 — 用于离线构建配对级有向关系语义教师)。
- **最接近的 2025–2026 轨迹蒸馏竞品（Related Work 必须正面对比差异）**：
  - `jeong2025mmkd` (CVPR 2025)：多模态知识蒸馏行人轨迹预测（蒸馏单人特征，未建模跨智能体联合 Copula 协方差）。
  - `li2026riskawarekd` (AEI 2026)：风险感知多模态蒸馏（缺少时序基础模型迁移先验与闭式联合风险积分）。

### 脉络 6：航空冲突概率、严格恰当评分规则与共形安全推理（15 篇）
- **航空/低空冲突与 AAP 直接对标论文**：
  - `paielli1997conflict` (JGCD 1997) & `kuchar2000review` (TITS 2000)：经典航空自由飞行冲突概率估计与 CDR 综述。
  - `kallinen2022lateral` (Risk Analysis 2022) & `zhong2024separation` (RESS 2024)：无人机碰撞风险与安全间隔划设。
  - `ma2026tmm` (IEEE RA-L 2026)：多模态概率 UAV 轨迹预测。
  - `jiang2025aap_ir` (**AAP 2025**) & `ma2026aap_logistics` (**AAP 2026**)：**必引！** 直接衔接 *Accident Analysis & Prevention* 期刊的交互风险与物流无人机实时风险评估语境。
- **概率评价、校准与分布无关安全包络**：
  - `brier1950verification`、`gneiting2007strictly` (JASA 2007)、`gneiting2008assessing` (Energy Score)、`scheuerer2015variogram` (**Variogram Score — 本文核心训练与评估指标之一！**)、`saito2015precision` (为何极度不平衡冲突检测必须优先看 **AUPRC** 而非 AUROC)。
  - `platt1999probabilistic` & `guo2017calibration` (ICML 2017)：现代神经网络概率校准。
  - `lei2018distribution` (Split Conformal)、`romano2019cqr` (NeurIPS 2019)、`gibbs2021aci` (**NeurIPS 2021, 在线自适应共形推理 ACI — 本文分布漂移下锁定 95% 覆盖率的核心武器！**)、`angelopoulos2023gentle` (共形预测入门必读)、`lindemann2023safe` (RA-L 2023, 动态环境共形安全规划)、`lee2026hierarchical` (分层数据分布无关推理)。

---

## 三、小白 4 天“必读 Top-12 精读清单”（不要 60 篇全通读！）

| 天数 | 必读论文（只读 Abstract + Intro + Method 核心图） | 读完收获 |
| :---: | :--- | :--- |
| **Day 1（低空问题与数据）** | `zhou2025uamtra2flow`、`shalaby2025miluv`、`ma2026aap_logistics` | 彻底懂 AAP 审稿口味和两套真实多机数据长什么样 |
| **Day 2（多机联合基线）** | `girgis2022autobot`、`rowe2023fjmp`、`weng2023jointmetrics` | 懂什么是 Scene-level Joint Prediction 以及为何必须测 minJADE/PDE |
| **Day 3（底座 + Copula + 蒸馏）** | `ansari2025chronos2`、`ashok2024tactis2`、`lopezpaz2016unifying` | 懂 TSFM 怎么迁移、Copula 怎么分开边缘与耦合、LUPI 特权蒸馏的数学本质 |
| **Day 4（安全评估与最新竞品）** | `scheuerer2015variogram`、`gibbs2021aci`、`fu2025moflow` | 懂 Variogram Score、在线共形 ACI 与 2025 流匹配竞品的本质区别 |
