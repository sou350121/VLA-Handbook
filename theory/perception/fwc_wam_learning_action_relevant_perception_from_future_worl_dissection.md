# 让未来变化监督当前感知：FWC-WAM 论文拆解 (FWC-WAM: Learning Action-Relevant Perception from Future World Changes)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-05
>
> **论文**: FWC-WAM: Learning Action-Relevant Perception from Future World Changes
> **链接**: https://arxiv.org/abs/2612.05117
> **证据版本**: arXiv:2612.05117v1 HTML 正文（2026-12-03）。候选摘要片段在 “un...” 处截断；正文摘要完整为 “uncertain and costly deployment-time intermediate”。本文只以 HTML 正文为证据，不用截断片段补写主张。
> **核心定位**: 不把生成未来当作推理输入，而是把演示中的未来变化当作训练期监督，直接对齐当前 action-to-observation attention；推理图与 FastWAM 保持一致。

> 证据标记：**论文报告**指正文/表格给出的数值；**作者主张**指作者对机制的解释；**条件性分析**指本文编辑基于论文证据的推断，需外部复现验证。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|------|------|
| 核心结论 | 未来预测对控制更有用的方式，是“教策略看哪里”，而不是“把未来喂给策略”。 |
| 适合精读 | 如果你在做 World Action model、VLA 鲁棒性、attention grounding，重点看 §1.2、§2、§5。 |
| 可以跳过 | 如果你只关心记忆机制或长上下文架构，这篇距离中等：论文没有提出 recurrent memory。 |
| 落地可行性 | 中高：训练期加辅助损失，部署期完全移除；但依赖可访问/可重算的 action-to-observation attention。 |
| 主要风险 | 严重视角变化仍未解决；背景纹理鲁棒性弱于 Bridge-WA；真实机器人只有两个任务、每任务 30 trials。 |

💡 **X-Ray 开场**

这篇论文问的是：World Action model 已经能预测未来，但动作分支是否真的在使用与动作相关的当前视觉区域？作者发现，共享特征、联合去噪、把动作条件在生成未来上，都不能保证这种“当前感知”被正确监督。FWC-WAM 的答案是：训练时用演示未来变化构造软空间目标，监督动作查询对当前观测的 attention；推理时不生成、不消费未来。对 VLA 研究者意味着，WAM 的耦合点可以从“输入/架构”移到“学习目标”。

📍 **研究全景时间线**

```
2022 RT-1 → 2023 LIBERO → 2024 OpenVLA / π0 → 2025 LIBERO-Plus / RoboTwin 2.0
→ 2026 FastWAM / Bridge-WA / FWC-WAM（本文）
```

本文位置：2026，把未来变化从推理输入改为训练监督；局限：未证明对严重视角变化、背景纹理变化普遍有效。

## 1. 核心架构/方法总览 (Overview / Architecture)

### 1.1 系统对比概览 (System Component Comparison)

| 模块 | 输入 | 输出 | 训练/部署 | 频率/时序 |
|------|------|------|-----------|-----------|
| World branch | 视频 latent、未来帧监督 | 未来视频预测目标 | 训练时参与视频目标；FWC 部署不构造未来帧 | 与 action 噪声级别独立采样 |
| Action branch | 当前多视角观测 token、语言、动作噪声 | 动作 chunk | 训练 + 部署 | 动作查询读取 initial-observation token |
| FPA target | 演示未来 latent z_t、初始 latent z_0 | 软空间目标 y | 仅训练 | 对每个有效训练样本，按未来帧索引 t 构造 |
| UAD | y、动作分支 attention P̄ | 低支持区高注意力惩罚 | 仅训练 | 每 camera 选 bottom 50% 低支持 token，再取 top-K 强响应 |
| Confidence gate | 原始未来变化能量的集中度 | g_b ∈ [0,1] | 仅训练 | 两个固定阈值：集中→全 UAD；模糊→减弱；近均匀→关闭 |
| Attention recompute | 同一 RoPE 变换后的 q、k、mask | P^l_qi | 仅训练 | 只监督最后六层 24–29 |

**论文报告的骨干设置**：FWC-WAM 建在 FastWAM 上，world branch 为 Wan2.2-TI2V-5B，action branch 为 30 层；LIBERO 使用两路 RGB 缩放到 224×224 后水平拼接，RoboTwin 使用三视角 384×320 mosaic；bfloat16、学习率 10^-4、主 LIBERO 模型训练 20,000 updates；监督第 24–29 层，λ_FPA=0.5、λ_UAD=0.1。论文未给出 λ_WM、λ_action、λ_FWC 的具体数值，也未展开预训练数据配方。

### 1.2 关键机制 (Key Mechanism)

- **监督缺口**：作者主张，WAM 的常见耦合方式只规定“信息如何流动”，没有规定“动作分支应从未来动力学中学到什么”。视频分支可以预测合理未来，动作分支仍可能靠静态背景、图像边界等偶然相关降低 imitation loss。
- **未来是 teacher，不是 input**：演示未来变化提供“动作后果出现在哪里”的 privileged hindsight；训练时用它监督当前 action query 的 attention，部署时策略只看当前观测。
- **FPA 做正监督**：把未来变化汇总成 camera-aware 软空间目标 y，再用 Jensen–Shannon divergence 对齐动作分支原生 attention 分布 P̄。
- **UAD 做负监督**：在 y 支持很弱的区域里，挖掘 P̄ 的高注意力 sink，作为 hard negatives 抑制；避免只做正向对齐后仍残留 shortcut。
- **Confidence gate 只调负监督**：变化场太扩散时，不定义可靠负样本；FPA 仍对每个有效目标生效。
- **部署零额外输入**：未来帧、变化场构造、显式 attention 重算、FPA、UAD、gate 全部关闭；保留 FastWAM 的参数、去噪 schedule 和动作采样路径。

⚡ **Eureka Moment**：把“预测未来”从推理时的额外条件，改成训练时对当前 attention 的空间监督；未来只教“看哪里/不看哪里”，不进入部署图。

### 1.3 信息流/架构图 (Flow / Diagram)

```
演示轨迹 o_{0:T}, a_{0:H-1}, ℓ
        │
        ├─ 当前观测 o_0 → action branch → 动作查询 attention P̄
        │
        └─ 未来 latent z_t → d_adj / d_anc → E → y（stop-gradient, camera-aware）
                                   │
                          FPA: JS(P̄, y) 正向对齐
                                   │
                          UAD: 低支持区 top-K 注意力 → 抑制
                                   │
                          confidence gate g_b 调制 UAD
                                   │
训练: L = λ_WM·L_WM + λ_action·L_action + λ_FWC·(L_FPA + L_UAD)
部署: 只保留 FastWAM 的观测→动作路径；未来/目标/重算/门控全部关闭
```

## 2. 数学核心 (Math Core)

📌 **Napkin Formula**（一行抓住本质）：

```
未来变化 y → 监督当前 action→observation attention P̄；推理图不变
```

**目标**：让动作分支对当前观测的 attention 分布 P̄ 接近未来变化目标 y，同时压低“未来变化不支持、但 attention 很强”的区域。

**基础 WAM 目标**（论文 Eq. 1）：

```
L_WM = E[ w_v(t_v) · || û^v_{t_v} − u^v_{t_v} ||_2² ]
L_action = E[ w_a(t_a) · || û^a_{t_a} − u^a_{t_a} ||_2² ]
```

视频噪声级别 t_v 与动作噪声级别 t_a 独立采样。作者指出：共享多模态骨干并不要求动作预测使用“参与演示变化”的当前视觉区域。

**未来变化能量**（论文 Eq. 2）：

```
d_adj_t(p) = sqrt( D^{-1} · || z_t(p) − z_{t−1}(p) ||_2² + ε )
d_anc_t(p) = sqrt( D^{-1} · || z_t(p) − z_0(p) ||_2² + ε )
E(p) = max_t [ α_adj·d_adj_t(p) + α_anc·d_anc_t(p) ]
```

- z_t：时间 t 的干净原生视频 latent，维度 D×H_z×W_z。
- d_adj：相邻未来帧差异，捕捉短时运动。
- d_anc：相对初始帧差异，捕捉持续状态变化。
- 填充 transition 被排除；E 池化到首帧 token grid，并按 camera 用 robust quantiles 归一化。
- 每个视角内，低于 change floor 的值被裁剪；剩余分数加小均匀 floor 归一化；再按该视角变化能量给 soft camera weight。

**camera-aware 目标**（论文 Eq. 3）：

```
y_i = ω_c · π_i^c,  i ∈ I_c
Σ_i y_i = 1
```

π_i^c 是 camera c 内的归一化分布，ω_c 是该视角的 camera mass。目标 y 是 stop-gradient；无有效 transition 或变化场退化的样本会被辅助损失跳过。

**动作到观测的 grounding**（论文 Eq. 4）：

```
P^l_qi = (1/N_h) · Σ_h [ A^{l,h}_{qi} / (Σ_{j∈V0} A^{l,h}_{qj} + ε) ]
P̄_i = (1/Q) · Σ_{q∈Q} (1/|S|) · Σ_{l∈S} P^l_qi
```

- A^{l,h}_{qi}：第 l 层、第 h 头，动作查询 q 到 initial-observation token i 的原生 attention 概率。
- 先对“分配给 initial observation 的 attention mass”做条件化，再对 heads 和选中层集合 S 平均，最后聚合有效动作查询。
- padded queries 忽略；action mask 阻止访问未来视觉 token。
- FlashAttention 不暴露概率时，用同一 RoPE 变换后的 q、k、mask 局部重算；只用于辅助损失，不替换策略原始 attention 输出。

**FPA 正对齐**（论文 Eq. 5）：

```
L_FPA = λ_FPA · E_b[ ν(t_a) · JS( P̄_b || y_b ) ]
```

JS 有界且对称，适合两个浓度不同的分布；ν(t_a) 单调加权，强调噪声更小、语义更可靠的动作查询。

**UAD 负监督**（论文 Eq. 6）：

```
L_UAD = λ_UAD · E_b[ ν(t_a) · g_b · (1/Q_b) · Σ_{q,c} Σ_{i∈H_bqc} P_bqi ]
```

H_bqc 是每 camera 挖掘出的 hard negatives：先把候选限制在 y 的最低支持部分（bottom 50%），再按 P_qi 选 top-K 响应（论文设为最强 5%），惩罚它们的 attention mass 之和。

**置信门控**：g_b ∈ [0,1]，由原始未来变化能量相对均匀场的集中度计算；每 camera 的集中度按变化能量组合，经两个固定阈值映射。集中 transition 给全 UAD，模糊 transition 减弱惩罚，近均匀变化关闭 UAD。门控只影响负监督，FPA 仍对每个有效目标生效。

**总目标**（论文 Eq. 7–8）：

```
L_FWC = L_FPA + L_UAD
L = λ_WM·L_WM + λ_action·L_action + λ_FWC·L_FWC
```

论文给出：相邻/锚点权重相等；监督最后六层；低支持集合为 target tokens 的 bottom 50%；hard negatives 取最强 5%；λ_FPA=0.5、λ_UAD=0.1（在 L_FWC 内）。λ_FWC、λ_WM、λ_action 的具体数值正文未给，标为待补。

**直觉**：y 是“未来变化告诉当前帧哪些 token 重要”的软标签；P̄ 是动作分支实际读当前帧的分布。FPA 拉近两者，UAD 把“y 不支持但 P̄ 很强”的 sink 压下去。监督只发生在训练期，因此不改变部署时的输入和计算图。

## 3. 带数字走一遍：玩具例子 (Worked Example)

> 以下数值均为**假设**，只为手算演示，不是论文实测。真实 token 数远大于 4，5% hard-negative 比例不会等于 1 个 token；这里为演示取 K=1。

**假设**：2×2 token grid，四个 token。未来变化目标与动作 attention 分布为：

```
y  = [0.50, 0.30, 0.15, 0.05]
P̄  = [0.40, 0.35, 0.20, 0.05]
ν(t_a) = 1, λ_FPA = 0.5, λ_UAD = 0.1
```

**FPA 计算**：JS 以 2 为底，取两个分布的均值 M：

```
M = (P̄ + y)/2 = [0.45, 0.325, 0.175, 0.05]
KL(P̄ || M) ≈ 0.0080 bit
KL(y || M) ≈ 0.0080 bit
JS(P̄ || y) = 0.5·KL(P̄||M) + 0.5·KL(y||M) ≈ 0.0080 bit
L_FPA ≈ 0.5 × 1 × 0.0080 = 0.0040
```

**UAD 计算**：y 的 bottom 50% 是 2 个 token：索引 3（0.15）和索引 4（0.05）。对应 P̄ 为 0.20 和 0.05。假设 K=1，取低支持区中最强响应 0.20：

```
UAD penalty = 0.20
L_UAD = 0.1 × 1 × 0.20 = 0.0200
L_FWC = L_FPA + L_UAD ≈ 0.0040 + 0.0200 = 0.0240
```

若 confidence gate 判断变化场模糊，设 g_b=0.2：

```
L_UAD = 0.1 × 1 × 0.2 × 0.20 = 0.0040
L_FWC ≈ 0.0040 + 0.0040 = 0.0080
```

这说明 gate 只减弱负监督；FPA 仍保留。**条件性分析**：如果 y 本身把背景 token 标得很高，FPA 会把动作分支推向背景；因此该方法仍依赖“未来变化≈动作相关区域”的假设。

**时序跨度验算**：假设历史上下文均匀采样 K=4 帧、Δt=0.1 s，则首末跨度是 (4−1)×0.1=0.3 s。若从当前参考 t 预测 t+1 至 t+5，H=5，终点距当前参考是 5×0.1=0.5 s。动作 chunk 长度为 5 只表示 5 个动作步，不能把 0.5 s 直接当作历史上下文或记忆窗口；论文也没有把单一 chunk 长度写成所有实验共有的记忆窗口。

## 4. 工程视角 (Engineering View)

| 项目 | 论文报告/设置 | 工程含义 |
|------|--------------|----------|
| 部署参数与 FLOPs | 作者称“by construction”不变 | 不在推理图加未来生成分支；适合已有 FastWAM 服务直接替换训练 |
| 动作生成吞吐 | FastWAM 与 FWC-WAM 约 2.0 FPS；joint denoising 约 1.2 FPS；IDM-WAM 约 1.0 FPS | 训练期监督不牺牲推理速度；条件在生成未来上的方案有明确延迟成本 |
| 真实机器人执行 | 30 Hz 执行动作 | 与 2.0 FPS 的 action-generation throughput 统计对象不同，不能当成同一频率 |
| 训练开销 | 额外目标构造 + 6/30 层 attention 统计 | 只加在训练侧；attention 重算不替换原输出 |
| 显存/精度 | bfloat16；主 LIBERO 20,000 updates | 论文未给显存、batch size、训练时长，不能编造 |
| 记忆机制 | 论文未描述 recurrent memory / memory bank | 不把动作 chunk 或未来 chunk 当记忆窗口；HiMem-WAM 的名称也不等于本文实现了记忆 |

**条件性分析**：这套方法最适合“已有 WAM 骨干、想提升鲁棒性但不想加推理延迟”的团队。工程风险在 attention 可访问性：如果底层使用了不暴露概率的 FlashAttention，需要局部重算 q/k/mask；论文说这不影响策略原始 attention 输出，但会增加训练实现复杂度。

## 5. 数据与评测 (Data & Eval)

### 5.1 训练/骨干设置（论文所述）

- 基于 FastWAM：Wan2.2-TI2V-5B world branch + 30-layer action branch。
- LIBERO：两路 RGB，缩放到 224×224，水平拼接。
- RoboTwin：三视角 384×320 mosaic。
- 优化：bfloat16，学习率 10^-4；主 LIBERO 模型 20,000 updates。
- 监督：action-to-initial-observation attention，第 24–29 层；λ_FPA=0.5，λ_UAD=0.1。
- 论文未展开预训练数据配方、数据开放范围、代码仓库；不能从“open generalist policies”推断其他模型的数据开放。

### 5.2 仿真评测

| 基准 | 任务/数据 | 评测协议 | 指标 |
|------|-----------|----------|------|
| LIBERO | 4 suites：Spatial、Object、Goal、Long（LIBERO-10），40 tasks | 每 task 50 initial states，共 2,000 episodes | success rate |
| LIBERO-Plus | 10,030 zero-shot instances，7 个扰动维度：camera、robot initial state、language、lighting、background、sensor noise、layout | 每个扰动实例 1 次 rollout；reset 后等 10 simulator steps；Spatial/Object/Goal horizon 400 steps，Long 700 steps | success rate |
| RoboTwin 2.0 | 50 个双臂任务，clean + randomized | 所有方法用同一 clean+randomized 混合演示；50 task 平均 | clean/random/avg success |

注意：400/700 steps 是 episode horizon；reset 后 10 steps 是评测等待步；二者都不是历史帧窗口或动作 chunk 长度。论文未统一给出 Δt、历史帧数、动作 chunk 长度，不能把某一设置的步长写成所有实验共有的记忆窗口。

### 5.3 真实机器人设置

- 平台：AgileX Split-Type ALOHA，两条 PiPER 臂。
- 任务：Pour Water、Clear the Table。
- 协议：FastWAM 与 FWC-WAM 用相同数据训练；相同观测与推理设置；30 Hz 执行动作；每方法每任务 30 independent trials。
- 成功定义：Pour Water 要求从壶倒水到杯且不洒到桌面，并把壶放回桌面；Clear the Table 要求把所有桌面垃圾放入垃圾桶。

### 5.4 主要结果（论文报告）

| 基准 | FastWAM | FWC-WAM | 差值 | 备注 |
|------|---------|---------|------|------|
| LIBERO overall | 97.6 | 98.6 | +1.0 | 基准接近饱和；比 OpenVLA-OFT 97.1 高 1.5 |
| LIBERO-Plus avg | 51.5 | 79.1 | +27.6 | 相对提升 (79.1−51.5)/51.5 ≈ 53.6%；比 HiMem-WAM 76.0 高 3.1 |
| RoboTwin 2.0 avg | 91.9 | 92.8 | +0.9 | 比 LingBot-VA 92.3 高 0.5；clean 93.0，random 92.6 |
| 真实机器人 avg | 35.0 | 60.0 | +25.0 | Pour 40.0→70.0；Clear 30.0→50.0；每任务 30 trials |

LIBERO-Plus 七维中，FWC-WAM 为 camera 51.9、robot 80.4、language 88.6、light 94.7、background 74.2、noise 81.1、layout 82.7。相对 FastWAM，camera +35.5、robot +35.9、noise +43.4；但 background 仍低于 Bridge-WA 的 94.3。

## 6. 能力与失败模式 (Capabilities & Failure Modes)

**能做什么**

- 在标准 LIBERO 上保持接近饱和的性能，并比 FastWAM 高 1.0 点。
- 在 LIBERO-Plus 的 camera、robot initial state、sensor noise 上获得大幅提升；作者主张这说明未来变化监督改变了动作分支使用的视觉证据，而不只是增加拟合容量。
- 在 RoboTwin 2.0 的 50 个双臂任务上，clean 93.0、random 92.6，说明增益不局限于 LIBERO 观测格式。
- 在真实机器人两个长时任务上平均从 35.0% 到 60.0%，且部署图不变。

**不能做什么/失败模式**

- **严重视角变化仍是硬伤**：camera 维度只有 51.9%；扰动等级从 1 到 5，成功率从 92.5% 降到 50.7%。作者明确说，未来变化监督能改善“观测支持内的证据选择”，但不能保证对严重视角变化不变。
- **背景纹理弱于 Bridge-WA**：74.2% vs 94.3%。这是论文自己报告的结构性失败，不应被平均分掩盖。
- **language/lighting 不是全面最强**：在受控范式比较中，FWC 的 language 88.6 低于 joint denoising 92.3、IDM-WAM 92.2；lighting 94.7 略低于 joint 95.0；UAD 使 lighting 下降 1.7。
- **真实机器人证据有限**：只有两个任务、每任务 30 trials；不能据此宣称对更多长时任务、更多平台普遍有效。
- **单一骨干**：主实验建在 FastWAM 上；不能推断对其他 WAM 骨干同样有效。
- **attention 只是诊断**：作者明确说 qualitative attention 不是因果证据；行为证据来自 component ablation。
- **基线来源混合**：LIBERO-Plus 的已发表方法结果取自 benchmark comparison；受控变体才共用 backbone/data/observation/action decoder。不要把所有基线当成同条件重跑。

### 6.1 隐含假设 (Hidden Assumptions)

1. **未来变化≈动作相关区域**：如果未来变化主要来自机器人手臂运动、光照闪烁或相机抖动，y 可能把动作分支推向非任务区域。论文用 camera-aware 归一化和 confidence gate 缓解，但没有证明对所有场景成立。
2. **演示未来在训练时可用且对齐**：方法依赖 demonstrated future；无效 transition 会被跳过，但论文未详细给出跳过率与数据过滤统计。
3. **原生 attention 可访问且语义可靠**：需要从 action query 到 initial-observation token 的 attention；FlashAttention 下要局部重算。重算是否与原始 attention 数值完全一致，论文说“same RoPE q/k/mask”，但未给数值误差。
4. **action mask 能阻止未来泄漏**：论文说 action mask 阻止访问未来视觉 token；这是方法成立的关键前提，外部复现应重点检查。
5. **固定阈值可跨任务迁移**：confidence gate 用两个固定阈值；论文未给跨 benchmark 的阈值敏感性。
6. **平均分代表性**：LIBERO-Plus 七维平均可能掩盖 camera/background 的结构性失败；论文自己也指出 camera 最难。
7. **无记忆机制**：论文没有提出 recurrent memory 或 memory bank；长时任务增益不能归因于记忆窗口。HiMem-WAM 的名称含 “hierarchical memory-gated”，但正文未展开其机制，不能把它的属性归给 FWC-WAM。

## 7. 与相关工作对比 (Comparison)

| 方法/范式 | 未来信息角色（论文所述） | 推理是否消费未来 | 记忆/数据开放说明 | 本文数据 |
|-----------|--------------------------|------------------|-------------------|----------|
| FastWAM-style | 视频 co-training；部署移除未来想象 | 否 | 论文未描述记忆；数据开放未说明 | LIBERO-Plus 51.5 |
| Joint denoising | 视频与动作作为 peer streams 联合去噪 | 是（联合去噪图） | 本文受控变体；数据同 FWC 训练协议；未描述记忆 | 74.0 |
| IDM-WAM | 动作预测条件在生成未来上 | 是 | 本文受控变体；未描述记忆 | 74.5 |
| FWC-WAM | 演示未来变化只做训练期感知监督 | 否 | 未描述记忆；数据开放未说明 | 79.1 |
| Bridge-WA | frozen teacher 导出 future-change target，学习 future-prior predictor；部署继续条件化策略 | 是 | 论文未说明数据开放；未描述记忆 | LIBERO-Plus 72.1；background 94.3 |
| LingBot-VA | 生成未来作为 action condition | 是 | 论文未说明数据开放；未描述记忆 | RoboTwin avg 92.3 |
| HiMem-WAM | 论文仅报告结果；名称含 hierarchical memory-gated，但正文未展开其记忆机制 | 未说明 | 不能推断其数据开放或记忆细节 | LIBERO-Plus 76.0 |

**条件性分析**：这张表的关键不是“谁分数高”，而是“未来信息在推理时是否被消费”。FWC 的差异点是 training-only supervision；Joint/IDM/Bridge/LingBot 都把未来或未来先验带入推理路径（或联合去噪图）。因此 FWC 的 2.0 FPS 与 joint 1.2、IDM 1.0 的对比，和成功率同样重要。

**面试 Tip**：被问“WAM 怎么耦合最好”，不要只答“共享特征/联合预测”。先问：未来信息在推理时是否被消费？如果被消费，延迟和误差传播怎么算？如果不被消费，它是否真的监督了当前 action-relevant perception？FWC 的答法是：未来只做 teacher，用 FPA 正对齐 + UAD 负抑制，部署图不变。

## 8. 精读建议 (Reading Guide)

- **值得精读原文的人**：
  1. 做 World Action model / VLA 鲁棒性的研究者：重点看 §1.2 的监督缺口、§2 的 FPA/UAD 公式、§5 的受控范式比较。
  2. 要把 WAM 落到真实机器人推理服务的工程师：重点看 §4 的吞吐与部署路径，以及 §5.3 的真实机器人协议。
  3. 研究 attention grounding / 可解释监督的人：重点看 §2 的 P̄ 构造与 §6 的 attention 诊断边界。

- **建议章节路径**：先读 §1.2 抓核心洞见 → 再看 §2 的公式与变量 → 然后 §5 的 LIBERO-Plus 消融与 §6 的失败模式 → 最后回看 §4 的工程代价。Related Work 可在熟悉 WAM/VLA 后跳过。

- **不值得精读的理由**：如果你只关心记忆机制、长上下文架构或 recurrent state，这篇没有提出新记忆模块；如果你已经熟悉 FastWAM/Bridge-WA 的接口差异，读摘要和 Table 4/5 即可。

---

[← Back to Theory](./README.md)

**关键引用**：FWC-WAM, arXiv:2612.05117 — https://arxiv.org/abs/2612.05117