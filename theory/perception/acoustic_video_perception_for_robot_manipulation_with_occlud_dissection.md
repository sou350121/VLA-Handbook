# 声学-视频感知：让机器人看见被遮挡的接触动力学 (Acoustic-Video Perception for Robot Manipulation with Occluded Contact Dynamics)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-20
>
> **论文**: Acoustic-Video Perception for Robot Manipulation with Occluded Contact Dynamics
> **链接**: https://arxiv.org/abs/2612.28126
> **核心定位**: 用 16 通道麦克风阵列把 10 kHz 摩擦声波束成形到 RGB 画面，生成空间对齐的 Acoustic Video；再用两种策略改造 ACT：AV-Attention 做训练期注意力监督，AV-History 做部署期历史声学输入。
>
> 证据版本：arXiv:2612.28126v1 的 HTML 全文；候选摘要为截断片段，未据其补写。所给记录未显示官方 PDF 与元数据摘要不一致。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|------|------|
| 核心结论 | 遮挡接触会通过摩擦辐射 vibroacoustic 声音；把声音定位到图像像素后，策略可获得视觉看不到的接触位置与进度线索。 |
| 适合精读 | 做 contact-rich manipulation、透明/遮挡物体、低成本多模态感知、ACT 策略改造的人；重点看 §IV、§V、§VI。 |
| 可以跳过 | 只关心语言条件 VLA、大规模预训练、仿真 benchmark 的读者；本文不涉及。 |
| 落地可行性 | 中。硬件成本低，但需要 16 通道阵列、相机-阵列校准、固定深度平面和较稳定声学背景；AV-Attention 部署无需音频，AV-History 需要实时波束成形。 |
| 主要风险 | 静态环境假设、固定深度平面、未处理谐波干扰与动态跟踪；每任务 40 条示范、20 次评测，统计证据有限。 |

💡 **X-Ray 开场**  
这篇论文解决的问题是：抓取、装配、推动时，真正决定成败的接触动力学常被物体或工具挡住，视觉看不到；单通道音频虽有声音，却不知道声音来自画面哪里。论文的发现是：用麦克风阵列做空间波束成形，可把接触声变成与 RGB 画面对齐的“声学视频”，既能在训练时监督策略看哪里，也能在部署时告诉策略“哪里已经接触/清洁过”。对 VLA 研究者意味着：低成本声学阵列可作为视觉之外的接触观测通道，但前提是场景静态、声源可定位、背景噪声可控。

📍 **研究全景时间线**

```
[1989] Squirt 用声音引导移动
   → [2000] robot audition 主动试听
   → [2025] ManiWAV 单通道音频-视觉操作
   → [2026] 本文 Acoustic Video
                  ↑ 当前位置：空间对齐声学图 + 训练监督/部署历史
局限：静态环境、固定深度平面、未处理谐波干扰与动态跟踪
```

## 1. 核心架构/方法总览 (Overview / Architecture)

### 1.1 系统对比概览 (System Component Comparison)

| 策略/模块 | 额外声学输入 | 空间对齐 | 训练信号 | 部署需求 | 关键限制 |
|---|---|---|---|---|---|
| Vision-Only | 无 | 不适用 | 行为克隆 L_BC | 三路 RGB | 看不到遮挡接触 |
| ManiWAV-Inspired | 单通道 log-mel 频谱，2.0 s 历史 | 否 | L_BC + ESC-50 增强/频谱 dropout | 单通道音频 | 非空间对齐；不是原版 ManiWAV，无接触麦克风/扩散 UNet |
| AV-Attention | 训练时用未来累积声学图 F | 是，池化到 overhead patch | L_BC + λ·L_attn，λ=0.05 | 仅 RGB，无需音频 | 需离线完整示范与未来图；静态场景 |
| AV-History | 部署时用历史累积声学图 H | 是，按 patch 加到 overhead token | L_BC | 实时 16 通道音频 + 波束成形 | H 只累积不遗忘；静态场景 |

基础策略是 encoder-only Action Chunking Transformer（ACT）：冻结的 DINOv2 with registers 编码三路相机，overhead 700 个 patch token，每个 wrist 140 个；14-DoF 双臂本体感受经 MLP 成 1 个 token；50 个 learned action queries；总序列 1031×384，经 3 个 self-attention block、12 heads。动作 chunk 为 1.0 s，对应 50 Hz 下 50 个关节位移。ManiWAV-Inspired 额外有 8 个音频 token，总长 1039。

### 1.2 关键机制 (Key Mechanism)

- **声学相机**：16 通道阵列采样 44.1 kHz，RGB 相机在阵列中心，overhead 1280×720@30 Hz，FoV 89.0°×57.9°；在固定深度 D 的平面上按 2 cm 间距建搜索网格，使声学图与 RGB 画面对齐。
- **SRP + MUSIC 互补**：SRP 输入先高通 3 kHz，得到稳健但扩散的宽带声压图；MUSIC 在 10 kHz、517 Hz 带宽上做窄带定位；SRP 图的 90 百分位阈值形成空间 gate，再与 MUSIC 图逐元素相乘。
- **History 与 Future 严格分开**：H 是截至当前 T 的已观测声学图 max-pool，作为 AV-History 的部署输入；F 是从 T 到示范结束的剩余声学图 max-pool，仅离线用于 AV-Attention 的注意力目标。F 不是历史上下文，也不能当部署输入。
- **AV-Attention**：只在 overhead 相机流上监督 action-query 对图像 patch 的注意力；目标 p 是 F 池化到 patch 网格后的分布，q 是最终 transformer block 中 action query 对 image patch 的平均注意力。只有目标非空的 (b,t) 对进入 G，静音尾段被排除。
- **AV-History**：50×90 历史图 resize 并平均池化到 20×35 patch 网格，每 patch 一个标量，经两层 MLP 嵌入后逐元素加到对应 overhead DINO token；不增加 token 数，也不经过 DINO 编码。

⚡ **Eureka Moment**：不是把单通道音频频谱“塞给”策略，而是先把摩擦声在相机画面中定位成像素级声压图；于是声音既能当训练期的空间注意力监督，也能当部署期的空间接触观测。

### 1.3 信息流/架构图 (Flow / Diagram)

```
16ch 44.1kHz ──> 2048-sample block ──> SRP(高通3kHz) + MUSIC(10kHz)
                                      └─> 90% gate ⊙ ──> A(x,y,t)

RGB 1280x720@30Hz ──> DINOv2 tokens ─┐
A ──> H = max past ──> 2-layer MLP ──> + overhead tokens   [AV-History 部署]
A ──> F = max future（离线）──> patch 分布 p ──> KL 监督 action-query attention [AV-Attention 训练]
```

## 2. 数学核心 (Math Core)

📌 **Napkin Formula**

```
Acoustic Video = 90%_gate(SRP_broadband) ⊙ MUSIC_10kHz
```

目标：先把声音定位到图像平面，再把定位结果变成训练监督或部署观测。核心公式如下。

```
W = 2D tan(89.0°/2),  H = 2D tan(57.9°/2)

delay_i(s_xy) = ||s_xy - m_i|| / c

A(x,y,t) = 1[SRP(x,y,t) ≥ P90(SRP)] ⊙ MUSIC(x,y,t)

H(x,y,T) = max_{0≤t≤T} A(x,y,t)
F(x,y,T) = max_{T≤t≤T_final} A(x,y,t)

L = L_BC + λ L_attn,  λ = 0.05
L_BC = ||a_gt - a_θ||_1
L_attn = (1/|G|) Σ_{(b,t)∈G} D_KL(p_{b,t} || q_θ,b,t)
```

> 符号说明：D 是阵列到搜索平面的固定深度；s_xy 是候选声源位置；m_i 是第 i 个麦克风位置；c 是声速；A 是声学图；H 是已观测历史累积图；F 是未来剩余声学图；p 是 F 池化后的目标分布；q_θ 是策略注意力分布；G 是非空目标的时间对集合；T_final 是示范结束时间。

直觉：SRP 负责“宽而稳”的空间能量，MUSIC 负责“窄而准”的 10 kHz 定位，90% gate 抑制扩散噪声；H 回答“哪里已经发生过接触”，F 回答“以后还会在哪里接触”。AV-Attention 用 F 教策略看哪里，部署时不需要声音；AV-History 用 H 让策略知道已经清洁/切割到哪里，部署时需要实时声音。

## 3. 带数字走一遍：玩具例子 (Worked Example)

> 以下为假设数值，仅验算公式，不是论文实验。

假设 2×2 patch 上的未来声学目标已归一化为分布：

```
p = [0.8, 0.2, 0.0, 0.0]
q = [0.4, 0.3, 0.2, 0.1]
```

以自然对数计算 KL：

```
D_KL(p||q)
= 0.8 ln(0.8/0.4) + 0.2 ln(0.2/0.3)
  + 0 ln(0/0.2) + 0 ln(0/0.1)
= 0.8×0.6931 + 0.2×(-0.4055)
= 0.5545 - 0.0811
= 0.4734
```

若假设行为克隆损失 L_BC = 0.1000，λ = 0.05，则：

```
L = 0.1000 + 0.05×0.4734 = 0.1237
```

再验算 H 与 F 的区别。假设三帧声学图：

```
A_t1 = [[0,0],[0,0]]
A_t2 = [[1,0],[0,0]]
A_t3 = [[0,1],[0,0]]
```

在 T=2 时：

```
H(T=2) = max(A_t1, A_t2)       = [[1,0],[0,0]]   # 已观测历史
F(T=2) = max(A_t2, A_t3)       = [[1,1],[0,0]]   # 未来剩余目标
```

这说明 H 与 F 不是同一个量：H 可部署，F 只用于训练监督。另注意，若均匀采样 K 帧、间隔 Δt，首末跨度是 (K-1)×Δt；若从当前 t 预测 t+1 至 t+H，终点距当前是 H×Δt。本文 1 s action chunk 是未来动作预测区间，不是历史上下文或记忆窗口。

## 4. 工程视角 (Engineering View)

- **时序与延迟**：16 通道 44.1 kHz 音频用 2048 样本块，块长约 46.4 ms，有效波束成形率 21.5 Hz；overhead RGB 30 Hz；策略推理 20 Hz（每 50 ms）；机器人控制 50 Hz（20 ms）。训练时相机与 AV 输入重采样到 50 Hz 控制时钟。声学图原生率低于控制率，部署时需缓冲/保持/重采样，不能把重采样后的 50 Hz 当作声学传感器原生 50 Hz。
- **动作 chunk 与记忆**：1.0 s chunk 在 50 Hz 下是 50 个动作步；推理 20 Hz，使用指数时间聚合衰减 0.05 处理重叠 chunk。该 1 s 是动作预测长度，不是所有实验共有的 memory window。AV-Attention 没有部署声学记忆；AV-History 的 H 是显式历史观测，不是循环隐状态。
- **计算与 token trade-off**：AV-History 通过逐 patch MLP 加和到 overhead token，token 数保持 1031，不增加 attention 序列长度；ManiWAV-Inspired 增加 8 个音频 token 到 1039。AV-Attention 部署完全走视觉，训练期才计算 F 与 KL。
- **部署约束**：AV-History 需要实时 16 通道音频、波束成形和校准；AV-Attention 部署只需 RGB，但训练示范必须完整，且要有可离线计算的未来声学图。固定深度平面和 2 cm 网格意味着物体大幅移动、相机-阵列相对位姿变化或动态声源会破坏对齐。
- **条件性分析**：若把该方法迁移到移动机器人或动态物体，需要动态声源跟踪、深度自适应网格和多频/自适应 MUSIC；本文明确把动态跟踪列为未来工作，未验证这些条件。

## 5. 数据与评测 (Data & Eval)

### 5.1 数据组成

论文在 5 个真实 vibroacoustic 操作任务上采集遥操作示范：每任务 40 条示范。输入包括 overhead + 2 路 wrist 相机、16 通道音频与 AV 观测。论文未声明代码仓库或公开数据发布；四个策略使用相同任务与示范数据，区别在额外声学输入与监督方式。

### 5.2 预训练与训练设置

视觉编码器为冻结的 DINOv2 with registers；论文未描述在该数据上微调 DINOv2，也未报告额外仿真预训练。策略用模仿学习训练，动作 chunk 1.0 s，训练 GPU 为 NVIDIA GeForce RTX 5090，软件环境 Ubuntu 24.04 LTS。

### 5.3 仿真评测

所给论文正文没有仿真评测；报告的是真实机器人 rollout。

### 5.4 真实机器人设置与指标

平台为双臂 I2RT YAM，线性夹爪，50 Hz 控制；每个 wrist 相机 640×480@30 FPS；overhead 声学相机 1280×720@30 Hz。每个方法、每个任务做 20 次 rollout；4 个策略 × 5 任务 × 20 次 = 400 次评测。每次 rollout 成功即终止，或达到 2 分钟超时（约为平均遥操作示范时长的两倍）。场景加入 0–3 个训练时未见的视觉干扰物，任务物体位置变化 5–10 cm；对比方法使用相同初始配置。

| 任务 | 成功标准 | 进度指标/备注 |
|---|---|---|
| Cable Threading | 拉出并抓住 USB 头 | 线缆在 hollow conduit 内视觉被遮挡 |
| Plastic Grinding | 磨掉 1 cm 蓝色标记的 >50% | 接触声提供磨削接触线索 |
| Transparent Film Peeling | 透明膜完全脱离手机屏 | 进度为已剥离膜长度归一化 |
| Sealed-Box Opening | 9 cm 胶带完全切开并开箱 | 进度为已切胶带长度归一化 |
| Surface Cleaning | 擦除 29 cm 蓝色标记的 >67% | 进度为 B_erased/B_initial；金属反光干扰视觉 |

论文正文报告的关键数字（论文实测，非完整表）：

- Cable Threading 成功率：AV-Attention 0.70，Vision-Only 0.50，ManiWAV-Inspired 0.55；AV-History 0.75。
- Transparent Film Peeling 进度：AV-Attention 0.75，Vision-Only 0.51，ManiWAV-Inspired 0.55；Finding 3 中 AV-History 为 0.56。
- Sealed-Box Opening 进度：两个基线为 0.29 与 0.11；AV-Attention 0.55，AV-History 0.33。
- Surface Cleaning 成功率：AV-History 0.80，Vision-Only 0.25，ManiWAV-Inspired 0.25；AV-Attention 进度 0.53，两个基线 0.38；AV-History 进度 0.77。
- Plastic Grinding 成功率：AV-History 0.55，Vision-Only 0.40，ManiWAV-Inspired 0.20。

论文摘要/引言给出的总体口径是：相较 Vision-Only 与单通道音频方法，平均成功率提高 21.0%、进度提高 16.1%。正文未给总体聚合公式或置信区间，逐任务数字需按上列条件理解。

## 6. 能力与失败模式 (Capabilities & Failure Modes)

- **AV-Attention 的强项**：当视觉证据存在但难识别时，用未来声学图把注意力拉向任务相关像素。Cable Threading 中注意力更集中于 conduit 开口和露出的线缆；Transparent Film Peeling 中更关注手机主体与薄膜边缘；Sealed-Box Opening 中出现更明确的瞄准阶段。
- **AV-Attention 的失败**：Cable Threading 仍受“出口检测歧义”影响，可能过早抓取或继续过推；Sealed-Box Opening 偶发留下亚毫米级未切胶带，导致箱盖打不开。
- **AV-History 的强项**：当接触状态本身难看见时，用历史累积声学图跟踪进度。Surface Cleaning 中显式跟踪已清洁覆盖，Plastic Grinding 中利用磨削点声学线索，Cable Threading 中对遮挡更稳健。
- **AV-History 的失败**：Surface Cleaning 中会失去接触；即使识别失败并重试同一位置，也未能恢复。Transparent Film Peeling 在有干扰物时偶尔抓不住手机主体，Finding 3 报告其进度 0.56 低于 AV-Attention 的 0.75。
- **作者解释与条件性判断**：作者把 ManiWAV-Inspired 在 Plastic Grinding、Sealed-Box Opening 上有时低于 Vision-Only 归因于“未空间对齐的频谱导致过拟合到与动作相关的声学模式”；这是作者解释，正文未用消融隔离该因果。条件性判断：若声学背景有音乐/人声谐波，10 kHz 目标只能部分衰减，谐波仍可能造成虚假激活。

### 6.1 隐含假设 (Hidden Assumptions)

- 环境静态，被操作物体相对声学相机不发生显著位移；动态跟踪未实现。
- 声学背景相对一致，无突变或瞬态噪声；未处理音乐、语音等谐波干扰。
- 声源位于固定深度 D 的平面搜索网格上；2 cm 网格与相机 FoV 校准成立。
- 任务确实产生 10 kHz 附近、由摩擦辐射的 vibroacoustic 声音；不是所有接触任务都满足。
- AV-Attention 的离线 F 来自完整示范，且静音尾段需排除；训练目标依赖示范完整性。
- 评测每任务每策略 20 次、每任务 40 条示范；正文未报告重复训练随机种子或置信区间，统计显著性待外部复现。

## 7. 与相关工作对比 (Comparison)

| 方案 | 声学表示 | 空间对齐 | 训练方式 | 部署方式 | 适用场景 |
|---|---|---|---|---|---|
| Vision-Only | 无 | 不适用 | 行为克隆 | 三路 RGB | 接触可见的常规操作 |
| ManiWAV-Inspired | 单通道 64-bin log-mel，2 s 历史 | 否 | L_BC + ESC-50 增强/频谱 dropout | 单通道音频 | 有声学线索但无需空间定位的任务；本文中常受未对齐表示限制 |
| AV-Attention | 未来累积声学图 F | 是 | L_BC + KL 注意力监督 | 仅 RGB | 视觉证据存在但难聚焦；部署不想加音频硬件 |
| AV-History | 历史累积声学图 H | 是 | L_BC | 实时音频 + 波束成形 | 接触状态/进度难看见；静态场景 |

数据开放范围：论文未声明公开代码或数据；四个策略共享同一 5 任务、每任务 40 条示范设置。记忆机制逐方法归属：AV-Attention 无部署声学记忆，F 是训练期未来目标；AV-History 的 H 是部署期显式历史观测，max-pool 所有过去帧、无遗忘；两者都不把 1 s action chunk 当记忆窗口。

**面试 Tip**：被问到时先答一句——“它把 10 kHz 摩擦声波束成形到 RGB 像素，AV-Attention 用未来声学图做训练监督、部署不用音频；AV-History 才用历史声学图做实时输入。”

## 8. 精读建议 (Reading Guide)

- **值得精读原文的人**：做 contact-rich manipulation、遮挡/透明物体操作、低成本多模态感知的研究者；想把 ACT 类策略改成声学-视觉策略的工程师；需要评估麦克风阵列在真实机器人上部署约束的人。
- **建议章节路径**：先读 §IV-B/C 看波束成形与 H/F 定义 → 再看 §V-B/C 看两种融合方式 → 然后 §VI-D/E 看真实设置与时序 → 最后 §VII 看逐任务失败模式；§II 相关工作可在熟悉背景后跳过。
- **不值得精读的理由**：如果你只关心语言条件 VLA、大规模预训练、仿真 benchmark，或必须处理动态物体/强谐波噪声，这篇的距离较远，读摘要与 §VIII 局限即可。

---
[← Back to Theory](./README.md)

关键引用：https://arxiv.org/html/2612.28126