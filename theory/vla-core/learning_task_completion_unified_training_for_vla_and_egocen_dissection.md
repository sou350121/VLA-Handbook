# 统一训练 VLA 与第一人称视频的任务完成度学习（Learning Task Completion: Unified Training for VLA and Egocentric Video）

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-06
>
> **论文**：Learning Task Completion: Unified Training for VLA and Egocentric Video
> **链接**: https://arxiv.org/abs/2612.05789
> **核心定位**：把训练中已验证的完成事件变成两个信号——完成后动作重标为 STOP、因果记忆用累计完成计数监督——在四个机器人记忆 backbone、三轮 π0.5 适配和两个第一人称视频基准上报告提升；训练后移除 Event Probe，推理零参数、零 FLOPs。

> 版本说明：本文依据 arXiv:2612.05789v1 的 HTML 正文（2026-12-03）。候选摘要片段在 “for” 处截断，正文摘要更完整；未发现候选摘要与 PDF 正文冲突的主张。以下数字均取自正文表格，不补写摘要外主张。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|---|---|
| 核心结论 | 在重复视觉场景下，用 verified completion 同时监督 STOP 动作与因果记忆的累计计数，可缓解 over-acting 与 premature stopping；Event Probe 训练后丢弃，推理零开销。 |
| 适合精读 | 做长程操作终止判定、VLA 记忆、第一人称视频错误检测的人；重点看 §3.2–3.3、§4.2–4.4。 |
| 可以跳过 | 只关心全新 VLA 架构、真实机器人全身控制、或不需要完成事件标签的读者。 |
| 落地可行性 | 中高：训练信号可接现有 memory backbone，但依赖可靠的完成事件标注/评估器；真实机器人闭环未验证。 |
| 主要风险 | 完成事件在真实部署中不易获得；跨域收益幅度不均；单任务出现负迁移。 |

💡 **X-Ray 开场**

这篇论文问：工作区画面几乎一样、但任务进度不同时，VLA 怎么知道“已经做完了”？作者发现，只加强停止目标会让策略提前停在 K-1，只加强记忆又会让它完成后继续抓；于是把训练中已验证的完成事件变成两个信号：完成后的动作重标为 STOP，记忆状态用累计完成计数做线性监督。对 VLA 研究者，它的意义不是新网络，而是一个可插拔的训练配方——推理时把 probe 丢掉，原模型不变。

📍 **研究全景时间线**

```
2024  CaptainCook4D、PREGO：第一人称程序错误检测的基准与在线方法
2025  π0.5、V-JEPA 2：强预训练 VLA 与视频编码器
2026  PREM、MemoryVLA 等记忆型 VLA 集中出现；本文 CREST 把完成事件同时用于动作与记忆 ← 当前
```

## 1. 核心架构/方法总览

### 1.1 系统对比概览

| 组件 | 输入 | 输出 | 时序/频率 | 训练/推理归属 |
|---|---|---|---|---|
| Termination Alignment | 训练 rollout、完成步 s_K、夹爪命令 g_t | 把 [t_K, t_close) 的动作替换为 a_STOP | 20 Hz 控制步 | 仅训练 |
| Horizon Slicing | 演示/rollout、较短目标 m<K | 前缀 + sibling 指令 q(m) + STOP | 仅训练 | 仅训练 |
| Event Probe | 记忆状态 h_t | 累计完成计数 c_t 的分布 | 每个历史步 | 训练时附加，部署移除 |
| ESM | 因果视觉特征 e_t | 多假设 readout h_t^b、权重 w_t^b | 机器人 5 Hz 历史 | 推理保留 |
| 视频 causal GRUCell | 因果视觉特征 | 当前步错误分数 ŷ_t | CC4D 1 Hz；HoloAssist 1 Hz | 推理保留 |
| π0.5 适配 | π0.5 + frozen ESM MAP token | 动作 | 20 Hz 控制；action chunk 50/exec 10 | 推理保留 |

逐模型归属要分清：ESM 是本文提出的多假设分段记忆，用于 from-scratch 机器人和 π0.5 适配的 frozen MAP token；PREM-style、GRU、causal attention 是对比 backbone，不是本文提出。视频侧 CaptainCook4D 用 frozen DINOv2-reg + causal GRUCell，HoloAssist 用 frozen V-JEPA 2 + causal GRUCell，都不是 ESM。π0.5 适配只启用 Termination Alignment，没有 Event Supervision（论文 Table A1）。

### 1.2 关键机制

- **问题诊断**：视觉进度歧义下，两个失败模式耦合。只强化停止目标，late re-grasp 从 31 降到 13，但 premature stop 从 5 升到 19，其中 14 次停在 K-1（论文 §3.1）。只加记忆，则完成后继续抓：over-acting 占 ESM 基线失败的 47.9%，重复任务上 65.8%。
- **Termination Alignment**：在策略自己访问过的失败状态上，把最终完成步 t_K 到首次夹爪闭合 t_close 的动作替换为六自由度零位移、开夹爪的 a_STOP；不需要 simulator replay。
- **Horizon Slicing**：同一场景有多个重复次数时，用 sibling 指令 q(m) 重标注前缀，迫使策略读目标计数，而不是记场景时长。
- **Event Supervision**：训练时给记忆状态接一个线性 Event Probe，监督累计完成计数 c_t；计数是单调整数，与时间解耦。多假设记忆用 mixture NLL，单状态用线性 cross-entropy。
- **ESM**：B=4 个分段假设，每个维护 active segment、closed-segment archive、封顶 16 的段计数、duration 和权重；用“预测 incoming 特征”的误差作为 stay/switch 证据，保留 top-B 候选。
- **失败反例**：每条标准 16-episode 机器人 batch 配 4 条失败 rollout 的 microbatch；反例上 detach 视觉编码器、task loss 置零，只让 memory 和 Event Probe 学“失败尝试不增加进度”。
- **零推理开销**：部署时删除 Event Probe，论文报告 ΔParams=0、ΔFLOPs=0、输出最大差 0.0。

⚡ **Eureka Moment**：把“任务完成”从隐式的视觉相似度问题，变成一个可验证的累计事件计数监督信号；同一个计数既告诉动作头何时停，也告诉记忆头哪些失败尝试不算完成。

### 1.3 信息流/架构图

```
训练：
(o_{0:t}, q) → frozen encoder → causal memory M_φ → h_t
                                      ├→ task head f_θ → â_t / ŷ_t
                                      └→ Event Probe g_ψ → ĉ_t   (仅训练)
完成事件 s_j → c_t = Σ_j 1[s_j < t] → L_event
失败 rollout → Termination Alignment / Horizon Slicing → ã_t

部署：
(o_{0:t}, q) → M_φ → f_θ → â_t / ŷ_t      （g_ψ 已删除）
```

先区分已观测历史帧与未来预测帧：CREST 的因果记忆只读 o_{0:t}，输出当前动作或当前步错误分数，没有未来帧生成头。ESM 的 ê_t 是在把 e_t 纳入记忆之前预测当前 incoming 特征，属于“对下一观测的预测”，用于分段评分，不改变输入因果性；它不是未来视频帧预测。

## 2. 数学核心

📌 **Napkin Formula**：

```
用完成计数 c_t 同时监督 STOP 动作与因果记忆：L = L_task + λ·L_event；部署丢掉 probe。
```

目标：让策略在完成第 K 个子目标后停住，并让记忆区分“失败尝试”与“真正完成”。

核心公式（代码块，非 LaTeX）：

```
累计完成计数：
c_t = Σ_j 1[s_j < t]

首次完成后夹爪闭合：
t_close = min{ t > t_m : g_{t-1} ≤ 0, g_t > 0 }

统一动作目标（m ≤ K）：
ã_t^(m) = a_t           , 0 ≤ t < t_m
ã_t^(m) = a_STOP        , t_m ≤ t < t_close
a_STOP = (0,0,0,0,0,0,-1)

总损失：
L_total = L_task(f_θ(o_{0:t}, h_t), y_t) + λ·L_event(Readout(h_t), c_t)

多假设 Event Probe 的 mixture NLL：
L_event = -log( Σ_b w_t^b · p_t^b[c_t] )
p_t^b = softmax(W h_t^b + b_0)

ESM 候选对数权重：
log w̃_t^{b,z} = log w_{t-1}^b + log p_haz(z | u_{t-1}^b, τ_{t-1}^b) - γ·||ê_t^{b,z} - e_t||_2^2
```

| 符号 | 含义 |
|---|---|
| t | 当前控制/视频步 |
| s_j | 第 j 个已验证完成事件的发生步；j=1..K |
| K | 任务要求的子目标总数 |
| g_t | 记录的夹爪命令；闭合计为 g_t>0 |
| a_STOP | 六自由度零位移、开夹爪的 absorbing STOP |
| h_t | 因果记忆状态 |
| c_t | 截至 t 的累计完成计数 |
| w_t^b | 第 b 个分段假设的归一化权重 |
| p_t^b | 第 b 个假设对计数 c_t 的预测分布 |
| λ | event loss 权重；机器人默认 0.5 |
| B | ESM 假设数，默认 4 |
| n_t^b | 封顶 16 的段计数 |
| τ_t^b | 段持续时间 |
| γ | 预测误差项权重 |

直觉：c_t 是单调递增的整数，时间流逝不会让它增加；a_STOP 是吸收动作，完成后不再产生位移；Event Probe 是线性可读性约束，逼记忆把“完成到第几个”编码在 h_t 里；ESM 用预测误差做分段证据，避免把失败抓取和完成子目标压进同一个状态。论文报告离线线性计数准确率从 78.2% 升到 98.6%（ESM）、58.4% 升到 98.9%（PREM-style），K-1→K 误读从 26.7% 降到 2.4%（论文 Table 5）。

## 3. 带数字走一遍：玩具例子（假设并验算）

**例子 1：计数与 STOP 替换。** 假设 K=3，完成步 s1=10、s2=20、s3=30（单位：控制步）；夹爪在 t=40 首次闭合，即 g_39=0、g_40=1。按公式：

```
t_K = s3 = 30
t_close = min{ t > 30 : g_{t-1} ≤ 0, g_t > 0 } = 40
替换区间 [30, 40) 的动作为 a_STOP
t=35 时：c_35 = 1[10<35] + 1[20<35] + 1[30<35] = 3
t=25 时：c_25 = 1[10<25] + 1[20<25] + 1[30<25] = 2
t=5  时：c_5  = 0
```

验算：c_t 在 s_j+1 处递增，t=35 已经过了 30，所以是 3；t=25 只过了 10 和 20，所以是 2。替换区间内动作全为 a_STOP，策略在完成第 3 个放置后保持开夹爪，不再回抓。

**例子 2：ESM 的 top-B 保留。** 假设 B=2，上一时刻两个 hypothesis 权重相等，log w=[0,0]。每个 hypothesis 有 stay/switch 两个候选，共 4 个。假设已算好的对数权重为：

```
h1 stay:   -0.6
h1 switch: -1.2
h2 stay:   -0.5
h2 switch: -1.0
```

取 top B=2：-0.5（h2 stay）与 -0.6（h1 stay）。softmax：

```
exp(-0.5)=0.6065, exp(-0.6)=0.5488
和 = 1.1553
权重 ≈ [0.525, 0.475]
```

验算：两个候选重归一化后和为 1；switch 候选被丢弃，说明当前视觉证据更支持“不换段”。这是假设数值，不是论文实验数字；论文的真实设置在 B=4、段计数上限 16、shared 8-step motion window。

## 4. 工程视角

| 项目 | 论文给出的条件 | 工程含义 |
|---|---|---|
| Event Probe 参数 | 4.6K–13.3K，占模型 <0.44% | 训练时多一个线性头；部署删除后 ΔParams=0、ΔFLOPs=0 |
| 推理延迟 | wall-clock 0.991–1.008× | 论文用 PyTorch FlopCounterMode、batch 1、8-step 机器人历史/64-step 视频流测得；不是真实机器人端到端延迟 |
| from-scratch 训练 | 8,000 steps，batch 16 episodes，20 Hz 控制，5 Hz 历史，chunk 8 | 训练成本主要在 rollout 与记忆前向；Event Probe 很轻 |
| π0.5 适配 | 2,000 steps/round × 3 轮，eff batch 32，action chunk 50（执行 10） | action chunk 50 是动作预测块，不是历史记忆窗口 |
| 视频训练 | CC4D 20 epochs；HoloAssist 15 epochs；chunk 512 | chunk 512 是训练序列配置，不能直接当作部署记忆窗口 |
| ESM 状态 | B=4，段计数上限 16，shared 8-step motion window | 8-step window 是 readout 的一小段；段归档是 closed-segment summary，不是原始帧缓存 |
| 反例 microbatch | 16 标准 + 4 失败，detach encoder，task loss=0 | 只让 memory/probe 学失败不计数，避免坏动作污染策略 |

采样跨度换算（通用提醒，不是论文实验设置）：均匀间隔下，K 个采样帧的首末跨度是 (K-1)×Δt。5 Hz 时 Δt=0.2 s，8 帧跨度 = 7×0.2 = 1.4 s。若从当前参考 t 预测 t+1 至 t+H，终点距 t 是 H×Δt；H=8、Δt=0.2 s 时是 1.6 s。注意 1.4 s 是“历史 8 帧的首末跨度”，1.6 s 是“未来 8 步的终点距离”，两者不能混用。论文没有报告未来帧预测头，这里只做单位换算。

记忆窗口的边界要特别小心：π0.5 的 action chunk 50 不是记忆窗口；视频 chunk 512 不是记忆窗口；ESM 的段计数上限 16 也不是帧窗口。论文真正用于读出的记忆是 ESM 的 active segment + closed-segment archive + shared 8-step motion window；视频侧是 causal GRUCell 的隐藏状态。不要把不同实验的步长、chunk 长度合并成一个“统一记忆窗口”。

条件性分析：如果完成事件由任务评估器或人工标注可靠给出，这套训练可以接在现有 memory backbone 上，增量成本主要是 rollout 采集和事件对齐；如果事件时间戳有噪声，线性 probe 可能学到错误的计数边界，STOP 替换也可能截断合法动作。论文没有报告事件噪声鲁棒性实验。

## 5. 数据与评测

### 5.1 仿真机器人 from-scratch

- 数据：LIBERO-Mem，10 个桌面操作任务：单周期 T1 bowl 1×、T2 bottle 1×；重复 T3 bowl 3×、T4 bottle 3×、T5 bowl 5×、T6 bowl 7×；swap T7–T8；两阶段空间 T9–T10。
- 编码器/记忆：frozen DINOv2-reg ViT-B/14，2 视角，每视角 17 tokens（CLS + 4×4 pooled patches，768-d）；四个记忆 backbone：ESM、PREM-style、GRU、causal attention。
- 训练：8,000 steps，batch 16，20 Hz 控制，5 Hz 历史，chunk 8，λ=0.5。
- 评测：validation 100 episodes/run；official unseen 200/run；sealed unseen3 300/run × 3 runs（每 arm 900 episodes）。指标是 strict success（完成后保持到 episode 结束）和 post-completion over-acting 计数。
- 论文报告：四个 backbone 在 sealed unseen3 上提升 +15.4 到 +22.6 pp；ESM 24.9→40.3，PREM-style 19.6→37.1，GRU 13.6→36.1，causal attention 12.8→30.3（Table 2a）。over-acting 下降 67%–89%（Table 3a）。

### 5.2 预训练 VLA 适配

- 设置：π0.5 + frozen ESM MAP token；linear+LN projector 512→1024；full fine-tune，无 LoRA；peak lr 1e-5；eff batch 32（8×4）；2,000 steps/round × 3 轮；action chunk 50，执行 10 步。
- 只启用 Termination Alignment，没有 Event Supervision（Table A1）。
- 评测：LIBERO-Mem official unseen；Round 1/2/3 分别 400/600/600 episodes；R0 起点 17.5%。
- 论文报告：R1 17.8→27.8（+10.0 pp），R2 22.7→44.5（+21.8 pp），R3 32.0→48.7（+16.7 pp）；R0 到 R3 为 2.78×；overshoots R2 280→111（-60%），R3 216→77（-64%）（Table 2c）。

### 5.3 第一人称视频（真实拍摄，非机器人控制）

- CaptainCook4D：official Recording Split R test，109 recordings、1,542 steps、605 mistakes；frozen DINOv2-reg ViT-B/14 768-d + causal GRUCell d=512，5 Hz→1 Hz；8 recs/batch，chunk 512，20 epochs，λ=0.5。跨编码器验证另用 V-JEPA 2（62 recordings、884 steps）。
- HoloAssist：official 207-recording validation，17,904 steps、939 mistakes；frozen V-JEPA 2 ViT-L/16 2048-d + causal GRUCell d=512，1 Hz past 2s；16 recs/batch，chunk 512，15 epochs，λ=0.25。
- 指标：Step AP、AUROC、R@0.1–1.0FA、ER F1、Brier、ECE；OOF 阈值按 recording-disjoint 5-fold 调。
- 论文报告：CC4D test 上 CREST Step AP 52.03、AUROC 63.80、R@0.5FA 66.12、ER F1 46.84、Steps 15+ AUROC 66.60（BASE 53.90，+12.70 pp）、Brier 0.326、ECE 0.306（Table 7a）。HoloAssist 上 mean Step AP 11.64、AUROC 68.36、ER F1 18.29，8 个 causal arms 中 AUROC 与 ER F1 均排第一（Table 7b）。

### 5.4 真实机器人设置

论文没有报告真实机器人闭环实验。机器人控制实验在 LIBERO-Mem 仿真中完成；CaptainCook4D 与 HoloAssist 是真实拍摄的第一人称视频，但不是机器人执行。因此不能把视频侧的提升外推为真实机器人操作收益。

数据开放范围：论文声明代码将开源（正文标注 “coming soon”），并称实验轨迹与评测记录在项目页；论文没有发布新的机器人或视频数据集，LIBERO-Mem、CaptainCook4D、HoloAssist 均为外部数据集。本文只依据论文正文，不额外推断代码可用性。

## 6. 能力与失败模式

以下“能力”栏是论文实测；“失败模式”中含编者的条件性分析，已单独标注。

| 能力 | 论文证据 | 条件/边界 |
|---|---|---|
| 减少 over-acting | sealed unseen3 上 ESM 113→12、PREM 103→24、GRU 117→23、Attn 154→51（Table 3a） | 依赖完成事件与 STOP 替换；只覆盖“完成后回抓”这一失败族 |
| 减少 premature stopping | K-1→K 误读 26.7→2.4%（ESM）、35.1→2.5%（PREM）（Table 5） | 不是零错误；Fig. 3a 只说明 CREST 下 premature 没有膨胀 |
| 长程重复任务 | T3–T6 提升 +14.7 到 +25.3 pp；T6 1.1→13.3（约 12×）（Table 3a） | T6 绝对值仍低，7 次重复仍难 |
| 视频后期步骤 | CC4D Steps 15+ AUROC 53.9→66.6（+12.7 pp）（Table 7a） | 视频绝对 AP 仍低（CC4D 52.0，HoloAssist 11.6） |
| 概率校准 | CC4D Brier 0.334→0.326，ECE 0.321→0.306（Table 7a） | 提升幅度小，需看置信区间 |
| 零推理开销 | ΔParams=0、ΔFLOPs=0、max diff 0.0、wall 0.991–1.008×（Table 10） | 只测了五个网络配置的头部，不是端到端机器人延迟 |

失败模式与限制：

- **单任务负迁移**：ESM 的 T10 从 85.6 降到 76.7（Table 3a）；T7–T8 swap 仅 0.0→0.6，说明 swap 类任务仍几乎失败。
- **VLA 适配的归因要窄**：π0.5 三轮只用了 Termination Alignment，没有 Event Supervision；VLA 的收益不能归给 Event Probe 或 ESM 的计数监督。
- **视频增益中等**：HoloAssist Step AP 只从 11.16 到 11.64（+0.5 pp），AUROC +2.4 pp；论文的强项在 AUROC/ER F1 排名和后期步骤，不在绝对 AP。
- **依赖事件标签**：训练需要 s_j（完成步）与失败 rollout；真实部署要有任务评估器、人工标注或可靠规则。论文 future work 也把弱监督/自动发现里程碑列为开放问题。
- **仿真域**：机器人实验限于 LIBERO-Mem 桌面操作；没有真实机器人、移动操作、双臂或人形验证。
- **失败族覆盖有限**：方法针对“完成后回抓/提前停”，不直接解决接触丰富抓取失败；论文 future work 明确提到需要更强的低层策略。
- **可逆/非单调程序**：论文在 IndustReal 上提到 reversible maintenance 需要 slot-level 监督；标量计数假设单调完成，对拆卸类程序不一定够。

### 6.1 隐含假设

- 完成事件 s_j 在训练数据中可靠、时间对齐；事件噪声不会被 Event Probe 放大。
- 测试任务与训练任务共享子目标结构；Horizon Slicing 需要同一场景的 sibling 指令与更短目标。
- 冻结视觉特征足以区分进度；如果编码器本身把不同进度映射到几乎相同的特征，线性 probe 也难分离。
- 视频 step annotation 的边界准确，OOF 阈值可跨 recording 迁移。
- 事件计数单调；对可逆程序，需要额外的 slot-state 监督。
- 评估器的成功/失败定义与任务真实完成一致；否则 STOP 标签会教错。

## 7. 与相关工作对比

| 方法族 | 代表 | 记忆/状态 | 进度信号 | 域 | 推理机制 |
|---|---|---|---|---|---|
| Video/Ego world models | V-JEPA 2、LWM、LEGO、EgoAgent、Cosmos Policy | latent dynamics 或 video rollout | 隐式视觉预测 | video/robot | world rollout / video encoder |
| Event-memory WAMs | FWM、DIM-WAM、MaP-WAM、MemoryWAM、CogWAM、WALL-WM | event bank 或持久 WAM 状态 | 辅助进度/事件关节 | robot | 额外 WAM/planner head |
| Memory VLAs | MemoryVLA、STVLA、PREM、CGEM、RMR-VLA | retrieval bank、gated RNN、显式 trace | 预测误差、critic、trace token | robot | retrieval/trace decoding |
| CREST（本文） | Action Alignment + Event Supervision + ESM | backbone-agnostic（ESM/PREM/GRU/Attn） | verified completions（动作 + 训练 probe） | robot、π0.5、ego video | backbone + task head；probe 删除 |

与 PREM-style 的区别：PREM 用预测误差调节视觉更新，CREST 把完成计数作为额外监督，且 Event Supervision 可作用于 PREM/GRU/attention 而不要求 ESM。与 MemoryVLA/RMR-VLA 的区别：那些方法在推理时做 retrieval 或输出 trace token；CREST 的训练 probe 不进入推理。与视频世界模型的区别：CREST 不做未来帧生成，只做当前步错误分数与累计完成计数。

面试 Tip：如果被问“CREST 到底新在哪”，一句话答——“它不是新 VLA，而是把完成事件变成训练时的计数监督：同一个 c_t 既把完成后的动作重标为 STOP，又逼记忆线性可读地编码进度；推理时 probe 丢掉，所以卖的是训练配方，不是推理架构。”

## 8. 精读建议

- **值得精读原文的人**：做长程操作终止判定/子目标切换的研究者；要给现有 VLA 加记忆监督的工程师；做第一人称程序错误检测、关心后期步骤漂移的人。
- **建议章节路径**：先读 §3.1 问题诊断 → §3.2 Termination Alignment/Horizon Slicing → §3.3 Event Supervision/ESM → §4.2 机器人结果 → §4.4 视频结果 → §4.5 部署成本；需要复现配置就看 Appendix A，需要统计细节就看 Appendix B。
- **不值得精读的理由**：如果你只关心全新 VLA 架构、真实机器人全身控制、或无法获得完成事件标签的场景，读摘要和 §4.2/§4.4 的表格即可；方法的训练配方比架构更值得看。

---

[← Back to Theory](./README.md)

**论文链接**：https://arxiv.org/abs/2612.05789