# HWM-0：统一世界模型扩展机器人学习（HWM-0 Technical Report: Scaling Robot Learning through Unified World Modeling）

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-16
>
> **论文**：HWM-0 Technical Report: Scaling Robot Learning through Unified World Modeling
> **链接**: https://arxiv.org/abs/2612.24933
> **核心定位**：用统一世界模型把具身理解、未来视觉预测与共享任务空间动作预测联合训练，从超过 10 万小时的人类、机器人和仿真经验学习机器人策略。
>
> **证据版本与摘要差异**：本文依据提供的 `arXiv:2612.24933v1` HTML 全文（页面标注 15 Dec 2026，cs.RO）；来源记录未提供可独立核验的官方 PDF 文本，因此不把候选摘要当作 PDF 正文。候选摘要片段在 “A single checkpoint achieves competitiv” 处截断；全文摘要进一步称“单 checkpoint 在五个机器人 benchmark 上、无需 benchmark-specific post-training 达到 competitive performance”“在多个机器人 benchmark 上达到 leading performance”，并提到真实世界实验。本文只使用全文 HTML 的正文、表格和图注，不用截断摘要补写主张。

## ⚡ 快速判断（30 秒读完这段就够）

| 维度 | 判断 |
|---|---|
| 核心结论 | HWM-0 将 VLM 语义条件、视频未来流匹配和共享任务空间动作流匹配放入同一多分支模型；作者报告多 benchmark 成功率和人类第一视角数据扩展收益。 |
| 适合精读 | 做 VLA、world-action model、多源机器人数据训练、跨 embodiment 动作适配的人，重点看 §2.1–2.4、§3、§4.1.1–4.1.2。 |
| 可以跳过 | 只关心单机器人模仿学习或纯视频生成细节的人，可先看快速判断和评测表。 |
| 落地可行性 | 中：机制清晰，但给定文本未给出权重开放范围、推理延迟和完整复现实验细节。 |
| 主要风险 | 跨 embodiment 依赖共享动作对齐与目标域适配；评测混合了不同模型变体和设置，不能把汇总数字当作同一条件结果。 |

💡 **X-Ray 开场**：机器人示教慢且覆盖窄，人类视频虽多却没有机器人动作标签。HWM-0 的做法是同时学习“任务语义”“未来画面”和“任务空间动作”，让视频未来预测与动作预测相互约束。对 VLA 研究者而言，它的关键不是单独生成未来视频，而是让动作分支读取视频分支的预测特征，并用共享动作空间拼接人类、机器人和仿真数据。

📍 **研究全景时间线**

```text
[2026-12-15] arXiv:2612.24933v1 发布 HWM-0 技术报告
       → [本文] 统一世界模型 + 多源世界经验 + 交叉 embodiment 动作适配
       → [待验证] 真实机器人定量复现、延迟、跨域记忆窗口与开放范围
```

来源只确认了上述 v1 节点；更早工作的具体年份未在给定全文正文中完整给出，故不补写。

## 1. 核心架构/方法总览

### 1.1 系统组件对比

| 组件/模型 | 输入 | 输出 | 时序/频率 | 训练与推理差异 | 归属与边界 |
|---|---|---|---|---|---|
| 理解分支 VLM | 任务指令、当前视觉观察、文本提示 | 场景 grounding 的语义 hidden states；对象/空间/子任务/过程回答 | 当前观察；语言自回归 token | Stage 1 做具身 VLM SFT；Stage 3 冻结，作为语义条件 | HWM-0 的理解分支；基于 Qwen3.5 与 RynnBrain 1.1 具身预训练权重 |
| 视频分支 DiT | 视觉历史、语义条件、含噪未来视频 latent | 未来视频 latent 的 flow velocity | 用物理时间 `t_v` 做 RoPE；可容纳不同帧率与不规则采样 | Stage 2 在约 10 万小时交互视频上预训练；Stage 3 联合训练 | HWM-0 的视频分支；不是动作策略单独组件 |
| 动作分支 | 当前 proprioceptive state token、含噪动作 token、语义条件、视频中间特征 | 共享动作与原生动作的 flow velocity | 当前状态在 `t_a=0`；未来动作步 `t_a=1..H`；文中动作 token 为 48 个、30 Hz | 32-block transformer，hidden size 1,024；Stage 3 联合训练；可加 embodiment-specific 输入投影/输出头 | HWM-0 的动作分支；48 步是动作 chunk 设置，不是所有实验的记忆窗口 |
| 历史打包模块 | 过去与当前观察的因果视频自编码器 latent | 多分辨率历史 token 上下文 | 相对当前观察的物理时间 RoPE；压缩窗口池化 | 用 `P_1/P_2/P_4` 控制视觉 token 数；未来帧作为预测目标 | HWM-0 的历史条件世界预测机制；论文未给固定历史帧数或时间跨度 |
| HWM-E2E | 任务流程、当前观察、内部 VLM planner 选出的子任务指令 | 子任务指令 + 语义表示，条件化世界/动作预测 | 当前观察驱动子任务选择 | 将 Stage 1 的具身 VLM 联合训练为内部 planner | HWM-0 的规划集成变体；不能把它的结果自动归给基础检查点 |
| HWM-Agent | 外部 agent、视觉反馈、底层 HWM-0 策略 | 子任务指令、执行监控与重规划 | 外部 agent 监控；带来额外推理成本 | 不要求对底层策略做任务特定更新 | HWM-0 的外部 agent 组合方式；不等于单一 checkpoint |

**数据开放范围（按模型归属）**：给定文本描述 HWM-0 的统一 mid-training checkpoint、下游 adaptation 与 `HWM-E2E`/`HWM-Agent` 组合方式，但没有明确声明权重、代码或许可的开放范围；不能据正文中的链接推断已开源。`HWM-E2E` 是联合训练的内部 planner 组合，`HWM-Agent` 是外部 agent 组合，两者不应合并为同一个模型的记忆机制。

### 1.2 关键机制

- **语义条件**：理解分支把指令和观察编码为 scene-grounded 语义表示；视频和动作分支通过 cross-attention 读取选定 prompt 位置的 hidden states。Stage 3 中理解分支冻结。
- **非对称 world-action attention**：动作分支在选定层关注视频分支的中间特征，直接利用预测动态，无需解码 RGB；视频分支可只用视频训练，不必依赖动作标签。论文同时说明，在有动作标签的联合训练样本上，动作损失也可更新视频分支。
- **跨 embodiment 共享动作**：共享动作由 EEF 位姿与开合组成，每侧为 3D 位置、6D 旋转和 1 个 opening 标量，共 20 维。机器人原生控制通过 embodiment-specific encoder、输入投影和输出头保留，适用于关节目标、手指关节和移动底盘等接口。
- **历史条件世界预测**：当前单帧难以确定动态状态，因此编码过去与当前观察并做多分辨率 history packing。这里的历史帧是已观测上下文；未来视频 latent 和未来动作 token 才是预测目标。
- **模态对齐 RoPE**：视频 token 用空间坐标与物理时间三维 RoPE；动作 token 用离散动作步一维 RoPE。视频到动作注意力先把视频时间 `t_v` 换成动作步轴 `r_a·t_v`，避免不同时间单位和空间相位混淆。

⚡ **Eureka Moment**：让动作分支在去噪过程中“借用”视频分支对未来动态的中间预测，同时用共享任务空间把不同 embodiment 的动作放进同一学习框架；这是统一世界模型而非视频生成外挂的关键。

### 1.3 信息流/架构图

```text
任务指令 + 当前观察
        │
        ▼
理解分支 VLM（Stage 1 SFT；Stage 3 冻结）
        │ 语义 hidden states
        ├──────────────────────────────┐
        ▼                              ▼
视频分支 DiT                    动作分支 Transformer
历史视频 latent + 未来噪声 latent   当前 state token + 未来含噪动作 token
        │ 预测未来视频 latent velocity    │ 预测动作 flow velocity
        │                              │
        └── 非对称视频→动作注意力 ───────┘
              （动作读取视频中间预测特征）

历史帧：已观测上下文   未来视频/动作：预测目标   动作 chunk：不等于记忆窗口
```

## 2. 数学核心

📌 **Napkin Formula**：

```text
L = Σ_m λ_m · E[ w_m(τ_m) · ||û_m − u_m||²_{M_m} ],  m∈{v,a}
```

目标是让模型在给定语义条件与已观测历史下，分别预测未来视频 latent 和动作 chunk 的 flow velocity；缺失目标、无效控制维度和时间 padding 由 mask 排除。

### 2.1 视频流匹配目标

```text
Ỹ_v = (1 − τ_v)Y_v + τ_v ε_v
u_v = ε_v − Y_v
L_video = E[ ||û_v − u_v||²_{M_v} ]
```

变量说明：`Y_v` 是干净的未来视频 latent；`ε_v` 是高斯噪声；`τ_v` 是噪声水平；`M_v` 排除已观测条件帧与时间 padding。论文称对所有 `τ_v` 等权，并以 2.8 的 timestep shift 采样。

### 2.2 联合世界-动作目标

```text
Ỹ_m = (1 − τ_m)Y_m + τ_m ε_m
u_m = ε_m − Y_m
L = Σ_m λ_m · E[ w_m(τ_m) · ||û_m − u_m||²_{M_m} ]
```

`λ_m` 平衡视频与动作目标；`w_m(τ_m)` 加权噪声水平；`M_m` 屏蔽缺失目标、未激活控制维度和 temporal padding。动作样本有共享任务空间监督，机器人样本还可提供原生控制监督。

### 2.3 历史打包与动作空间对齐

```text
C_t = Concat[ P_1(Z_t^end), P_2(Z_t^near), P_4(Z_t^far) ]
P_s：kernel 与 stride 为 (s, 2s, 2s) 的可训练 3D 投影
```

```text
^{C_t}T_{E_k} = (^{W}T_{C_t})^{-1} · ^{W}T_{E_k}
z_k = f_s(x_k)
z_k^e = z_k + f_e(q_k^e)
```

式 `^{C_t}T_{E_k}` 把第 `k` 个动作目标步骤的 EEF 位姿表达在当前观察的相机坐标系中，整个动作 chunk 固定 `C_t`。`x_k` 是共享动作，`q_k^e` 是 embodiment `e` 的原生控制；单独输出头分别预测共享与原生动作。

### 2.4 时间轴与记忆边界

```text
均匀间隔 K 个采样帧：首末跨度 = (K − 1) × Δt
从当前参考 t 预测 t+1 至 t+H：终点距当前参考 = H × Δt
视频→动作时间映射：tilde_t_v = r_a · t_v，K_{v→a} = R^{1D}_{r_a t_v} K_v
```

直觉：动作查询与动作键在离散动作步轴上对齐，视频键先映射到同一动作步轴再参与注意力。**连续未来 chunk 的预测区间不是历史上下文，也不是记忆窗口**。

## 3. 带数字走一遍：玩具例子

以下为**假设数值**，仅用于验算公式，不是论文实验。

假设视频目标 `Y_v=1`、噪声 `ε_v=−1`、噪声水平 `τ_v=0.25`：

```text
Ỹ_v = (1 − 0.25)×1 + 0.25×(−1) = 0.5
u_v = (−1) − 1 = −2
若模型预测 û_v = −1.8，则平方误差 = (−1.8 − (−2))² = 0.04
```

再假设动作目标 `Y_a=0`、噪声 `ε_a=1`、`τ_a=0.5`：

```text
Ỹ_a = 0.5
u_a = 1
若模型预测 û_a = 0.7，则平方误差 = (0.7 − 1)² = 0.09
```

设 `λ_v=1`、`λ_a=2`、`w_v=w_a=1`、mask 全为 1：

```text
L = 1×0.04 + 2×0.09 = 0.22
```

时间换算例子：若动作控制率 `r_a=30 Hz`，视频时间戳 `t_v=0.1 s`，则 `tilde_t_v = 30×0.1 = 3` 个动作步，视频键在动作注意力中落在动作步轴第 3 步附近。若动作 chunk 有 `K=48` 个均匀未来动作 token、`Δt=1/30 s`，则首末 token 跨度为 `47/30 ≈ 1.567 s`；从当前参考预测 `t+1` 到 `t+48`，终点距当前为 `48/30 = 1.6 s`。这只能说明该动作 chunk 的预测区间，不能推出历史记忆窗口也是 48 步。

## 4. 工程视角

| 工程约束 | 论文可确认的内容 | 落地含义 |
|---|---|---|
| 动作块长度 | 动作分支输入为当前状态 token + 48 个含噪动作 token，每步 30 Hz | 控制接口需要处理约 1.6 s 的 chunk 终端跨度；不能把该设置外推到所有 benchmark 或记忆长度 |
| 模型规模 | 动作分支 32-block transformer、hidden size 1,024；视频分支基于因果视频 VAE 与 DiT | 训练/推理成本高；论文未报告吞吐、延迟或显存，不能量化服务能力 |
| 多 embodiment 适配 | 共享动作输出 + 原生动作输入投影/输出头；部署时用几何映射或学习 adapter | 新机器人需要目标域示教或适配；共享动作对齐质量是工程风险 |
| 历史上下文 | 多分辨率 history packing 控制视觉 token 数 | 需要按时间距离压缩历史；保存哪些帧、压缩窗口如何设置，给定文本未给完整参数 |
| 规划组合 | HWM-E2E 使用内部 VLM planner；HWM-Agent 使用外部 agent 监控与重规划 | 外部 agent 明确增加推理成本；不能把规划收益归为底层策略免费能力 |
| 标注流水线 | VLM 生成场景、子任务、关键帧标注；结构验证与独立 VLM 语义抽检 | 数据质量影响语义条件；抽检不是全量人工验证，仍有误差传播风险 |

## 5. 数据与评测

### 5.1 训练数据与阶段

Table 1 的物理交互数据总计约 `108,155.40` 小时、`5,683.1k` episodes、`16,306` tasks；人类第一视角视频约 `98,904.64` 小时、占多数，真实机器人约 `7,029.42` 小时，仿真约 `2,221.34` 小时。语义监督约 `119.83M` QA records 与 `26.84M` subtask spans。Table 1 统计的是唯一数据集规模，不是采样权重或多 epoch token 数；论文未在给定正文给出完整 epoch 次数。

预训练流程：Stage 1 做具身视觉语言 SFT；Stage 2 用约 10 万小时交互视频预训练视频分支；Stage 3 用 Stage 2 视频 checkpoint 初始化视频分支，再与动作分支联合 mid-training。Stage 3 训练混合包含人类视频、机器人示教、仿真和“selected robot benchmarks 的训练划分”；因此，“无需 benchmark-specific post-training”与训练混合中包含 benchmark 训练划分并不矛盾，但阅读结果时必须保留这一条件。

### 5.2 仿真评测

Figure 5 汇总八个仿真 benchmark，覆盖 general manipulation、generalization、robustness 和 dexterous manipulation；各面板量纲不同。RoboDojo 在 42 个任务、五类能力上按 3 个 seed 平均，Table 2 中 HWM-0 使用 **HWM-E2E**，得到平均 progress score `48.20`、terminal SR `40.89%`；Memory 类 SR `66.78%`。论文同时承认 HWM-0 在 Generalization 和 Precision 上仍落后领先策略。Mind2Act World 的 Table 3 在每策略 9,000 episodes、Clean/Random 等分设置下报告 HWM-0 overall score `17.92`、SR `17.26%`；Mind2Act 组合视图 SR 为 `9.73%`，作者称仍有较大提升空间。

口径提醒：摘要/贡献段称单 checkpoint 在五个 benchmark 上无需 benchmark-specific post-training 达到 competitive；正文又展示八个仿真 benchmark、十个 major benchmarks 的 broader evaluation，并涉及下游 adaptation 与 HWM-E2E。不能把这些不同设置合并成“同一检查点无条件领先”。

### 5.3 真实机器人设置

作者摘要和图 1 声称真实世界实验展示了 generalist manipulation、dexterous adaptation 与 agent-guided execution；但给定 HTML 文本未包含真实机器人实验的数值表、控制接口细节和完整设置，因此本文不将其纳入定量比较，也不能据此推断真实世界泛化幅度。

## 6. 能力与失败模式

**作者展示或声称的能力**：单 checkpoint 跨五个 benchmark 的竞争性表现；增加第一视角人类经验改善动作预测和闭环执行，且增益延伸到训练分布外的机器人观察与未见任务变体；指令跟随；通过共享动作适配不同 embodiment；通过 HWM-E2E 或 HWM-Agent 组合子任务。

**具体失败模式与限制**：

- RoboDojo 的 Generalization 与 Precision 仍不是最佳，说明统一世界模型并不自动解决所有精细控制与场景泛化。
- Mind2Act 的 Mind2Act 组合成功率仅 `9.73%`，说明“会推理”与“会执行”的组合仍弱。
- Stage 3 中含部分 benchmark 训练划分；跨 benchmark 比较需要核对训练集重叠与后训练条件。
- 人类动作监督依赖可靠手部轨迹、相机标定与一致性检查；标注依赖 VLM 生成和抽检，存在质量控制成本。
- HWM-Agent 需要额外推理和重规划；底层策略不自动获得长期记忆。
- 给定文本未报告推理延迟、失败恢复、长时任务统计和权重开放范围。

### 6.1 隐含假设

1. 共享 EEF 动作空间足以对齐人类手、机器人夹爪与灵巧手；局部坐标轴和 wrist-centered 原点统一后，剩余差异可由 adapter 吸收。
2. 历史打包能保留决定当前动态的关键信息；但论文未给统一的历史帧数与时间跨度。
3. 物理时间 RoPE 与动作步轴映射能正确处理视频和动作的时间单位差异；该假设依赖准确的时间戳与采样率。
4. 语义标注能稳定提供任务意图与对象 grounding；VLM 标注错误会进入条件表示。
5. benchmark 成功率在相同设置下可比；实际应分别看模型变体、checkpoint 和是否经过目标域 adaptation。

## 7. 与相关工作对比

| 方法/设置 | 论文中的角色与条件 | 可比较结果 | 不能据此推断 |
|---|---|---|---|
| HWM-0 / HWM-E2E（RoboDojo） | Table 2 明确使用 HWM-E2E，3 seeds 平均 | 平均 PS `48.20`、SR `40.89%`；Memory SR `66.78%` | 不能说是纯基础 checkpoint 的结果 |
| Era0（RoboDojo） | Table 2 对比策略 | 平均 PS `43.80`、SR `38.58%` | 论文未在给定正文展开其架构与训练数据，不能做机制归因 |
| GigaBrain-0.8-WAM-Preview（RoboDojo） | Table 2 对比策略 | 平均 PS `44.05`、SR `38.09%` | 不能把 HWM-0 的优势概括为所有类别均领先 |
| InternW0-Δ（Mind2Act World） | Table 3 中较强参考策略 | overall score `8.68`、SR `8.67%` | 设置与 HWM-0 相同表内口径，但不应外推其他 benchmark |
| HWM-0（Mind2Act World） | Table 3，9,000 episodes/策略，Clean/Random 等分 | overall score `17.92`、SR `17.26%`；组合视图 SR `9.73%` | 不能把总体领先理解为组合推理已解决 |
| HWM-0 + HWM-Agent | 外部 agent 负责规划、监控和重规划 | 作者仅作能力展示；给定文本无数值表 | 不能量化其相对 HWM-E2E 的收益或成本 |

**面试 Tip**：被问“HWM-0 和普通视频世界模型差在哪”，答：它把 VLM 语义条件、未来视频流匹配和共享任务空间动作流匹配联合起来，并让动作分支通过非对称注意力读取视频预测特征；48 步只是该动作分支的 chunk 设置，不是记忆窗口。

## 8. 精读建议

- **值得精读原文的人**：做 VLA 与世界模型联合训练的研究者；需要把人类视频、机器人示教和仿真混合训练的工程师；要评估跨 embodiment 动作 adapter 可行性的团队。
- **建议章节路径**：先读 §2.1–2.4 理解分支、历史打包、共享动作与 RoPE；再看 §3 的三阶段训练和 Table 1；最后读 §4.1.1–4.1.2 的 RoboDojo/Mind2Act 条件与结果。
- **不值得精读的理由**：如果只关心单机器人示教或纯视觉生成质量，且不关注动作表示和跨 embodiment 适配，读摘要与快速判断即可。

---
[← Back to Theory](./README.md)

**关键引用**：[HWM-0 Technical Report, arXiv:2612.24933v1](https://arxiv.org/abs/2612.24933)