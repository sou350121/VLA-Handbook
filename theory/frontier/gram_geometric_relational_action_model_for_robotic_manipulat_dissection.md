# 几何关系动作模型：GRAM 如何缓解视觉目标捷径 (GRAM: Geometric Relational Action Model for Robotic Manipulation)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-26
>
> **论文**: GRAM: Geometric Relational Action Model for Robotic Manipulation
> **链接**: https://arxiv.org/abs/2612.40603
> **核心定位**: 论文指出视觉目标条件 VLA 会学到“看预测视觉目标找捷径”的优化路径，导致几何信息用不起来；GRAM 把任务相关实体之间的几何关系显式建模并解码成 action proposals，再与 visual-goal 一起条件化 action expert。
>
> **证据版本说明**: 本笔记依据提供的 arXiv:2612.40603v1 HTML 全文（页面标示 24 Dec 2026）。候选摘要是截断片段，本文不以其补写；来源记录未给出“官方 PDF 与元数据摘要不一致”的已验证标记。若后续 PDF 正文与元数据摘要冲突，应以已验证身份的 PDF 正文为准。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|------|------|
| 核心结论 | 在 DIAL 式 visual-goal VLA 上，直接拼接几何特征收益有限；GRAM 通过 actor-target 关系 token 与 action proposal token，把几何变成更可直接用于动作生成的接口。 |
| 适合精读 | 做目标条件 VLA、3D-aware policy、空间泛化评测、仿真到真实人形操作的研究者与工程师。重点看 §3.2、§5.3、§C。 |
| 可以跳过 | 只关心纯语言规划、无几何/无视觉目标预测的 VLA，或只做固定桌面重复任务的人。 |
| 落地可行性 | 中。需要双目深度/pointmap、任务相关实体定位、辅助监督和额外推理开销；论文在仿真和 IRON 人形上有结果，但真实任务只覆盖高度相关三类设置。 |
| 主要风险 | 大位移外推仍低于 50%；依赖 stereo depth 与事件标注；几何监督与真实数据分布强相关；论文未给出可验证代码仓库或开放许可。 |

💡 **X-Ray 开场**：这篇论文问的是：为什么给 VLA 加了 3D 几何，它仍然不按几何行动？作者发现，预测未来视觉目标提供了一条更容易优化的捷径，动作专家主要依赖 visual goal，几何特征被边缘化。对 VLA 研究者而言，这意味着“多给几何输入”不等于“模型会用几何”，需要把几何组织成任务相关、可解码为动作锚点的结构。

📍 **研究全景时间线**（只列来源确认节点）

```
2024 RoboCasa / GR1 Tabletop 基础
  → 2025 GR00T N1、SpatialVLA、π0.5 等 VLA / 3D-aware 路线
  → 2026 DIAL：visual-goal latent world modeling 与 inverse dynamics
  → 2026 GRAM：显式 actor-target 几何关系 + action proposal ← 当前位置
     局限：大外推仍低，真实任务仅高度变化三类设置
```

## 1. 核心架构/方法总览 (Overview / Architecture)

### 1.1 系统对比概览 (System Component Comparison)

| 模块 | 输入 | 输出 | 时序/条件 | 训练与推理差异 |
|------|------|------|-----------|----------------|
| 几何感知 | 双目图像、相机内参 | pointmap `p_t`；用 FoundationStereo 估计深度后反投影 | 当前观测 `o_t` 的几何 | 训练与推理都需 stereo；论文称只用 stereo 做深度估计，后续视觉输入用右相机图像 |
| Actor branch | 本体状态 `s_t`（关节角、末端位姿等） | `z_actor`，`N_actor=8` 个 token | 当前手部几何 | MLP 生成 query，对几何 latent 做 cross attention |
| Target branch | LLM 中的可学习 target tokens、指令、观测 | `z_target`，`N_target=8` 个 token | 当前任务相关物体/放置目标 | LLM 语义关联后，以 target token 为 query 取几何特征 |
| Relation enumeration | 所有 target-actor token 对 | `z_rel`，`N_actor×N_target=64` 个 token（按默认设置） | 当前实体间关系 | 拼接特征差与 Hadamard 积，再经 MLP |
| Action proposal | `N_prop=4` 个可学习 proposal tokens、relation tokens | `z_prop` | 未来动作块的锚点，不是历史记忆 | cross attention 后与 goal/obs/target/actor/rel 拼接 |
| Action expert | 噪声 `ε`、状态 `s_t`、拼接条件 `z_t` | 动作块 `A_t=(a_{t+1},…,a_{t+H})` | 未来执行窗口 | flow matching；模拟 `H=16`，真实 `H=50` |
| 辅助监督 | 手位置、grasp/release 事件、GT action chunk | actor/target/relation/proposal 的坐标监督 | 训练时事件前后用 mask | 仅在训练中监督 token；推理时作为条件 |

### 1.2 关键机制 (Key Mechanism)

- **先区分“历史观测”与“未来预测”**：VLA 以当前观测 `o_t`、指令 `l`、状态 `s_t` 生成未来动作块 `A_t=(a_{t+1},…,a_{t+H})`。`z_goal` 是对未来视觉目标的 latent 预测；`A_t` 是未来执行窗口。二者都不是历史上下文或记忆窗口。
- **视觉目标捷径**：DIAL 式 inverse dynamics 从观测表示和 visual goal 学动作。作者假设：从预测视觉目标解码动作，比从 3D 输入抽取任务相关几何关系更容易优化，因此策略会依赖 2D 预测线索，即使拼接几何特征也继续忽视它。图 8 的替换实验支持这一诊断：对 DIAL w/ geom，替换 visual-goal 特征会显著改变动作/破坏成功率，替换几何特征影响很小。
- **把几何变成关系**：不是把 pointmap 特征直接塞给 action expert，而是先定位“手”（actor）和“指令相关物体/放置目标”（target），再枚举所有 actor-target 对，生成关系 token。
- **把关系解码成动作 proposal**：proposal token 查询 relation token，形成少量动作锚点；这些锚点与 visual goal、观测、target、actor、relation 一起条件化 action expert。作者称这能让策略同时利用 world modeling 与几何推理。
- **辅助监督贯穿各阶段**：actor 监督当前左右手位置；target 监督 grasp/release 位置；relation 监督“手到 grasp/release 的位移”；proposal 监督 action chunk 中手位置。论文表 3 显示，去掉关键 token 或全部辅助损失都会明显下降。

⚡ **Eureka Moment**：关键不在“给 VLA 更多几何”，而在“把几何重写成任务相关的 actor-target 关系，并在动作生成前解码成 action proposals”。

### 1.3 信息流/架构图 (Flow / Diagram)

```text
双目图像 ──FoundationStereo──> depth ──反投影──> pointmap p_t
                                                   │
                                                   ▼
                                           SelfAttn 几何 latent
                                             │           │
本体状态 s_t ──MLP(query)──cross-attn───────> z_actor    │
指令 + 观测 + target tokens ──LLM──> target_hat ──cross-attn──> z_target
                                             │           │
                                             └─枚举所有 target×actor 对─┐
                                                                        ▼
                                          z_rel(i,j)=MLP([target_i-actor_j, target_i⊙actor_j])
                                                                        │
可学习 proposal tokens ──cross-attn──────────────────────────────────────> z_prop
                                                                        │
visual-goal z_goal + z_obs + z_target + z_actor + z_rel + z_prop ──拼接──> z_t
                                                                        │
噪声 ε + 状态 s_t ───────────────────────────────> ActionExpert ──> A_t=(a_{t+1},…,a_{t+H})
```

## 2. 数学核心 (Math Core)

📌 **Napkin Formula**：

```text
关系 token = MLP([target − actor, target ⊙ actor])
动作块 = ActionExpert(ε, s_t | z_goal, z_obs, z_target, z_actor, z_rel, z_prop)
```

先给目标：让几何信息以“任务相关实体间关系”的形式进入动作生成，并用辅助坐标监督保证这些 token 真的编码几何。

```text
p_t = SelfAttn(pointmap_t)

z_actor = CrossAttn(q=MLP(s_t), k=p_t, v=p_t)

z_target = CrossAttn(q=target_hat, k=z_obs, v=p_t)

z_rel(i,j) = MLP([z_target_i - z_actor_j, z_target_i ⊙ z_actor_j])

z_prop = CrossAttn(q=z_prop_learnable, k=z_rel, v=z_rel)

z_t = [z_goal, z_obs, z_target, z_actor, z_rel, z_prop]

A_t = ActionExpert(ε, s_t | z_t)
```

总损失：

```text
L = λ_action · FlowMatching(A, A_hat)
  + λ_goal · L_goal
  + λ_aux · (L_actor + L_target + L_rel + L_prop)
```

> 符号与论文一致：`s_t` 为本体状态；`o_t` 为当前观测；`p_t` 为 pointmap；`z_goal` 为预测的视觉目标 latent；`z_obs` 为观测表示；`z_actor`、`z_target`、`z_rel`、`z_prop` 分别为 actor、target、relation、proposal token；`⊙` 为 Hadamard 积；`ε` 为 flow matching 初始噪声；`A_hat` 为 GT 动作块。默认设置：模拟 `N_actor=8`、`N_target=8`、`N_prop=4`；损失权重 `λ_action=0.5`、`λ_goal=0.5`、`λ_aux=0.1`。

变量与直觉：

| 符号/模块 | 作用 | 直觉 |
|-----------|------|------|
| `z_rel(i,j)` | 第 i 个 target 与第 j 个 actor 的关系 | 用差捕捉相对位置，用逐元素积捕捉交互；每个关系 token 都可被坐标监督 |
| `L_actor` | 匹配 actor token 到当前左右手位置 | 先匹配右手，再在剩余 token 中匹配左手；迫使 actor 表示“手在哪里” |
| `L_target` | 匹配 target token 到 grasp/release 位置 | `m_grasp`、`m_release` 在事件前为 1、事件后为 0，避免监督已发生事件 |
| `L_rel` | 监督手到 grasp/release 的位移 | 关系表示不只知道“物体在哪”，还知道“相对手要移动多少” |
| `L_prop` | 监督 proposal token 到手位置 | 把关系解码成未来动作锚点，供 action expert 使用 |

**时序提醒**：论文把 `A_t` 定义为从当前参考 `t` 预测 `t+1` 至 `t+H`。若时间步长为 `Δt`，终点距当前参考是 `H×Δt`，不是 `(H−1)×Δt`。若均匀取 `K` 个未来采样帧，首末跨度才是 `(K−1)×Δt`。因此不能把 `H=16` 或 `H=50` 直接当成历史上下文或记忆窗口。

## 3. 带数字走一遍：玩具例子 (Worked Example)

> 以下为**假设**的简化例子，用来验算关系监督与采样跨度；不是论文实验数据。

假设当前右手位置 `x_right=(0,0,0)`，grasp 目标 `x_grasp=(0.10,0,0.05)`，release 目标 `x_release=(0.20,0,0.16)`。则关系监督目标位移为：

```text
d_grasp   = x_grasp   - x_right = (0.10, 0, 0.05)
d_release = x_release - x_right = (0.20, 0, 0.16)
```

假设模型预测的关系坐标为 `d_hat_grasp=(0.12,0,0.04)`、`d_hat_release=(0.18,0,0.16)`。按三维 MSE：

```text
MSE_grasp   = [(0.12-0.10)^2 + (0-0)^2 + (0.04-0.05)^2] / 3
            = 0.0005 / 3 ≈ 0.0001667

MSE_release = [(0.18-0.20)^2 + (0-0)^2 + (0.16-0.16)^2] / 3
            = 0.0004 / 3 ≈ 0.0001333
```

若当前时刻在 grasp 前，按论文 mask 设定 `m_grasp=1`、`m_release=1`（二者各自在对应事件发生前为 1），则：

```text
L_rel ≈ 1×0.0001667 + 1×0.0001333 = 0.0003000
```

若已在 grasp 后、release 前，则 `m_grasp=0`、`m_release=1`，只监督 release 位移。这个例子说明：target/relation 监督是“事件前才监督对应目标”，不是永远同时监督。

再验算未来窗口：假设 `Δt=1`，`H=16`，从 `t` 预测 `t+1` 到 `t+16`，终点距当前为 `16×1=16`。若均匀取 `K=4` 个未来采样帧，首末跨度是 `(4−1)×1=3`。论文附录给出的具体 proposal 监督步为：模拟 16 步 chunk 的第 3、7、11、15 步；真实 50 步 chunk 的第 12、24、37、49 步。它们不能反过来当作历史记忆长度。

## 4. 工程视角 (Engineering View)

| 项目 | 论文数据/设置 | 工程含义 |
|------|---------------|----------|
| 模拟推理 | GRAM 约 316.4 ms/policy call；执行全部 16 个预测动作；均摊 19.8 ms/env step（表 A3） | 双目深度和几何分支增加单次调用延迟，但一次预测执行 16 步可摊薄成本 |
| 与 DIAL 对比 | DIAL 139.6 ms/call、8.7 ms/env step；GRAM 每 call 约多 177 ms、均摊多约 11 ms/env step | 额外成本主要来自 FoundationStereo 与几何分支；是否值得取决于空间泛化收益 |
| 其他基线 | FastWAM 32/10，374.5 ms/call、37.5 ms/env step；X-WAM 32/10，334.3 ms/call、33.4 ms/env step | “每 call 延迟”与“每环境步延迟”不可混用；预测/执行比例不同 |
| 模型规模 | GRAM 表 A3 记为 6.32B + 0.37B（含每次调用运行的冻结模块） | 部署需留出 stereo 深度模型与 pointmap 编码的显存/算力 |
| 真实机器人 | IRON 人形；状态 54 维；动作块 `H=50`，每动作 42 维；真实点图由 4 层、61M 参数编码器从零训练 | 真实设置与模拟的几何编码器不同；不能把模拟部署细节直接外推到真实 |
| 记忆边界 | GRAM 没有显式 recurrent memory；visual goal 是未来 latent，proposal 是未来动作锚点 | 不要把 action chunk、proposal 数量或 `H` 宣称为历史记忆窗口；论文未验证长时记忆 |

工程上最现实的约束是：**几何分支的收益必须覆盖 stereo 深度估计、pointmap 编码和额外 token 注意力的成本**。论文只在单张 H200 上报告 timing；没有给出不同硬件、不同控制频率或长时间闭环抖动数据，不能外推为通用实时性结论。

## 5. 数据与评测 (Data & Eval)

### 5.1 预训练与实现归属（逐模型区分）

| 模型/变体 | 预训练/初始化 | 几何与视觉目标 | 训练设置归属 |
|-----------|---------------|----------------|--------------|
| GR00T-Qwen3、π-Qwen3、FAST-Qwen3、OFT-Qwen3 | 用 StarVLA 从 Qwen3-VL-4B 训练，全部参数可训练 | 共享 VLM，动作头不同；未加 GRAM 式关系分支 | GR00T-Qwen3 用 flow-matching DiT；π-Qwen3 用 layer-wise flow-matching expert；FAST-Qwen3 自回归 FAST token；OFT-Qwen3 并行回归。GR00T/π/SpatialVLA 用 joint state；FAST/OFT 不用 |
| SpatialVLA-Qwen3 | 在 GR00T-Qwen3 上重实现 SpatialVLA 几何模块；使用 Qwen3-VL-4B（StarVLA），与使用 Qwen2.5-VL-3B 的 GRAM 不共享 VLM backbone | 仅与 GRAM 共享 FoundationStereo pointmap 这一几何输入；Ego3D 正弦位置编码，8 个频率，池化到 8×8 视觉 token 网格 | 与 GRAM 的对照只在相同几何输入（pointmap）层面成立，不等同于共享 backbone，也不等同于原始 SpatialVLA 全部设置 |
| GR00T N1.6 | 从 GR00T-N1.6-3B 检查点微调 | 官方 codebase；视觉编码器和 LLM 冻结，除顶部 4 层 LLM 外训练 projector 与 flow-matching action DiT | 模拟训练 30k iterations；测试 4 denoising steps；没有 GRAM 关系模块 |
| π0.5 | 从 π0.5 base 检查点微调；PaliGemma 2B + 300M action expert | 模拟遵循官方 recipe，无本体输入；真实把本体状态离散为语言 prompt token | 模拟 30k iterations、测试 10 flow-matching steps；真实 40k iterations；无 GRAM 关系模块 |
| FastWAM | 从 Wan2.2-TI2V-5B 训练 | 视频 DiT 与 1B action DiT 联合训练；测试只去噪动作，不生成未来视频 | 模拟 80k iterations；测试 10 steps；不使用 GRAM 几何关系 |
| X-WAM | 从 Wan2.2-TI2V-5B 训练，未用发布的 X-WAM 检查点 | 训练时 depth branch 回归模拟器 GT depth latent；测试只采样动作，不生成视频/深度 | 模拟 80k iterations；测试 10 steps；不是 GRAM 的 stereo pointmap 路线 |
| DIAL | 官方 codebase 与 recipe；与 GRAM 共享 Qwen2.5-VL-3B、visual-goal 预测和 action expert | visual-goal latent；模拟不加 GRAM 几何组件 | 模拟 80k iterations；真实采用两阶段训练；是 GRAM 的直接基线 |
| GRAM | 在 DIAL codebase 上实现，共享 Qwen2.5-VL-3B、visual-goal 和 action expert，差异在几何组件 | 模拟用 FoundationStereo pointmap（32 refinement iterations，第二视角偏移 6 cm），pointmap 由冻结 VLM 视觉编码器的可训练副本编码；真实用 4 层 61M 参数编码器 | 模拟 80k iterations、batch 256；真实同 DIAL 两阶段、优化器和 schedule；测试 4 denoising steps，执行全部 16 个动作（模拟） |

**开放范围**：提供文本未给出可验证代码仓库或数据开放许可；正文只有项目页占位文字，本笔记不补 URL。RoboCasa-Geom 是论文提出的 benchmark，但其发布/许可状态在提供文本中未说明。

### 5.2 仿真评测设置

- **RoboCasa GR1 Tabletop**：24 个任务，每任务 1,000 条训练轨迹；官方评测每任务 50 episodes；OOD 变体包括 unseen appearance（18 任务）、unseen combination（14 任务）、unseen object types（32 任务），均每任务 50 episodes。
- **RoboCasa-Geom**：在官方数据与 RoboCasa-Geom-Train 混合训练后评测；覆盖 24 个任务，经可行性检查保留 1,549 个 test cases（单轴 542/600、组合 719/768、关系 288/288）；每个 test case 10 episodes。注意“test case”是“一个任务在一个配置下”，不是一次 episode。
- **RoboCasa-Geom-Train**：每任务 1,000 条轨迹，200 条 nominal、200 条 X 位移、300 条 Y 位移、300 条 Z 位移；每次只沿单轴平移；`PnPWineToCabinetClose` 未增强。训练从未同时平移两轴，因此组合测试都是未见组合。
- **变化范围**：单轴 X 7 档、范围 `[-25,+10] cm`；Y 8 档、`[-5,+15] cm`；Z 10 档、`[-12,+8] cm`。组合测试 `Z×Y`、`Z×X`、`Y×X` 每任务 32 个配置。关系测试只对 18 个 Pick-and-Place 任务定义，物体与放置目标分别独立移动，排除全零后每任务 16 个配置。
- **插值与外推**：单轴配置按任务训练支撑集标注 interpolation/extrapolation；同一偏移对不同任务可能标签不同，因此不能把某个偏移全局称为外推。

### 5.3 真实机器人设置

- 平台：IRON 人形机器人；约 60k 条遥操作轨迹训练；每 test case 10 trials；测试时不针对测试设置再微调（π0.5 与 GR00T N1.6 仍从发布检查点微调，DIAL/GRAM 采用两阶段训练）。
- 训练表高：几乎全部在 90 cm 或 100 cm；另有 160 条在 87.5、97.5、107.5、112.5 cm，各 40 条。
- Task 1 绝对高度：测试 88、90、92、94、96 cm；只有 90 cm 在训练中出现，因此论文明确称其为 interpolation，不是 extrapolation。
- Task 2 关系高度：测试表高 94 cm（未见）；物体下垫 1 或 2 本书，或放置容器下垫 1、2、3 本书；160 条多高度轨迹中仅 15 条有书在物体下，没有书在容器下。
- Task 3 结构高度：表高 94 cm（未见）；指令指定货架层；多数 shelf 轨迹未指定层，仅约 4% shelf 轨迹指令点名层。

### 5.4 关键结果（论文表 1、表 2）

| 方法 | 官方 SR | Appearance | Combination | Object Types | Geom Z | Geom Z×Y | Geom Z×X | Rel-Y | Rel-X |
|------|---------|-------------|-------------|--------------|--------|----------|----------|-------|-------|
| DIAL | 70.2 | 73.4 | 77.9 | 50.3 | 58.0 | 47.4 | 50.1 | 74.7 | 69.9 |
| FastWAM | 73.3 | 68.0 | 75.0 | 55.7 | 60.4 | 51.6 | 44.9 | 69.4 | 66.9 |
| X-WAM | 71.0 | 66.0 | 72.3 | 51.9 | 61.6 | 51.0 | 50.6 | 71.7 | 68.2 |
| SpatialVLA-Qwen3 | 71.2 | 67.2 | 75.7 | 48.8 | 59.4 | 52.8 | 48.4 | 69.4 | 63.7 |
| GRAM | 77.0 | 75.8 | 82.1 | 53.2 | 71.1 | 62.2 | 61.1 | 77.1 | 73.4 |

> 以上为论文报告的成功率（%）。GRAM 在官方、Appearance、Combination 及 RoboCasa-Geom 八类中总体领先；但在 Object Types 为 53.2，低于 FastWAM 的 55.7，因此“所有 OOD 都最好”不成立。论文称在 Z、Z×Y、Z×X 上比第二名约高 10%，这是作者按表总结。

真实机器人平均成功率（每个 test case 10 trials）：

| 方法 | Task 1 绝对高度 Avg | Task 2 关系高度 Avg | Task 3 结构高度 Avg |
|------|---------------------|---------------------|---------------------|
| π0.5 | 36.0% | 28.0% | 45.0% |
| GR00T N1.6 | 28.0% | 14.0% | 10.0% |
| DIAL | 38.0% | 40.0% | 27.5% |
| GRAM | 66.0% | 78.0% | 50.0% |

> Task 3 的 Avg 对应表中“In Shelf / Correct Tier”多项合计；不能把“放进货架”与“放到指令指定层”混为同一指标。

### 5.5 消融与捷径分析

论文在 RoboCasa-Geom-Train 上训练 **20k iterations**，评测高度变化类别，表 3 报告 `Z=-10 cm` 位移下的成功率：

- DIAL：31.0%；DIAL w/ geom：35.5%；加 visual-goal dropout 0.5：55.0%；GRAM：69.0%。
- 结构消融是嵌套移除，不能读成单项独立贡献：仅去 proposal 为 65.0%；去 relation+proposal 为 62.0%；去 target+relation+proposal 为 35.5%；去 actor+relation+proposal 为 59.5%；去 visual goal+proposal 为 35.0%。
- 损失消融：去掉全部辅助损失降到 42.0%；单独去掉各项损失下降较温和。
- 图 8 的替换分析：对 DIAL w/ geom，替换 visual-goal 使动作变化大、闭环破坏明显；替换几何特征影响小。作者据此认为策略过度依赖 visual goal，几何输入被边缘化。

## 6. 能力与失败模式 (Capabilities & Failure Modes)

**能做什么（论文实测范围内）**

- 在 RoboCasa GR1 Tabletop 官方数据上，GRAM 报告 77.0% 成功率，高于 DIAL 70.2%；在 RoboCasa-Geom 的 Z、Z×Y、Z×X 等高度相关类别上提升明显。
- 显式建模 actor-target 关系后，表 3 的 (c) 行同时移除 Target token 以及 Relation、Proposal 组件时，成功率从 69.0% 降到 35.5%；这显示“任务相关实体定位/关系结构”是设计中的关键脆弱点，但不能把该降幅全部归因于仅去掉 target token 的单项效应。
- 真实 IRON 上，Task 2 关系高度平均 78.0%，高于 DIAL 40.0%；Task 3 结构高度 50.0%，高于 DIAL 27.5%，但作者也指出 π0.5 在该任务较强，可能受益于预训练指令跟随能力。

**不能做什么/失败模式**

- 空间泛化仍未解决：作者在 Limitations 明确说，RoboCasa-Geom 单轴、组合、关系平均仍在 60%–80%，最大偏移下低于 50%。
- Object Types OOD 不是最佳：GRAM 53.2，低于 FastWAM 55.7。
- 真实机器人只覆盖高度相关三类任务；不能据此宣称对移动操作、任意物体、长时任务或动态场景有效。
- 依赖 stereo 深度与 pointmap 质量；论文未报告遮挡、低纹理、深度噪声或相机标定误差下的敏感性。
- 依赖训练轨迹中可识别的 grasp/release 事件做辅助监督；真实部署若无事件标注，训练配方需要重新设计。
- Task 3 训练中指层指令仅约 4% shelf 轨迹，结构性语言-几何对应仍是数据瓶颈。
- 没有显式历史记忆模块；动作块是未来执行窗口，不能把 `H` 或 proposal 数量当作记忆长度。

### 6.1 隐含假设 (Hidden Assumptions)

- 双目相机可得且 FoundationStereo 的深度估计足够可靠；论文没有给出深度误差与最终成功率的分离分析。
- 任务相关实体可由 target token 语义匹配定位；若指令指代模糊、多物体同义或场景拥挤，匹配可能失效。
- Actor branch 用本体状态定位手；这对人形/双臂设置成立，但不自动适用于无本体状态或非手部末端。
- 辅助监督中的 grasp/release 事件可从训练轨迹识别；真实场景是否总能识别未验证。
- 关系 token 的默认数量 `N_actor=8`、`N_target=8` 足以覆盖左右手与多个目标；更多实体或更复杂关系未系统验证。
- 训练中的几何增强来自可控平移/重放，真实世界扰动分布可能不同。

## 7. 与相关工作对比 (Comparison)

| 方法/路线 | 关注点 | 几何/视觉目标机制 | 训练与数据归属 | 适用场景与边界 |
|-----------|--------|-------------------|----------------|----------------|
| GR00T N1.6 | 通用人形 VLA | 官方 flow-matching action DiT；没有 GRAM 式 actor-target 关系 | 从官方 checkpoint 微调；模拟 30k iterations；真实 40k iterations | 强基线，但论文表中高度/关系设置较弱 |
| π0.5 | 开放世界 VLA | PaliGemma + action expert；本体状态在真实设置离散进 prompt；无关系 token | 从 base 检查点微调；模拟 30k、真实 40k iterations | 真实 Task 3 较强，作者归因于预训练指令跟随；不代表几何关系建模 |
| SpatialVLA-Qwen3 | 3D 空间表示 VLA | 在 GR00T-Qwen3 上重实现几何模块；与 GRAM 同 pointmap 输入；无显式关系/proposal | Qwen3-VL-4B；StarVLA；模拟 80k iterations | 说明“同几何输入但不同结构”的差异；不是 GRAM 等价替代 |
| DIAL | visual-goal latent world modeling | 用预测 visual goal 条件化 inverse dynamics；GRAM 的直接基线 | Qwen2.5-VL-3B；模拟 80k iterations；真实两阶段训练 | 捷径诊断的主要对象；加几何特征收益有限 |
| FastWAM / X-WAM | world action models | 视频/动作联合建模；X-WAM 训练时用 GT depth 辅助，但测试不生成深度 | FastWAM 从 Wan2.2；X-WAM 无发布检查点；按官方 codebase 训练 | 作为强基线；论文中 Object Types 上 FastWAM 高于 GRAM；不能把二者机制合并 |
| GRAM | 几何关系 + action proposal | actor-target 关系枚举、proposal 解码、auxiliary token supervision | 在 DIAL 上增加几何组件；模拟 80k iterations；真实同 DIAL 两阶段 | 在高度与关系变化上强，但大外推仍弱、依赖 stereo 与事件监督 |

**面试 Tip**：被问“GRAM 不就是给 DIAL 加 3D 吗？”可以答：不是。论文的核心诊断是 DIAL 会绕开直接拼接的几何特征；GRAM 的关键是把几何拆成任务相关 actor-target 关系，再解码成 action proposals，并用坐标监督强迫这些 token 承载几何，从而改变优化路径。但也要补一句：它仍依赖双目深度与事件标注，大外推尚未解决。

## 8. 精读建议 (Reading Guide)

- **值得精读原文的人**：做目标条件 VLA 的研究者，尤其关心 visual-goal shortcut 与 3D 信息利用效率的人；要做人形机器人空间泛化评测的工程师；要评估 stereo depth + 关系 token 是否值得部署成本的系统设计者。
- **建议章节路径**：先读 §3.2 与图 2，理解 actor/target/relation/proposal 的信息流；再看 §5.3 与图 8，确认捷径诊断；然后读 §4、§C 与表 A2–A6，判断 RoboCasa-Geom 的配置与可行性过滤；最后看 §5.1、§B.1/B.2，核对各基线预训练与训练 iterations。可跳 §2 相关工作中的早期 3D 视觉综述，除非要补背景。
- **不值得精读的理由**：如果你不做机器人学习、不关心 3D 几何或目标条件控制，读摘要与 §1.2 即可；如果你只需要一个固定桌面任务的模仿学习基线，GRAM 的额外几何分支和评测复杂度可能不划算。

---

[← Back to Theory](./README.md)

**关键引用**：论文链接：https://arxiv.org/abs/2612.40603 。提供文本中的项目页仅为占位，未给出可验证 URL；不补写代码仓库或额外链接。