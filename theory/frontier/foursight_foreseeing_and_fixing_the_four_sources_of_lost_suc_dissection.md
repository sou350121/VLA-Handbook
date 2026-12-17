# FourSight：在训练前预判并修复模仿策略的四类失成功率 (FourSight: Foreseeing and Fixing the Four Sources of Lost Success in Imitation Policies)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-17
>
> **论文**: FourSight: Foreseeing and Fixing the Four Sources of Lost Success in Imitation Policies
> **链接**: https://arxiv.org/abs/2612.25992
> **核心定位**: 把生成式模仿策略的失成功率拆成 Bias、Seed、Noise、Rollout 四个可测来源，用同一套 advantage-weighted MLE 把“还能捞回的成功率”训练回一个单网络；相对 StED、Golden Ticket 等在匹配 simulation budget 下提升，但不是等 GPU 算力比较。

> 版本说明：本文依据来源记录中的 arXiv:2612.25992v1 HTML 全文正文（2026-12-16）写作。候选元数据摘要片段在 “We split lost succes” 处截断，与全文摘要已显示部分一致；我不以该片段补写正文，也不把未核验的 PDF 当作额外证据。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|------|------|
| 核心结论 | 失成功率可被操作性地分成四类，并在训练前用 simulator fork 测量每类的 held-out headroom；FourSight 按测得余量分配候选生成与训练预算，最后仍部署一个单网络。 |
| 适合精读 | 做扩散/流匹配策略后训练、DAgger 专家查询、best-of-N/噪声选择、VLA 自改进的人；重点看 §3、§4.4、§5.3 与附录 A/B。 |
| 可以跳过 | 只关心大规模预训练、真实机器人部署或通用 VLA 架构的人；这篇是仿真中的策略改进诊断框架。 |
| 落地可行性 | 中：部署端是单网络单次推理，但训练依赖可重置/可 fork 的模拟器、多个 training seeds，有时还需要专家 takeover。 |
| 主要风险 | “same budget”指相同 simulation budget，不是相同 GPU time；跨基准的定量预测较弱，LIBERO-90 同预算对 Golden Ticket 不显著。 |

💡 **X-Ray 开场**
这篇论文先问：一个模仿策略到底在哪一步丢掉了本来能成功的 episode？它发现，同一条扩散策略换一组推理噪声就能翻转 43% 的 episode 结果；同一批数据只换初始化也会落入不同 basin；而 action chunk 的 advantage 高度局部，必须在线重测。对 VLA 研究者而言，关键不是再加一种 RL loss，而是先测量“哪类干预还有多少可回收余量”，再把有限预算花在最有 headroom 的来源上。

📍 **研究全景时间线**

```
2023  Diffusion Policy 等生成式模仿策略成为默认路线
      ↓
2026  Golden Ticket、StED、ADAPT 等近邻/并发工作探索噪声 ticket、sibling chunks、偏好学习
      ↓
2026  FourSight（本文）← 当前位置
      贡献：先做四源 headroom 诊断，再用一个 objective 和 gate 训练回单网络
      局限：依赖 simulator fork；跨基准定量预测弱；真实机器人未验证
```

## 1. 核心架构/方法总览

### 1.1 系统对比概览

论文的“四来源”不是四个独立模块，而是四类候选生成器与同一套评分、加权、门控流程的组合。来源：[论文 §2.2–§3.4](https://arxiv.org/html/2612.25992)。

| 模块 | 输入 | 输出 | 频率/时序 | 训练/推理差异 |
|------|------|------|-----------|----------------|
| 状态采样与 fork | student 自己 episode 的决策点 | 可回放的模拟器状态 | 每轮、每 episode 取一个或少数点；默认测 1,500 个状态 | 仅训练/诊断使用；部署不用 |
| Headroom 测量 | 每个状态下的候选组与 student continuation | held-out 选择增益 h_X | 每轮；候选默认 2 条 continuation，一条选择、一条评分 | 仅测量 |
| Recover（Bias） | 所有 sibling 都失败的状态 | 专家 takeover 到 episode 结束 | 每轮；专家调用按预算与风险×救援率分配 | 训练时加入 expert-label pool |
| Reconcile（Seed） | 其他 training seeds 的 chunk、step-averaged ensemble chunk | 候选 chunk 与 ensemble teacher 标签 | 每轮；共享初始噪声 | 训练用；部署仍单网络 |
| Reweigh（Noise） | 同一模型的不同初始噪声：per-step 或 per-episode ticket | 候选 chunk 或整条 episode 的 success | per decision 或 per episode；ticket 可在部署前搜索 | 训练用；ticket 搜索改部署策略，不改网络 |
| Reroll（Rollout） | 同一 start、同一采样流程的 G 次重跑 | 组内 success 方差 | 每轮；仅训练用 | 不能部署时选择“运气” |
| 训练目标 | student 自己状态上的 (s,a)、Â、anchor | 更新后的 student | 每轮；最多 3 轮 | 单 objective，多样化候选 |
| Gate | full update、leave-one-out、zero-sum、pruned 候选 | 接受的 π_{t+1} 或拒绝本轮 | 每轮在 development starts 上选 | 最终配置通常只评测一次 held-out；Tool Hang 例外评测两次后按 episode 平均（§2.3、§5.1） |

> 时序口径提醒：本文没有“未来帧预测”头。观测是策略输入，动作 chunk 是未来动作序列，不是历史帧上下文，也不是记忆窗口。论文未报告观测帧堆叠长度，因此不能从 action chunk 推出帧采样跨度。若另做均匀帧采样，K 个历史帧首末跨度是 `(K-1)×Δt`；若从当前参考 t 预测 t+1 至 t+H，终点距 t 是 `H×Δt`。这是通用口径，不是本文的记忆窗口。

### 1.2 关键机制

- **先测再训**：在 student 自己访问的状态上 fork，比较“同一状态下不同候选”的 held-out 成功率，而不是训练一个跨策略 value function。
- **嵌套候选集**：`C_N(s) ⊂ C_S(s) ⊂ C_E(s)`。先看 student 自己的噪声候选，再加入其他 training seeds，最后加入专家 takeover。四来源按成本递增排列，是操作性边际诊断，不是唯一因果归因。
- **Noise 与 Rollout 要分开**：per-step/per-episode noise 是可复现、可在部署时固定的 ticket；Rollout 是同一采样流程重跑的组内方差，不能部署时选择。
- **Probe 判断 anchor**：step-averaged ensemble 若整体优于 student（Δ_probe 为正且区间排除 0），就作为 teacher 给 student 状态打标签；若 ensemble 整体不如 student，zero-sum 只作为每轮 gate 的候选之一（以 student 为 reference），不是默认项，是否采用依任务与验证结果而定；论文在 peg insertion（官方与 1 mm）的四个隔离案例中三次降低、一次提高（提高 4.4 点）。
- **预算按 headroom/成本分配**：每轮用 leave-one-out 检查每个 generator 的实际边际贡献，贡献为负的 generator 下一轮不再分预算；gate 只在 development starts 上接受不回归的更新。
- **部署保持单网络**：所有候选、ensemble 和专家标签都训练回一个 student；最终仍是 single-pass inference。episode-level ticket 搜索是部署策略选择，不是增加网络。

⚡ **Eureka Moment**：不要先问“用哪种 RL/蒸馏 loss”，而要先测“在当前 student 的状态上，哪类候选还能把成功率捞回来、每单位成本捞回多少”；然后才决定生成哪种候选、给多少权重。

### 1.3 信息流/架构图

```text
student π_t 的 episode
        │
        ▼
在决策点 fork 模拟器，保存 student 自己访问的状态
        │
        ├─ Recover: 所有 sibling 失败 → 专家 takeover 到结束
        ├─ Reconcile: 其他 seeds / step-averaged ensemble chunks
        ├─ Reweigh: 同模型不同 noise（per-step 或 per-episode ticket）
        └─ Reroll: 同 start、同采样流程重跑 G 次
        │
        ▼
用当前 student 继续到 episode 结束，得到 q̂(a;s)
        │
        ├─ 计算 held-out headroom h_g 与 probe Δ_probe
        ├─ 按 Ĝ_g = κ_g h_g 与成本 c_g 分预算
        └─ 生成 D_g 与 expert-label pool
        │
        ▼
训练一个 objective：
  advantage-weighted MLE on student 自己状态 + anchor
  以及 leave-one-out / zero-sum / pruned 候选
        │
        ▼
development-set gate：接受 π_{t+1}，否则拒绝本轮
        │
        ▼
停止：无 headroom 区间排除 0 / 预算耗尽 / 最多 3 轮
        │
        ▼
最终 student：单网络、单次推理；必要时搜索并固定 episode ticket
```

## 2. 数学核心

📌 **Napkin Formula**：

```text
先测 h_X = 在候选集 C_X 中“会选择”比“平均候选”多出的成功率；
再用 Â 加权的似然，把这个选择增益写回一个 student 网络。
```

### 2.1 Headroom：四来源的可回收余量

```text
h_X(s) = E[q(â_X(s); s)] - q̄(s)

â_X(s) ∈ C_X(s)
C_N(s) ⊂ C_S(s) ⊂ C_E(s)
```

| 符号 | 含义 |
|------|------|
| `s` | student 自己 episode 中的状态 |
| `q(a;s)` | 执行候选 chunk `a` 后，由当前 student 继续到结束的成功概率 |
| `C_N(s)` | 同一 student 的 K 个初始噪声产生的 chunk |
| `C_S(s)` | 在 `C_N` 上加入其他 training seeds 的 chunk |
| `C_E(s)` | 在 `C_S` 上加入专家 takeover |
| `â_X(s)` | 在一半 continuation 上选出、在另一半上评分的候选 |
| `q̄(s)` | student 自己候选的平均成功率 |

四来源读法：

```text
Noise   = h_N
Seed    = h_S - h_N
Bias    = h_E - h_S
Rollout = 同一 start 重跑 G 次的组内 success 方差（不是 gain）
```

Rollout 的方差近似：

```text
Var_hat = mean_s [ p̂_s(1-p̂_s) · G/(G-1) ]
```

Noise 与 Rollout 的差别是：ticket 的差异可复现、可在部署时固定；reroll 的差异只是“运气”，不能选择。论文也明确说 Rollout 是 variance，不是 headroom，因此需要 `κ_Roll` 把它换算成预测增益，且这个换算只靠 leave-one-out 缓慢校准。

### 2.2 候选 Advantage 与训练目标

```text
Â(a;s) = q̂(a;s) - (1/|G_g(s)|) ∑_{a'∈G_g(s)} q̂(a';s)
```

```text
J_t(θ) = ∑_g α_g E_{D_g}[ max(Â,0) · log π_θ(a|s) ]
         + λ E_{D_E}[ log π_θ(a|s) ]
```

| 符号 | 含义 |
|------|------|
| `G_g(s)` | generator `g` 在状态 `s` 生成的候选组 |
| `q̂(a;s)` | 用当前 student 做真实 continuation 得到的 Monte-Carlo 成功率 |
| `D_g` | 第 t 轮由 generator `g` 购买的状态–候选对 |
| `D_E` | expert-label pool： demonstrations、历史成功 takeover、衰减的 student 正候选 |
| `α_g` | 各 generator 的训练权重；预算阶段由 Ĝ_g 决定 |
| `λ` | anchor 项权重；默认每个 batch 一半给 anchor |
| `log π_θ` | 对扩散/流策略替换为负 denoising loss |

**直觉**：减去组均值，是为了去掉“这个状态本身好不好”，只保留“这个候选相对同组替代品好不好”。权重 `max(Â,0)` 是截断线性权重：不设温度，候选低于组均值就没有正权重；它属于 reward-/advantage-weighted regression 家族，但不是某个固定 χ² trust region 的精确解。论文附录 A 说明，固定半径的 trust region 会得到 `ρ_i(A_i - τ)_+`，只有特定半径才对应 `τ=0`；而 Eq.3 还不按状态归一化，因此 advantage spread 大的组会得到更多总权重。

### 2.3 零和变体与 ensemble probe

当候选整体不比 student 好时，直接把 student 拉向候选混合可能伤害强基座。论文给出一个条件使用的 zero-sum 变体：

```text
L_zs = -∑_i q*_i log softmax_i( -β [ℓ_θ(a_i) - ℓ_πt(a_i)] )

q*_i ∝ max(Â_i, 0)
```

在 `θ=π_t` 处，其梯度等价于把组内归一化权重中心化：提高 `q*_i > 1/K` 的候选似然，降低其余候选；一阶项中“等权自训练”成分消失。它不是默认项，只作为 gate 的候选之一。

Ensemble probe 则用 step-averaged denoising 更新判断 seed ensemble 是否整体更好：

```text
x_{k-1} = Φ( x_k, (1/M) ∑_m ε_θm(x_k, k, o) )
```

若 `Δ_probe` 的区间整体为正并排除 0（例如下界 > 0），ensemble 作为 teacher 给 student 状态打标签；若仅在负侧排除 0，则不能把 ensemble 当 teacher。这相当于一次以 ensemble 为 labeller 的 DAgger 轮次，但最终仍训练回单网络。

### 2.4 预算分配与校准

```text
Ĝ_g = κ_g h_g
share_g ∝ Ĝ_g / c_g
α_g ∝ Ĝ_g

m_g = dev(U) - dev(U \ g)
κ_g ← κ_g · clip(m_g / Ĝ_g, 1/4, 4)
```

其中 `c_g` 是该 generator 每单位数据消耗的 simulator steps；`U \ g` 是去掉 generator `g` 后重新训练的同预算变体。若 `m_g ≤ 0`，下一轮该 generator 不再分预算。这个设计的关键是：它衡量的是“在真实剂量下的边际贡献”，能抵消所有 arm 共有的漂移，例如 anchor 漂移。

## 3. 带数字走一遍：玩具例子

> **以下为假设玩具例子，不是论文实验数据。** 目的是验算 held-out headroom 与 advantage 权重。

假设一个状态 `s` 只有两个候选 A、B，真实 continuation 成功率都为 0.5。我们用两条 continuation 做“一半选择、一半评分”：

```text
选择半：A 成功 1 次，B 成功 0 次  → 选择 A
评分半：A 成功 0 次，B 成功 1 次
```

验算：

```text
组均值 q̄ = (0 + 1)/2 = 0.5
held-out 选择得分 = A 在评分半的得分 = 0
h_held-out = 0 - 0.5 = -0.5
```

如果在同一半上既选择又评分：

```text
in-sample 选择得分 = 1
h_in-sample = 1 - 0.5 = +0.5
```

同一个候选选择，held-out 与 in-sample 相差 1.0 分；这正是论文强调的“不要用同一批 continuation 既选又评”，否则会把 continuation luck 误当成 chunk quality，并高估 headroom。

再看优势加权。假设另一个状态上估计：

```text
q̂(A) = 0.8，q̂(B) = 0.2
组均值 = 0.5
Â(A) = +0.3，Â(B) = -0.3
max(Â,0) → (0.3, 0)
```

若按组内归一化，权重为 `(1, 0)`；但 Eq.3 不按状态归一化，因此该状态对总目标贡献的总权重是 `0.3`，不是 1。若使用 zero-sum 的 `q*`，则 `q*` 归一化为 `(1,0)`，但损失写成相对冻结参考的 softmax 形式。这个差别说明：`max(Â,0)` 不是“固定半径 trust region 的解”，而是一个阈值固定在组均值处的截断线性成员。

## 4. 工程视角

### 4.1 成本结构

- **最大成本是 fork 与 continuation，不是网络推理**。每个状态需要候选组、每条候选需要 2–4 条 continuation；默认 headroom 测量用 1,500 个状态，episode-level 组用 `300 starts × 8 tickets`。工程上应把模拟器 fork 做成可批量、可回放、可缓存的服务。
- **精确回放是前提**。MuJoCo 类环境恢复状态可精确重放；ManiSkill3 CPU physics 写回 state dict 会丢 contact cache，论文改为重建场景并回放 action prefix；GPU physics 有残余误差：peg insertion 在抓取阶段恢复使回放成功率下降 6.6 点，但 headroom 只移 0.3 点，仍在区间内。
- **训练成本被额外 seeds 放大**。在 ManiSkill3 上，计入额外 training seeds 后，FourSight 同 simulation budget 的 GPU time 是基线的 2.2–2.3 倍；但论文称仍低于基线 4 倍预算运行的 GPU time。部署端仍是单网络单次推理，延迟不随候选数增加。
- **专家调用是稀缺资源**。专家 takeover 到 episode 结束，一次调用一次 takeover；论文在官方 PegInsertionSide 用 1,130 次调用达到 84.4%，而 full DAgger 用 10,000 次达到 70.9%。但专家状态选择仍不稳定：官方 PegInsertionSide 主任务在 255 次调用时比随机选择低 3.6 点；1 mm 变体的 risk×rescue 排序不如 ThriftyDAgger-style；StackCube 上单独 ranking 比 FourSight 更早达到 90% 标记（116 对 181 次调用）。论文自己称这是“最不成熟的部分”。
- **Reroll 不能部署选择**。它只提供整条 episode 的组内方差，优势被赋给整条 episode，用于训练；它不告诉你是哪个决策重要。Noise ticket 不同，因为 ticket 可以在 development starts 上搜索后固定到测试时，改变的是部署策略，不是网络。

### 4.2 控制频率与记忆边界

论文的动作执行单位是 action chunk：策略在决策点发出一个 chunk，执行其中一部分后再次采样。论文没有报告“历史帧堆叠长度”或“未来帧预测区间”，也没有显式记忆模块；因此不能把 chunk 长度写成所有实验共有的记忆窗口。不同实验的动作 chunk 长度、控制频率和观测堆叠并未在正文中统一给出，工程落地时应逐任务确认，而不是从本文推断一个全局值。

## 5. 数据与评测

### 5.1 预训练/起点、仿真评测、真实机器人分开看

| 任务/基准 | 起点与数据 | 训练/微调 | 观测/输出/记忆 | 仿真评测设置 |
|-----------|------------|-----------|----------------|--------------|
| Transport、Tool Hang（RoboMimic） | 发布的低维 Diffusion Policy checkpoint；Transport 用 multi-human 数据，Tool Hang 用 proficient-human 数据 | Transport 的 reported cell 为无 demonstration anchor 的 weighted seed groups；Tool Hang 的 reported cell 使用同源 demonstrations 作为 anchor，并采用以 student 为 reference 的 zero-sum 变体（Table 1 注、§3.4） | 低维观测；输出 action chunk；论文未报告显式记忆模块 | 仿真；1,000 held-out starts；same simulation budget |
| Three Piece Assembly D2（robosuite/MimicGen） | 图像 Diffusion Policy，在 MimicGen D2 数据上训练；5 个 seeds | Reconcile 两轮 DAgger，50% demonstration share | 图像观测；输出 action chunk；未报告显式记忆 | 仿真；1,000 held-out starts；same budget 2.21M simulator steps |
| PegInsertionSide、StackCube（ManiSkill3） | 官方 diffusion-policy baseline，state 观测，100 demonstrations；各 5 seeds | 从同一基座继续训练；Peg 从 5 seeds 中 development 最佳者起步，基线也用同一 seed | state 观测；输出 action chunk；未报告显式记忆 | 仿真；1,000 held-out starts；same budget 38.0M/10.6M steps；4 倍预算 152M/42.5M |
| LIBERO-90 的 14 个任务 | 发布的 π_{0.5} LIBERO checkpoint；按任务 per-task LoRA 微调 | episode-level noise groups（8 tickets/start）训练，最终可再搜索 ticket | VLA；输出动作；论文未报告额外记忆模块 | 仿真；每任务 100 test starts；same budget 每任务 800 episodes（100 training starts × 8 tickets） |
| Peg insertion 间隙实验（12/3/1/0.5 mm） | closed-loop privileged expert；每个间隙 1,000 条专家 demonstrations；5 seeds | 用于诊断与专家调用研究 | CPU physics；重建场景+前缀回放 | 仿真；每行 300 个状态；held-out 1,000 starts |

- **预训练/起点**：Transport/Tool Hang 与 π_{0.5} 使用发布 checkpoint；ManiSkill 使用官方 diffusion-policy baseline；MimicGen 使用图像 diffusion policy。论文正文未给出 FourSight 的代码仓库链接，因此不能据此判断其代码开放范围；这里只记录起点权重与数据来源。
- **仿真评测**：所有报告结果都在仿真中，没有真实机器人实验。评测使用固定 held-out initial conditions：每任务 1,000 个（LIBERO 为 14×100）；bootstrap 对 initial conditions 重采样 10,000 次，报告 90% 区间。最终配置通常只评测一次；Tool Hang 评测两次后按 episode 平均。多 seed arm 在配对前按 episode 平均。
- **真实机器人设置**：论文没有真实机器人结果。作者在 limitations 中明确指出，所有测量依赖 simulator fork；在真实机器人上获得同样标签需要可重置场景或 learned simulator，而 §5.2 显示 learned consequence model 在 contact-rich 阶段还不够准确。

### 5.2 有条件的主结果

- **主表条件**：Table 1 的所有方法从同一 base policy 起步，使用相同 simulation budget；这不是相同 GPU time。FourSight 在 5 个任务上同预算领先最强已发表基线 +5.4 至 +10.9 点；在 LIBERO-90 上对 Golden Ticket 为 +1.5，区间 [-0.9, +3.9] 包含 0，作者明确说这不能算清晰胜出。大预算下 LIBERO +4.1 [+1.7, +6.6]，但很大一部分来自 task 77 的 +37 点；去掉 task 77 后只剩 +1.6。
- **预算放大**：PegInsertionSide 在 4 倍预算下达到 51.7%，对最强基线 +24.2；StackCube 从 +5.4 到 +6.2。作者解释 peg 的第二轮重新测量 seed headroom 后继续花在 seed siblings 上。
- **主表不是统一循环**：Table 1 的单元格是在循环统一之前产生的特例，包括 weighted seed/noise groups、重新搜索 ticket、由 positive probe 选择的 ensemble relabelling、Transport 无 demonstration anchor、LIBERO episode-level noise groups 等。Table 3 的专家循环也使用较早的 gate，其候选只有 full update 与是否带 zero-sum，不能自动关掉某个 generator。
- **专家调用实验**：Table 3 在相同专家调用数下比较。PegInsertionSide 从 28.2% 到 84.4%，用 1,130 次 takeover；同调用数 ThriftyDAgger-style 66.7%，random 72.6%，full DAgger 10,000 次 70.9%。StackCube 上所有专家查询方法都约 96%，FourSight 与 ThriftyDAgger-style 的差为 -0.3，区间包含 0。
- **单 generator 条件**：Table 2 显示，matching rung 的 headroom 大时训练该 generator 可增益 10–17 点；headroom 近零时不增益或伤害。最干净的对照是 peg clearance 从 3 mm 放到 12 mm：noise headroom 从 2.73 降到 0.17，noise-sibling 训练增益从 +16.7 变成 -8.3。但 Rollout 还没有 held-out 单 generator 单元格；其 round-0 leave-one-out 边际贡献为 +2.0 [-0.6, +4.5]，不显著。

## 6. 能力与失败模式

### 6.1 能做什么

- **训练前判断哪类干预值得做**：在 student 自己状态上测 held-out headroom，比训练一个跨策略 value function 更贴近当前策略；论文报告当 matching rung headroom 近零时，该 rung 在单元格中从未产生增益。
- **在强基座上避免回归**：Tool Hang 上所有基线都低于 base；FourSight 用 student anchor 的 zero-sum 变体得到 +5.0 [+2.4, +7.6]。ADAPT 的 Table 1 脚注值为 43.8%，比 base 49.0% 低 5.2 点、比 FourSight 54.0% 低 10.2 点；正文另有“比 base 低 11.0 点”的表述，与表注不一致，故不把 11 点当表格结论。Gate 只在 development starts 上接受不差于当前 student 的更新。
- **把多 seed/多噪声/专家标签蒸馏回单网络**：Three Piece Assembly 上单 student 58.6%，五 seed ensemble 58.4%，差 +0.2 [-2.2, +2.5]；推理成本从五次降到一次。
- **减少专家调用**：在 peg insertion 上，专家只问“所有 sibling 都失败”的状态，1,130 次调用超过 full DAgger 的 10,000 次；但作者也承认状态选择并不稳定。

### 6.2 不能做什么/失败模式

- **不能把 headroom 当作跨基准的定量预测器**。作者报告：跨基准的 noise headroom 与增益 rank correlation 主要由 peg insertion 驱动，去掉 peg 就消失；预注册的 35 个预测中 9 个正确、9 个部分正确、17 个错误。它能可靠判断“这一 rung 是否值得训练”，但不能稳定给出“能涨多少点”。
- **不能替代 simulator fork 来学 consequence model**。在官方 ManiSkill3 基座上，用 10,000 个 forked states 训练的 consequence model 对新状态的 chunk 排序 AUC 只有 0.46–0.56；held-out state 的 advantage vector 与最近训练状态的相关性只有 0.02；policy 改进后同一 chunk 的 advantage 相关性也只有 0.52–0.58。这个模型在同一轮内可用于部署选择（peg +7.2，stack +5.6），但大预算下不能替代 re-fork。
- **专家状态选择仍不成熟**。官方 PegInsertionSide 主任务上 255 次调用低于随机 3.6 点；1 mm 变体上 risk×rescue 排序不如 ThriftyDAgger-style；StackCube 上 sibling routing 留下的状态池专家救援率只有 46%，ranking 反而更差。作者说“which states to send to the expert is the least settled part”。
- **计算口径容易误读**。同 simulation budget 下 FourSight 的 GPU time 是基线的 2.2–2.3 倍；主表不是等算力比较。额外 seeds 的训练、选起始 seed、专家调用都应计入预算。
- **LIBERO 的胜出不稳健**。同预算对 Golden Ticket 不显著；大预算 +4.1 中 task 77 贡献很大；训练一个跨 14 任务的统一模型会比 Golden Ticket 低 5.4 点（不是相对 per-task 设置），因此论文报告的是 per-task 设置。
- **真实机器人未验证**。所有 fork、continuation、ticket 选择都在仿真中完成；真实场景的可重置性、专家可用性和物理缓存误差都没有实证。

### 6.3 隐含假设

- 模拟器状态可以精确恢复，或至少恢复误差不会改变 headroom 的相对排序；论文只对部分 ManiSkill3 设置报告了残余误差。
- 候选 chunk 的 continuation 成功率能代表“执行该 chunk 后再由当前 student 继续”的真实质量；这默认 continuation 分布与部署分布一致。
- 同一状态下的候选共享相同噪声流，能够降低 Monte-Carlo 方差；但也假设这种 common random numbers 不会掩盖候选间差异。
- Student 自己访问的状态覆盖了关键失败模式；如果失败模式在 student 从未到达的状态，fork 诊断看不到。
- 有多个可用 training seeds；若只有很少 seeds，Seed 来源的估计会退化。
- 有可选专家；没有专家时，Bias 来源无法直接回收，只能通过其他候选间接改善。
- 评测 initial conditions 与开发集分离，且最终配置只选一次；论文承认 Transport 同预算 recipe 有一个例外，在 reported starts 上选了约十种配置，带来约 0.3 点的选择偏差。

## 7. 与相关工作对比

| 方法 | 候选来源 | 评分/加权方式 | 是否需要专家 | 与 FourSight 的关键差异 |
|------|----------|----------------|--------------|--------------------------|
| StED | 恢复状态上的 sibling chunks，加整 episode imitation | 至少一次成功的候选，exponential advantage weights | 否 | FourSight 先测 headroom 再决定 generator；加入 training seed 与专家来源；用 gate 防止回归 |
| ADAPT | 从 demonstrations 分支的 sibling chunks | pairwise preference loss | 否 | FourSight 用 group-relative Monte-Carlo advantage 与 student anchor/zero-sum 条件选择；在 Tool Hang 上 ADAPT 低于 base |
| Golden Ticket | 搜索一个初始噪声 vector，固定整条 episode | successive halving 搜索 ticket | 否 | FourSight 把 episode noise 作为可训练 generator，也允许训练后重新搜索 ticket；但 LIBERO 同预算并不显著胜出 |
| Self-imitation | 策略自己成功的 episode | 成功 episode 训练 | 否 | FourSight 显式分解失败来源，并用候选选择而不仅是成功筛选 |
| DAgger / ThriftyDAgger | 专家在访问状态上标注/接管 | 全量或按 novelty/risk 选择 | 是 | FourSight 先用 student sibling 去掉可自行修复的状态，再只在所有 sibling 失败处问专家；状态选择并非处处更好：1 mm peg insertion 的 risk×rescue 排序不如 ThriftyDAgger-style，但官方 PegInsertionSide 同调用数下为 84.4% 对 66.7%，3 mm 变体也领先 +6.2 点 |
| FourSight | 四类 generator：Recover、Reconcile、Reweigh、Reroll | held-out headroom + group-relative Â + max(Â,0) + anchor；LOO 校准与 gate | 可选 | 一个 objective、四个候选生成器；部署单网络单次推理；诊断与训练共用同一套 fork 数据 |

**面试 Tip**：如果被问“四类来源会不会重复计数”，答：论文用的是按成本排序的嵌套候选集边际 headroom，是操作性诊断而非唯一因果归因；换顺序会重新分配同一总余量。Rollout 还是 variance，不是 gain，需要 `κ_Roll` 换算，因此不能把它和前三者的点数直接相加。

## 8. 精读建议

- **值得精读原文的人**：做扩散/流匹配策略后训练的人，重点看 §2.2 的嵌套候选集、§3 的 objective 与 budget 分配、§5.2 的“为什么 advantage 必须在线测量”；做 DAgger 专家查询的人，重点看 §4.4–§4.5 与 Figure 3；做 VLA 自改进评测的人，重点看 §5.3 的 clearance 诊断和附录 B/C 的预算口径。
- **建议章节路径**：先读 §2.1–§2.2 → 再看 §3.1–§3.4 → 然后 §4.4/§5.3 → 最后附录 A/B/C。Related work 可在理解四来源后快速扫过。
- **不值得精读的理由**：如果你不做机器人策略后训练、不依赖可 fork 模拟器，或只关心真实机器人部署与预训练规模，这篇离你的问题较远；读摘要与快速判断即可。它没有真实机器人结果，也没有代码仓库链接可供核验。

---

[← Back to Theory](./README.md)

关键引用：论文全文 https://arxiv.org/html/2612.25992 ；文中数字分别来自该版本 §4.2 Table 1、§4.4 Table 3、§5.3 Table 4、附录 B/C。