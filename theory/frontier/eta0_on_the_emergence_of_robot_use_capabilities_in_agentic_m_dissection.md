# η0 与 OpenETA：仿真交互如何涌现 robot use 能力 (η0: On the Emergence of Robot Use Capabilities in Agentic Models)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-25
>
> **论文**: η0: On the Emergence of Robot Use Capabilities in Agentic Models（arXiv:2612.40976v1，2026-12-24，HTML 全文）
> **链接**: https://arxiv.org/abs/2612.40976
> **核心定位**: 27B agentic model 通过统一接口 OpenETA 控制仿真与真机；Stage 2 only 变体仅用 2,083 条 LIBERO 成功交互做 SFT，即在无 RoboCasa 示范下把 RoboCasa 提到 50.4%，并在 Franka 位移场景 5/5 成功；完整两阶段 η0（含 Stage 1 的真实与仿真数据）取得 LIBERO-Pro 目标改变 81.0%，并展示一次性技能迁移。
> 本稿依据 v1 HTML 全文；正文摘要与所附元数据摘要一致。

## ⚡ 快速判断（30 秒读完）

| 维度 | 判断 |
|---|---|
| 核心结论 | 把机器人操作写成“测量—移动—重规划”的文本工具循环，用完整交互轨迹做离线 SFT，可在新仿真器与真机上产生迁移（论文表 3、表 6）。 |
| 适合精读 | 做 robot agent、VLA 评测、仿真到真机迁移的读者，重点看 §2、§4.4、§5.4 与附录 D。 |
| 可以跳过 | 只关心连续动作生成或视频未来帧预测的人，本文不预测未来帧，主线是显式闭环工具调用与上下文管理。 |
| 落地可行性 | 中：接口与训练路线可复用，但 27B 模型、每 trial 1 小时预算、真机样本较小，且未给出代码/权重仓库。 |
| 主要风险 | 评测预算不统一（Kimi 12 小时但限制 40 motions，η0 1 小时可超过）、部分基线来自不同试验数、真机仅少量 trials，不能把演示当成普适保证。 |

💡 **X-Ray 开场**：这篇论文问的是：一个 agentic model 能否仅从仿真交互中学会“使用机器人”，而不把动作直接预测成 VLA 的连续控制 token？它给出的答案是：把感知与动作封装成 `mark_point/bbox/move_to/motion_traj/finish` 等命令，模型读完工具反馈再决定下一步；从 Kimi 教师轨迹中保留失败抓取和思考过程做 SFT。对 VLA 研究者最重要的是：动作可以是工具调用，评测还必须同时看动作预算、交互次数与任务改变，而不只是单一成功率。

📍 **研究全景时间线**

```
2023 RT-2 / LIBERO → 2024 RoboCasa → 2025 LIBERO-Pro、π0、π0.5 → 2026 η0 (v1: 2026-12-24)
```

本文的位置是“agentic robot use + 仿真交互迁移”路线；局限是模型/数据仓库未在正文给出，且真机统计量有限。

## 1. 核心架构/方法总览

### 1.1 系统对比概览（逐模型归属）

| 组件/模型 | 功能与时序 | 训练与数据归属 | 上下文/记忆归属 | 何时使用 |
|---|---|---|---|---|
| Qwen3.8-27B Base | 输入图像、目标与历史，输出文本命令；经 OpenETA 执行 | 预训练 VLM，未做本文机器人训练 | 主基准走 OpenETA 标准 harness；是否完全共用压缩策略未单独说明 | 基线；用于 Stage 2 only 起点 |
| Stage 1 | 同上 | Qwen Base + 3.92M examples、17 个来源；6,000 updates | 不单独定义记忆；经 OpenETA 评测 | 只做 embodied pretraining |
| Stage 2 only | 同上 | Qwen Base + 2,083 条 LIBERO 教师交互；2 passes、2,279 updates | 同上 | 隔离 agentic SFT 贡献 |
| η0 | 27B 主模型；完整两阶段 | 先 Stage 1，再 Stage 2；最终 step 2,279 | 主基准：约 200,000/262,144 tokens 时压缩到约 4,096 tokens；部署 harness：4-Block，`K=24 turns`；附录 D：800-token 笔记 | 主仿真与真机评测 |
| Kimi K3.1 Pro | 教师 agent；生成成功轨迹；也被评测 | 不在本文训练；2,083 条轨迹来自 38/40 个 LIBERO 任务 | 接口外模型，内部记忆未说明 | 数据生成与基线；预算不同 |
| OpenETA | 感知/动作工具接口；仿真 20 Hz，运动段 1–60 ticks，每段一个夹爪命令 | 无训练 | 接口本身不保存策略状态，但校验观测 ID；历史由模型侧上下文提供 | 所有主评测共用 |
| System 2 / System 0 | 可选上层协调与执行前安全检查；System 0 检查约 47 ms/proposal | 非本文训练模块；使用 GPT-6.3 Astra 或人工、IK/碰撞检查 | 非主基准共有；附录按版本分别评估 | 仅在多级部署附录中启用 |
| 4-Block context | Block 1 KV 缓存静态前缀；Block 2 摘要账本；Block 3 `K=24 turns` 原文尾部；Block 4 实时观察 | 部署 harness，不是主表 3 的统一设置 | 峰值 <100K tokens；短/中程不解压 | 多级部署与附录消融 |
| 附录 D 跨会话笔记 | 短自然语言 card（100–300 tokens，任务总上限 800） | Gemini 4 Neon 写 success_playbook；ETA0-27B 写 guards/principle；执行器冻结 | RoboLab 独立实验；精确任务名检索 | 记忆机制边界实验，非主基准 |

> 注：论文未给出代码或模型权重仓库；页面标注许可为 CC BY-NC-SA 4.0。训练数据只列出数据集名称，开放范围无法从正文确认。

### 1.2 关键机制

- **把动作做成工具命令**：模型可先测量，再移动，再依据新图像决定是否重试；`finish` 结束 episode。
- **保留失败交互**：教师轨迹包含空抓后的观察与再规划；SFT 训练 CoT 与 JSON 命令 token，观测与工具结果作为上下文。
- **统一接口迁移**：在 Franka 上保持权重不变，只更换相机与控制器连接。
- **两阶段分工**：Stage 1 学习 grounding、计划与运动；Stage 2 学习何时查询、移动、重试。
- **可选安全/协调模块**：System 2 给文本建议，System 0 检查 IK 与 swept collision；主基准是精简的 η0 + OpenETA。

⚡ **Eureka Moment**：关键洞见不是“更大的 VLA”，而是把机器人使用建模成可监督的**测量—执行—反馈**文本循环，并用完整轨迹（含失败）而不是只有成功动作来训练。

### 1.3 信息流

```
Goal + live images + h_t (已观测历史)
        ↓
η0: text CoT + JSON command
        ↓
OpenETA ── mark_point / bbox ──→ 深度、3D 点、区域统计
        ├─ move_to / motion_traj → 仿真器或机器人控制器
        └─ finish → benchmark / 人工确认
        ↓
r_t (测量或执行报告) + 新观测 o_{t+1}
        ↓
追加到 h_t；接近上下文上限时压缩
```

## 2. 数学核心

📌 **Napkin Formula**

```
c_t ~ p_θ(· | g, h_t, o_t)
(r_t, o_{t+1}) = H(c_t, o_t; E_t)
```

这里 `g` 是目标，`h_t` 是已观测交互历史，`o_t` 是当前观测，`c_t` 是命令或回答，`H` 是 OpenETA 与环境的交互，`r_t` 是测量或执行反馈。核心直觉：**动作改变的是下一次观测，策略在闭环中重规划**。

相对运动的实现是：

```
p* = p_t + d
R* = exp((π/180)·[u]×)·R_t
```

`p_t, R_t` 为当前测量位姿，`d` 为基座系平移，`u` 为轴角向量；仿真按 20 Hz 插值，每段 1–60 ticks。SFT 目标是：

```
L_SFT = -Σ_i log p_θ(x_i | x_<i)
```

缺失的位姿分量在损失中 mask。

> 这里 `h_t` 是已观测历史帧、历史 JSON、CoT 与工具结果；`o_{t+1}` 是动作后的**新观测**，不是预测的未来帧。本文没有未来帧或视频 chunk 预测目标，因此连续未来 chunk 的预测区间不能被当作历史上下文或记忆窗口。`motion_traj` 是执行目标点序列，不是未来预测 chunk。

时间步要分开看：20 Hz 下每 tick 为 0.05 s；1–60 ticks 即 0.05–3 s。若取 K 个等间隔历史帧，首末跨度是 `(K-1)×Δt`；若从当前 `t` 预测 `t+1…t+H`，终点距当前参考是 `H×Δt`。η0 不做后者；4-Block 的 `K=24` 是 turns，不是帧数。

## 3. 带数字走一遍：玩具例子

以下均为**假设性验算**，数值沿用论文 carrot 片段量级，不是新增实验。

**假设 1：相对移动闭环**

```
p_t = (100, 50, -49) mm；目标 approach z = 150 mm
d_z = 150 - (-49) = 199 mm
理想 p* = (100, 50, 150) mm
若实际到达 z = 150.8 mm，则误差 = 0.8 mm
下一相对指令 d_z' = 150 - 150.8 = -0.8 mm
```

验算：下一命令从实际端点 150.8 出发，目标回到 150；这正是论文所说“若未到位，下一次相对移动从实际端点开始”的闭环含义。

**假设 2：压缩触发**

```
假设每轮新增 5,000 tokens，阈值 200,000，窗口 262,144：
40 × 5,000 = 200,000 → 第 40 轮触发
压缩后约 4,096；再 39 轮 = 4,096 + 195,000 = 199,096 < 200,000
第 40 轮后 = 204,096 → 约第 80 轮再次触发
```

验算通过。它只说明阈值机制与“摘要后重新计数”，不代表论文的真实每轮 token 速率。

## 4. 工程视角

- **预算**：LIBERO、LIBERO-Pro、RoboCasa 每 trial 1 小时 wall-clock，包含推理、仿真执行、API 等待，排除 GPU 队列。Kimi 评估预算为 12 小时、120 calls、40 motions、2,400 simulator steps；η0 可超过 40 motions，在 LIBERO-Pro 平均 40.47 motions。**这不是等预算比较**。
- **服务**：四个 Qwen checkpoint 以 BF16 在两块 H200 上用 vLLM 服务，DFlash2 `K=7`，temperature 0.8，top-p 0.95，top-k 20，repetition penalty 1.08，每次最多生成 49,152 tokens。
- **控制时序**：仿真 20 Hz、1–60 ticks/段，先 close 再 lift 的分离命令允许中间检查抓取；不要把这 60 ticks 当作记忆窗口。
- **System 0**：检查约 47 ms/proposal，但被拒后重规划中位 19.0 s；附录中 always-on 三层的调用与 token 成本在少数 IK 反复失败任务上爆炸，说明应 gated 或 repair-first。
- **接口合规性**：Franka 单物体 20 trials 中，Qwen Base 有 75.1% 命令被 JSON parser 拒绝，η0 为 4.2%。这提示“命令格式合规”本身可能是迁移瓶颈，不能全部归因于感知。
- **速度**：η0 在 Franka 上单块中位 116.1 s、食物 178.9 s、排序 329.0 s；成功但仍慢。LIBERO-Pro 表 5b 的 613 个共同成功 trial 中，平均完成时间从 13.83 降到 5.98 分钟，生成 tokens 从 95,470 降到 19,620。

## 5. 数据与评测

### 5.1 预训练与 SFT

Stage 1 使用 3.92M examples、17 个来源：

| 数据池 | 样例数 | token 预算 | 监督 |
|---|---:|---:|---|
| 原生机器人命令 | 18,738 | 30% | AgiBot 44 维命令 |
| 仿真交互 | 7,476 | 30% | 完整 episode 与短动作窗 |
| 末端执行器 waypoint | 1,230,440 | 25% | 时间、位姿、夹爪状态 |
| 计划 | 1,312,668 | 10% | 粗/细子任务序列 |
| 2D grounding | 1,355,047 | 5% | 点、框、路径 |

前两个池只占 0.67% examples，却获得 60% token 预算。来源包括 BridgeData V2、DROID、ABC-130K、RoboCOIN、MolmoAct2 Bimanual YAM、RoboMIND、RoboMIND 2.0、Galaxea Open-World，以及 LIBERO、LIBERO-Pro、BENAVIOR-1K Challenge 2026、RLBench、VLABench 等。Stage 1 做 6,000 updates，每 update 16 packs、每 pack 最多 262,144 tokens，128 张 H200。

Stage 2 用 2,083 条成功 LIBERO episodes（38/40 任务，每任务 51–60 条），切成 2,279 fragments、55,076 个教师 turns；平均/最大 fragment 为 64,001/129,560 tokens。训练两个 pass，每 update 2 fragments，共 2,279 updates，16 张 H200。Stage 2 only 与 η0 都用最终 step 2,279。

### 5.2 仿真评测

设置：LIBERO 40 任务 × 10 starts = 400 trials；LIBERO-Pro 200 个扰动变体 × 5 starts = 1,000 trials；RoboCasa 24 任务 × 10 starts = 240 trials。按有效 starts 计成功率，排除少量基础设施错误。

| 模型 | LIBERO | LIBERO-Pro | RoboCasa |
|---|---:|---:|---:|
| Qwen Base | 18.0% | 17.2% | 25.0% |
| PEAR | 72.0% | 61.5% | 33.8% |
| Stage 1 | 68.3% | 64.3% | 35.0% |
| Stage 2 only | 85.5% | 79.9% | 50.4% |
| η0 | 88.5% | 82.0% | 53.3% |
| Kimi K3.1 Pro† | 64.0% | 62.3% | 28.5% |

†Kimi 预算不同；PEAR 取 native harness 与 OpenETA 的较高分。

关键条件结论：Stage 2 only 在没有任何 RoboCasa 数据的情况下，把 RoboCasa 从 25.0% 提到 50.4%，论文称增加 61 个成功 starts/240 trials；Stage 1 再加 SFT 到 53.3%，但 LIBERO-Pro-10 两者几乎打平（51.2% 对 51.6%）。LIBERO-Pro 的 task-change 上 η0 为 81.0%，作者对比的三款 VLA 已发表率为 0.0–0.8%；但 Language 和 Object 上 η0 为 83.5% 和 81.0%，反而低于 VLA 的 90.5–97.3% 与 90.5–96.0%。VLA 为官方排行榜数字、每变体 50 trials，而 η0 每变体 5 trials，**不能当成完全同协议对比**。

LIBERO-Pro-10 上 η0 的 180 次失败中有 121 次在该子集；其中 46 次来自两个没有 Stage 2 成功示范的任务（依赖未标视角的 left/right）。其余 8 个任务也只到 62.5%，低于其他三个 suite 的 92.1%。

### 5.3 真实机器人设置

- **Franka**：单臂，3 相机（external、wrist、auxiliary），512×512 center crop；120 calls、80 actions/trial。η0 完成 29/30：blocks 10/10、food 10/10、sorting 4/5、perturbation 5/5。Qwen Base 单物体 1/20。
- **目标位移**：抓手下探到 100 mm 以下时暂停并移动方块。η0 与 Stage 2 only 都 5/5 成功且不再微调；但首次侧向动作目标高度不同：η0 五次均在 120–180 mm，Stage 2 only 仅两次高目标、三次为 40–42 mm。新位置第一次抓取：η0 5/5，Stage 2 only 4/5。所有 10 次都在 28 calls、15 actions 内完成。
- **Piper 双机械臂**：训练中未见该 embodiment；长程 cooking 任务完成，日志 879.7 s、32 calls、15 actions、14 visual queries；garment folding、drawer storage 及附录 E 的 sleeve replacement、disc insertion 失败。论文未给 Piper 的总 trial 分母。
- **一次性技能迁移**：每项仅一次 demonstration，权重冻结，且与 30 trials 分开；花插入与白板写 ETA 属于两次定性物理演示，不是统计显著实验。写 ETA 的证据较强，因为示范“2”中不含 ETA 的字母形状。

### 5.4 上下文与跨会话记忆

主基准标准 harness：在 262,144 窗口中达到 200,000 tokens 时，用约 4,096 tokens 摘要目标、进展、位姿与未决问题，再以新图像恢复。4-Block 是**部署 harness**：Block 1 静态前缀 KV 缓存，Block 2 stage summary ledger，Block 3 原文尾部 `K=24 turns`，Block 4 当前观测；短/中程任务不压缩。附录表 13 的 160-rollout 消融中，K24N 在 LIBERO-40 为 92.5% native（37/40），K6N 为 77.5%，峰值 prompt 99.6K；但这是另一组实验，不应与主表 3 的 88.5% 混成一个结果。

附录 D 是独立 RoboLab v0.3.3 实验：10 个 main tasks × 10 个固定场景 = 100 scenes，4 轮 R1–R4，每轮每任务收集 3 个新 episodes；记录 1,317/1,320 个 episodes。冻结 ETA0-27B 执行；Gemini 4 Neon 写 success_playbook，ETA0-27B 写 guards 与 meta_principle。结果：无笔记 15/100；playbooks only 第 4 轮 20/100；完整四类 card 第 4 轮 23/100；完整组在第 1–4 轮为 22、15、20、23，存在明显回退。零基线任务从 0/40 只到 2/40；新任务 zero-shot 为 A 3/60、B 4/60、C 1/60。结论：笔记能改进行为、减少动作数（共同成功场景中位 22.5→15.5），但不能救零基线，也不能自动迁移到新任务名。

## 6. 能力与失败模式

**能做什么**：跨仿真器迁移；目标移动后重新定位并抓取；双臂长程任务（Piper 的 cooking）；按指令改变分拣目的地（反转指令两例成功）；目标改变时持续重规划；一次性演示后迁移书写技术。

**不能/薄弱处**：没有示范的 left/right 歧义任务基本失败；LIBERO-Pro-10 长尾差；LIBERO-Pro 失败 174/180 是超时、6 次发生在上下文压缩；Piper 的衣物折叠、抽屉、细薄圆盘操作失败；Qwen Base 的高 JSON 拒绝率说明接口合规性会被误读成感知问题；附录 D 的记忆有回退且不能零样本迁移；System 2 的原始问答和静态标记图可能掉点，always-on 三层系统在长尾任务上比精简 System 1 更贵且更差。

### 6.1 隐含假设

- “教师成功轨迹”能代表可学习的交互策略；但没有“删去失败恢复交换”的对照，无法证明失败抓取信息本身带来多少增益。
- 共享同一个预训练 VLM，无法区分哪些能力是预训练已有、哪些由机器人监督产生；“emergence”是作者解释，不是因果分离实验。
- 主基准与 Kimi、PEAR、VLA 的预算/试验数不统一，成功率不能无条件横向比较。
- 5 trials/variant 的 LIBERO-Pro 设置方差可能大；系统 2/0 的结论还依赖特定 preview/JSON 版本。
- 真机只覆盖单臂 Franka 与有限 Piper 场景，未记录接触标志不能证明安全；作者也指出仍需验证。
- OpenETA 可用性依赖相机标定、深度质量和指令可由 JSON 表达；这不是任意机器人平台即插即用的证明。

## 7. 与相关工作对比

| 路线 | 核心表示 | 训练/接口 | 与 η0 的关系 |
|---|---|---|---|
| RT-2 / OpenVLA | 离散动作 token 的 VLA | 直接学习观测到动作 | η0 用文本工具调用与闭环重规划；动作时延和接口不同 |
| π0 / π0.5 | flow matching 连续动作，π0.5 还预测子任务 | VLA | 已发表 LIBERO-Pro task-change 0.0–0.8%；η0 为 81.0%，但协议/试验数不同 |
| Cosmos Policy / Fast-WAM | 预测未来结果或视频 | world action models | η0 不预测未来帧；二者在 LIBERO-Pro 的整体成功率为 45.6%/51.4%，应与 η0 同基准的 82.0% 对齐；53.3% 是 η0 在 RoboCasa 的结果，不能与这两个 LIBERO-Pro 数字并列比较 |
| PEAR | 预测末端执行器命令 | 可走 native 或 OpenETA | 表 3 中 72.0/61.5/33.8；η0 88.5/82.0/53.3 |
| Kimi K3.1 Pro | 教师 agent | 生成 2,083 episodes | 数据来源；评测预算不同，η0 数值更高不能单独解释为能力更强 |

**面试 Tip**：被问“η0 比 VLA 强在哪”时，先说“强项是 task change 和闭环查询”，再补一句“但 Kimi、VLA 的预算与 trials 不一致，且真机样本小，不能只背 82% 和 53% 的对比”。

## 8. 精读建议

- **值得精读的人**：做 robot agent / VLA 评测的研究者；关心仿真轨迹 SFT 迁移到真机的工程师；需要上下文压缩和工具接口设计的人。
- **建议路径**：先读 §2.2–2.4 与表 1、表 3；再读 §4.4、§5.4 与附录 D；工程部署重点看附录 C.3–C.5。附录 B 的大段多级协调可后读。
- **不值得精读的理由**：如果你只关心连续动作头、视频未来预测或大规模真机统计，这篇的价值主要是接口与评测条件，而不是直接给出可复现的权重/仓库。

---
[← Back to Theory](./README.md)

**关键引用**：[论文摘要与版本](https://arxiv.org/abs/2612.40976) · [HTML 全文](https://arxiv.org/html/2612.40976)