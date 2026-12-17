# 从单条视频学习“去哪里”：未见多房间布局中的移动操作泛化 (Knowing Where to Go: Generalizing Mobile Manipulation to Unseen Environments from a Single Video)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-17
>
> **论文**: Knowing Where to Go: Generalizing Mobile Manipulation to Unseen Environments from a Single Video
> **链接**: https://arxiv.org/abs/2612.24470
> **核心定位**: 把“环境特定空间知识”从 VLA 权重中剥离：用一条环境视频 tour 推断 3D 结构，再只在导航子任务上向固定低层 VLA 注入距离/方向提示，从而在未见多房间布局中恢复导航与操作能力。

> **来源说明**：本文依据 arXiv:2612.24470v1 的 arXiv HTML 正文（页面标注 15 Dec 2026）撰写；候选摘要为截断片段，未用于补写正文主张。正文摘要与候选可见部分一致，未发现需要用候选摘要替代正文的冲突。另需注意：论文内部对 RoboCasa tour 存储帧数有 96 帧（§B.4）与 48 帧（§C.3/D.3）两种写法；本文不据此推断统一 tour 时长。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|------|------|
| 核心结论 | 对未见多房间布局，给低层 VLA 提供准确的距离/方向导航提示可大幅恢复性能；从单条视频 tour 显式重建 3D 的 Qwen-3D planner 泛化最好。 |
| 适合精读 | 做多房间移动操作、VLA 分层规划、空间 VLM 泛化、仿真评测设计的读者；重点看 §4、§5、§6。 |
| 可以跳过 | 只关心单房间桌面操作、或不关心空间表示与导航提示的读者；读摘要与 §6 即可。 |
| 落地可行性 | 中低：仿真中有效，但依赖 tour、相机标定、里程计与 DA3/SLAM；真实家庭未验证。 |
| 主要风险 | 3D 几何重建误差、域偏移、低层执行器任务成功率仍低；实验只在仿真中改变布局，未覆盖真实机器人设置。 |

💡 **X-Ray 开场**  
这篇论文问的是：VLA 在熟悉厨房里会拿东西、会放置，但到了没见过的多房间住宅，为什么总走错房间？作者先发现：只要给策略提供 oracle 的距离和方向，性能就能大幅恢复；于是用一条环境视频 tour 推断 3D 结构，让高层 planner 给导航子任务附加极坐标提示，低层 VLA 继续复用原有导航与操作技能。对 VLA 研究者意味着：环境特定知识未必需要写进策略权重，部署时用一条视频补空间先验可能更现实。

📍 **研究全景时间线**

```
[2023] HomeRobot OVMM 等多房间移动操作评测
   → [2024] RoboCasa / VSI-Bench：单房间操作与视频空间理解
   → [2025] π0.5、Cambrian-S 等 VLA/空间视频模型
   → [2026] RoboCasa365、XR-1、Qwen-3D、GPT-6 Astra
   → [本文] 单条视频 tour → 3D 空间先验 → 未见多房间布局
             当前位置：仿真泛化验证；真实家庭与持续记忆仍未解决
```

## 1. 核心架构/方法总览 (Overview / Architecture)

### 1.1 系统对比概览 (System Component Comparison)

| 模块/模型 | 输入 | 输出/接口 | 训练/推理与时序归属 | 记忆/注意 |
|------|------|------|------|------|
| π0.5 executor | 子任务指令、当前自我中心观测、本体状态 | 动作 chunk | 论文从一次 100k-step midtraining 派生；带导航提示的层级策略用 85k-step checkpoint；flat 用 100k 后再 30k step 任务-only 微调 | 公式允许短观测历史，但 §D.3 未给逐相机历史帧数；不能把 16 步动作 chunk 当作历史记忆窗口 |
| XR-1 executor | 同上 | 动作 chunk | 论文将作者通用 XR-1-5B checkpoint 在 80/20 RoboCasa/MolmoSpaces 混合上全量微调 120k updates；所有层级 XR-1 共用该 checkpoint；flat 再加 10k updates | 推理用 4 个历史观测/相机，间隔 2 个 control step；内部每 16 步刷新 16-action plan，每个 control step 接收观测维护图像历史 |
| 高层 planner（Qwen3-VL-4B 系列） | 任务指令、当前左/右肩与腕相机、16 个 tour 视图 | 下一子任务；导航子任务附加距离与方向 | 各 tour-conditioned planner 中，CS/CP/V3R/Q3D 从 §5 对应空间 checkpoint 出发，Stock Qwen3-VL-4B 直接从 Qwen3-VL-4B-Instruct 初始化（无 §5 空间 midtraining），均训练 25k updates、batch 16、共 400k examples；每 16 个 control step 重规划 | tour 的 16 个 RGB 视图在 episode 内固定；当前观测随决策更新；不是长期环境记忆 |
| Q3D（est. geometry） | tour RGB、当前 RGB、已知标定、里程计 | 3D 点云条件的高层 planner | 用 DA3 从 RGB 估计深度/位姿，在线 SLAM 重定位并修正配准；Q3D 做 5 cm 体素池化、3D RoPE；planner 仍 25k updates | 固定 tour RGB 不等于固定机器人相对几何：几何输入随机器人移动变换到当前 base frame；SLAM 在线细化配准 |
| Q3D（GT geometry） | 模拟器深度与相机位姿 | 同上 | privileged 变体，其他 planner 不获得该信息 | 作为上界参考，不是可部署设置 |
| Cambrian-S / Cambrian-P / V3R planner | RGB 视频 tour + 当前观测 | 子任务与导航提示 | CS 无几何输入/监督；CP 加相机位姿头；V3R 用冻结 CUT3R 特征交叉注意力；均为 RGB 路线 | 不显式输入 3D 点云；论文在 π0.5 executor 的 Unseen-Hard 设置下报告 RGB-only planner 提示准确率约 19–25%，接近 18.75% 随机基线 |
| GPT-6 Astra planner | 任务、16 个 tour 视图、当前 RGB、上一轮对话与短记忆 | 子任务 + 数值导航提示 | proprietary，未做任务特定微调；每 128 个 control step 重规划 | 有 previous exchange 与 short memory；论文实测其导航提示在未见环境不稳定 |

> **数据开放范围**：论文未给代码仓库、许可证或数据发布清单；只说明使用 RoboCasa365、MolmoSpaces、ProcTHOR、VSI-590K 等数据源。论文把 GPT-6 Astra 标为 proprietary；其余模型未给许可证细节，不能推断“全部开放”。

### 1.2 关键机制 (Key Mechanism)

- **分层解耦**：高层 VLM planner 负责“环境特定空间推理”，低层 VLA 负责“可迁移的导航与操作技能”。论文明确说，直接让低层 VLA 以控制频率处理整段环境视频计算昂贵，而且多数机器人数据没有 tour；因此只让 planner 低频读 tour。
- **导航提示接口**：导航子任务被写成自然语言加极坐标提示，例如 `navigate to the plate (3.0 m, 0.39 rad)`；操作子任务仍用任务与子任务文本。提示只给目标位置，不替 planner 选目标；planner 仍可能叫错物体或重复已完成子任务。
- **Oracle 动机实验**：论文在 Seen 与 Unseen-Hard 比较 flat、`π0.5 + oracle`、`XR-1 + oracle`。oracle 只提供目标真值距离/方向，仍由 planner 选子任务；结果显示 oracle 显著减少错误房间停留与无效行走（§3.2）。
- **空间表示研究**：在相同 Qwen3-VL-4B backbone 与空间训练数据下比较 NT、PH、CS、CP、V3R、Q3D。Q3D 把视觉 token 反投影为 metric 3D 点、5 cm 体素池化、替换为 3D RoPE，并加 robot token；作者发现显式 3D 在域外迁移最好，尽管分布内 bearing 准确率不一定最高。
- **一条 tour 多标签**：一个 MolmoSpaces tour 配 6 个不同目标问题，共享视觉前缀、答案独立；论文报告 6 labels/tour 比 1 label/tour 在所有 split 提升，尤其 RoboCasa（§E.9）。但“等概率采样 MolmoSpaces 与 VSI-590K”不等于等损失权重：MolmoSpaces 每题 6 个答案且答案更长，贡献约 93% 监督答案 token（§B.2）。

⚡ **Eureka Moment**：THE 关键洞见是——**VLA 的泛化瓶颈不一定是“不会操作”，而是缺少环境特定的“目标在哪个房间/哪个方向”的先验；用一条视频 tour 显式恢复 3D 结构，并把距离/方向作为导航子任务提示注入，就能让固定低层策略复用技能。**

### 1.3 信息流/架构图 (Flow / Diagram)

```
任务指令 ℓ + 当前相机 o_t + 固定 16 视图 tour V
        │
        ├─ RGB 路线：CS / CP / V3R ─────────────┐
        │                                       │
        └─ 3D 路线：DA3 + 在线 SLAM（est.）      ├→ π_high → 下一子任务 s_t
           或模拟器深度/位姿（GT，privileged）──┘        │
                                                        ├─ 操作子任务：文本 c_t
                                                        └─ 导航子任务：文本 + (d_t, θ_t)
                                                                 │
低层 π_low（π0.5 或 XR-1）+ 当前观测/本体/历史 → 动作 chunk → 机器人
```

oracle 分支不读 tour：planner 仍预测子任务；若预测到导航子任务，evaluator 用模拟器真值计算目标距离/方向并附在子任务后（§D.1）。

## 2. 数学核心 (Math Core)

📌 **Napkin Formula**

```
环境特定空间先验 z_t = f(V, o_t)；导航指令 c_t = (s_t, d_t, θ_t)
```

先给目标：高层 planner 根据任务、当前观测和 tour 表示，预测下一子任务；导航子任务额外预测目标相对机器人 base 的距离 d 与方向 θ。低层 VLA 再以该指令生成动作 chunk。

```text
s_t ~ π_high(· | ℓ, o_t, z_t)

若 s_t 为导航子任务：
c_t = (s_t, d_t, θ_t)，其中 (d_t, θ_t) 为目标相对机器人 base 的距离与方位

a_{t:t+H-1} ~ π_low(· | c_t, o_t, q_t)
```

变量说明：

| 符号 | 含义 |
|------|------|
| ℓ | 任务指令 |
| o_t | 当前自我中心视觉观测；论文中 planner 用左/右肩与腕相机，executor 的相机配置按模型分别设置 |
| V | 单条离线环境视频 tour；实现中选 16 个按时间排序的视图 |
| z_t | tour 的空间表示；RGB 路线为视频/图像 token，Q3D 路线为 3D 点云条件 |
| s_t | 下一子任务，文本形式 |
| c_t | 送给低层策略的指令；导航时附加极坐标提示 |
| q_t | 机器人本体状态 |
| H | 低层一次预测的动作 chunk 长度；不同模型/训练设置不可混用 |

空间 QA 标签与 planner 提示的量化方式要分开：

```text
§5 空间 QA 距离标签：I = floor(r / 0.5 + 0.5)，无上限
§5 方位标签：J = 最近 16 个方向之一，间隔 22.5°，0° 朝前、正角向左
答案格式：dI,aJ

§6 planner 导航提示：d ∈ {0.5, 1, 1.5, 2, 3, 4, 6} m
方位以 22.5° 为步长，例如 0.39 rad 约 22.5°
```

评测指标：

```text
SR = (1/|E|) Σ_e 1[episode e succeeds]
PR = (1/|E|) Σ_e (c_e / P_{τ_e})
```

其中 `c_e` 是 episode 中已完成的不同 placement 目标数，`P_{τ_e}` 是该任务的总 placement 目标数；PR 对每个 episode 等权，不是按 placement 数加权。

“within one circular bin”不是连续角度误差阈值：它接受 3 个方位标签，随机基线是：

```text
3 / 16 = 18.75%
```

时序口径也要明确：

```text
K 个均匀采样帧，间隔 Δ：首末跨度 = (K-1) × Δ
从当前参考 t 预测 t+1 至 t+H：终点距当前参考 = H × Δt
```

因此，连续未来 action chunk 的预测区间不能直接当作历史上下文或记忆窗口；模式采样帧的首末跨度也不能直接等同于未来 chunk 长度。论文中 XR-1 的 4 个历史观测/相机、π0.5 的 16 步动作 chunk、训练时的 20 动作窗是不同口径。

## 3. 带数字走一遍：玩具例子 (Worked Example)

> 以下为**假设示例**，用于验算量化与时序，不是论文实测。

假设机器人当前 base frame 下，目标位于 `(2.77, 1.15) m`，x 轴朝前、y 轴朝左。则：

```text
r = sqrt(2.77² + 1.15²) ≈ sqrt(7.6729 + 1.3225) ≈ 3.00 m
θ = atan2(1.15, 2.77) ≈ 22.5° 向左
```

按 §5 空间 QA 标签：

```text
I = floor(3.00 / 0.5 + 0.5) = floor(6.5) = 6  → 距离 3.0 m
J = round(22.5 / 22.5) = 1 → 方位 22.5°
答案：d6,a1
```

若评测采用“within one circular bin”，真实 bin 为 1，则接受 `a0,a1,a2` 三个标签，随机命中率为 `3/16 = 18.75%`。按 §6 planner 提示格式，则距离取 `{0.5,1,1.5,2,3,4,6} m` 中最近的 3.0 m，方向写成 `0.39 rad` 左右，得到示例提示 `navigate to the target (3.0 m, 0.39 rad)`。

再验算时序：假设 tour 均匀选 `K=16` 帧、帧间隔 `Δ=0.2 s`，则首末跨度是 `(16-1)×0.2=3.0 s`；假设低层在 20 Hz 下预测 `H=16` 个未来动作，`Δt=0.05 s`，则 `t+1` 到 `t+16` 的终点距当前参考 `16×0.05=0.8 s`。这两个数分别描述“tour 采样跨度”和“未来动作区间”，不能互相替代，也不能把 0.8 s 的 chunk 当成全局记忆窗口。

## 4. 工程视角 (Engineering View)

- **控制频率与规划频率**：仿真控制 20 Hz；论文中微调 planner 每 16 个 control step 重规划一次，即 `16×0.05=0.8 s`，约 1.25 Hz。π0.5 executor 每 16 步动作 chunk 查询一次并执行全部 16 个动作；XR-1 executor 每个 control step 接收观测维护历史，内部每 16 步刷新 16-action plan。GPT-6 Astra 每 128 个 control step 重规划，即 `128×0.05=6.4 s`。
- **动作 chunk 与训练窗**：§B.5 说 executor 训练样本是 20 个动作的 chunk、20 Hz、窗口锚点间隔 50 ms；§D.3 说 π0.5 推理按 16-step action chunk 查询，XR-1 用 16-action chunk。不要把训练窗 20、部署 chunk 16、XR-1 历史 4 帧合并成“所有实验共有的记忆窗口”。
- **延迟与吞吐 trade-off**：高层低频读 16 视图 tour 和当前三相机，避免低层控制频率处理整段视频；多个问题共享一次 tour 编码可提高监督密度，但会增加每个训练样本的答案数并改变损失权重。
- **几何重建是瓶颈**：Q3D est. geometry 用 DA3 从 RGB 估计深度/位姿，再用在线 SLAM 重定位；论文明确说与 GT 的剩余差距主要来自 DA3 重建误差，重定位无法完全修复。部署时需要已知相机标定与机器人里程计；论文未研究标定/里程计误差的鲁棒性。
- **条件性判断**：如果真实家庭中 tour 有运动模糊、遮挡或标定漂移，3D 点云质量与提示稳定性会先受影响；这类系统更适合“先离线建好 tour 几何、在线只做轻量重定位”的部署方式，而不是每次控制都重跑视频模型。

## 5. 数据与评测 (Data & Eval)

### 5.1 预训练/训练数据

- **空间训练数据**：ProcTHOR/MolmoSpaces 生成 9,120 条 tour，覆盖 4,205 个房子、63,798 个 query pose、750,324 个 polar 问题；每条 tour 最多 48 帧，训练取 16 个 tour 帧加两个 query 图。每例最多 6 个目标问题；目标在源 tour 可见、在 query 不可见。另混入 VSI-590K，采样前 590,611 题，留出 2% 后 576,857 题。两个来源等概率采样，但损失权重不等。
- **机器人训练数据**：论文基于 RoboCasa365 pretraining 数据（300 任务 × 100 演示），混合 80% RoboCasa action windows 与 20% MolmoSpaces object-directed navigation；数据源约 31k RoboCasa episodes/296 任务/27.1M valid windows，以及约 48k MolmoSpaces episodes/8.4M valid windows。π0.5 与 XR-1 的 executor 训练/微调设置不同，不能互相替代。
- **模型归属**：XR-1 作者预训练规模被论文描述为 100k 小时移动操作数据；§3.2 动机实验的 flat XR-1 使用作者发布的 RoboCasa365 checkpoint（无微调），而 XR-1 + oracle 使用本文在 80/20 RoboCasa/MolmoSpaces 混合数据上微调 120k updates 的分层 XR-1 checkpoint；§6.3 的 flat XR-1 也使用本文混合数据微调后再做 10k task-only 更新的 checkpoint（§E.5 比较两个 flat checkpoint 不同）。π0.5 的层级/非层级执行器来自同一次 100k-step midtraining 的不同 checkpoint。

### 5.2 仿真评测设置

- 论文扩展 RoboCasa365，选 10 个导航密集任务；每个设置 20 episodes/task，共 `200 episodes (10 tasks × 20)`。三种设置：Seen（训练厨房，餐桌在厨房内）、Unseen-Easy（餐桌移到独立餐厅）、Unseen-Hard（再加一个带诱饵桌的第三房间）。
- tour 在 episode 开始时给出；C.3 说 tour 由冻结起始状态渲染、机器人隐藏、不推进物理，48 帧、8 fps，厨房与餐厅各半；D.3 说从原 tour 均匀选 16 个按时间排序视图并全程固定。B.4 另写 RoboCasa tour 为 96 帧、8 fps；本文保留该内部不一致，不据此推算统一时长。
- 指标：placement rate（PR）与 full-task success rate（SR）。PR 对每个 episode 等权；任务有 1 至 4 个 placement 目标。论文表格编号在正文交叉引用中有不一致，本文按表内容引用。
- **关键实测**：XR-1 executor 下，Unseen-Hard 的 flat 为 PR 19.5%、SR 4.0%；Q3D est. geometry 为 PR 49.6%、SR 18.5%；Q3D GT 为 PR 54.6%、SR 17.0%（§6.3 placement 表与 §E.2 full-task 表）。π0.5 executor 下，Q3D est. 的 Unseen-Hard PR 24.8%，flat 10.9%；GT 32.5%。作者摘要称 Q3D 与 oracle 空间引导“匹配”；摘要所指 oracle 是 §3.2 的 XR-1 + oracle（Unseen-Hard PR 48.4%），不是使用模拟器 tour 深度与位姿的 Q3D GT（54.6%）。Q3D est. 的 49.6% 与 XR-1 + oracle 的 48.4% 基本匹配；Q3D GT 54.6% 是额外的特权化 tour 几何上界，不是摘要中的 oracle 导航基线。
- **提示准确率与结果相关**：论文报告导航提示 bearing 准确率与 placement rate 的 Pearson r 为 0.89（π0.5，18 个 planner-setting 对）和 0.85（XR-1，21 对）。在 π0.5 executor 下，仅以 RGB 视频读取 tour 的 planner 在 Unseen-Hard 的提示准确率约 19–25%，接近 18.75% 随机基线；同一 π0.5 设置下，Q3D GT 在三个设置中的提示准确率均保持在约 75%。

### 5.3 真实机器人设置

论文未报告真实机器人实验。§7.1 明确说实验在仿真中系统改变空间布局，但物体身份、厨房风格等仍在训练分布内；真实家庭 tour、用户录制视频与标定/里程计误差的鲁棒性留作未来工作。

## 6. 能力与失败模式 (Capabilities & Failure Modes)

**能做什么（论文实测/作者主张）**

- 在未见多房间布局中，显式 3D planner 明显优于 RGB-only planner：XR-1 executor 下 Q3D est. 把 Unseen-Hard PR 从 flat 的 19.5% 提到 49.6%，SR 从 4.0% 提到 18.5%。
- 改善房间选择：Unseen-Hard 中，Q3D est. 使“第一次离开厨房就进餐厅”的比例在 π0.5 下为 73.5%、XR-1 下为 88.5%；进入诱饵房间的比例分别降到 25.5% 与 12.0%（§6.3 Table 7）。
- 一条 tour 可跨任务复用：tour 在任务执行前采集，不依赖具体任务，也不要求机器人演示或微调低层策略。
- 论文报告 Q3D est. 相对多个非 privileged planner 在 XR-1 的 Unseen-Hard 上有一致提升（paired permutation test，Holm 校正后多为 p=0.014；§E.10）。但 π0.5 下 full-task success 比较的校正 p 值多为 1.00，说明低层执行器与指标会改变结论强度。

**不能做什么/失败模式**

- **仿真到真实未验证**：只在仿真中改变布局；真实家庭、真实相机标定、真实里程计与用户视频质量均未测。
- **几何重建误差**：Q3D est. 仍落后 GT；论文把剩余差距主要归于 DA3 重建误差。在 π0.5 executor 的 Unseen-Hard 设置下，RGB-only planner 的提示准确率约 19–25%，接近 18.75% 随机基线，说明“看视频”不等于“会定位”。
- **低层成功率仍低**：Unseen-Hard 下最好的 open-weight 设置 SR 约 18.5%，任务长程、噪声大；placement rate 比 full-task success 更能反映部分进展。
- **planner 仍会选错目标**：oracle 只提供位置，不替 planner 选物体；指令错误、重复子任务、目标不可解析都会导致失败。
- **训练配方未完全隔离**：作者承认不同空间表示的训练流程不同，无法完全分离“3D 表示”本身的贡献；Q3D 还额外使用里程计与相机-机器人标定，RGB-only VLM 没有原则性接口使用这些信息。
- **tour 生成有任务信息**：C.3 的 tour 强制包含餐桌取景；§E.4 显示去掉强制取景对结果影响不一，且全房间 72 帧 tour 与两房间 48 帧 tour 长度不匹配，不能当作完全任务无关的 tour 消融。

### 6.1 隐含假设 (Hidden Assumptions)

- 任务开始时已有一条离线、静态环境的 tour；机器人不会在任务中更新“物体被移动后在哪里”的长期记忆。
- 相机内参/外参已知，机器人里程计可用；GT 变体还假设模拟器深度与位姿可用。
- 目标在场景中可解析，且 planner 能正确命名目标；空间提示只解决“怎么去”，不解决“去哪个物体”。
- 评测布局只改变空间结构，物体身份与厨房视觉风格仍在训练分布内。
- 低层执行器在不同 planner 之间固定，因此比较的是 planner 的空间表示，不是端到端联合训练。

## 7. 与相关工作对比 (Comparison)

| 方法/基线 | 关注点 | 架构与训练方式 | 适用场景 | 关键限制/结果 |
|------|------|------|------|------|
| Flat π0.5 / Flat XR-1 | 无 tour、无层级 | 直接任务条件 VLA；XR-1 用本文混合数据微调 checkpoint | 熟悉布局强，未见布局弱 | Unseen-Hard XR-1 PR 19.5%、SR 4.0% |
| Hier. no nav hint | 有子任务但无空间提示 | 高层预测子任务，不给距离/方向 | 检验“只分层是否足够” | 相对 flat 无明显提升；XR-1 Unseen-Hard PR 18.4% |
| Stock Qwen3-VL-4B planner | tour 作为 RGB 上下文，但无空间 midtraining | 子任务预测微调 | 检验通用 VLM 直接读 tour | 提示不准会伤害 Seen；XR-1 Unseen-Hard PR 25.7% |
| CS / CP / V3R | RGB 视频 + 隐式/几何监督 | CS 无几何；CP 相机位姿头；V3R 冻结 CUT3R 特征交叉注意力 | 空间 VLM 表示比较 | 域外提示准确率明显低于 Q3D；XR-1 下 PR 15.9–25.6% |
| Q3D est. geometry | 显式 3D 结构 | DA3 + 在线 SLAM → 5 cm 体素 + 3D RoPE | 论文最强可部署 open-weight 路线 | XR-1 Unseen-Hard PR 49.6%、SR 18.5%；仍受重建误差限制 |
| Q3D GT geometry | 显式 3D 上界 | 模拟器深度/位姿，privileged | 诊断几何误差上限 | XR-1 PR 54.6%；不可直接部署 |
| GPT-6 Astra | 通用 proprietary planner | 无任务特定微调；每 128 step 重规划；短记忆 | 零样本高层规划对照 | 未见环境导航提示不稳定；XR-1 PR 24.6%，低于 Q3D est. |

**面试 Tip**：被问到这篇论文时，先答“它把环境特定空间知识从 VLA 权重里拆出来，用单条视频 tour 的 3D 结构给导航子任务加极坐标提示”，再背三个数：XR-1 Unseen-Hard 的 placement 19.5%→49.6%、full-task success 4.0%→18.5%、Q3D GT placement 54.6%；最后主动补一句“这是仿真结果，真实家庭、标定误差与持续记忆尚未验证”。

## 8. 精读建议 (Reading Guide)

- **值得精读原文的人**：做多房间移动操作 benchmark 的研究者；做 VLA 分层规划/空间 VLM 的工程师；需要评估“单条视频能否替代环境微调”的部署团队。
- **建议章节路径**：先读 §3.2 的 oracle 动机实验 → §4 的层级接口 → §5.1/§5.3 的空间表示与泛化反转 → §6.1–§6.3 的评测协议与主结果 → §7.1 局限；附录重点看 §B.5（训练口径）、§D.2（DA3/SLAM）、§E.4（tour 消融）与 §E.10（配对检验）。
- **不值得精读的理由**：如果你只做单房间桌面操作、不关心空间表示或导航提示，读摘要与 §6 结论即可；如果你已熟悉分层 VLA 与 3D RoPE，重点只看其评测协议和失败模式。

---

[← Back to Theory](./README.md)

**关键引用链接**：论文 https://arxiv.org/abs/2612.24470