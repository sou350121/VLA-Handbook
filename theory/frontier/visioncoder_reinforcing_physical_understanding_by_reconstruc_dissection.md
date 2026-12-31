# VisionCoder：把世界重建为可执行代码以强化物理理解 (VisionCoder: Reinforcing Physical Understanding by Reconstructing the World as Executable Code)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-31
>
> **论文**: VisionCoder: Reinforcing Physical Understanding by Reconstructing the World as Executable Code
> **链接**: https://arxiv.org/abs/2612.48731
> **核心定位**: 用“对象级可执行物理程序重建”替代静态问答或机器人控制监督，在冻结视觉编码器与 projector 的条件下，通过物理门控 RL 获得可迁移的物理先验。
>
> 版本说明：以下依据提供的 arXiv:2612.48731v1 HTML 全文（页面日期 2026-12-30）。候选摘要为截断片段，与全文摘要一致，未用于补写正文；本文以全文中的 Table、公式与附录为准。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|---|---|
| 核心结论 | 论文报告：让 MLLM 从交互视频重建可执行 MuJoCo MJCF 程序，并用物理引擎验证，再把最终程序的物理门控回报用于 RL，可零样本迁移到视觉编码、空间 VQA 和仿真机器人操控。 |
| 适合精读 | 如果你在做多模态具身 Agent、程序化世界模型、仿真到真实迁移或物理理解后训练，重点看 §1.1、§2、§5 和 §6。 |
| 可以跳过 | 如果你只关心真实机器人实机部署或端到端 VLA 动作策略，这篇论文没有真机实验，距离中等。 |
| 落地可行性 | 中：核心依赖可仿真 3D 资产、MuJoCo 评测器和多轮 agent harness；论文未给出真实机器人平台结果，也未提供可核验代码仓库链接。 |
| 主要风险 | 奖励由隐藏参考资产的行为定义；评测以 MuJoCo 仿真为主，真实世界噪声与真机部署未验证；多对象长时任务已在 RoboCasa365 上评测，但单对象预训练带来的提升较小（9.5%→11.1%）。 |

💡 **X-Ray 开场**

这篇论文问的是：能否不依赖机器人轨迹或人工 QA 标签，仅靠 3D 资产和物理引擎，教会 MLLM 理解物体“怎么被支撑、怎么运动、受力后怎么响应”？它的做法是让模型把观测视频重建成可执行的 MuJoCo 程序，再在物理引擎里检查重建是否可站立、可接触、可关节活动、受力后是否合理。对 VLA 研究者而言，这意味着“物理理解”可以被外化为对象级可执行程序，而不是只停留在静态答案或机器人动作监督上。

📍 **研究全景时间线**

```
2023  Code as Policies：用程序控制机器人
        ↓
2024  Real2Code、URDFormer 等真实到仿真/铰接物体重建工作
        ↓
2026  VisionCoder（本文）：对象中心、可执行物理程序、物理门控 RL
        ← 当前位置：把“重建”变成可验证 RL 任务，而不是只做资产恢复
        ← 局限：单对象仿真、强依赖参考资产与 MuJoCo 评测
```

## 1. 核心架构/方法总览 (Overview / Architecture)

### 1.1 系统对比概览 (System Component Comparison)

| 模块 | 输入 | 输出 | 时序/频率 | 训练与推理差异 |
|---|---|---|---|---|
| 任务定义 | 两阶段视频 V、复合关键帧 K、对象类别、总质量、地面网格间距 m | 任务 q=(V,K,m) | 每个对象一个任务；视频包含静止环绕与推拉释放两阶段 | 训练与评测都使用同一任务定义；论文没有未来帧预测任务 |
| 策略模型 | 视觉 token、交互历史 h_t、工具观察 o_t | 动作 a_t、最终 MJCF 程序 c_τ | 多轮 agent loop；VisionCoder-Sim 的 RL rollout 与验证用 90-turn budget，外部迁移基准使用各自 native budgets | SFT 与 RL 都冻结视觉编码器与 multimodal projector；RL 中 MoE router 可训练并做 routing replay |
| Agent harness | shell、文件编辑、图像检查、计划更新工具 | 工作区状态 z_t、观察 o_t | 120-turn 采集预算；完成过滤要求不超过 110 turns | 训练时把参考资产与评测器隔离在工作区外；奖励只给最终提交程序 |
| 物理评测器 | 最终提交程序 c_τ、隐藏参考资产 c_ref | 物理行为 rollout、门控与奖励 R | 仅在完整轨迹结束后对最终提交程序评测；不是控制频率 | 确定性、非可微物理仿真；不训练 learned verifier |
| 训练阶段 | SFT：587 条自生成高分轨迹；RL：60 个 on-policy RL step | VisionCoder-SFT、VisionCoder | SFT 为 2 epochs、78 updates；RL 为 60 steps | 先自举 SFT 冷启动，再在同一对象内做 RLOO 优势估计 |

> 注意：论文中的 60 个 “RL step” 指 60 次 on-policy 更新轮次，不是视频时间步或机器人控制频率；G=8 是每个对象采样的轨迹条数，不是上下文帧数。

### 1.2 关键机制 (Key Mechanism)

- **Code as Generator**：输入不是让模型直接回答“物体是什么”，而是要求模型写出一个可执行的 MJCF 程序，使程序在 MuJoCo 中的几何、接触、关节和受力行为同时解释视频的两个阶段。
- **行为等价而非代码匹配**：隐藏参考资产 c_ref 只用于渲染视频和生成参考行为；评测比较的是执行结果，不比较代码 token 或语法。因此结构不同但动力学等价的程序可以得到相同信用。
- **物理门控**：任何缺失、不可解析或物理不可行的提交都得到 R=0。论文列出六项硬检查：MJCF 干净加载、显式碰撞几何、重力下静止平衡、无穿透、可动部件持续运动学连接、数值稳定。
- **动力学加权**：可行提交按 scale、shape、articulation、behavior 四轴加权；权重为 3/18、4/18、7/18、4/18，articulation 与 force-response 合计 11/18，即 61.1%。
- **冻结视觉通路**：两个训练阶段都冻结 vision encoder 和 multimodal projector；SFT 还冻结 PLE、QSA 与 MoE router；RL 阶段仅 vision encoder 和 projector 保持冻结，其余语言模型模块（包括 MoE router）可训练，其中 MoE router 使用 routing replay 稳定训练。作者用这一点主张：下游提升来自语言模型内部的物理推理变化，而不是视觉 token 被重新编码。

⚡ **Eureka Moment**：关键不是“让模型写代码”，而是把物理可行性做成乘法门控，再把最终程序在物理引擎中的行为回报变成 RL reward；这样视觉上合理但物理上漂浮、穿透或关节错误的程序会直接拿零分。

### 1.3 信息流/架构图 (Flow / Diagram)

```
对象视频 V + 关键帧 K + 标量元数据 m
                │
                ▼
        多轮 agent harness H
  写 MJCF → 本地 MuJoCo 试跑 → 看渲染/差异 → 修订
                │
                ▼
          最终程序 c_τ
                │
                ▼
   隔离容器中的确定性物理评测器
   六项硬检查 → 通过？ ──否──→ R = 0
                │是
                ▼
   scale + shape + articulation + behavior 加权
                │
                ▼
   RLOO 同对象组内优势 → on-policy RL 更新
```

> 论文没有“历史帧窗口/未来预测窗口”的设定：输入是已观测视频与关键帧，输出是可执行程序。若把多视角关键帧均匀采样，首末跨度应为 (K-1)×Δt；但论文未报告 K 的帧数和 Δt，不能据此反推动作 chunk 长度或记忆窗口。90/120 turn 是 agent 交互轮次，不是记忆窗口。

## 2. 数学核心 (Math Core)

📌 **Napkin Formula**

```
在物理可行集合内，最大化候选程序与隐藏参考资产的行为一致性
```

先给目标：用物理引擎把“重建”变成可验证的前向问题。

```text
Y_c = S(c; U)
Y_ref = S(c_ref; U)

c* = argmax_{c ∈ C_phys(q)} F(Y_c, Y_ref)
```

变量说明：

| 符号 | 含义 |
|---|---|
| c | 候选 MJCF 可执行程序 |
| c_ref | 隐藏参考 3D 资产；只生成观测与参考行为，不作为目标代码 |
| S | MuJoCo 物理仿真器 |
| U | 统一物理探针集合，包含静止稳定性检查与受控力驱动 |
| Y_c, Y_ref | 候选与参考资产在同一探针下的行为 rollout |
| C_phys(q) | 通过六项硬检查的物理可行程序集合 |
| F | 几何与动力学一致性评分 |

门控奖励：

```text
R(τ,q) = w_scale·s_scale + w_shape·s_shape
       + w_joint·s_joint + w_beh·s_beh,   若 c_τ ∈ C_phys(q)
       = 0,                              否则

(w_scale, w_shape, w_joint, w_beh) = (3,4,7,4)/18
```

其中 articulation 与 behavior 合计 11/18，约 61.1%。评分轴包括：尺度对数比、闭合/打开姿态多视角轮廓 IoU、Hungarian 匹配后的关节类型/轴/枢轴/范围/扫掠体积、以及开启阈值、驱动力响应、释放后静止姿态与稳定性。

同对象 RLOO 优势：

```text
A_qi = R_qi - (1/(G-1))·Σ_{j≠i} R_qj
```

论文设 G=8；若同一对象 8 条轨迹的奖励极差 max R - min R < 0.08，则该组被跳过。保留组中所有 8 条轨迹（包括零奖励失败）都进入优势计算，且组内优势和为零。

MoE 稳定化目标：

```text
J_B(θ) = (1/N)·Σ_{q∈B}Σ_{i=1}^{G}Σ_{k∈M_qi}
         A_qi · sg[min(2, p_qik(θ)/p_qik^roll)] · log p_qik(θ)
```

`sg[...]` 表示 stop-gradient，`p_qik^roll` 是 rollout 引擎概率，`p_qik(θ)` 是训练器概率，`N` 对所有可训练 token 归一化。论文用 R3 重放 expert routes，并用 TIS 限制跨引擎概率漂移；报告 R3 在 40 个 MoE 层上平均覆盖率 99.99%，平均绝对 NLL 差 0.00097，裁剪比例平均 0.003%。

直觉：奖励不是“像不像图”，而是“在相同物理探针下行为像不像隐藏资产”；门控防止漂浮、穿透和错误关节拿静态外观分；RLOO 只在同一对象内部比较，避免把对象难度误当成策略质量。

## 3. 带数字走一遍：玩具例子 (Worked Example)

> 以下为假设数值，用于验算公式，不是论文实验结果。

假设某候选程序通过六项硬检查，四个分项为：

```text
s_scale = 0.8
s_shape = 0.7
s_joint = 0.6
s_beh   = 0.5
```

则：

```text
R = (3×0.8 + 4×0.7 + 7×0.6 + 4×0.5) / 18
  = (2.4 + 2.8 + 4.2 + 2.0) / 18
  = 11.4 / 18
  = 0.6333
```

验算动力学占比：

```text
静态部分 = (2.4 + 2.8) / 18 = 5.2 / 18 = 0.2889
动力学部分 = (4.2 + 2.0) / 18 = 6.2 / 18 = 0.3444
总奖励 = 0.2889 + 0.3444 = 0.6333
```

若同一对象采 8 条轨迹，该候选奖励 0.6333，其余 7 条平均奖励 0.55，则：

```text
A = 0.6333 - 0.55 = 0.0833
```

该候选获得正优势。若它未通过任一硬检查，则 R=0，直接失去竞争机会。这个例子说明：门控是乘法开关，动力学分项虽然权重高，但只有在物理可行后才被计入。

## 4. 工程视角 (Engineering View)

- **训练成本**：论文报告 SFT 使用 587 条轨迹、500 个对象、约 61.86M tokens，2 epochs、78 updates，在 8×H200 上约 11 小时；RL 为 60 steps、每步 16 个不同对象、每对象 G=8 条 rollout，共覆盖 960 个唯一对象。这里的“step”是更新轮次。
- **多轮交互成本**：在 VisionCoder-Sim 中，RL rollout 与验证使用 90-turn budget；外部迁移基准使用各自的 native budgets；SFT 采集使用 120-turn budget，过滤要求 110 turns 内完成。上下文窗口 256K tokens，历史超过 196,608 tokens 自动摘要。论文报告在上下文中超过 30 张渲染图时，一次模型调用约 7.0 秒，而原生 Codex CLI 约 22.5 秒，固定墙钟预算下可多 15–20% turns。
- **评测确定性**：奖励由非可微物理仿真确定性给出，不训练 learned verifier；这降低了 reward model 漂移，但要求评测器与资产管线高度工程化。论文报告 6,311 个参考资产全部通过物理检查；644 个资产审计中参考自评均分 0.980；渐进损坏实验从 0.988 降到 0.186；30 个对抗完整性测试通过；采集阶段 5,410 个有效提交零运行时失败。
- **MoE RL 稳定性**：rollout 用 4 个 2-GPU vLLM 副本，训练用 Megatron 8-way context/expert parallelism，同一批 8×H200。R3 重放 40 层 MoE 路由，TIS 截断比例平均 0.003%，梯度范数保持在 0.008–0.021。工程含义是：跨推理/训练引擎的 MoE 路由与概率漂移必须显式处理，否则长轨迹 on-policy RL 容易不稳定。
- **条件性分析**：如果要在新资产域落地，最大瓶颈不是模型推理，而是资产清理、MJCF canonicalization、物理探针和评测器一致性；论文的 canonicalization 会移除用户添加的地面、freejoint、actuator、equality、tendon、keyframe、sensor，并重置重力与时间步。任何依赖这些标签的任务都需要重新设计评测。

## 5. 数据与评测 (Data & Eval)

### 5.1 后训练数据与训练设置（非从零预训练）

| 项目 | 论文内容 |
|---|---|
| 基座 | Qwen4-35B-A3B |
| 环境 | VisionCoder-Sim，6,311 个交互式 3D 对象，1,309 类；6,161 训练 / 150 验证 |
| 资产来源 | 六个公开仓库聚合为五组来源；候选 17,790，元数据过滤后 8,567，视频检查后 6,726，最终 6,311。来源包括 Objaverse、PhysX-Omni、UniPhysGen、GRUtopia、SimReady/Palatial |
| 监督信号 | 无人工 QA 标签、无参考代码、无机器人轨迹；以隐藏参考资产的行为作为参考 |
| SFT | 从零样本 Qwen4-35B-A3B 采集 6,491 条轨迹，5,410 条有效；保留 587 条满足 R≥0.75、完整性检查、主动视觉检查、110 turns 内完成且每对象最多 2 条的轨迹，覆盖 500 个对象 |
| RL | 60 steps；每步 16 个不同对象、每对象 G=8；三阶段课程把每批 hard zero-score 对象从 4 提到 5、再到 6；跳过奖励极差 <0.08 的组 |
| 冻结/可训练 | SFT 冻结 vision encoder、projector、PLE、QSA、MoE router；RL 冻结 vision encoder 与 projector，MoE router 可训练并做 routing replay |
| 数据开放范围 | 作者声称将公开发布确定性评测器、资产整理与验证脚本、agent harness 和模型权重；论文未给出可核验代码仓库链接，不能视为已经开放 |

### 5.2 仿真评测设置

| 评测域 | 设置 | 关键结果（论文 Table 1/2） |
|---|---|---|
| VisionCoder-Sim 验证 | 150 个任务，平均规则奖励 | Qwen4-35B-A3B 0.476；SFT 0.555；VisionCoder 0.665 |
| 3DHarnessBench | 100 个任务，60 分钟上限，2-run mean | Chamfer 0.019→0.012（约 -37%）；SigLIP2 0.901→0.922 |
| CC-HARD | 128 个任务，100 calls，2-run mean | VisualScore 0.879→0.956；CLIP 0.848→0.926 |
| DrawAI-Bench Lite | 80 个任务，100 calls，2-run mean | SSIM 0.677→0.726；Edge F1 0.571→0.603 |
| VSI-Bench | 5,130 个视频问题，32 个均匀帧，8 任务非加权平均；单次、无工具 | 30.3%→33.7%，+3.4 个百分点 |
| MMSI-Bench | 1,000 个多图问题；单次、无工具 | 51.0%→53.5%，+2.5 个百分点 |
| RoboDojo | 1,020 episodes：34 tasks×10 layouts×3 seeds | 26.3%→29.8%，+3.5 个百分点；Score 31.4→35.0 |
| RoboTwin 2.0 | 750 episodes：50 tasks×15 seeds | 54.9%→60.1%，+5.2 个百分点 |
| RoboCasa365 | 1,500 episodes：50 tasks×30 seeds | 9.5%→11.1%，+1.6 个百分点 |

机器人操控统一使用 HexaShell 作为 agent harness，禁用 prebuilt skills，并在相同 layouts 与 seeds 下比较。论文还报告：按官方加权，SFT 在 RoboDojo、RoboTwin 2.0、RoboCasa365 三个操控套件上均低于基座，而 physics-verified RL 反转下降；但 RoboDojo 的 per-task Score 中 VisionCoder-SFT 为 27.6，略高于基座的 27.2（per-task SR 均为 22.4%），因此该下降结论应限定在官方加权指标。appearance-only RL 在 CC-HARD 上达到 0.960，接近甚至略高于 full 的 0.956，但在 RoboDojo 与 RoboTwin 2.0 上进一步下降。

### 5.3 真实机器人设置

论文没有报告真实机器人本体部署或真机实验；所有机器人操控结果均为仿真评测。任何“可迁移到真实机器人”的说法都应视为待外部验证，而不是论文已证实的结论。

## 6. 能力与失败模式 (Capabilities & Failure Modes)

**能做什么：**

- 单对象可执行重建：从两阶段视频恢复尺度、外形、关节连接与受力响应；定性例子中把漂浮盖子、分离把手、穿透圆盖修成可稳定驱动结构，奖励约 0.80–0.89。
- 跨格式视觉编码迁移：虽然只在 MJCF 上训练，论文报告 Blender、HTML、SVG 生成均有提升。
- 无工具空间 VQA 的选择性提升：VSI-Bench 的提升集中在 Route planning +10.8、Room size +6.5、Relative direction +6.1、Object size +5.8 个百分点；Object count +0.3、Appearance order -2.1、Absolute distance -1.0 个百分点，说明非几何子任务基本不变或略降。
- 推理效率：论文报告在 8 个迁移基准中的 7 个减少 reasoning tokens，RoboTwin 2.0 减少 43%（84.1k→48.0k），3DHarnessBench 减少 40%（123.0k→74.1k），CC-HARD 增加 6%。

**不能做什么 / 边界：**

- 细拓扑不占优：3DHarnessBench 的 median Betti error 从 0.770 升到 0.824，论文解释为 primitive assembly 对细孔洞/腔体信号不足。
- 多对象长时任务较弱：RoboCasa365 仅从 9.5% 到 11.1%，论文认为单对象预训练对多对象长时厨房任务帮助较小。
- SFT 会伤操控（按官方加权）：SFT 在 RoboDojo、RoboTwin 2.0、RoboCasa365 的官方加权指标上均低于基座；但 RoboDojo 的 per-task Score 为 27.6，略高于基座的 27.2（per-task SR 同为 22.4%），不能泛化为所有指标都下降。appearance-only RL 在操控上继续变差。
- 仍与前沿闭源模型有差距：论文 Table 2 中 GPT-6 Astra、Opus 5.5 在操控任务上仍明显更高；这里只作上下文，不是同条件受控比较。
- 没有真实机器人、没有真实噪声、没有在线自适应；奖励依赖隐藏参考资产与统一物理探针。

### 6.1 隐含假设 (Hidden Assumptions)

- 可仿真的 3D 资产足够代表目标物理世界；如果资产缺失或物理参数错误，奖励会把模型推向错误行为。
- 两阶段视频足以暴露全部关键力学属性；但遮挡、摩擦、质量分布等隐变量可能无法从视频中辨识。
- 单对象重建得到的先验可以迁移到多对象操控；论文只给出了有限支持，RoboCasa365 提升较小。
- 冻结视觉通路后，语言模型内部的变化足以解释迁移；但 agent harness 的工具使用与多轮试错仍可能影响结果。论文用 harness 控制实验（Table 4）报告：相同权重换 Codex CLI 与 VisionCoder Agent 只有小幅非方向性波动，固定 harness 后 SFT/RL 仍提升。
- “无人工标签”不等于零数据工程：公开资产整理、MLLM 元数据过滤、视频检查和参考自评仍是必要管线。

## 7. 与相关工作对比 (Comparison)

| 方法/基线 | 关注点 | 训练信号 | 适用场景 | 论文中的定位 |
|---|---|---|---|---|
| Code as Policies | 程序化机器人控制 | 机器人控制任务 | 固定模拟器/机器人 | 让模型写控制程序，不是重建对象 |
| Real2Code、URDFormer 等 real-to-sim | 几何/铰接恢复 | 重建或资产管线 | 资产恢复 | 不后训练通用 MLLM |
| CodingDINO | 多格式视觉编码 | 视觉编码 RL | 2D/3D 代码生成 | 直接多格式训练；论文提醒基座与数据不同，不能当同条件比较 |
| Qwen4-35B-A3B | 基座模型 | 无本文后训练 | 通用 MLLM | 受控对照 |
| VisionCoder-SFT | 自举 SFT | 587 条自生成轨迹 | 单对象重建 | 视觉编码提升，VQA 混合，操控下降 |
| VisionCoder | 物理门控 RL | 最终程序的物理回报 | 单对象重建 | 三域零样本迁移；论文主张物理验证是关键 |
| Appearance-only RL | 仅尺度与闭合轮廓 | 无物理门控、无运动奖励 | 消融 | CC-HARD 接近 full，但操控显著更差 |

**面试 Tip**：被问到时可以答：“VisionCoder 的核心不是让模型直接输出机器人动作，而是用可执行 MJCF 重建把物理可行性变成 reward；最有说服力的证据是 appearance-only RL 在 2D 视觉编码上能追平，但在 RoboDojo/RoboTwin 上反而下降，说明物理门控和动力学奖励才是迁移到具身控制的关键。”

## 8. 精读建议 (Reading Guide)

- **值得精读原文的人**：做多模态具身 Agent 的研究者；需要评估“对象级物理先验能否替代机器人数据”的工程师；研究可执行世界模型与物理评测器的读者。
- **建议章节路径**：先读 §3.1–3.3 理解 Code as Generator 与物理门控；再看 §4.2–4.3 和 Table 1–3 看跨域迁移与消融；最后读附录 A.2 与 B.2 看评测器阈值和 MoE RL 稳定性。可跳过大量相关工作铺陈。
- **不值得精读的理由**：如果你不做机器人学习、不关心仿真物理评测，或已经熟悉 MuJoCo/MJCF 与 agentic RL，读摘要和 Table 1–3 即可；论文没有真机结果，不能替代真实平台验证。

---

[← Back to Theory](./README.md)

关键引用：[VisionCoder](https://arxiv.org/abs/2612.48731)