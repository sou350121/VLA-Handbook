# Auriga-Atom：冻结规划器与动作模型的分层组合 (Auriga-Atom: Hierarchical Composition of Deliberative Planners and Action Models for Bimanual Manipulation)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-27
>
> **论文**: Auriga-Atom: Hierarchical Composition of Deliberative Planners and Action Models for Bimanual Manipulation  
> **链接**: https://arxiv.org/abs/2612.40608
> **核心定位**: 把冻结的 deliberative VLM 规划器（System 2）与冻结的动作模型（System 1）通过三个权重解耦接口组合，在双臂仿真操作中同时降低 prefill token 并提升选择性委派后的完成率。  
> **版本说明**: 依据 arXiv:2612.40608v1（2026-12-24）正文。候选摘要为截断片段，止于“four-layer hierarchical control a…”，不含正文中的 52.3% 等实验数字；未发现其与正文摘要冲突，本文数字以正文和表格为准。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|---|---|
| 核心结论 | 论文实测：在 16 个 RoboDojo 任务、800 个对齐 episode 上，选择性委派达 52.25%（418/800），高于 System 2 单独 49.5%（396/800），同时总 token 少 14.1%、未缓存输入 token 少 15.5%。 |
| 适合精读 | 做分层 VLA／双臂操作／推理成本优化的人，重点看 §2 三接口、§4.1 轨迹修正、§4.2 Judge、§6.3 预设 Pareto。 |
| 可以跳过 | 只关心端到端联合训练或真实机器人接触控制的人，这篇主要是冻结组合与仿真系统评测。 |
| 落地可行性 | 中：接口和闭式 Refiner 易复现，但 Judge 需对每个动作模型 checkpoint 重新拟合与校准，且真实部署未验证。 |
| 主要风险 | 全部为确定性仿真且 deliberation 暂停；Judge 分布偏移、3D 接触点误差和 hand-back 姿态不匹配会限制迁移。 |

💡 **X-Ray 开场**：这篇论文问的是：既然 deliberative 规划器擅长毫米级几何检查但 prefill 很贵，反应式动作模型擅长接触执行却会漂移，能否不联合训练、只靠运行时接口把两者拼起来？论文的回答是：可以，但关键不是“接上一个动作模型”，而是同时管理条件输入、运行时监督和动作边界。对 VLA 研究者，这意味着系统比较单位应是“规划器 + 动作模型 + hand-back 契约”，而不是单个策略模型。

📍 **研究全景时间线**

```text
[2022] SayCan/Code as Policies：语言规划器 + 技能库
  → [2023] Diffusion Policy/ACT：动作 chunk 降低复合误差
  → [2024] π0/OpenVLA：VLA 规模化
  → [2025] Hi Robot、π0.5、Gemini Robotics、GR00T N1：分层或双系统
  → [2026] Auriga-Atom：冻结 System 2/System 1 + 三接口 + RoboAtomic
  ← 当前位置：仿真双臂、权重解耦、可换规划器；真实平台与联合双向接触仍开放
```

## 1. 核心架构/方法总览

### 1.1 系统对比概览

| 模块/模型 | 输入 → 输出 | 时序/频率 | 训练与开放范围 | 记忆/历史归属 |
|---|---|---|---|---|
| System 2 规划器（Auriga harness，主实验 gpt-6.2-sol） | 任务 g、计划 P_t、证据 E_t、工具回执 → 工具调用 h_t 或几何网关 A 调用 | episode 级决策；暂停仿真做测量/IK 预览 | 论文中冻结；未训练；模型权重开放范围未声明 | 维护 P_t、E_t；这是规划状态，不是视觉 keyframe 记忆 |
| Interface 1：条件接口 | 提示元组、头/腕图、本体感觉、active-arm mask、预算、可选 x* → 动作模型请求 | 每次动作模型重规划 | 无权重；外部模型用无状态 adapter | 可带 25 Hz 短滑窗与 K 个“动作起始”关键帧；System 2 经 A 改场景后按 epoch 清空 |
| Interface 2：监督接口 | 首 chunk 置信度、执行帧、预算 → 拒绝/继续/接管回执 | 首步前门控；执行中按 chunk 或自适应检查 | 可选 Judge 8.15M，只读；需按动作模型拟合 | 无跨 episode 学习记忆；用关键帧比较进度 |
| Auriga-Atom（System 1，VLA） | L3/L2/L1 指令 + 图像 + 状态 → 32×26 未来动作 chunk | 25 Hz 控制；32 步未来预测；执行 16、14 或 24 步前缀 | Qwen3.5 VLM + flow-matching action expert；3,500 条仿真示教；评估冻结；权重开放未声明 | 仅由 harness 提供历史帧；32 步 chunk 是未来预测，不是历史窗口 |
| Trajectory Refiner | 预测 chunk + System 2 的 x* → 修正后 chunk/减速尾 | 每个 chunk；m=4 步 hand-back 减速 | 零可训练参数；无需额外动作模型查询 | 无记忆 |
| RoboAtomic | 12 个动作模型 → 六维能力分 | 718 settings/model；3 种子用于 D4/D5 | 论文称将发布 benchmark suite 与 trajectories；未给代码仓库 | 是评测基准，不是控制器记忆机制 |

**外部动作模型归属**：WALL-OSS-1.0-lite、Era0、GigaBrain、WorldScape 在主闭环中作为冻结动作模型，经同一条件与监督 harness 接入，原生执行步幅分别约为 16、10、16、24 步；它们没有 confidence readout，因此不启用置信度门控。论文没有说明这些模型的权重新训练或开放范围，不能把 Auriga-Atom 的 K 关键帧记忆归给它们。

### 1.2 关键机制

- **控制层与指令层分离**：四层是 Planning、Delegation & Supervision、Action Generation、Actuation；三级指令是 L3 全局任务、L2 子任务、L1 每臂原子命令。前者回答“谁控制”，后者回答“指令多细”。
- **历史帧与未来预测必须分开**：25 Hz 滑窗是已观测历史；K 个 keyframe 是较早动作起点处的已观测帧；32×26 是未来动作 chunk。K 不是等间隔采样，不能计算 `(K−1)×Δt`；未来动作若预测 t+1 到 t+H，终点距当前参考是 `H×Δt`。执行前缀 16/14/24 也不是记忆窗口。
- **三接口补三类边界损失**：I1 解决 stale memory 与 prompt mismatch；I2 用门控、idle-arm clamping、视觉监督和接管回执解决静默失败与被动臂漂移；I3 用 `x*` 锚定抓取中心并用减速尾解决 mid-chunk 退出跳变。
- **选择性委派而非全面放权**：紧公差装配和 6-DoF 对齐走几何网关 A；短、分布内、接触丰富子任务才交给动作模型。

⚡ **Eureka Moment**：冻结模型能否组合成功，取决于它们之间有没有可测量的“3D 锚点、置信度、停止契约”；规划器和动作模型本身不是唯一决定因素。

### 1.3 信息流/架构图

```text
System 2（episode 级）
  ├─ 几何网关 A：测量 3D / 预览 IK / 直接精动
  └─ 委派请求 h_t = (L3, L2, L1_seq, 预算, x*)
        ↓ Interface 1：条件 + epoch 记忆 + adapter
   D：委派与监督
        ├─ Interface 2：首 chunk 门控 → 执行 → 视觉监督/接管
        └─ System 1：Auriga-Atom 预测未来 32 步动作
              ↓ Interface 3：x* 信任域对齐 + hand-back 减速
           IK / 25 Hz 执行 → 回执 r_t + 新观测 o_{t+1}
        ↑
System 2 验证回执，更新 P_t 与后续委派
```

## 2. 数学核心

📌 **Napkin Formula**

```text
只在 p0 ≥ τ_admit 时把未来 chunk 交给 System 1；成功收益 G 与失败恢复 C 的盈亏平衡为 p* = C/(G+C)
```

先给目标：用校准置信度决定“是否委派、执行多长”；用闭式几何修正降低边界误差。

**准入与两档执行前置长度**

```text
p* = C / (G + C)
若 p0 < τ_admit，则在任何物理步前拒绝

H_exec(p) = H_short，若 p < τ_warn 或存在运动学压力
          = H_long，若 p ≥ τ_warn 且运动学正常
```

变量：G 为一次干净委派节省的期望 planner token，C 为失败后的恢复成本；论文配对成本给出 token 盈亏平衡 0.196（G=1.654M，C=0.404M），部署阈值 τ_admit=0.28，警告边 τ_warn=0.48。M4/M5 的两档前缀为 14 或 24 步；M1–M3 使用固定 16 步。**这些不是统一记忆长度。**

**闭式抓取对齐**

```text
c_k = p_k + R_k·ℓ
Δ = x* − c_k

若 ||Δ|| ≤ ε：
δ_i = min(1, i/k) · min(1, ρ/||Δ||) · Δ
p_i' = p_i + δ_i
否则保持原 chunk
```

变量：p_k 是闭合锚点位置，R_k 是姿态，ℓ 是到指中点的固定偏移；ρ=2 cm 是信任域，ε=5 cm 是意图门限。该式保证位移有界、从 0 连续爬升，并保留姿态、夹爪时序和被动臂。

**只看未来的只读 Judge**

```text
Q(o_t, m_t, g_s, A_t, b_t) = Pr(Y_s = 1 | o_t, m_t, g_s, A_t, b_t)
q_t = σ(z_t)
m_s = min_{t∈s} q_t

p_t = σ((logit(q_t) + β) / T)
```

论文实测校准参数为 T=3.171、β=−1.7285。Judge 读取候选未来 chunk `A_t` 与剩余预算 `b_t`，但动作模型 token 从不反向关注 Judge；因此动作输出保持 bit-identical，阈值可与模型权重解耦。

## 3. 带数字走一遍：玩具例子

以下均为**假设算例**，用于验算论文机制，不是新增实验。

**假设 A：时序与窗口区分。** 设控制频率 25 Hz，`Δt=0.04 s`。若从当前参考 t 预测 t+1 至 t+32，则终点距 t 为 `32×0.04=1.28 s`，首末未来动作跨度为 `(32−1)×0.04=1.24 s`。若 M5 实际执行 24 步前缀，最后执行动作距 t 为 `24×0.04=0.96 s`，首末执行动作跨度 `23×0.04=0.92 s`。历史上 K=2 或 10 个 keyframe 不是均匀采样，不能套用 `(K−1)Δt`；Track I 的“8 秒真实历史”是对照诊断设置，也不是所有实验共有的 K 窗口。

**假设 B：门控。** 取论文配对成本 G=1.654M、C=0.404M，则 `p*=0.404/(1.654+0.404)=0.196`。若某请求假设 `p0=0.25`，虽高于盈亏平衡，但低于 τ_admit=0.28，按部署规则应零步拒绝。按简化期望，若放行净收益为 `0.25×1.654−0.75×0.404=+0.1105M token`；系统仍拒绝，说明 τ_admit 是保守阈值，受召回、恢复轮次和校准风险影响，不是纯 token 最优。

**假设 C：抓取对齐。** 设预测抓取中心相对 `x*` 的残差为 `Δ=(3,4,0) cm`，则 `||Δ||=5 cm`，刚好过 ε；ρ=2 cm，闭合锚点 k=4。于是 `δ_4=min(1,4/4)×min(1,2/5)×(3,4,0)=(1.2,1.6,0) cm`，锚点残余 3 cm；第 i 步位移为 `i/4×(1.2,1.6,0)`，每步变化范数 0.5 cm。若 `||Δ||=6 cm>ε`，原 chunk 不变。

## 4. 工程视角

- **成本结构**：System 2 在动作模型执行时不耗 planner token，因此规划成本随委派子任务数而非动作步数增长。论文实测 M5 每 episode 未缓存输入加监督器 token 为 353.1k，System 2 单独为 417.8k；总 token 2.37M 对 2.76M。外部动作模型为 372.4k–407.2k，并未全面超过 M5。
- **控制频率与边界**：25 Hz 控制、250 Hz 物理，每个控制步含 10 个物理子步。32 步预测 chunk 并不等于一次执行 32 步：M5 为 24 或 14 步前缀，其他预设不同。hand-back 的 `m=4` 步减速只沿未执行 chunk 尾插入；论文报告 89 个 moving hand-back 的中位速度跳变由 7.3 降到 1.7 mm/step。
- **运行时保护**：idle-arm clamping 覆盖已派发前缀；holding-state guard 防止已夹持物体被误释放；视觉监督器按 chunk 或自适应触发，接管时立即停止动作模型并返回结构化 receipt。Judge 延迟约 6.3 ms/chunk。
- **部署约束**：预算是“调用上限 144 步，可一次扩到 216 步”并保留 20% recovery reserve；不同实验的 cap、stride、K 都不同，不能把某一预设的 24 步前缀或 10 个关键帧当成所有实验通用配置。

## 5. 数据与评测

**训练数据与预训练/微调（仿真）**：Auriga-Atom 用 35 个 RoboDojo 任务、每任务 100 条示教，共 3,500 条双臂 ARX X5 仿真 episode；由本体速度/夹爪变化推断 L1 边界，再由 VLM/LLM 生成 L1/L2 标签，得到 14,498 个 subtask 与 51,209 个 bimanual atom。模型为 Qwen3.5 VLM 加 flow-matching action expert，训练时可经 `K_C,V_C` 更新 VLM，部署评估冻结。Judge 另用 34 个任务族、每族 100 布局的闭环 rollout 训练，当前 Judge 不跨动作模型 checkpoint 迁移。

**仿真评测设置**：RoboAtomic 对 12 个动作模型，每模型 718 settings，跨四 track、六维 D1–D6；论文报告 8,616 个 nominal settings、11,784 个计分 trial（D4/D5 三 seed 共用分母）。Auriga-Atom 综合分 45.97，第二名 WALL-OSS 38.95；D2 为 31.23，D5 Macro Joint SR 为 74.54±4.66、Macro Retention 95.83±0.93。主闭环在 16 个 RoboDojo 主动操作任务、每系统 800 个对齐 episode 上评测，每个任务 50 个布局；主表所有行使用 gpt-6.2-sol high effort。M2/M4 只用 80 个 Clean-API episode，不能与 800 episode 行直接同分母比较。

**主结果条件**：M5 的 418/800（52.25%，Score 58.04）对 System 2 的 396/800（49.5%，Score 55.51），89 胜 67 负，McNemar p=0.092；论文只称方向性提升，未称统计显著。四个外部动作模型在相同条件与监督 harness 下为 47.25%–49.12%，但无置信度门控；Precision 子集最高下降 8.67 pp（WALL-OSS），deposit_coin 下降 14.0 pp。选择性路由下，12.8% 物理步交给动作模型；254 个实际执行步的 episode 上，完成率与 System 2 持平于 74.4%，但高负载接触任务 token 明显下降；净增 22 个完成全部出现在动作模型零执行步的 546 个 episode 中，作者将其解释为“抑制有害委派”与“执行有益委派”同样重要。

**Refiner 与 Judge 的限定结果**：抓取套件 60 布局、两轮中，闭式对齐把闭合误差中位数 2.04 cm（288 次闭合）降至 0.23 cm（289 次），95% bootstrap CI 为 [−2.19,−1.61] cm，亚厘米闭合由 11% 升至 67%；但在 16 任务 80 episode 上仅 35/80→41/80，p=0.26，作者明确将端到端通过率增益视为未解决。Judge 在 2,899 个 L2 attempt 上，1,000 updates 达 90.69% 准确率/0.9801 AUROC，部署 3,000 updates 为 86.24%/0.9784，失败召回 98.21%；31.7% 的失败在第 1 个 decision 触发，82.5% 在 8 个 decision 内触发。

**真实机器人设置**：没有。全部基准是 Isaac Sim/RoboDojo 确定性物理仿真，规划 deliberation 时暂停仿真；论文明确将 actuator latency、joint compliance、未建模摩擦、非暂停观测陈旧和真实安全限位列为限制。因此不能据此声称真实双臂平台已可用。

## 6. 能力与失败模式

- **能做什么**：在双臂仿真中把紧公差几何操作留给 System 2，把分布内接触子任务交给动作模型；通过门控在零物理步拒绝低置信度请求；通过闭式修正稳定抓取闭合与 hand-back；通过冻结接口在不重训 Auriga-Atom 的情况下换规划器。45 个匹配 episode 的 gate-disabled 探测中，规划器从 gpt-6.2-sol 换到 gpt-6.3-astra 后，耦合完成率由 24/45（53.3%）到 40/45（88.9%），单独新规划器为 36/45（80.0%），总 token 4.41M 到 2.44M；但只有一轮、且处于 logging-only 置信度模式。
- **不能做什么**：不能仅凭自然语言保证 6-DoF hand-back 兼容。plug_in_charger 的 5 个失败 episode 审计中，动作模型 5/5 完成开抓，但 4/5 返回的夹持姿态与插孔轴不对齐，导致反复重抓直至超时。该任务在 16 任务主套件之外，属于失败机制审计，不是主指标。
- **其他失败模式**：外部模型精度子集下降；宏观 L2 委派下门控很少触发（每次运行 1–3 次），因此 scored macro 相对 unscored 无稳定收益；无 Judge 的外部模型绕过置信度门控；同步紧密双臂接触在全部测试模型中仍困难；x* 只给 3D 位置，不约束物体在夹爪中的姿态。

### 6.1 隐含假设

1. System 2 能可靠测量 3D 接触点 x*；Refiner 继承 x* 误差，不修正错误接近轴或抓后滑移。
2. 成本比 G/C 与校准参数在部署分布保持稳定；论文自己报告 raw ECE 0.264、温度缩放后可到 0.046，但 prompt 变化仍造成 logit 偏移，需要 β/T 修正。
3. 仿真暂停使规划器拥有“最新状态”；真实异步系统会出现观测陈旧、延迟与力/速度安全约束。
4. 关键帧记忆足够替代连续历史；论文的 K 值和 flush 机制是系统设计，不等于已证明对所有长程任务最优。
5. 外部动作模型适配器只解决格式与 stride；其内部记忆、动作头时序和失败模式并未被统一。

## 7. 与相关工作对比

| 方法 | 关注点 | 架构/耦合 | 训练方式 | 3D 接触通道与记忆 | 适用场景 |
|---|---|---|---|---|---|
| Hi Robot | 开放指令分层 | 高层 VLM + 低层 π0 | 高层 VLM 在合成交互数据上微调 | 仅语言子目标；论文指其无持久 episodic memory | 开放语言指令 |
| π0.5 / Gemini Robotics / GR00T N1 | 双系统基础模型 | 规划与动作专家共享或联合训练 | 联合训练/蒸馏，换 backbone 成本高 | 取决于模型；本文不展开 | 端到端通用机器人 |
| Auriga 原版 | 单环 deliberative harness | System 2 通过几何网关写每个动作 | 冻结 VLM + 工具调用 | 有 3D 工具，但无冻结动作模型委派 | 高精度长程规划，prefill 贵 |
| Auriga-Atom | 冻结组合与运行时边界 | 四层 + 三接口；System 2/1 均冻结 | 规划器不训练；动作模型独立训练；Judge 后拟合 | x* 3D 通道；分层条件；K keyframe + epoch flush | 仿真双臂，选择性委派与成本控制 |
| RoboAtomic | 诊断评测 | 四 track、六维 | 不训练控制器 | 不是记忆机制 | 分离评测能力胶囊 |

**面试 Tip**：被问到“这和普通分层 VLA 有什么区别”时，答：不是把 VLM 当高层、策略当低层就结束，而是把边界做成三个可测接口：条件与 epoch 记忆、运行时置信度/接管、闭式动作修正；并且明确区分已观测历史帧与未来动作 chunk。

## 8. 精读建议

- **值得精读原文的人**：做推理成本控制或 agent harness 的 VLM 研究者；做双臂操作、需要选择性委派与失败接管的系统工程师；需要设计“冻结模型组合”评测协议的人。
- **建议章节路径**：先读 §2.3 三接口和 §4.2 Judge → 再看 §6.3 预设与 Pareto → 然后读 §4.1 Refiner 与 §5 RoboAtomic；可跳过大量参考文献细节和未采用模型的全排行榜，除非要做基线横向复现。
- **不值得精读的理由**：如果不做机器人学习、只关心单模型端到端训练，或已熟悉分层 VLA 且不关心运行时门控，读摘要与主表即可。论文未提供真实机器人验证，也没有给出可据以直接复现的代码仓库；在提供的正文记录中仅见“将发布 benchmark suite 与 evaluation trajectories”的作者承诺。

---

[← Back to Theory](./README.md)

关键引用：[Auriga-Atom 论文](https://arxiv.org/abs/2612.40608)。