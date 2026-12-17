# 摄像头就够了：让 VLA 学会无力传感器的接触密集操作 (Camera is All You Need: Teaching VLA Contact-rich Manipulation without Force Sensors)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-17
>
> **论文**: Camera is All You Need: Teaching VLA Contact-rich Manipulation without Force Sensors
> **链接**: https://arxiv.org/abs/2612.24864
> **核心定位**: 把接触力从动作标签里拆出来：VLA 学“到达运动”，轻量 residual 从无传感器外部扭矩估计学“接触偏移”，无需力传感器。
>
> 证据版本：arXiv:2612.24864v1 HTML 全文（2026-12-15）；候选 metadata 摘要为截断文本，本稿未用它补写论文主张。来源记录未显示需以官方 PDF 覆盖摘要的冲突。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|------|------|
| 核心结论 | 在 compliant arm 上，演示中的 command–reach disparity 携带接触力；ExTra 用 reached-position VLA 预测运动、用 torque-conditioned residual 预测 offset。 |
| 适合精读 | 做 contact-rich VLA、无力传感器力觉估计、compliant control 的读者；重点看 §3.1、§3.3、§4.4、§4.5。 |
| 可以跳过 | 只关心纯视觉抓取或仿真 benchmark 的读者；本文没有仿真评测，且依赖 compliant position-controlled arm。 |
| 落地可行性 | 中高：不需力传感器、VLA 结构不变、residual 仅 1.02M 参数；但需要记录 command/reached，并做接触准静态假设。 |
| 主要风险 | 共享 residual 仅覆盖训练任务；跨机器人共享未验证；接触非准静态或控制器刚度变化会削弱 Eq.4。 |

💡 **X-Ray 开场**

接触密集任务不是“到了位置”就成功，还要“按多重”。论文发现：在 compliant arm 上，操作员命令一个略超过表面的目标，臂停在表面，命令与到达位置之间留下一个小 offset，这个 offset 近似对应外部关节扭矩。ExTra 因此不把力当额外输入塞给 VLA，而是让 VLA 只学 reached motion，再让一个小 residual 从无传感器估计的外部扭矩补回 contact offset。

📍 **研究全景时间线**

```text
[2023] ACT 使用 leader-arm commands，标签中保留 command–reach disparity
   → [2025] π0.5 / TA-VLA 等 VLA 与 torque-aware 方案发展
   → [2026] ExTra：把 motion 与 contact offset 分给两个模型，且不需要力传感器
   ← 当前位置；局限：共享 residual 仅限训练任务，未验证跨机器人共享
```

## 1. 核心架构/方法总览 (Overview / Architecture)

### 1.1 系统对比概览 (System Component Comparison)

| 模块 | 输入 | 输出 | 时序/频率 | 训练/推理差异 |
|------|------|------|-----------|----------------|
| Base VLA | 多视角图像 I_t、语言 ℓ、机器人状态 s_t | 未来 H=50 步 reached joint positions | 策略时间步 15 Hz；每 10 步重规划 | 先用 reached positions 微调并冻结；不读扭矩的 π0.5 为主骨干 |
| Torque observer | 关节运动、motor effort/控制力矩命令 | 估计外部关节扭矩 τhat_ext | 100 Hz | 用约 13 分钟无接触运动辨识动力学；运行时 momentum observer |
| Contact residual ρ | s_t、最近 L=31 帧扭矩历史、相对 motion plan | 接触偏移 δhat | 与策略同查询；只修正前 Hr=20 步 | 在冻结 VLA 的缓存预测上训练 3000 steps |
| Compliant controller | qhat^c = motion plan + offset | 关节命令 | 15 Hz 执行；每 10 步重规划 | KUKA 为 joint impedance，UR5e 为 joint admittance |

**逐模型归属**

- **π0.5**：主骨干；输入图像、语言、机器人状态，主实验不输入扭矩；单任务用 LoRA 微调 30,000 steps；共享版在四个 KUKA 任务上 full fine-tune 30,000 steps。
- **TA-VLA**：保留其发布的 π0 骨干；在 KUKA 上读 measured external joint torque，在 UR5e 上读 motor current；论文提及其 temporal history，但未给长度，不能把 ExTra 的 31 帧扭矩历史归给它。
- **FACT (Joint)**：基于 π0.5；读 measured external joint torque；未在 UR5e 评测。
- **FACT (Wrench)**：基于 π0.5；UR5e 直接读 wrist wrench，KUKA 上由 external joint torque 重建 flange wrench；无腕部传感器。
- **ExTra 变体**：保留各 VLA 骨干，但 base 改为 reached-position 标签，所有扭矩输入改为本文 sensorless estimate；每个 task/base 单独 residual，另有共享 π0.5 与共享 residual 设置。

**记忆机制不要混用**：H=50 是未来预测 chunk，不是历史上下文；L=31 是 residual 的扭矩历史输入长度；Hr=20 是 residual 修正步数；He=10 是实际执行并重规划的步数。论文未给出 TA-VLA/FACT/π0.5 的统一历史窗口。

### 1.2 关键机制 (Key Mechanism)

- **标签选择是核心**：reached-position 标签 q_{t+1} 只含运动；command 标签 q^c_t = q_{t+1} + Δ_{t+1} 同时含运动与接触偏移。
- **扭矩观测不能替代标签偏移**：Table 2 中，即使 TA-VLA/FACT 读 measured torque，改用 reached-position 标签后，12 个 policy–task 格从 51.3% 降到 3.8%。
- **residual 的基座必须是 reached-position VLA**：同一 residual 放在 command-trained base 上，三任务总体为 55.0%，低于 reached-position base 的 81.3%（Table 3）。
- **无传感器估计足够**：同一 reached-position π0.5 base，residual 用 sensor external torque 为 78.3%，用本文估计为 83.3%，差异不显著（p=0.64，Table 4）。

⚡ **Eureka Moment**：力已经在演示的 command–reach disparity 里；不要把它埋进单一动作标签，而应让 VLA 学 reached motion、让 residual 从外部扭矩学这个 offset。

### 1.3 信息流/架构图 (Flow / Diagram)

```text
图像 + 语言 + 状态
        ↓
   Base VLA（reached positions，冻结）
        ↓
  未来 H=50 步 motion plan
        ↓                        关节运动 + motor effort
        │                               ↓
        │                     Torque observer @100Hz
        │                               ↓
        │                     最近 L=31 帧 τhat_ext
        ↓                               ↓
   Contact residual ρ（s_t + plan + torque history）
        ↓
  δhat（前 Hr=20 步 offset）
        ↓
  qhat^c = motion plan + δhat
        ↓
  Compliant controller：执行前 He=10 步，15Hz，随后重规划
```

## 2. 数学核心 (Math Core)

📌 **Napkin Formula**：

```text
Δ_{t+1} = q^c_t - q_{t+1} ≈ -K^{-1} τ^{ext}_{t+1}
```

目标：把演示命令拆成“到达运动 + 接触偏移”，并让 residual 学偏移。

```text
Δ_{t+1} = q^c_t - q_{t+1}

Δ_{t+1} ≈ -K^{-1} τ^{ext}_{t+1}

qhat_{t+k}^{c} = qhat_{t+k+1} + δhat_{t,k}

δ*_{t,k} = q^c_{t+k} - qhat_{t+k+1}
         = Δ_{t+k+1} + (q_{t+k+1} - qhat_{t+k+1})

r(t) = K_O [p(t) - phat(t)]
dot r = K_O (τ^{ext} - r)
```

符号说明：

- q^c_t：t 步发出的 commanded joint position。
- q_{t+1}：下一时刻实际到达的 measured joint position。
- Δ_{t+1}：command–reach disparity。
- K：关节刚度；论文 KUKA/UR5e 均为 K=1000 Nm/rad。
- τ^{ext}：环境施加的外部关节扭矩。
- qhat_{t+k+1}：冻结 VLA 的 reached-position 预测。
- δhat_{t,k}：residual 输出的接触偏移。
- r：momentum observer 的外部扭矩估计；τhat_ext = r。

直觉：准静态接触时，命令变化很小，Δ 近似控制器偏转 e；簧式恢复力矩 K e 平衡外部扭矩，所以 Δ 与 τ^{ext} 成比例。residual 目标 δ* 主要就是 Δ，另含 base 的小运动预测误差。论文 Appendix C 显示 residual 输出由 disparity 主导：α=0.79–1.02，R²_Δ=0.62–0.83；motion error 项 β≤0.20，R²_m≤0.03。

## 3. 带数字走一遍：玩具例子 (Worked Example)

> 假设：一维关节、准静态、无噪声、K=1000 Nm/rad；环境施加的阻力矩 τ^{ext}=-10 Nm。

```text
Δ = -K^{-1} τ^{ext} = -(1/1000) × (-10) = +0.010 rad = 10 mrad
```

演示中实际到达 q_reach=0.200 rad，则命令应为：

```text
q^c = q_reach + Δ = 0.200 + 0.010 = 0.210 rad
```

VLA 在 reached-position 标签上预测 qhat=0.200 rad；residual 的目标为：

```text
δ* = q^c - qhat = 0.210 - 0.200 = 0.010 rad
```

若 residual 只输出 δhat=0.007 rad，则命令为 0.207 rad，接触偏移恢复比例 CFR≈0.007/0.010=0.70。验算：0.207-0.200=0.007 rad；若输出 0.010 rad，则 CFR=1.0。该例说明 residual 学的是 offset，不是整个动作。

## 4. 工程视角 (Engineering View)

- **时间预算**：策略时间步 15 Hz，Δt=1/15≈0.0667 s；预测 H=50 个未来帧 q_{t+1}…q_{t+50}，终点距当前参考 H×Δt=3.33 s，首末未来帧跨度为 (H-1)×Δt=49/15≈3.27 s。执行前 He=10 步，重规划周期 10×Δt≈0.667 s，约 1.5 Hz 重规划。
- **不要混用窗口**：H=50 是未来 chunk，不是历史上下文；L=31 是 residual 扭矩历史输入；若按 100 Hz 均匀采样，31 帧首末跨度为 30×0.01=0.30 s，但正文未明确该 31 帧与策略步的采样对应，不能把它当策略记忆窗口。
- **计算成本**：单臂 residual 1,020,274 参数；3000 steps、batch 256、学习率 1e-3，约 4 分钟/单 A100；VLA 冻结。运行时主要额外成本是 100 Hz observer 与轻量 residual。
- **部署约束**：需 compliant position-controlled arm，能记录 commanded/reached joint positions，并能报告 motor effort/控制力矩命令；需已知/给定控制器关节刚度 K，并辨识动力学参数、驱动增益与摩擦等。UR5e 无关节扭矩传感器，估计只确定到公共尺度，residual 对扭矩输入标准化可消除该尺度。

## 5. 数据与评测 (Data & Eval)

**预训练**：论文称使用预训练 VLA；π0.5 为主骨干，TA-VLA 保留 π0 骨干，FACT 基于 π0.5。论文未展开预训练数据配比；不推断代码/数据开放范围，候选 repo_url 为空。

**仿真评测**：无。所有报告结果为真实机器人。

**真实机器人设置**：KUKA LBR iiwa 7 双臂 + Robotiq Hand-E，四任务 Plug、USB、Button、Unplug；UR5e 上重复 Plug、Button。每任务每机器人 60 条 VR teleoperation 演示；目标物在 30×20 cm 区域随机；每 cell 20 trials、单一训练 seed；策略读 scene camera 与腕部 camera。成功标准为完全插入、按钮触发或插头分离。KUKA 为 joint impedance，UR5e 为 joint admittance；两者 K=1000 Nm/rad。

**关键实测**（Table 1）：KUKA 四任务平均，π0.5 从 40.0% 到 85.0%；TA-VLA 65.0% 到 85.0%；FACT (Joint) 51.3% 到 80.0%；FACT (Wrench) 47.5% 到 78.8%。共享 π0.5：command-trained 45.0%，per-task ExTra 76.3%，shared ExTra 77.5%。UR5e：π0.5 42.5% 到 82.5%，TA-VLA 62.5% 到 82.5%，FACT (Wrench) 77.5% 到 90.0%。

**离线指标**：CFR 衡量预测命令相对演示 disparity 的恢复比例；validation episodes 上 reached-position π0.5 的 CFR 0.00–0.03，加 residual 后 0.87–0.94；held-out USB 两条演示上，residual 0.77–0.86，command-trained π0.5 仅 0.54。

## 6. 能力与失败模式 (Capabilities & Failure Modes)

**能做**：在 compliant arm 上，用相机 VLA + 无传感器 torque estimate 完成插入、按压、拔插；提升多个 VLA 骨干；跨 KUKA iiwa 与 UR5e 迁移 Plug/Button；单 residual 可覆盖四个训练任务。

**不能做/未验证**：共享 residual 以 one-hot task 输入，只覆盖训练任务，未测 unseen task；未训练跨机器人共享 residual；base 与 residual 两阶段训练，未做联合训练；非准静态接触、快速变化命令或刚度显著变化会削弱 Δ≈-K^{-1}τ；Button 中命令持续移动，Eq.4 解释 70% disparity；UR5e admittance 有滞后，解释 74–78%；UR5e 无传感器估计 false contact 39.8%，不如 KUKA 的 0%。

### 6.1 隐含假设 (Hidden Assumptions)

- 接触近似准静态，关节速度/加速度可忽略。
- 控制器刚度 K 已知且近似恒定；UR5e admittance 的 ξ 在接触中近似 settle。
- 演示同时记录 commanded 与 reached joint positions，且 teleoperation 命令能表达“按压”。
- 相机与语言足以确定 reached motion；接触偏移由扭矩信号解释。
- motor effort 可报告且无接触运动足以辨识动力学与摩擦。
- 任务对象在演示随机范围内；未验证分布外对象或新接触物理。

## 7. 与相关工作对比 (Comparison)

| 方法 | 接触信号 | 动作标签/训练 | 是否把 motion 与 contact 分开 | 适用场景 |
|------|----------|----------------|-------------------------------|----------|
| ACT | leader-arm command 隐式携带 disparity | 单一策略学 command | 否 | 示范含接触偏移的模仿学习 |
| TA-VLA | motor current/扭矩 token | command-trained VLA | 否，扭矩作为输入 | torque-aware VLA |
| FACT | force/wrench conditioning | command-trained VLA | 否，力条件化动作 | 接触密集 VLA |
| ExTra（本文） | 无传感器 external torque estimate | reached-position VLA + residual | 是 | compliant arm、无力传感器 |

**面试 Tip**：被问“ExTra 和 residual policy 有何不同”时答：常规 residual 修一个已预测全动作的 base；ExTra 故意让 base 只学 reached motion，使 residual 的目标几乎就是 contact offset，从而把运动与接触解耦。

## 8. 精读建议 (Reading Guide)

- **值得精读原文的人**：做 contact-rich VLA 的研究者；要在无力传感器产线部署 compliant arm 的工程师；研究 command–reach disparity 与 torque observer 的控制背景读者。
- **建议章节路径**：先读 §3.1 与 Eq.1–4 理解 offset 的物理意义 → 再看 §3.3 的 residual 监督与 §4.4 的 base-label 消融 → 最后看 §4.5 与 Appendix A 的 torque estimator 对比；§2 相关工作可后读。
- **不值得精读的理由**：若不做真实机器人接触任务、已熟悉 momentum observer，或只关心仿真泛化，读摘要与 Table 1 即可。

---

[← Back to Theory](./README.md)

关键引用：论文链接 https://arxiv.org/abs/2612.24864；数据来自该论文 HTML v1 的 §3、§4、Table 1–4、Appendix A–E。