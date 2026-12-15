# Lento 1.0：以最小完备接口解锁实时通用机器人使用智能体 (Lento 1.0: Unlocking Real-time Generalist Robot-Use Agents via Minimal-Complete Interfaces)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-15
>
> **论文**: Lento 1.0: Unlocking Real-time Generalist Robot-Use Agents via Minimal-Complete Interfaces
> **链接**: https://arxiv.org/abs/2612.18627
> **核心定位**: 针对基于大 VLM 的 RUA 延迟高、开源紧凑 VLM 操纵弱的问题，用 Min ARI、纯仿真闭环轨迹 SFT 和 RUAInfer 服务栈，把 27B 开源 VLM 推到接近 GPT-6 Astra 的仿真成功率与亚秒级（网络排除）真实动作延迟。
> **依据版本**: 提供的 arXiv HTML 全文 v1（2026-12-11）；候选摘要为截断片段，未用于补写。来源记录未显示官方 PDF 与元数据摘要不一致。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|------|------|
| 核心结论 | 在 ARI 表达力接近饱和处训练 CoT-free 27B 策略，可在约 6.6k 仿真闭环轨迹下逼近专有大模型，并用 serving 把真实延迟压到 0.89s（网络排除） |
| 适合精读 | 如果你做 agentic robot control、低延迟多模型 serving、仿真到真实迁移，重点看 §2、§4.3、§5 |
| 可以跳过 | 如果你只关心端到端 VLA 预训练、灵巧手/力控装配，这篇距离中等 |
| 落地可行性 | 中：接口和运行时设计可复用，但强依赖 RGB-D 标定、MolmoPoint、云 GPU 与稳定网络 |
| 主要风险 | Min ARI 是 operating regime 而非普适最优点；3D relative motion 仍有明显差距；真实定量仍以 Franka 为主 |

💡 **X-Ray 开场**  
机器人用大模型时，慢在远程 API、冗长 CoT 代码和不断膨胀的视觉历史；开源紧凑 VLM 则卡在不会把语言和图像落到精确动作。论文的答案是先把 VLM 与机器人之间的动作-反馈接口收缩到“最小完备”，再用闭环失败恢复轨迹做 SFT，最后用共享观测、前缀 KV、Observer 和云边重叠把延迟打下来。对 VLA 研究者，它的价值不在新动作头，而在说明接口设计和闭环监督如何决定有限数据下的泛化与实时性。

📍 **研究全景时间线**

```text
2023 Code as Policies / RT-2 → 2024 SWE-agent（ACI）/ RoboCasa
→ 2025 OpenVLA / π0.5 / VLABench → 2026 GPT-6 Astra
→ [2026 Lento 1.0] ← 当前位置
局限：Min ARI 不是普适最优点；3D contact alignment、灵巧手与力控仍未解决
```

## 1. 核心架构/方法总览

### 1.1 系统对比概览

| 模块 | 输入 | 输出 | 时序/频率 | 训练/推理归属 |
|------|------|------|-----------|----------------|
| Lento 27B Policy | 任务指令、当前图像、机器人状态、语义图、历史 cell/receipt | 一个 canonical Python cell | 每个 decision turn 输出一次；无显式 CoT | Qwen3.8-27B 经纯仿真闭环 SFT；LoRA r=64、α=64，冻结 ViT |
| Observer | 运动前参考帧与当前帧、Gripper intent 等压缩标量 | 干扰判定/中断信号 | 动作中检查；Policy 生成期间可每 0.1s 交错检查；非固定控制频率 | 复用 Lento 的 27B 权重，history-free 成对对比 |
| MolmoPoint | 当前 RGB 与自然语言 query | 像素坐标，再由深度反投影为世界坐标 | 每次 ground/move_pose 调用时 | 冻结的 Molmo2-8B，不随 Lento 训练 |
| 语义图工具 | 当前多视角 RGB-D | 紧凑 object-relation 表 | 每个 motion boundary 刷新 | FastSAM-x + SigLIP2，默认推理组件 |
| 执行器 | Python cell | 结构化 execution receipt 与新状态 | 每个 turn；单 cell 最多 32 次 primitive 调用、600s、60 cells/episode | 同步执行，stdout/stderr 仅审计不回灌 |
| RUAInfer | 共享观测、Policy/Observer/感知请求 | action packet、中断、KV/会话控制 | 每 turn 与动作中；云边预结算重叠 | 推理服务栈，不改变策略训练 |

**上下文与记忆归属（逐组件）**

| 组件 | 记忆机制 | 注意 |
|------|----------|------|
| Lento Policy | 历史 cells 与 receipts 作为 append-only cached KV prefix；当前状态与当前图像作为可替换 live tail；历史图像被剪枝 | 不是固定 K 帧视频记忆；上下文由 cell/receipt 历史与当前 tail 决定 |
| Lento Observer | 只对比旧参考帧与当前帧，静态提示缓存，查询长度 O(1) | 不保留 episode 历史，不触碰 Policy KV cache |
| MolmoPoint | 只处理当前 RGB 查询 | 不承担跨 turn 记忆 |
| Base Qwen | 同 harness 的 zero-shot 基线，在相同 I* 接口下运行 | 本文未对其做 Lento 式 SFT，不能把 Lento 的 prefix 机制归给它 |
| GPT-6 Astra | 默认 unconstrained coding、多轮交互、低 reasoning effort | 专有模型；本文未给出其内部记忆实现，不能与 Lento prefix 混同 |

### 1.2 关键机制

- **Min ARI（I*）**：五个核心 primitive 为 ground、move_pose、move_delta、set_gripper、finish；移动与双臂通过 navigate_to、move_base、move_torso、arm 绑定扩展，不新增能力类型。ground/move_pose 用自然语言 query 经冻结 MolmoPoint 定位，再按 RGB-D 反投影到世界坐标。
- **Bias-variance 解释**：接口过窄会缺 grounded reaching 或多轮反馈，产生 approximation bias；接口过宽会引入冗余 API 与无约束编码，同一动作有多种写法，抬高有限数据学习方差。论文的 ARI sweep（3 seeds，加权 LIBERO-Pro/RoboTwin/RoboCasa）中，GPT-6 Astra 从 unconstrained 63.5% 到 Min ARI 61.3%，去掉 grounded reaching 降至 41.2%，去掉多轮反馈降至 18.1%；Base Qwen 在同一 I* 下仅 3.3%。作者据此主张 inverted-U，但也明确 I* 是 operating regime，不是唯一最优点。
- **能力对齐的闭环 SFT**：训练数据约 6,584 条仿真轨迹、108,251 个 Python cells，来自 LIBERO-130、RoboTwin、RoboCasa Seen、RoboPainter Seen；由 GPT-6 Astra、Claude Opus 5.5 等在多轮仿真中采集，经模拟器成功过滤、去 CoT、规范化到 I*。监督重点是 semantic-spatial grounding、3D relative motion、failure-to-recovery，而不是只学无错演示。
- **CoT-free 但保留 thinking 能力**：机器人控制时 enable_thinking=False，只输出短 canonical Python cell；通用多模态评测时重新开启 thinking mode，论文称可保留大部分预训练能力。

⚡ **Eureka Moment**：把动作-反馈层收缩到表达力接近饱和的最小完备接口，让 27B 开源 VLM 在有限 SFT 数据下把 grounding、3D relative motion 和闭环自纠错内化，而不是靠外显 CoT 或无限工具。

### 1.3 信息流/架构图

```text
任务指令 ℓ + 当前图像 o_t^img + 状态 s_t + 语义图 + 历史(a,r)
        ↓
Lento 27B Policy（CoT-free）
        ↓ 一个 canonical Python cell a_t
执行器：ground/MolmoPoint + move_pose/move_delta/set_gripper/...
        ↓
结构化 receipt r_t + 新状态
        ↓
下一轮；失败则在 cell 内分支或下一 turn 重试
        ├─ Observer：旧参考帧 vs 当前帧，动作中检查 → mid-motion stop
        └─ Cloud-Edge：settling 期间预上传/预编码，停止后只传最终位姿
```

## 2. 数学核心

📌 **Napkin Formula**：

```text
J* − J(π̂) = approximation bias + estimation error
接口太窄 → bias 大；接口太宽 → 有限数据下方差大
```

**目标**：用 ARI 定义的策略类 Π_I，在 N 条轨迹下逼近 oracle 成功率 J*。论文给出的分解为：

```text
J* − J(π̂_{I,D})
= [J* − sup_{π∈Π_I} J(π)]
+ [sup_{π∈Π_I} J(π) − J(π̂_{I,D})]

Estimation Error ≤ O(sqrt(C(Π_I) / N))
```

| 符号 | 含义 |
|------|------|
| J* | 无约束 oracle 策略的任务成功率 |
| Π_I | ARI I 诱导的可实现策略类 |
| π̂_{I,D} | 从固定数据集 D 学到的紧凑 VLM 策略 |
| N = |D| | 轨迹数 |
| C(Π_I) | 策略类的有效复杂度 |
| 第一项 | approximation bias：接口能表达什么 |
| 第二项 | estimation error / learning variance：有限数据下学得多难 |

**直觉**：Min ARI 不是“工具越少越好”，而是让接口刚好覆盖必要能力；再少会出现表达缺口，再多则把有限监督分散到大量等价代码写法上。

**SFT 目标**：只对当前 Python cell token 计算 per-cell 归一化 NLL，system、历史、状态和图像 token 全部 mask：

```text
L_SFT(θ)
= −(1/|D|) Σ_{(h_t,a_t)∈D}
  (1/|a_t|) Σ_{j=1}^{|a_t|}
  log π_θ(a_{t,j} | h_t, a_{t,<j})
```

**上下文与 prefix 拆分**：

```text
h_t = [ℓ, (a_1,r_1), ..., (a_{t-1},r_{t-1}), s_t, o_t^img]

h_t = [ cached KV: ℓ || (a_1,r_1) || ... || (a_{t-1},r_{t-1}) ]
      || [ live tail: s_t || o_t^img ]
```

这里 o_t^img 是当前多视角图像，不是历史帧集合；历史以 cell/receipt 文本进入 cached KV，旧图像被剪掉。Observer 进一步把查询写成与 episode 长度无关的成对对比：

```text
h_{t,m}^{obs} = [ ℓ_obs || r̃_{t,m} || o_{t,0}^{ref} || o_{t,m}^{cur} ]
|h_{t,m}^{obs}| = O(1)
```

**语义定位与反投影**：

```text
p_surf = ( T_{world←c} [ d K_c^{-1} [col,row,1]^T, 1 ]^T )_{1:3}
p_goal = p_surf + Δp_offset
```

变量：c 为相机，K_c 为内参，T 为相机到世界外参，d 为像素处深度，Δp_offset 为任务偏移。直觉：27B 策略负责“选哪个语义目标”，MolmoPoint 负责像素级定位，深度几何负责抬到 3D 世界点。

## 3. 带数字走一遍：玩具例子

以下为**假设示例，非论文实测**，只用于验算 Eq.1 的 inverted-U 直觉。设 J*=100，N=10,000，误差界取 10·sqrt(C/N)。

| 接口 | sup J | C(Π_I) | 估计误差界 | 学习后 Ĵ ≈ sup−误差 | 总 gap |
|------|-------|--------|------------|----------------------|--------|
| 表达不足 | 60 | 4 | 0.2 | 59.8 | 40.2 |
| unconstrained coding | 90 | 144 | 1.2 | 88.8 | 11.2 |
| Min ARI 附近 | 89.5 | 25 | 0.5 | 89.0 | 11.0 |

验算：Min ARI 的 bias 为 10.5，比 unconstrained 的 10 略大，但学习误差从 1.2 降到 0.5，总 gap 11.0 略优于 11.2；表达不足则 bias 40 直接主导。这个例子说明“接口更全”不一定更好，关键看有限数据下复杂度代价。

**时间语义校验（假设）**：若 Δt=0.5s、K=5 个历史采样帧，首末跨度是 (5−1)×0.5=2.0s；若从当前 t 预测 t+1 至 t+H 且 H=5，终点距 t 是 5×0.5=2.5s。两者不是同一概念。本文不预测连续未来视频 chunk；实际上下文只保留当前 o_t^img，历史是 cells/receipts，不能把未来 chunk 或 K 帧窗口直接当成本文记忆窗口。

## 4. 工程视角

| 环节 | 论文实测 | 口径与条件 |
|------|----------|------------|
| 仿真 inter-action 延迟 | 0.57s 中位（1×B300）；0.93s（8×H100）；1.92s（8×A800） | 图 12；中位端到端动作间延迟，不含仿真机器人运动时间 |
| 真实 Franka E2E | Lento 0.89s 均值、0.97s 中位；GPT-6 Astra 11.10s 均值、7.71s 中位 | 表 3；稳态每动作，排除网络上传抖动与首动作 warmup；Lento 在 8×H100 服务 |
| 相对速度 | 对 GPT 均值 12.5×、中位 7.9×；对 Base Qwen 2.8× | 表 3 文本；不是所有网络条件下都成立 |
| Prefix KV | 正文称最高 70%；附录 13.1.3 报 LIBERO 67.59%、RoboTwin 79.03%（来源内部数值不一致，原文未解释） | 论文 §5.1.2/附录 13.1.3；有界上下文 |
| Full history → prefix | 平均 E2E 1.705s → 1.444s；episode 81.97s → 77.97s | 表 17；8×H100、LIBERO-10、Observer 开启 |
| Observer | 172.4ms 仿真 / 416.8ms 真实；>98% 计算与运动重叠 | 表 16；动作中检查，不是固定控制周期 |
| 真实干扰恢复 | 有/无 Observer 均 8/10；中位 E2E 2.03s → 1.74s；episode 88.3s → 78.9s | 表 6；含机器人-云网络传输，10 episodes |
| 云边预结算 | observation-to-policy wait 1,380ms → 97ms，14.2× | 表 7；物理 Franka，pre-settling overlap |

**工程含义**：延迟优化不是单独把 VLM 推理加速，而是拆成三段：云端多模型共置与 speculative decoding，减少 policy/perception 串行；prefix context 把历史图像从每轮 prompt 中拿掉；云边 overlap 把上传/编码藏到机械臂 settling 后面。代价是系统耦合更强：需要共享观测缓冲、会话级中断/KV 驱逐、GPU 共置与稳定网络。

**不能混用的设置**：离散操纵多为逐 turn 的 canonical cell，单 cell 中位 54–97 tokens；RoboPainter 是 20Hz 流式 brush-tip pose，单次调用最多 200 步。论文没有给出一个“所有实验共有的动作 chunk 长度”或“固定记忆窗口”。仿真标准评测在转轮间暂停物理以隔离策略质量；LIBERO-Dynamic 与真实机器人则让物理持续运行。

## 5. 数据与评测

**预训练与 SFT 分开看**：Lento 从 Qwen3.8-27B 初始化，论文只做纯仿真 post-training，不做 RL、不用真实机器人数据。训练数据 6,584 episodes / 108,251 cells；其中 train 6,253 / 102,865，held-out validation 331 / 5,386。四源构成为 LIBERO-130 1,649/20,632、RoboTwin 2,296/25,163、RoboCasa 1,870/54,124、RoboPainter 769/8,332。5,815 个离散操纵 episode 通过原生模拟器成功 predicate；769 个 RoboPainter episode 用连续 canvas Mean IoU 监督。所有 unseen generalization suite 与真实机器人数据均未进入训练。

**训练配方**：冻结预训练 ViT，只对语言模型 attention 的 q/k/v/o_proj 加 LoRA；5 epochs，峰值 LR 2×10⁻⁵，AdamW，BF16 FSDP2，最大上下文 262,144 tokens；loss 只覆盖当前 Python cell。论文报告 3 个随机种子；仿真评测为 3 seeds，并评估 lowest-validation-NLL checkpoint。

**仿真评测**：8 个 benchmark、10 个 split，其中 4 个 seen held-out test、6 个 zero-shot unseen；指标为 SR、RoboPainter Mean IoU、RoboColiseum 0–100 score。Lento、Base Qwen、GPT-6 Astra 走相同 harness；Prior Open RUAs 的 Table 1 数字来自各自原生 harness，不能当作同 harness 对比。主要结果：全 10 split 平均 Lento 52.44% vs GPT-6 Astra 54.40%、Base Qwen 7.04%；seen 平均 56.90% vs 53.78%；unseen 平均 49.47% vs 54.82%。Lento 在 LIBERO 84.87% vs 80.00%、RoboTwin 64.00% vs 54.00%、LIBERO-Pro 76.67% vs 84.00%、VLABench 65.50% vs 79.80%、RoboLab 55.50% vs 63.89%、RoboColiseum 59.00% vs 76.10%；RoboCasa-Unseen 8.33% vs 4.17%，RoboPainter-Unseen 31.82 vs 20.94 Mean IoU。RoboCasa-Seen Lento 39.21% 低于 GPT 55.88%。

**能力级诊断**（表 2）：Target Grounding 60.31 vs GPT 78.83、Base 21.07；Relative-Motion-Only 39.35 vs 51.21、Base 0.79；Recovered Success Rate 46.55 vs 47.31、Base 10.28。Recovered 指标定义为：

```text
Recovered Success Rate = (S − F) / N × 100%
```

S 为成功 episode 数，F 为零 execution_failed 的无错成功数；它衡量“全部 episode 中靠恢复完成的占比”，不是给定失败后的条件恢复概率。

**消融**（表 4；所有 SFT 行均为 matched LIBERO-only SFT，GPT-6 Astra 行为零样本参考而非 SFT）：direct pixel 29.46 → semantic query 51.00；unconstrained coding 的 Qwen SFT 24.45 → Min ARI 51.00（GPT 零样本参考 76.92 → 74.81）；offline compiled cells 14.08 → closed-loop SFT 51.00；GPT 单轮 open-loop 35.47 → 多轮 closed-loop 76.92。这些数字支持“接口规范 + 失败恢复监督”是有限数据下的关键，而不是单纯模型规模。

**真实机器人**：定量主实验为单臂 Franka，四个桌面 suite ×10 episodes，zero-shot；Lento 平均 82.5%，Base Qwen 30.0%，GPT-6 Astra 97.5%。Lento 在 Multi-Object 10/10、Lighting 7/10、Tablecloth 8/10、Instruction Following 8/10；GPT 为 10/10、10/10、10/10、9/10。平均 episode time：Lento 70.8s、Base 83.4s、GPT 165.9s。ARX X5 与 YAM 为跨 embodiment 定性 rollout，未给同等规模定量表。动态干扰实验为 10 episodes、5 类扰动各 2 次；LIBERO-Dynamic 为 40 tasks、0.03m/s 连续漂移。通用多模态保留在六个 suite 上以 thinking mode 评估，正文只给图 8 与 AIME 2026 93.96% 等局部数字，未列全部分数，不能补写。

## 6. 能力与失败模式

**能做什么**：在 seen 仿真任务上超过或接近 GPT-6 Astra；zero-shot 迁移到未见 simulator/embodiment 的仿真 split；在 Franka 上处理多物体、光照/桌布扰动、指令关系与人类中途干扰；保留 thinking mode 的通用多模态能力，并在真实机器人上完成白板绘画、解方程、物理 Sudoku、字母拼写等 zero-shot 任务。跨 ARX X5/YAM 的钢琴、抽屉、分类、擦布、键盘输入为定性展示。

**不能做什么/仍失败**：3D relative motion 是最大 residual gap，整体 39.35 vs 51.21；在 VLABench、RoboLab、RoboColiseum 的 relative-motion-only 差距尤其大。Target grounding 仍低于 GPT-6 Astra；真实成功率 82.5% 低于 97.5%。RoboCasa-Unseen 仅 8.33%，接近 floor。系统不支持多指灵巧手、高速动态抓取、可变形物 shaping、合规力反馈装配；这些会重新引入 approximation bias。真实定量主要是 Franka 四 suite，跨 embodiment 仍以定性为主；云边延迟依赖网络与 GPU 共置。

### 6.1 隐含假设

- **Min ARI 不是普适最优点**：作者明确说它是 finite-data、CoT-free、紧凑 VLM 的 practical operating point；模型规模、数据量 N 或 RL 预算变化后，最佳接口可能右移。
- **定位与深度可靠**：MolmoPoint 的像素定位、RGB-D 标定、深度有效性是 grounding 的前置条件；论文未证明在强遮挡、透明/反光物体上仍稳定。
- **闭环反馈足够结构化**：策略依赖 execution receipt 的 status、pose、gripper 等字段；如果底层控制器回报噪声大或延迟，恢复逻辑会退化。
- **仿真标准评测暂停物理**：标准 turn-based 仿真在推理时暂停物理，隔离策略质量；真实在线动态只由 LIBERO-Dynamic 与物理实验部分覆盖。
- **延迟口径不等于全链路**：0.89s 是网络排除、排除 warmup 的稳态每动作；表 6 含网络时中位为 1.74s。不能把 0.89s 当作任意网络下完整 wall-clock。
- **跨 embodiment 证据不均**：Franka 有 4×10 episodes 定量；ARX/YAM 主要是 qualitative rollout，不能外推为同等成功率。

## 7. 与相关工作对比

| 方法 | 接口/CoT | 训练与数据 | 代表结果 | 适用场景 |
|------|-----------|------------|----------|----------|
| Base Qwen3.8-27B | 同 harness 的 Min ARI，无 CoT | zero-shot，无机器人 SFT | 全 10 split 7.04%；Franka 30.0% | 诊断模型侧能力缺口 |
| PEAR-27B | 原生 harness，显式 CoT 约 3.2k tokens/turn | 多轮仿真 RL | LIBERO 74.4%；LIBERO-Pro 57.4（62.1†）；RoboLab 22.1/37.3 | 强 RL、可接受长 CoT |
| CaPtain-4B | 原生 harness，显式 CoT | LIBERO SFT + privileged critic RL | LIBERO 73.8%；LIBERO-Pro 68.6%；RoboTwin 22.6% | 小模型 + 特权 critic |
| RoMA-27B | 原生 harness，显式 CoT | 5,000 合成环境 SFT+RL | LIBERO-Pro 56.1†；RoboLab 39.3% | 环境规模化 RL |
| GPT-6 Astra | unconstrained coding，低 reasoning effort | 专有，未在论文中训练 | 全 10 split 54.40%；Franka 97.5%，11.10s E2E | 强泛化但高延迟 |
| Lento 1.0 | Min ARI I*，CoT-free | 约 6.6k 纯仿真闭环轨迹 SFT，无 RL/真实数据 | 全 10 split 52.44%；Franka 82.5%，0.89s 网络排除 | 实时、有限数据、开源权重 RUA |

> 数据开放范围按论文归类：Lento 被称为 open-weight；论文称开源 RUAInfer/RLark 运行栈，但训练数据是否完整发布未在正文给出可核验清单，本文不推断。GPT-6 Astra 为专有模型；Base Qwen 与 prior open RUAs 的开放范围按其各自来源，不能与 Lento 的训练数据混同。

**面试 Tip**：被问“为什么不用更强工具/更长 CoT？”时，先回答“有限 SFT 数据下接口复杂度会变成学习方差”，再补“Lento 的收益来自 Min ARI + 失败恢复监督 + serving 共设计，而不是单一模型规模”。

## 8. 精读建议

- **值得精读原文的人**：做多模态具身 Agent 的研究者；需要把 VLM 策略部署到真实机器人、关心延迟/吞吐/模块边界的工程师；研究仿真到真实 zero-shot 迁移与闭环自纠错的人。
- **建议章节路径**：先读 §2 理解 ARI 与 bias-variance → 再看 §4.3 的受控消融 → 然后 §5 的 RUAInfer 延迟拆解 → 最后 §3.4 的真实机器人条件与表 3。§7 相关工作可在需要定位 PEAR/CaPtain/RoMA 时再扫。
- **不值得精读的理由**：如果你只关心端到端 VLA 的预训练目标、动作头结构或灵巧手/力控控制，这篇的核心是 RUA 接口与 serving，不是 VLA 层新架构；读摘要与表 1、表 3 即可。

---
论文链接：https://arxiv.org/abs/2612.18627  
[← 返回 Theory 索引](./README.md)