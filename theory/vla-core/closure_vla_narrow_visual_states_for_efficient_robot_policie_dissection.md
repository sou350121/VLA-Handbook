# CLOSURE-VLA：用窄视觉状态换取高效机器人策略 (CLOSURE-VLA: Narrow Visual States for Efficient Robot Policies)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-06
>
> **论文**: CLOSURE-VLA: Narrow Visual States for Efficient Robot Policies
> **链接**: https://arxiv.org/abs/2612.05230
> **核心定位**: 冻结 VLA 骨干，把 512 个视觉位置拆成 64 个全宽位置与 448 个 128 维窄状态，保留原位置注意力寻址，换取 OpenVLA-OFT 全策略 1.34×、匹配前缀 π0/π0.5 1.30×/1.31× 加速。
>
> **证据边界**: 本文依据 arXiv:2612.05230v1 [cs.RO] 03 Dec 2026 的 HTML/PDF 正文写作。来源记录中的 candidate abstract_snippet 在 “prefix key/valu” 处截断，且缺少正文摘要中的 96.35%/96.95%、1.91×/1.34× 等数字；本文不拿该截断摘要补写或替代正文主张。论文正文提到 Code/HF weights，但未给出可核验 URL，本文不列代码仓库。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|------|------|
| 核心结论 | 论文实测：OFT 上 96.35% 平均成功率 vs dense 96.95%，decoder-trunk P50 25.75 ms vs 49.16 ms（1.91×），full-policy P50 70.99 ms vs 94.78 ms（1.34×）；π0/π0.5 对 matched-prefix dense 的 full-policy 加速为 1.30×/1.31×。 |
| 适合精读 | 如果你在做 VLA 推理加速、视觉 token 压缩、冻结骨干适配、动作 chunk 蒸馏，重点看 §3.1–§3.3、§4.3 与 Appendix C。 |
| 可以跳过 | 如果你只关心真实机器人泛化、新任务泛化或端到端重训练，这篇距离中等；实验只在 LIBERO 仿真。 |
| 落地可行性 | 中。冻结骨干 + 轻量适配路径清晰，但每个 suite 需额外 102.4 MiB 部署文件，且真实接触/时序未验证。 |
| 主要风险 | 对 dense 有掉点，尤其 π0 Goal/Long；位置与读出更新的独立贡献在论文中仍不确定；注意力质量不等于读出敏感性。 |

💡 **X-Ray 开场**  
这篇论文解决的是：VLA 每次出动作都要把几百个视觉位置按全宽跑一遍，太贵。它发现：不必删掉大多数 patch，也不一定合并它们；可以保留每个 patch 在 attention 中的“地址”，但把非关键位置压成低维状态，让它们仍能生成 Q/K/V 并逐层更新。对 VLA 研究者意味着：加速不一定等于“少看几个 token”，也可以是“保留位置、降低宽度”，并用教师读出蒸馏把窄路径对齐到冻结骨干。

📍 **研究全景时间线**

```
2023  RT-2 把机器人控制写成自回归 token 预测
2025  OpenVLA-OFT 并行预测 8 步动作 chunk，512 个视觉位置全宽
2025  π0 / π0.5 用 flow matching 生成连续动作 chunk
2026  CLOSURE-VLA：64 个全宽位置 + 448 个 128 维窄状态
        ↑ 本文位置：在“删 token / 合并 token”之外，走“保位置、降宽度”
局限：仅 LIBERO 仿真；跨机器人、真实接触与安全失败处理未验证
```

## 1. 核心架构/方法总览 (Overview / Architecture)

### 1.1 系统对比概览 (System Component Comparison)

> 逐模型归属：下表不把 OFT 的 8 步 chunk、π0/π0.5 的 10 步 denoising、5 命令执行混为同一个“记忆窗口”。

| 模型/骨干 | CLOSURE 作用位置 | 视觉预算 | 动作解码/执行 | 训练监督 | 记忆/缓存机制 | 论文实测 |
|---|---|---|---|---|---|---|
| OpenVLA-OFT | block 0 全宽；共享前缀后，blocks 1–31 的 native FFN 只处理 64 个视觉位置 | 64 个全宽视觉位置 + 448 个 width-128 窄状态；两视角共 512 个视觉位置 | joint decoder 含 56 个 action slots；action head 输出 8×7 连续 chunk；每个 policy query 预测 8 条命令 | Eq.(4) student-path readout 蒸馏 + Eq.(5) 八步动作蒸馏 | 每个 policy query 初始化新状态与宽度分配；分配在深度方向固定；最终 block 无窄状态更新 | 平均 96.35% vs dense 96.95%；trunk P50 25.75 ms，full-policy 70.99 ms |
| π0 | 冻结 LIBERO checkpoint；第一个 prefix block 后，64 个全宽图像位置，其余 448 个窄状态 | 64 个全宽位置 + 448 个 width-128 状态；窄路径为 action expert 构建 prefix K/V cache | action expert 做 10 步 denoising；每个 query 执行前 5 条命令 | 直接监督 prefix K/V；动作项权重见 Appendix C | 窄状态在 prefix construction 中每个 policy query 更新一次；expert 在 10 步 denoising 中读同一 cache | 89.90% vs dense 93.10%；matched-prefix full-policy 1.30× |
| π0.5 | 同上，但冻结的是 π0.5 LIBERO checkpoint | 同上；K64 配置 | 同上：10 步 denoising，执行前 5 条命令 | 同上 | 同上；不能把 10 步 denoising 当作视觉历史窗口 | 96.30% vs dense 96.75%；matched-prefix full-policy 1.31× |

### 1.2 关键机制 (Key Mechanism)

- **位置身份保留**：窄位置不删除，仍在原始序列位置参与 shared attention；使用 native head layout、RoPE 与 visibility mask。宽位置走 native Q/K/V；窄位置用 block-specific affine maps 从窄状态生成 Q/K/V。
- **宽度分离**：宽位置保留 native 输出投影、残差与 FFN；窄位置只走轻量读出更新。OFT 中 blocks 1–31 的 native FFN 只处理 64/512 个视觉位置，视觉行数减少 87.5%。
- **选择器**：每个视角分成 16 组 4×4 patch；用 block-1 probe 的 rotary key 与 unrotated value，按 visual RMS 缩放后拼接；组内中心化，取 leading principal direction 两端的两块。每相机 32 个，共 64 个全宽视觉位置；其余 448 个进入窄集合。在线 selector 对每个输入做 PCA；entrance encoder 用训练集 K/V 在 RoPE 前单独做 PCA。
- **冻结骨干 + 轻量适配**：OFT 先缓存冻结 dense teacher 状态，拟合 encoder 与 affine readouts；后续只训练 Eq.(1) 的 residual updates。flow 变体直接监督 prefix K/V，并监督动作。
- **不是“少看”，是“降宽但保地址”**：这使 CLOSURE 与 hard pruning 的关键差别不在保留多少位置，而在被压缩的位置是否仍可被 attention 读取、是否仍有位置特定内容。

⚡ **Eureka Moment**：THE 关键洞见是——**把“注意力可寻址性”和“全宽计算”拆开**。大多数视觉位置可以不再全宽，但不能失去原位置地址；用 128 维状态承载它们，再用教师读出蒸馏把窄路径对齐到冻结骨干。

### 1.3 信息流/架构图 (Flow / Diagram)

```text
OpenVLA-OFT 路径
两路 16×16 patch（512 个视觉位置）
  → block 0：所有位置 native width d=4096
  → selector：每视角 16 组 4×4，每组取 2 个极值 → 32/view = 64 wide
  → R：64 个视觉位置 + 56 个 action slots + 非视觉位置
  → D：448 个窄位置，z^1 ∈ R^{448×128}
  → blocks 1..31：
       wide：native Q/K/V、输出投影、残差、FFN
       narrow：affine Q/K/V from z^l，按原位置拼回序列
       shared attention：native heads、RoPE、visibility mask
       narrow 更新：z^{l+1} = z^l + Residual([z^l; P o^l])
  → final block：无窄状态更新
  → action head 读 56 个 action slots → 8×7 chunk
```

```text
π0 / π0.5 路径
image + instruction + state
  → prefix block 0
  → selector：64 个全宽图像位置
  → 448 个窄状态在 prefix construction 中更新
  → 在原视觉索引处生成 prefix K/V cache
  → frozen action expert 做 10 步 denoising，每步读同一 cache
  → 每个 policy query 执行前 5 条命令
```

> 注意：OFT 的 8×7 是动作 chunk；π0/π0.5 的 10 步是 action expert denoising 步数；5 条是每 query 执行命令数。三者都不是历史上下文窗口，也不能互相替代。

## 2. 数学核心 (Math Core)

📌 **Napkin Formula**（一行抓住本质）：

```text
保留地址，压缩宽度：512 个视觉位置 → 64 个全宽 + 448 个 128 维状态；attention 仍覆盖全序列。
```

### 2.1 视觉残差宽度账本

目标：把“视觉位置数”与“每个位置的计算宽度”分开算。

```text
dense_visual_residual = 512 × d
closure_visual_residual = 64 × d + 448 × r
ratio = (64d + 448r) / (512d)
```

变量说明：

| 符号 | 含义 |
|---|---|
| d | 骨干 native width；OFT 中 d=4096 |
| r | 窄状态宽度；主配置 r=128 |
| 64 | 两视角合计的全宽视觉位置数 |
| 448 | 两视角合计的窄视觉位置数 |

直觉：attention 仍跨全序列，但窄位置不再携带全宽残差；OFT 中 64d+448r 是 dense 512d 的 15.2%。这解释“视觉 FFN 行数减少 87.5%”与“full-policy 加速小于 trunk 加速”为什么能同时成立。

### 2.2 窄状态逐层更新

```text
z_i^{l+1} = z_i^l + W2^l SiLU(W1^l [z_i^l; P o_i^l] + b1^l) + b2^l
```

| 符号 | 含义 |
|---|---|
| z_i^l | 第 l 层第 i 个窄位置的 128 维状态 |
| o_i^l | 该窄位置在 native 输出投影前的 attention 输出 |
| P | 固定 Gaussian 投影，把 o_i^l 降到 r 通道 |
| W1^l、W2^l、b1^l、b2^l | 每层可训练的 residual 更新参数 |
| [;] | 拼接 |

直觉：窄状态不是静态 embedding；它用自己的 attention readout 逐层修正。最终 block 不做窄状态更新。

### 2.3 student-path readout 蒸馏

```text
O_R^l = Attn(Q_R^S, [K_R^S, K_D^S], [V_R^S, V_D^S])
O_R^{l,*} = Attn(Q_R^S, [K_R^S, K_D^T], [V_R^S, V_D^T])
L_read^l = || O_R^l - sg(O_R^{l,*}) ||_F^2 / max(|| sg(O_R^{l,*}) ||_F^2, eps)
```

| 符号 | 含义 |
|---|---|
| R | 全宽位置集合，含 56 个 action slots |
| D | 448 个窄位置集合 |
| 上标 S/T | student / dense teacher |
| sg(·) | stop-gradient |
| eps | 1e-8，每个 observation |

直觉：在 student 自己的 queries 与 wide K/V 下，把 narrow positions 的 teacher K/V 代入，得到局部替换目标；只让 target 带 stop-gradient。它衡量的是“局部替换误差”，不是全局策略误差。

### 2.4 八步动作蒸馏

```text
E_{t,j} = (A_S)_{t,j} - (A_T)_{t,j}
L = mean_read
    + ||E||_1 / 56
    + 0.25 × (1/24) Σ_{h=1}^8 || Σ_{t=1}^h E_{t,xyz} ||_1
    + 0.05 × (1/8) Σ_{t=1}^8 max(0, 0.05 - s_t(g_t - 0.5))
```

| 符号 | 含义 |
|---|---|
| A_S、A_T | student / teacher 的 8×7 动作 chunk（反归一化后） |
| E_{t,j} | 第 t 步、第 j 通道的动作误差 |
| g_t | student 的连续 gripper 命令 |
| s_t | teacher gripper ≥0.5 时为 +1，否则 -1 |
| mean_read | 监督 blocks 上的平均 readout loss |

直觉：第一项对齐局部读出；第二项对齐整体动作；第三项惩罚跨连续命令累积的平移漂移；第四项把 gripper 输出推在 teacher 决策阈值同侧。flow 变体不直接套这个 8 步目标，而是直接监督 prefix K/V，并附加动作项。

## 3. 带数字走一遍：玩具例子 (Worked Example)

> 以下为**假设性数值验算**，只用来检查论文的宽度账本；不是论文新增实验。

假设：两视角各 16×16，共 512 个视觉位置；d=4096；主配置 K=64 个全宽位置，r=128。

```text
dense 视觉残差值 = 512 × 4096 = 2,097,152
CLOSURE 视觉残差值 = 64 × 4096 + 448 × 128
                    = 262,144 + 57,344
                    = 319,488
比例 = 319,488 / 2,097,152 ≈ 0.15234 = 15.2%
FFN 视觉行数比例 = 64 / 512 = 12.5%
FFN 视觉行数减少 = 1 - 12.5% = 87.5%
```

窄状态 residual 模块参数量（论文 Appendix A）：

```text
30 × (3r^2 + 2r)
= 30 × (3×128^2 + 2×128)
= 30 × 49,408
= 1,482,240
```

论文另报：encoder 与 readouts 约 49.66M 系数，固定 Gaussian 投影约 0.52M，合计约 51.67M 新增值；部署文件每 suite 占 102.4 MiB。验算与正文一致。

延迟例子（论文实测，A800、batch size 1）：

```text
OFT dense trunk P50 = 49.16 ms
OFT CLOSURE trunk P50 = 25.75 ms
trunk speedup ≈ 49.16 / 25.75 ≈ 1.91×

OFT dense full-policy P50 = 94.78 ms
OFT CLOSURE full-policy P50 = 70.99 ms
full-policy speedup ≈ 94.78 / 70.99 ≈ 1.34×
```

条件性分析：trunk 加速明显大于 full-policy，因为预处理、后处理与动作 expert 等固定开销不随视觉宽度同比缩小。π0/π0.5 的 full-policy 加速对 matched-prefix dense 分别为 1.30×/1.31×；对 native dense 的 1.64×/1.52× 是另一个基准，不能与 matched-prefix 数字混用。

## 4. 工程视角 (Engineering View)

### 4.1 延迟与吞吐 trade-off

| 范围 | Dense | CLOSURE | 论文口径 |
|---|---:|---:|---|
| OFT trunk P50 | 49.16 ms | 25.75 ms | 1.91×；OFT K64 |
| OFT trunk P90 | 49.27 ms | 25.80 ms | 同一 replay |
| OFT LLM mean | 48.94 ms | 25.56 ms | decoder call |
| OFT full-policy P50 | 94.78 ms | 70.99 ms | 1.34× |
| OFT full-policy P90 | 96.07 ms | 72.15 ms | 含预处理与后处理 |
| π0 matched-prefix full-policy P50 | 337.26 ms | 259.07 ms | 1.30×，四 suite 平均 |
| π0.5 matched-prefix full-policy P50 | 419.87 ms | 321.47 ms | 1.31×，四 suite 平均 |

工程含义：

- **瓶颈分层**：OFT 的 trunk 接近减半，但 full-policy 只拿到 1.34×；π0/π0.5 的 prefix P50 从 129.36→51.26 ms、188.90→90.60 ms，expert 平均变化小于 0.08 ms。说明主要收益在 prefix 视觉侧，action expert 与 I/O 是下限。
- **内存不是主卖点**：π0 peak allocated memory 12.32→12.26 GiB，π0.5 13.77→13.70 GiB；论文明确说 expert 仍在所有 active positions 读 full-head K/V，限制峰值内存节省。部署文件每 suite 另加 102.4 MiB。
- **计时条件**：OFT 用 BF16、batch 1、A800；flow 计时用 FP32、batch 1、A800；矩阵 FLOPs 排除 selector eigendecomposition 等无 FLOP 估计的算子。工程复现必须对齐这些条件。
- **控制频率未报告**：论文没有给真实控制频率；只能从 P50 延迟推断，但真实部署还要验证接触、时序余量与失败处理。
- **时间窗口别混用**：本文没有把多帧历史作为主机制。若另设 K 帧均匀历史，首末跨度是 (K-1)×Δt；若从当前参考 t 预测 t+1 至 t+H，终点距当前参考是 H×Δt。连续未来 chunk 的预测区间不是历史上下文，也不是记忆窗口；不能把 OFT 的 8 步 chunk、π0/π0.5 的 10 步 denoising、5 命令执行写成所有实验共有的记忆窗口。

### 4.2 部署约束

- 每个 suite 需要独立拟合的 CLOSURE 模块与部署文件；不是一套权重跨 suite 直接复用。
- 选择器是输入相关 PCA，仍需计算；FLOP 账本不完整覆盖这部分。
- 窄状态更新每个 policy query 一次；flow expert 的 10 步 denoising 复用同一 cache。这个设计适合“每 query 重规划”的部署，不适合把 cache 当成跨 query 的长期记忆。

## 5. 数据与评测 (Data & Eval)

### 5.1 预训练/冻结骨干与适配数据

- **冻结骨干**：OpenVLA-OFT、π0、π0.5 均冻结；CLOSURE 只拟合窄路径、readouts 与 residual updates。论文没有报告从头预训练新 VLA。
- **OFT 适配数据**：使用 OFT recipe 的 modified LIBERO RLDS demonstrations；按 demonstration episode 划分，每 episode 采 3 个 observation（早/中/晚）。训练/开发计数：Spatial 389 episodes/1167 obs，Object 411/1233，Goal 384/1152，Long 341/1023。
- **flow 适配数据**：窄路径使用各 suite 全部 demonstration training frames：Spatial 47,611；Object 60,862；Goal 46,819；Long 91,245。每个 suite 用一次 final action-and-cache sweep。
- **数据开放范围**：论文正文提到 Code/HF weights，但没有可核验 URL；本文不列仓库。数据侧只确认使用 LIBERO 仿真 demonstrations。

### 5.2 仿真评测设置

| 项目 | OFT | π0 / π0.5 |
|---|---|---|
| 基准 | LIBERO 四个 suite | LIBERO 四个 suite |
| 回合数 | 每 suite 500 episodes；每任务 50 个官方初始状态 ×10 任务 | 每 suite 500 shared initial states；每方法 2,000 episodes |
| 输入 | 两相机、proprioception、instruction | 两相机、proprioception、instruction |
| 动作接口 | 每 query 8 条命令；8×7 chunk | 每 query 10 步 denoising；执行前 5 条命令 |
| 计时 | BF16、batch 1、A800；20 observations/suite，4 个 ordered clips，重复 6 次，120 个 warm 样本 | FP32、batch 1、A800；20 shared observations/suite，6 轮，120 个 warm 样本 |
| 统计 | 50 个初始状态/任务；seed 7；task-bootstrap 区间 | paired starts，共享初始状态与 denoising noise；task-bootstrap 区间 |

### 5.3 关键结果与条件

- **OFT**：CLOSURE 平均 96.35%，dense 96.95%，相对准确率 99.38%；trunk P50 25.75 ms vs 49.16 ms；full-policy 70.99 ms vs 94.78 ms。最大掉点在 Object：95.40% vs 98.40%；两个 basket-placement 任务贡献 15 个净损失中的 12 个，CLOSURE 在 12 个 paired case 中都达到 35-query 限制，而 dense 在 18–28 query 内成功。
- **π0**：CLOSURE 89.90% vs dense 93.10%；matched-prefix full-policy 1.30×。相对 Hard K64 提升 34.35 点，相对 Hard K128 提升 11.55 点；但相对 native dense 仍低 3.20 点，Goal 上三个任务贡献 38 个净损失中的 26 个。
- **π0.5**：CLOSURE 96.30% vs dense 96.75%；相对 Hard K128 高 2.10 点（95% 区间 [0.4,4.0]）；Long 上 451 vs 432 成功。matched-prefix full-policy 1.31×。
- **cost-matched 控制**：π0 上 CLOSURE vs PCA Hard K88 为 90.50% vs 65.50%，+25.00 点（95% 区间 [16.75,34.00]），矩阵 FLOPs 差 0.42%，full-policy P50 差最多 0.55 ms；π0.5 上 vs PCA Hard K80 为 97.50% vs 85.25%，+12.25 点（[7.25,17.50]），但多 7.47–7.94 ms/query。
- **VLA-ACL 对齐**：官方 k64 为 96.25%，对齐 action window 后 96.40%；CLOSURE 96.35%。论文说两者点估计相近，CLOSURE trunk 少 1.85 ms、full-policy 少 1.48 ms（P50 70.99 vs 72.47 ms）。注意 VLA-ACL k64 实际保留 128 个跨视角位置，而 CLOSURE K64 是 64 个全宽位置。

## 6. 能力与失败模式 (Capabilities & Failure Modes)

### 6.1 能做什么

- 在冻结 OFT 上，以 64 个全宽位置 + 448 个窄状态接近 dense 成功率，同时显著降低 trunk 延迟。
- 在 π0/π0.5 上，以 prefix K/V cache 的形式接入 flow action expert，不改 action expert 的 denoising 步数与执行命令数。
- 在同等 full-policy 延迟附近，明显优于 hard pruning / PCA deletion 控制；论文把它解释为“保地址 + 保位置特定内容”的收益。
- 对 wrist-camera 遮挡有初步仿真鲁棒性：π0.5 Long 上 CLOSURE 92/100，Hard K64 55/100，Hard K128 80/100，dense 95/100；但这是特定 mask 与 cohort。

### 6.2 不能做什么/失败模式

- **不是真实机器人验证**：论文明确说实验用 LIBERO 仿真；物理部署需要单独验证接触行为、时序余量与失败安全处理。
- **对 dense 有掉点**：OFT Object、π0 Goal/Long、π0.5 Long 都有明确下降；在 π0 的 Goal suite（500 个 paired initial states）中，52 个 Dense-only 成功在 CLOSURE 下都达到 300-step 限制，说明该 suite 的失败与长时程完成有关。
- **位置与读出更新的独立效应不确定**：原位置 vs tile 内共享 rotary index 的 500-pair 估计为 +3.6 点，95% 区间 [-1.4,9.8]；per-position vs tile-mean update 为 +1.8 点，区间 [-2.4,6.2]。论文自己说独立收益仍未解决。
- **注意力质量不等于读出敏感性**：π0 Long 上，早期/晚期 narrow attention mass 为 69.3%/25.4%（denoising step 1），但 tile-summary K/V 替换的相对平方读出误差为 0.0443/0.1220；晚期层 attention mass 更低，却对聚合更敏感。仅用 attention mass 选位置会漏掉这种层间敏感性。
- **训练成本与部署开销**：OFT teacher cache 每 suite 113.61–136.86 GiB；部署文件每 suite 102.4 MiB；flow 每 suite 需独立拟合。不是“零成本 plug-in”。
- **FLOP 账本不完整**：selector eigendecomposition 等算子未计入矩阵 FLOPs；因此“同等 FLOPs”结论要结合延迟与实现细节看。

### 6.1 隐含假设 (Hidden Assumptions)

- 冻结骨干的 dense teacher K/V 足以作为窄路径的局部监督目标；局部读出对齐能转化为闭环成功率。
- 每个 policy query 重新初始化宽度分配、且在深度方向固定，足以覆盖该 query 的视觉需求。
- 窄状态每个 query 更新一次，flow expert 10 步 denoising 复用同一 cache，足以保持动作质量。
- 选择器用 block-1 probe 的 K/V 统计量做 PCA，能泛化到该 suite 的初始状态分布；跨 suite 迁移不一定成立。
- LIBERO 仿真成功率与真实接触行为相关；论文没有验证这一点。
- 64 个全宽位置是主配置，但 OFT 上 width 64 与 128 的平均成功率分别为 96.45% 与 96.35%，四宽度 sweep 没有单调趋势；这说明“宽度 128 最优”不是强结论。

## 7. 与相关工作对比 (Comparison)

| 方法 | 关注点 | 视觉预算/机制 | 训练方式 | 适用场景 | 论文中的关键对比 |
|---|---|---|---|---|---|
| Dense OFT | 原始全宽策略 | 512 个视觉位置全宽 | 原始 OFT | 上限参照 | 96.95%，trunk 49.16 ms |
| CLOSURE-VLA | 保位置、降宽度 | 64 全宽 + 448×128 窄状态 | 冻结骨干 + readout/action 蒸馏 | OFT / π0 / π0.5 | OFT 96.35%，1.34× full-policy；π0/π0.5 matched-prefix 1.30×/1.31× |
| VLA-ACL k64 | 可学习 token 选择 | 官方 k64 实际保留 128 个跨视角位置 | 动作一致性训练 scorer | OFT | 96.25%；对齐 window 后 96.40%；trunk 27.60 ms |
| VLA-Pruner | 语义-动作剪枝 | OFT：目标保留 25%（约 128/512）；flow：K64 | 剪枝配置 | OFT / OpenPI | OFT 96.30%，trunk 42.05 ms；π0（K64）70.60% |
| FastV K64 | 早期 attention 剪枝 | 64 位置 | 训练-free/端口 | OFT / OpenPI | OFT 90.75%，trunk 33.01 ms；π0 47.55% |
| DivPrune K64 | 多样性选择 | 64 位置 | 端口 | OFT / OpenPI | OFT 71.80%；π0.5 93.15% |
| SpecPrune-VLA K64 | 自推测剪枝 | 64 位置，可继续减 | 端口 | OFT / OpenPI | OFT 90.55%，trunk 57.61 ms |
| VLA-ADP K64 | 运动门控剪枝 | K64，但部分 query 走 dense | 端口 | OFT / OpenPI | OFT 89.25%；π0 56.70% |
| Hard K128 / PCA K88 | 硬删除/保留位置 | 128 或 88 位置 | 控制 | π0/π0.5 | π0 Hard K128 78.35%；PCA K88 65.50% |

**面试 Tip**：被问“CLOSURE 和 token pruning 有什么区别？”一句话答：pruning 是删位置或合并状态，CLOSURE 是保留每个位置在 attention 中的地址，把非宽位置压成 128 维状态并逐层更新；所以它是“宽度压缩 + 地址保留”，不是“少看几个 patch”。再补一句：速度数字要对齐基准——OFT 对 dense 是 1.34×，π0/π0.5 对 matched-prefix dense 是 1.30×/1.31×，不要拿 native dense 的 1.64×/1.52× 混说。

## 8. 精读建议 (Reading Guide)

- **值得精读原文的人**：
  - 做 VLA 推理加速、视觉 token 压缩、冻结骨干适配的研究者；重点看 §3.1–§3.3 与 Appendix A/C。
  - 要复现 LIBERO 效率基线、比较 pruning 与“保地址降宽”的工程师；重点看 §4.3、Table 2、Table 8–11。
  - 想把窄状态机制迁移到其他 action expert 的工程团队；先看 §3.2 与 Appendix C 的 cache 监督。
- **建议章节路径**：先读 §3.1–§3.3 建立机制 → 再看 §4.3 的 cost-matched 控制与 §5 的评测条件 → 最后看 Appendix C 的 flow 训练与 Appendix J 的 OFT 消融。Appendix G 的成功 rollout 示例可跳，除非要做定性展示。
- **不值得精读的理由**：如果你不做机器人学习、不关心推理效率，或只想要真实机器人泛化结论，读摘要即可；这篇的实证范围是 LIBERO 仿真，真实部署仍需外部验证。

---
[← Back to Theory](./README.md)

**关键引用链接**：[论文 HTML](https://arxiv.org/html/2612.05230) · [arXiv abs](https://arxiv.org/abs/2612.05230)