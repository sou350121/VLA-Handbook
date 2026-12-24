# PipeKV：用渐进式 KV 刷新降低 Flow-Matching 机器人策略推理延迟 (PipeKV: Low-Latency Inference for Flow-Matching Robot Policies via Progressive KV Refresh)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-24
>
> **论文**: PipeKV: Low-Latency Inference for Flow-Matching Robot Policies via Progressive KV Refresh
> **链接**: https://arxiv.org/abs/2612.37657
> **核心定位**: 面向解耦式 VLA/WAM，以“上一周期历史 KV 先启动、当前观测 KV 按层渐进替换”的执行调度，在不减少 action expert 去噪步数的前提下重叠编码与去噪，并用混合 KV 适配训练缓解分布偏移。

> 来源说明：本文只依据提供的 arXiv HTML 正文（arXiv:2612.37657v1，页面标注 2026-12-22）。提供材料未含官方 PDF，因此不声称完成 PDF 与摘要的逐字核验；未用候选摘要补写正文。正文中未出现与候选摘要已核对数字的明显冲突。引用只指向本次论文链接，不补写 Project Page 或代码仓库 URL。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|---|---|
| 核心结论 | 用上一 planning cycle 的 KV 提前启动 AE，再按固定 frontier `F_i` 逐层引入当前观测 KV；π0.5 在 LIBERO 总体成功率 96.45%，all-current 基线 97.00%，p95 model-call latency 176.83→127.49 ms；Fast-WAM 在 RoboTwin 2.0 总体 91.06%，基线 91.80%，163.38→119.91 ms（论文 Table 3/4、§4.2–4.3）。 |
| 适合精读 | 做 VLA/WAM 推理部署、KV cache、CUDA 流水线、闭环延迟优化的人，重点看 §3.3–3.5、§4.3、§4.4。 |
| 可以跳过 | 只关心世界模型预训练、视频未来预测、或只靠减少去噪步数提速的人；本文主线是执行调度而非新生成模型。 |
| 落地可行性 | 中高：不改 AE 结构和 10 步去噪，但要求 backbone 能按层暴露 KV，并实现 CUDA stream/event 依赖；还需混合 KV 适配训练。 |
| 主要风险 | 历史 KV 与当前观测存在分布/时间差，LIBERO-Plus 总体低 4.42 个百分点、视角扰动低 11.82 个百分点；真实机器人每任务仅 30 次试验，不能外推为普遍鲁棒。 |

💡 **X-Ray 开场**：传统解耦式 VLA 先等整段当前观测编码完，再跑多步 action denoising，两段延迟近似相加。PipeKV 的想法是：先用上一周期缓存的 KV 开始去噪，当前观测的 KV 哪一层先就绪，就按预定节奏把那一层换新，从而让编码和去噪重叠。对 VLA 研究者而言，这意味着“不减少模型调用次数”也能压缩端到端关键路径，但代价是要显式训练模型适应历史/当前混合条件。

📍 **研究全景时间线**

```
2024  π0：flow-matching VLA，VLM backbone + action expert 的解耦接口
        ↓
2025  π0.5：VLM backbone 输出 layer-wise prefix KV，AE 迭代去噪
        ↓
2026  Fast-WAM、V-AEFusion/Reflex 等：WAM、缓存复用与流式执行
        ↓
2026  PipeKV（本文）：渐进层间 KV 刷新 + 混合 KV 适配 ← 当前位置
      局限：主要验证 π0.5/Fast-WAM 与特定基准，更多 backbone/机器人待外部复现
```

## 1. 核心架构/方法总览 (Overview / Architecture)

### 1.1 先区分时间对象

PipeKV 复用的是什么？论文设定中，规划周期 `r` 生成未来长度 `H` 的动作序列，执行前 `R` 个动作后重规划（§3.2）。实验里生成 50 个动作，执行前 10 个后重规划（§4.1）。因此：

- **已观测历史**：上一规划周期的观测 `o^{r−1}` 编码出的 KV 缓存 `C^{r−1}`；当前观测 `o^r` 正在编码。
- **未来预测**：当前动作序列是未来动作 chunk，不是未来视频帧。论文相关工作总结称 Fast-WAM 推理时不生成未来视频；PipeKV 也不把动作 chunk 当作历史记忆窗口。
- **时间跨度口径**：均匀采样 `K` 帧时，首末跨度是 `(K−1)×Δt`；若从当前参考 `t` 预测 `t+1` 到 `t+H`，终点距当前参考是 `H×Δt`。论文未给帧率和控制周期，不能把“10 帧差”或“50 个动作”直接换算成秒，也不能把动作 chunk 长度写成所有实验共有的记忆窗口。

### 1.2 系统对比概览

| 模块/模型 | 架构与 KV 接口 | 记忆机制 | 训练/推理差异 | 数据或权重开放范围（仅据正文） |
|---|---|---|---|---|
| π0.5 | SigLIP + 视觉投影得到视觉 token；指令与机器人状态嵌入；18 层 Gemma backbone 产生 layer-wise prefix KV；AE 接收带噪动作与 time-conditioned AdaRMSNorm，动作 token 查询 prefix KV 和自身 KV，输出 flow field | 标准推理使用当前观测完整 KV；PipeKV 推理时复用上一周期 KV，分层替换为当前 KV；episode reset 清空历史缓存，首次调用全用当前 KV | LIBERO/LIBERO-Plus 适配冻结视觉编码器与 VLM，只训练 AE 及动作/时间投影层；推理保留 10 步去噪 | 图 3 说明使用公开的 LeRobot π0.5 LIBERO 权重；适配细节见 §4.1 |
| Fast-WAM | 视频扩散 backbone 在当前观测上编码为 world representations，供 AE；通过 layer-wise KV 接口连接 | PipeKV 集成后同样使用历史 KV 启动与渐进刷新；但提供正文未给其层数、frontier 和缓存窗口细节，不能把 π0.5 的 18 层配置外推给它 | 按 Fast-WAM 原训练配置和 Clean/Random 评测协议；效率实验使用 10 步去噪、每次 50 个动作 | 提供正文未说明权重/数据开放细节 |
| PipeKV 适配策略 | 不改变 AE 结构，只改变 prefix KV 来源；训练时构造阶段相关的 mixed-KV 条件 | 训练历史来自同一 demonstration episode；推理历史来自上一 planning cycle | 训练和推理使用同一层间 cache-source 选择规则；论文以 π0.5 给出 `g(t)` 映射 | 作者声称有 Project Page: PipeKV，但提供文本未给 URL；本文不补写 |

### 1.3 关键机制

- **串行瓶颈**：标准推理先得到所有当前 KV，再跑 `S` 步 AE 去噪，因此编码延迟与去噪延迟近似相加（§1、§3.2）。
- **渐进刷新**：第 `i` 个去噪步使用 frontier `F_i`：前 `F_i` 层用当前 KV，其余层保留上一周期 KV；frontier 单调不减，`F_1=0`、`F_S=L`（§3.3）。
- **保留全部 AE 评估**：PipeKV 不减少去噪步数，也不改 Euler 更新；它改变的是每一步等待哪些层、读取哪些 KV（§3.1、§3.3）。
- **混合 KV 适配**：原始 AE 通常只用 all-current KV 训练；推理混合历史与当前 KV 会造成条件分布偏移，因此用同一 episode 的时间配对观测构造 mixed-KV 训练样本（§3.4）。
- **固定 frontier**：frontier 预先固定，不依赖运行时完成速度；事件同步只保证“该步要用的最深当前层已就绪”，不是动态调度（§3.3、§3.5）。

⚡ **Eureka Moment**：把 KV cache 看成“按层到达的流水线资源”，而不是等整段 prefix 齐备后才打开的开关；于是编码与多步去噪可以在层粒度重叠。

### 1.4 信息流/架构图

```text
上一周期已观测 o^{r-1} ──→ 历史 KV 缓存 C^{r-1}_1 ... C^{r-1}_L
                                      │
当前观测 o^r ──→ backbone 分层编码 ──→ C^r_1 ... C^r_L
                                      │
第 i 步去噪：等待 a_{F_i}
   ℓ ≤ F_i  : 用 C^r_ℓ
   ℓ > F_i  : 用 C^{r-1}_ℓ
        ↓
   AE 全部 L 层 → Euler 更新 → 下一步 i+1
```

注意：图中历史 KV 对应已观测的上一周期观测；未来动作 chunk 在 AE 中去噪生成，不是未来观测帧，也不构成长期记忆窗口。

## 2. 数学核心 (Math Core)

📌 **Napkin Formula**

```text
每步 i：前 F_i 层取当前 KV，其余取上一周期 KV；等待 a_{F_i} 后跑完整 AE。
```

**目标**：在不减少 AE 评估次数、保持多步 flow-matching 去噪的前提下，缩短“当前观测编码 + 多步动作去噪”的关键路径。

**层间 KV 选择**（论文 Eq. 1）：

```text
C̃_{ℓ}^{r,i} = C_ℓ^r        if ℓ ≤ F_i
              = C_ℓ^{r-1}    if ℓ > F_i
```

**参数与变量**：

| 符号 | 含义 |
|---|---|
| `r` | planning cycle 索引 |
| `i` | 去噪步索引，`1..S` |
| `ℓ` | backbone 层索引，`1..L` |
| `F_i` | 第 `i` 步使用当前 KV 的层数，单调不减，`F_1=0`、`F_S=L` |
| `C_ℓ^r` | 当前观测在第 `ℓ` 层的 KV |
| `C_ℓ^{r-1}` | 上一周期在第 `ℓ` 层的 KV |
| `ρ` | 平均当前 KV 使用率 |

**平均当前 KV 使用率**（论文 Eq. 2）：

```text
ρ = (1/(S·L)) · Σ_{i=1}^{S} F_i
```

主配置为 `S=10`、`L=18`、`F_i=2(i−1)`，即：

```text
F = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]
ρ = 90/180 = 0.5
```

论文特别指出：full-cache switching 若前 5 步全历史、后 5 步全当前，也能得到 `ρ=0.5`，但两者在“层 × 去噪步”上的条件分配不同；`ρ` 只描述总量，不能替代完整 frontier（§3.3）。

**混合 KV 训练目标**（论文 Eq. 3–4）：

```text
x_t = (1−t)·x + t·ε
L = E[ || v_θ(x_t, t; C̃^{r,g(t)}) − (ε−x) ||_2^2 ]
```

其中 `x` 是 demonstration actions，`ε` 是高斯噪声，`t` 按基础模型的时间分布采样；`v_θ` 预测 flow field。论文以 π0.5 给出：

```text
g(t) = clip(round((1−t)·S) + 1, 1, S)
```

`g(t)` 把训练时间 `t` 映射到对应去噪步的 frontier，使训练和推理使用同一层间 cache-source 规则（§3.4）。历史条件在训练中来自同一 episode 内的配对观测，在推理中来自上一 planning cycle 的缓存。

**流水线完成时间**（论文 Eq. 5）：

```text
e_i = max(e_{i−1}, a_{F_i}) + d_i,    a_0 = e_0 = 0
T_call = max(a_L, e_S)
```

`a_ℓ` 是第 `ℓ` 层当前 KV 就绪时刻，`d_i` 是第 `i` 步去噪耗时；`T_call` 是 policy inference call 完成时刻，不含后续执行 `R` 个动作。实际延迟还受资源竞争、数据搬运和 host 提交开销影响。

**直觉**：如果当前 KV 到得慢，关键路径受 `a_L` 限制；如果去噪步慢，关键路径受 `e_S` 限制。渐进 frontier 让每一步只等“本步需要的最深层”，而不是一开始等全部 `L` 层。

## 3. 带数字走一遍：玩具例子 (Worked Example)

以下为**假设例子**，不是论文实测；只用于验算 Eq. 5 的递推。设 `S=10`、`L=18`、`F_i=2(i−1)`，假设每层当前 KV 就绪时间为 `a_ℓ=10ℓ` ms，每步去噪 `d_i=5` ms（各步相同）。于是 `a_18=180` ms。

| 步 i | `F_i` | 等待的 `a_{F_i}` | 递推得到 `e_i` |
|---:|---:|---:|---:|
| 1 | 0 | 0 | 5 |
| 2 | 2 | 20 | 25 |
| 3 | 4 | 40 | 45 |
| 4 | 6 | 60 | 65 |
| 5 | 8 | 80 | 85 |
| 6 | 10 | 100 | 105 |
| 7 | 12 | 120 | 125 |
| 8 | 14 | 140 | 145 |
| 9 | 16 | 160 | 165 |
| 10 | 18 | 180 | 185 |

因此 `T_call=max(a_18, e_10)=max(180,185)=185` ms。若串行等待全部当前 KV 后再跑 10 步，则为 `180+10×5=230` ms；在这个假设中重叠节省 45 ms。验算要点：第 1 步只用历史 KV，所以可从 0 开始；第 2 步起关键路径逐渐被当前 KV 就绪时刻接管；最后一步必须等到第 18 层当前 KV。

若把 `d_i` 调大到 20 ms，则 `e_10` 会超过 180 ms，关键路径转为去噪主导；这说明 PipeKV 的收益依赖“编码就绪时间”和“单步去噪时间”的相对关系，不能只看 step 数。论文 §4.3 的实测中，π0.5 的 VLM encoding 118.94 ms、单步 denoising 5.77 ms，二者独立计时之和 124.71 ms 只是参考，不是联合执行实测；PipeKV p95 为 127.49 ms，比该参考高 2.78 ms（2.2%）。

## 4. 工程视角 (Engineering View)

| 维度 | 论文给出的证据 | 工程含义/条件 |
|---|---|---|
| 延迟 | π0.5 p95 176.83→127.49 ms（降 27.9%）；Fast-WAM 163.38→119.91 ms（降 26.6%）（§4.3、Fig. 4） | 是 model-call latency，不含执行 `R=10` 个动作；不能由 127.49 ms 直接推出闭环控制频率，因为论文未给动作执行耗时和控制周期 |
| 关键路径 | `T_call=max(a_L,e_S)`；Table 3 的 124.71 ms 是独立计时之和的参考 | 需要测量 `a_ℓ` 分布与 `d_i`；若当前 KV 慢或资源竞争严重，收益会被等待吞掉 |
| 同步 | encoder 与 AE 在独立 CUDA stream；每层 KV 记录 readiness event；跨设备时在 KV transfer 完成后记录（§3.5） | 工程上要暴露 layer-wise KV 就绪事件；`p95` 消融包含 KV transfer 与 synchronization overhead（§4.4），但硬件/驱动条件仍影响结果 |
| 内存 | 历史与当前缓存保留到本 inference call 的读取完成；当前缓存保留给下一周期复用（§3.5） | 至少需要同时保留历史与当前 prefix KV；论文未报告显存占用，不能量化“双缓存”成本 |
| 冷启动 | episode reset 清空历史缓存和动作队列，首次调用全用当前 KV；评测实现还会初始化 prefix cache（§3.5） | 首个周期没有历史 KV 可复用，延迟与后续周期不同；p95 统计口径需说明是否包含 reset/首调用 |
| 精度/量化 | π0.5 计时设置是 RTX 3090、BF16、batch size 1、CUDA Graphs；200 对相邻观测来自 80 episodes（§4.3） | 这是特定配置；论文未给量化误差或跨 GPU 的泛化结果，不能把 27.9% 当作任意部署的保证 |
| 调度 | frontier 固定，不依赖运行时完成速度；作者将自适应 KV reuse/refresh 列为未来工作（§5） | 低抖动、可预测，但对慢层/快层变化不自适应；若某层 KV 迟到，会阻塞该步全部 AE 层 |

工程上最值得注意的边界是：PipeKV 优化的是“编码—去噪”重叠，不是执行器动作队列、网络通信或机器人控制周期的全链路延迟。真实机器人实验只报告成功率，未报告真实机器人端到端延迟（§4.6）。

## 5. 数据与评测 (Data & Eval)

### 5.1 预训练与适配训练

论文没有报告 PipeKV 从零预训练新模型，也没有给出预训练数据规模；它基于既有 π0.5 与 Fast-WAM。LIBERO/LIBERO-Plus 上，π0.5 的视觉编码器和 VLM 参数冻结，只对 AE、动作投影和时间投影层做适配训练：10,000 次参数更新，effective batch size 32，峰值学习率 `10^{-4}`（§4.1）。注意单位是 parameter updates，不是 epochs。Fast-WAM 按原训练配置和 Clean/Random 协议集成 PipeKV（§4.1）。

### 5.2 仿真评测

| 设置 | 模型/配置 | 评测单位 | 关键结果（论文报告） |
|---|---|---|---|
| LIBERO | π0.5 + PipeKV；10 步去噪，每次生成 50 个动作，执行前 10 个后重规划 | 每个 LIBERO 任务独立评测 50 次，共 2,000 个 test episodes；消融为四个 suite 各 500 episodes | PipeKV 总体 96.45%；all-current KV 基线 97.00%（Table 4；Table 1 中原 π0.5 为 96.9）。差 0.55 个百分点 |
| LIBERO-Plus | π0.5 + PipeKV；图 3 使用同一公开 LeRobot π0.5 LIBERO 权重和官方协议 | 按 episode 加权总体成功率 | PipeKV 81.67% vs all-current 86.09%，差 4.42 个百分点；相机视角扰动 57.66% vs 69.48%，差 11.82 个百分点 |
| RoboTwin 2.0 | Fast-WAM + PipeKV；Clean/Random 协议 | 按论文标准评测 | PipeKV 91.52%（Clean）、90.60%（Random）、91.06% 总体；Fast-WAM 总体 91.80%，低 0.74 个百分点 |
| 消融 | 同训练预算的独立适配模型；相同 π0.5 10k checkpoint 做延迟对比 | LIBERO 四 suite 各 500 episodes；200 对观测、20 次 warm-up、step-wise/layer-wise CUDA Graphs | PipeKV 96.45%/127.90 ms；V-AEFusion `k=5` 93.75%/149.79 ms；layer-wise without history 91.30%/127.41 ms；decayed historical KV 96.20%/127.71 ms；all-current 97.00%/176.84 ms（Table 4） |

Table 4 的机制证据是：去掉未刷新层的历史 KV 会降到 91.30%，说明历史条件在渐进刷新早期并非可有可无；V-AEFusion 的 full-cache switching 与 PipeKV 有相同 `ρ=0.5`，但成功率 93.75% 低于 PipeKV 的 96.45%，延迟 149.79 ms 高于 127.90 ms。该对比支持“层间分配方式”而非只看平均当前 KV 使用率。

### 5.3 真实机器人设置

真实机器人有两个任务：block storage 与动态环境中的 placement。分别收集 200 和 300 个训练示例，推理在 NVIDIA RTX 3090，基线为 π0.5；每个方法每任务 30 次独立试验（§4.6）。结果：block storage 为 π0.5 93.33% vs PipeKV 90.00%（低 3.33 个百分点）；动态 placement 为 60.00% vs 83.33%（高 23.33 个百分点）。动态任务提升明显，但每任务仅 30 次试验，且只有一个动态任务，应视为可行性证据而非统计上稳健的泛化结论。论文未报告真实机器人推理延迟。

### 5.4 历史 KV 的时间相似性

用 80 个归档 LIBERO demonstration episodes 中固定的 200 个当前观测，覆盖 35 个任务指令，各配一个同 episode 中 10 帧之前的观测；提取实际送入 AE 的视觉 KV。第 1、9、18 层的 K 余弦相似度均值为 0.958、0.933、0.896，V 为 0.919、0.859、0.886（§4.5）。这支持“10 帧前的 KV 仍具较高时间相关性”，但这是归档 LIBERO 观测上的相关性分析，不是动态闭环中误差传播的因果证明；10 帧的具体时间跨度也未给帧率，不能换算秒。

## 6. 能力与失败模式 (Capabilities & Failure Modes)

| 能做什么 | 不能做什么/需注意 |
|---|---|
| 在保留 10 步 AE 评估与 Euler 更新的情况下重叠 backbone 编码和去噪；对 π0.5 与 Fast-WAM 均报告延迟下降 | 不是所有 VLA 都有 layer-wise KV 接口；若模型只暴露整段 prefix，需要改接口或无法直接套用 |
| 用固定 frontier 提供可预测的流水线依赖；按层等待当前 KV | 固定 frontier 不根据运行时快慢自适应；某层迟到会阻塞该步全部 AE 层；作者把自适应调度列为未来工作 |
| 用 mixed-KV 适配缓解训练 all-current、推理 mixed 的分布偏移 | 训练历史来自同一 episode 配对观测，推理历史来自上一 planning cycle；两者不完全同分布，动态场景下仍可能失配 |
| 在 LIBERO、LIBERO-Plus、RoboTwin 2.0 和两个真实机器人任务验证 | LIBERO-Plus 总体仍低 4.42 个百分点，相机视角低 11.82 个百分点；作者解释为视角不确定性叠加历史时间滞后，属条件性解释，未完全验证 |
| 在动态 placement 中比 π0.5 高 23.33 个百分点 | 真实机器人每任务 30 次试验；block storage 反低 3.33 个百分点；不能声称所有真实任务都提升 |

### 6.1 隐含假设 (Hidden Assumptions)

1. **历史 KV 仍有足够条件信息**：相邻 planning cycle 的观测变化不应大到使历史 KV 过时；LIBERO-Plus 视角扰动和动态目标变化是压力测试，但论文只给了有限证据。
2. **层间 KV 可独立就绪与同步**：假设框架能按层记录 event、等待最深所需层，并允许 AE 与 encoder 并发；跨设备时还假设 KV transfer 可被事件正确覆盖。
3. **固定 frontier 与硬件时序匹配**：假设等待 `a_{F_i}` 不会让流水线长期空转；实际受 GPU 资源竞争、host 提交、传输带宽影响，论文的 p95 只覆盖其测试设置。
4. **训练配对能代表推理混合条件**：同一 episode 内的时间配对用于模拟上一周期缓存，但闭环推理中历史来自上一 planning cycle，且动作已执行 `R` 个；分布差距未被完全刻画。
5. **“动作 chunk”不是记忆窗口**：PipeKV 的缓存复用针对上一周期已观测 KV，不是把未来 50 个动作或未来视频帧当作历史上下文；若工程实现把两者混淆，会误判记忆长度和延迟来源。

## 7. 与相关工作对比 (Comparison)

| 方法/方向 | 关注点 | 是否改变模型/步数 | 与 PipeKV 的关键差别 |
|---|---|---|---|
| 标准 all-current KV 推理 | 先完整编码当前观测，再跑 AE | 不改模型、保留多步 | 编码与去噪串行；Table 4 基线 97.00%、176.84 ms |
| V-AEFusion | 用历史 KV 提前启动，等完整当前 prefix 后整体切换 | 主要改执行/条件切换 | full-cache switching；与 PipeKV 同为 `ρ=0.5` 时 Table 4 为 93.75%、149.79 ms；PipeKV 是层间渐进刷新 |
| Reflex | 结构化缓存与流式异步执行，解耦视觉编码和动作生成 | 执行调度 | 论文将其列为相关工作；PipeKV 聚焦 layer-wise current-KV readiness 与多步 AE 去噪的细粒度协调 |
| 少步生成/蒸馏类（如 SnapFlow、AdaVLA 等） | 减少模型评估次数或步长 | 改变生成步数/采样 | PipeKV 保留原始 10 步 AE 评估，目标是重叠而非减少去噪步 |
| 训练/架构压缩类（如 VLA-Cache、EfficientVLA 等） | token 选择、缓存、压缩或轻量结构 | 改变计算路径/模型 | PipeKV 不改 AE 架构，只改 prefix KV 来源并加 mixed-KV 适配 |

**面试 Tip**：被问“PipeKV 和 V-AEFusion 有什么区别”时，先答“不是整段 prefix 切换，而是按层渐进刷新；同样的平均当前 KV 使用率 `ρ=0.5` 下，论文 Table 4 报告 PipeKV 96.45%/127.90 ms，V-AEFusion 93.75%/149.79 ms”，再补一句“这是特定 π0.5/LIBERO 与计时设置，不能直接保证任意硬件”。

## 8. 精读建议 (Reading Guide)

- **值得精读原文的人**：做 VLA/WAM 在线部署的工程师；研究 KV cache 复用与多步 flow-matching 调度的人；需要评估“保留步数但重叠编码”的架构师。
- **建议章节路径**：先读 §3.3–3.5 建立 frontier、Eq. 1/2/5 和事件同步；再看 §4.3–4.4 的延迟与消融；最后读 §4.2、§4.6 看成功率代价和真实机器人边界。§2 相关工作可快速扫过，除非要写文献综述。
- **不值得精读的理由**：如果你只关心世界模型预训练、未来视频生成、或一步生成蒸馏，这篇的主线不是这些；如果你已有成熟 layer-wise KV 流水线，重点看其 mixed-KV 训练和评测口径即可。

---

关键引用：[PipeKV 论文](https://arxiv.org/abs/2612.37657)

[← Back to Theory](./README.md)