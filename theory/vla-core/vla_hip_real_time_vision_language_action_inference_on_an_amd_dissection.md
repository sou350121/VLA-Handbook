# vla-hip：在 AMD APU 上用 HIP kernel 与参考门控数值做实时 VLA 推理 (vla-hip: Real-Time Vision-Language-Action Inference on an AMD APU with HIP Kernels and Reference-Gated Numerics)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-10
>
> **论文**: vla-hip: Real-Time Vision-Language-Action Inference on an AMD APU with HIP Kernels and Reference-Gated Numerics
> **链接**: https://arxiv.org/abs/2612.13120
> **核心定位**: 针对 AMD Strix Halo APU（gfx1151）从零写一套 HIP 推理引擎，用一个引擎覆盖 11 个 open VLA / world-action 模型，并用「独立参考 + bitwise 回归 + 噪声底」把机器人动作数值纳入可发布门控。

> **版本与摘要差异说明（重要）**
> 本次证据是 arXiv:2612.13120v2 [cs.RO]（2026-12-09）的 HTML 正文。候选元数据里的 abstract_snippet 对应更早的摘要版本，未包含 FlashRT 的 RDNA 后端描述、每次推理能耗数据与 GEAR-SONIC 全身栈案例。本文所有主张、数字、基线一律以 v2 正文（含 Table 1–5、Figure 1–7 说明与 §6–§8）为准，不用候选摘要补写或替代。正文亦未提供代码仓库之外的额外 URL，本文引用只使用上述论文链接与正文中出现的项目地址字符串（不额外构造）。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|------|------|
| 核心结论 | 在同一颗 Ryzen AI Max+ 395 上，vla-hip 比 CPU 参考引擎快 7.9–22.7×、比 vla.cpp 的 ROCm 后端快 2.4–8.1×、比同 GPU 上最好的 PyTorch 配置快 1.7–3.7×，且每次推理能耗低 3–13× |
| 适合精读 | 你在做边缘侧 / 单板侧 VLA 部署、kernel 形状优化、或需要「数值门控」流程的推理栈工程 |
| 可以跳过 | 你只关心 VLA 模型结构与训练方法——本文不训练任何模型，全部是推理与系统测量 |
| 落地可行性 | 中高（代码 Apache 2.0、权重开放、脚本齐全；但只覆盖 gfx1151 一个 ISA，闭环全在仿真） |
| 主要风险 | 单一硬件 + 单一会话测量；PyTorch 基线与本文 worklaod 不完全对齐（chunk 长度、prompt padding）；无真机验证 |

💡 **X-Ray 开场**

先问三个问题：**（1）它解决什么问题？** VLA 策略跑在机器人旁边的小机器上，推理延迟直接决定控制频率；在 NVIDIA GPU 和 CPU 上都有成熟优化栈，但在 AMD APU 上此前的基准（VLA-HWBench）发现"只有通用编译"，没有 fused kernel，也没有低比特路径。**（2）它发现了什么？** 一次 VLA 调用里的矩阵只有几十到几百行（前缀几百行、动作头 10–60 行），这种形状下 GEMM 的算术强度极低，是彻头彻尾的权重带宽瓶颈，所以真正的收益来自"每个权重只流一次"的 kernel 形状，而不是图捕获或逐元素融合——消融里 HIP graph 对延迟的影响最多 2%。**（3）对 VLA 研究者意味着什么？** 部署侧的胜负手不在模型，而在"矩阵形状 × 内存层级"的匹配；同时它给了一套可复用的数值验收流程（对独立参考做动作余弦门控 + 逐位回归 + 噪声底比较），这是把"能跑"变成"敢发"的关键工程环节。

📍 **研究全景时间线**（只列来源可确认的年份节点）

```
2023 LIBERO 基准提出
   │
2024 OpenVLA（token-by-token 解码的代表）
   │
2025 π0 / π0.5（flow matching 动作专家）、GR00T N1、SmolVLA、Qwen3-VL
   │
2026 TensorRT/FlashRT（含 ROCm CDNA 与 RDNA 后端）、vla.cpp、Embodied.cpp、
     VLA-HWBench（在 Ryzen AI Max+ 395 上测 18 个 VLA，指出该芯片"只有编译"）
   │
[本文 vla-hip v0.4.0 / 发布 v0.4.1] ← 当前位置：把 kernel 融合 + 低比特权重
     搬到 AMD APU 的 gfx1151 上，覆盖 11 个模型
   │
局限：单一 ISA（gfx1151）；CDNA 移植"计划中但未做"；全部闭环在仿真；
      X199 低功耗档（45–55 W）未实测
```

## 1. 核心架构/方法总览 (Overview / Architecture)

### 1.1 系统对比概览 (System Component Comparison)

vla-hip 本身不是模型，是一个 **C + HIP 写的、不依赖框架的推理引擎**：模型从 GGUF 文件加载，`engine.c` 按 architecture 分发到各模型文件，所有模型共享同一套 kernel。下表把引擎各层与"频率/时序"讲清楚。

| 层 | 组件 | 输入 | 输出 | 时序 / 频率 | 训练 or 推理 |
|----|------|------|------|------------|-------------|
| 权重层 | GGUF 加载 + 一次性打包 | 上游 checkpoint 转出的 GGUF | 按 kernel 读取的布局 | 每次进程启动一次 | 推理 |
| 前缀层 | 视觉塔 + VLM backbone（如 Qwen3-VL） | 图像 patch、语言 prompt、机器人状态 | prefix 的 K/V（留在 GPU） | 每次调用一次 | 推理 |
| 动作头 | flow-matching 专家 / DiT / 单次解码器 | prefix K/V + 噪声 | 动作 chunk | 每次调用 1、4、5 或 10 个去噪步 | 推理 |
| 图层 | HIP graph（模型允许时整调用捕获，含去噪循环） | — | 一次 replay | 捕获一次、replay 多次 | 推理 |
| 门控层 | 独立参考引擎对比 | 固定输入集 | 余弦 / max\|Δ\| 判定 | 每次改数值的提交 | 离线校验 |

**逐模型归属表**（严格来自论文 Table 2，注意属性不可互换：不同模型的视觉视角数、动作维度、去噪步数与参考引擎各不相同）：

| 模型 | 动作生成方式 | 视角 | 动作数 × 步数 | 门控参考 |
|------|-------------|------|--------------|---------|
| SmolVLA | flow-matching 专家，joint attention | 2 | 50 × 10 | vla.cpp CPU |
| π0.5 | flow-matching 专家，joint attention | 2 | 50 × 10 | vla.cpp CPU |
| GR00T N1.7 | DiT，cross-attn 到 LM | 2 | 40 × 4 | vla.cpp CPU |
| VLA-JEPA | DiT，cross-attn 到 LM | 2 | 7 × 4 | vla.cpp CPU |
| TurboVLA | ACT decoder，单次前向 | 2 | 12 × 1 | vla.cpp CPU |
| VLA-Adapter | bridge attention，单次前向 | 2 | 8 × 1 | vla.cpp CPU |
| Xiaomi-Robotics-0 | DiT over LM K/V（16 层） | 2 | 30 × 5 | Embodied.cpp CPU |
| Xiaomi-Robotics-1 | DiT over LM K/V（36 层） | 3 | 10 × 5 | PyTorch CPU，f32 |
| LingBot-VLA-V2 | MoE 专家（32 experts，top 4） | 3 | 50 × 10 | PyTorch CPU，bf16 |
| X-VLA | soft-prompted DiT | 2 | 30 × 10 | Embodied.cpp CPU，f32 |
| LingBot-VA | video + action diffusion（world-action model） | 2 | 按 chunk 划分 | PyTorch CPU |

> **数据与权重开放范围（逐模型）**：论文 §4 称"所有模型权重都是开放的；GGUF 文件由 vrfai 发布，或用仓库中点名的 converter 从上游 checkpoint 转换"。但**参考实现的可得性并不一致**：前六个模型有 vla.cpp 的 C++ CPU 参考，Xiaomi-Robotics-0 与 X-VLA 用 Embodied.cpp 的 C++ CPU 参考，而 Xiaomi-Robotics-1、LingBot-VLA-V2、LingBot-VA 只有 PyTorch CPU 参考（后两者分别用 bf16 与未标注精度的 PyTorch 策略）。这一点直接决定了下文门控强度的差异。

### 1.2 关键机制 (Key Mechanism)

1. **按行数分档的 BF16 WMMA GEMM**。这是全文的收益主来源。四档：T ≤ 64 的 packed kernel（每个 wave 计算一条窄列带，权重只从显存流一次）；65–256 行的 mid-size kernel（K-chunking + K-start 旋转，摊开 DRAM page）；视觉塔用的 wide-tile kernel；大前缀用的带 LDS 双缓冲的 tiled kernel。
2. **epilogue 融合**。bias、GELU/GeGLU、RoPE、残差加法、adaptive-norm 调制按模型需要塞进 GEMM 的 epilogue，省掉中间张量往返。
3. **短序列 attention 分型**：FP16 WMMA 配 FP32 softmax 累加。flash-style kernel 用于前缀；一个 kernel 专攻动作专家对缓存 prefix K/V 的 joint attention（π0.5 这一类）；DiT block 对 backbone 层的 cross-attention；VLA-JEPA 与 Xiaomi-Robotics-1 通过门控后才启用 FP16 WMMA ViT attention。
4. **常驻 + 图捕获**。权重上传一次并按 kernel 布局打包；前缀的 K/V 留在 GPU 给动作头用；去噪步之间没有任何 activation 回 host。模型允许时整个调用（含去噪循环）捕获成一个 HIP graph。
5. **可选 W8A16**。只把动作头 GEMM 的权重存 INT8（每个输出列一个 scale），激活仍是 BF16。因为 BF16 与 INT8 的 WMMA 峰值速率相同（约 48–50 TFLOP/s vs 49–51 TOP/s），INT8 省的是字节，不是算力。
6. **参考门控数值流程**（§5）：固定输入集 → 与独立引擎比对 → 图与 eager 逐位一致 → 与上一版逐位回归 → 改数值的改动必须低于策略自身采样噪声的散布。

⚡ **Eureka Moment**：一次 VLA 调用的矩阵只有 T ≤ 64 行，此时 GEMM 的算术强度远低于该芯片约 200 ops/byte 的 ridge point，于是**延迟 ≈ 把权重从显存流一遍的时间**——所以优化目标从"减少 launch、减少融合"整体转向"让每个权重正好被读一次、且读得合并"；这也解释了为什么图捕获最多只值 2%。

### 1.3 信息流/架构图 (Flow / Diagram)

```
             ┌──────────────── 一次 VLA 调用（单个 HIP graph，模型允许时）────────────────┐
 图像(2/3 视角) │                                                                        │
 语言 prompt ──┼─→ 视觉塔(wide-tile GEMM, 必要时 FP16 WMMA ViT attn)                    │
 机器人状态    │        ↓                                                               │
             │   VLM backbone（如 Qwen3-VL-4B）→ prefix K/V 常驻 GPU，不回 host          │
             │        ↓                                                               │
 噪声 ────────┼─→ 动作头：flow-matching 专家 / DiT cross-attn / 单次解码器                │
             │        ↑ 每步 GEMM 走 T≤64 packed kernel（权重流一次）+ 融合 epilogue      │
             │        ↑ attention：joint / cross / flash-style，FP16 WMMA + FP32 softmax │
             │        ↓                                                               │
             └──→ 动作 chunk（如 50×10、40×4 …）                                          ┘
                        ↓
             [离线] 门控：与 vla.cpp / Embodied.cpp / PyTorch-CPU 参考逐模型比对
```

## 2. 数学核心 (Math Core)

📌 **Napkin Formula**（一行抓住本质）：

```
time_floor(T, K, N) = max( 2·T·K·N / Peak , 2·K·N / BW )   →  T ≪ ridge 时被第二项支配
```

先给目标：判断"一次 T 行的 GEMM 到底卡在算力还是带宽"，从而决定 kernel 该往哪优化。

```
ops        = 2·T·K·N                # FLOPs（权重 K×N，激活 T×K）
w_bytes    = 2·K·N                  # BF16 权重字节
intensity  = ops / w_bytes = T      # 单位：FLOP/Byte
ridge      = Peak / BW              # 该硬件的拐点
```

变量说明（按论文 Table 1 的实测上限）：

| 符号 | 含义 | 本文取值（gfx1151 实测） |
|------|------|------------------------|
| Peak | BF16 WMMA 峰值 | 48–50 TFLOP/s（40×512 FLOP/clk，2.4–2.5 GHz） |
| BW | DRAM 读带宽 | 238–240 GB/s（LPDDR5X-8000，256 bit，峰值 256） |
| BW_MALL | 32 MB Infinity Cache 带宽 | ~1.04 TB/s（4–32 MB 工作集） |
| ridge | 拐点 | ≈ 48e12 / 240e9 ≈ 200 FLOP/Byte |

直觉：T ≤ 64 时 intensity ≤ 64，离 200 的拐点差三倍以上，**任何 tile 划分带来的重读都会被直接放大成延迟**。这解释了论文 §3 的结论：vendor GEMM 为大 T 调优，在小 T 下要么让 GPU 空转，要么重复读权重。

门控判据（论文 §5，逐模型数值不同，不能混用）：

```
cos(a_engine, a_ref) ≥ 0.9999
max|Δa| ≤ 3e-2                      # arm 维度，BF16 与 INT8 均适用
# X-VLA 更紧：BF16 0.99999 / 1e-2；INT8 0.99998 / 2e-2
# LingBot-VLA-V2（14 关节）：cos ≥ 0.999, max|Δ| ≤ 0.3（INT8: 0.998 / 0.4）
```

> 符号与本文/相关文档保持一致：`a` 为动作 chunk，`Δ` 为逐元素差；gripper 维度单独处理——π0.5 与 GR00T N1.7 按符号比较，VLA-JEPA 按是否跨过 0.5 比较，因为这类维度在两种模式间跳变，用连续余弦没有意义。

**一个必须写清楚的时序纪律**：本文出现的 `50×10`、`40×4` 是"动作数 × 去噪步数"，**不是时间步、也不是历史上下文窗口**。论文没有给出每个动作步对应的时间间隔，因此不能把动作 chunk 长度换算成秒；同样，去噪步数（10/4/5/1）是同一个未来 chunk 内的迭代次数，与"已观测历史帧"无关。工程上可确定的时长量包括 §8 的策略周期 200 ms（5 Hz）、decoder 的 20 ms tick（50 Hz），以及 1 kHz EtherCAT 总线（1 ms 周期）、MuJoCo 2 kHz 步进（0.5 ms）和上游 500 Hz DDS 指令周期。

## 3. 带数字走一遍：玩具例子 (Worked Example)

> 以下为一个**假设**的低维例子，用于把上面的不等式算穿；参数取论文 Table 1 的实测上限，但与论文任何具体模型无关。所有除法与乘法均已验算。

**设定**：T = 32 行（典型动作头规模），K = N = 2048，BF16 权重。

```
ops       = 2 × 32 × 2048 × 2048 = 268,435,456 ≈ 2.68e8 FLOP
w_bytes   = 2 × 2048 × 2048      = 8,388,608   ≈ 8.39 MB
intensity = 32 FLOP/Byte          （远低于 ridge ≈ 200）

算力下限 = 2.68e8 / 48e12 ≈ 5.59 µs
带宽下限 = 8.39e6 / 240e9 ≈ 34.95 µs      ← 支配项
若权重能整块留在 32 MB MALL：8.39e6 / 1.04e12 ≈ 8.07 µs（仍 > 5.59 µs）
```

结论校验：把 T 拉到 200（即 ridge 点），算力下限升到约 34.9 µs，与带宽下限持平——**交叉点正是 ridge point**，说明公式与论文"T ≤ 64 时被带宽大幅支配"的表述自洽。

再看系统层的一个验算：§8 的策略周期 200 ms，vla-hip 在全负载下 observation-to-action p50 = 64.6 ms：

```
占周期比例 = 64.6 / 200 = 32.3%
剩余余量   = 200 - 64.6 = 135.4 ms   （论文写 135 ms，一致）
对照 PyTorch ROCm：200 - 123 = 77 ms
p99 情形：200 - 66.0 = 134 ms（30 分钟运行）
```

再验算能耗与延迟的比例关系（`E ≈ P̄ × t`）：SmolVLA 4.3 J / 46.9 ms ≈ 91.7 W；π0.5 11.5 J / 129.4 ms ≈ 88.9 W；GR00T N1.7 6.2 J / 69.3 ms ≈ 89.5 W——都落在论文所述"任一引擎连续运行时 package power 平均 85–93 W"的区间内。**这是本人基于论文数字的算术一致性检查，不是论文的额外实验**；它支撑了作者"功率跟时间走，所以更快就意味着更省电"的主张。

## 4. 工程视角 (Engineering View)

**延迟 → 控制频率的换算必须区分口径。** 论文 §7「Against the clock」是在"仿真机器人等每一次推理、并以 20 Hz 执行动作"的设定下测的：π0.5 在 vla.cpp CPU 引擎上 0.6 Hz、在 vla-hip 上 7.5 Hz（该数字记录于 v0.3.1 引擎）；SmolVLA 1.9 Hz 对 20 Hz；GR00T N1.7 1.8 Hz 对 14 Hz。注意 SmolVLA 的 20 Hz 是**被动作频率封顶**的结果（1000/46.9 ≈ 21.3 Hz 的推理能力已超过 20 Hz 的动作周期），不能当成"推理固有频率"。

**单位与次数纪律（容易写错，务必分开）**：

| 量 | 单位 | 本文数值示例 | 陷阱 |
|----|------|------------|------|
| 每次推理延迟 | ms/call | 46.9（SmolVLA BF16） | 不等于控制周期 |
| 去噪步数 | steps/chunk | 10（SmolVLA、π0.5、LingBot-VLA-V2、X-VLA） | 同一 chunk 内的迭代，不是时间步 |
| 动作 chunk 长度 | actions | 50（SmolVLA/π0.5/LingBot-VLA-V2）、40（GR00T N1.7） | 不是历史帧数，也不是记忆窗口 |
| 策略周期 | ms（Hz） | 200 ms（5 Hz，§8） | 与 chunk 长度无固定换算 |
| 控制/总线频率 | Hz | decoder 50 Hz、仿真 EtherCAT 1 kHz、MuJoCo 2 kHz | 各自独立线程/核心 |
| 评测频率 | episodes/suite | 200（LIBERO） | 与推理次数不同 |

**量化 trade-off**：INT8 只在内存受限处有用。GR00T N1.7 的 INT8 DiT 权重省 22%（54.1 ms vs 69.3 ms）；但 X-VLA 的 DiT 跑 262 行，GEMM 已不再内存受限，字节→BF16 的转换开销超过减半权重字节的收益，结果 INT8 反而更慢（122.7 ms vs 115.7 ms）。**这是全文最值得记住的反例**：低比特不是免费午餐，它依赖"调用是否仍然是权重流瓶颈"这个前提。

**图捕获不是万灵药**。消融显示：SmolVLA 从 hipBLAS 372 ms → packed WMMA 246 ms → 融合 FP16 attention 47.7 ms → HIP graph 47.0 ms → INT8 专家权重 44.7 ms（总体 8.3×）；π0.5 的 GEMM 贡献 4.65×（916→197 ms），attention 1.51×，INT8 1.11×（总体 7.8×）；GR00T N1.7 的图捕获"什么都不改"（69.8→69.5 ms），VLA-JEPA 的图只改 2%。作者的解释是引擎本身只发少量大 kernel，时间在 kernel 里而不在 launch 里——这与 PyTorch 里 torch.compile 把 π0.5 的 launch 从约 13,000 降到 15 的收益逻辑形成对照。

**内存与核心分区**。APU 上 CPU 与 GPU 共享一套 LPDDR5X 和一个功率预算。vla-hip 预测时默认只占 2 个核（阻塞同步时 1 个），而 vla.cpp 的 CPU 引擎吃满 16 个。§8 的分区是：VLA 跑在 core 0–7、decoder 在 core 14、core 15 模拟 1 kHz EtherCAT 主站。这种分区的价值在共享带宽上可见：当旁边是占 85% GPU 的 vla.cpp ROCm 后端时，同一个 decoder 在同一核上从 0.89 ms p50 涨到 1.44 ms p50（p99.9 从 1.86 ms 到 2.17 ms）——**更快的 VLA 顺带给控制器留出了带宽**。

**roofline 校核**：作者用 `bench/roofline/roofline.py` 按各模型的 GEMM/attention 形状算出理论下界，覆盖实测端到端时间的 61–72%（π0.5 130.0 ms 对 87 ms 下界；SmolVLA 46.8 对 32；GR00T N1.7 69.0 对 50；LingBot-VLA-V2 356.6 对 217.7）。也就是说仍有 28–39% 不在这些算子模型里——作者没解释这部分，是读者应自行追问的空间。

## 5. 数据与评测 (Data & Eval)

**预训练：本文不涉及。** vla-hip 不训练任何模型，只加载上游开放权重并转成 GGUF。backbone 跨度从 DINOv3 + BERT（TurboVLA）到 Qwen3-VL-4B（Xiaomi-Robotics-0/1、LingBot-VLA-V2）。因此所有"效果"数字都是推理等价性 + 闭环成功率，不含训练曲线。

**仿真评测（本文全部闭环的所在）**：

| 基准 | 覆盖模型 | 规模 | 对照 |
|------|---------|------|------|
| LIBERO | 8 个 VLA + LingBot-VA（仅 LIBERO-10） | 每个 suite 200 episodes；vla-hip 在取噪声的模型上平均 2 个噪声种子 | 同 harness 的 vla.cpp（Xiaomi-Robotics-0、X-VLA 用 Embodied.cpp）CPU 引擎 |
| RoboCasa | Xiaomi-Robotics-1 | 走小米自家评测客户端 | — |
| RoboTwin 2.0 | LingBot-VLA-V2 | 单一任务 beat_block_hammer，10/10 seeds；原始渲染与经 OIDN GPU 去噪渲染各一遍 | — |
| GEAR-SONIC + MuJoCo | GR00T N1.7（G1 专用 checkpoint） | 仿 Unitree G1；30 分钟 / 9,000 次调用 | 同芯片同 checkpoint 的 PyTorch ROCm 路径 |

**LIBERO 主结果**（论文 Table 4，成功率 %，跨 suite 均值）：GR00T N1.7 93.2（BF16）/ 94.1（INT8）/ 94.3（CPU 引擎）；π0.5 72.8 / 72.6 / 71.9；SmolVLA 67.4 / 67.9 / 66.8；VLA-JEPA 98.1 / 98.4 / 97.6；TurboVLA 97.3 / – / 97.6；VLA-Adapter 97.1 / – / 96.3；Xiaomi-Robotics-0 97.9 / 97.3 / 97.9；X-VLA 97.3 / 96.9 / 96.8；LingBot-VA（LIBERO-10）97.3 / 95.5 / –。作者的结论是：八个 VLA 的 BF16 均值与 CPU 引擎相差在 1.1 个百分点内，INT8 与 BF16 相差在 1.0 个百分点内，都在 200 episode suite 的 run-to-run 散布之内。

**真实机器人设置：本文没有。** 论文 §10 明确写"所有闭环都在仿真中"。唯一接近系统级的部分是 §8 的仿真 G1 + 仿真 EtherCAT 总线 + MuJoCo 2 kHz 步进，作者也声明"没有实时内核"。这一点在读 §8 的"G1 摔倒次数"时必须牢记：0/8（vla-hip）、1/4（vla.cpp ROCm）、2/4（CPU 引擎）是**仿真里的少数几次运行**，作者自己定性为"显示趋势，不是成功率"。

**评测协议细节（可复现性关键）**：延迟来自 `bench/ab.sh`，每个 case 在独立进程跑 3 次，GPU 空闲 15 s 后开始，warmup 后 30 次 graph replay（π0.5 是 eager 路径，50 次调用），取三个 p50 的中位数。vla-hip 的数字来自 v0.4.0 build 的**一次会话**——这是本文外部效度上最该打折扣的一点。

## 6. 能力与失败模式 (Capabilities & Failure Modes)

**能做（论文实测）**：

- 一个引擎跑 11 个模型（10 个 VLA + 1 个 world-action model），覆盖三种动作生成范式：joint attention 的 flow-matching 专家、cross-attn 的 DiT、单次前向解码器，外加视频扩散的动作图族。
- 相对 CPU 参考引擎快 7.9–22.7×；相对 vla.cpp 的 ROCm 后端（同一批 GGUF 走 ggml HIP kernel）快 2.4–8.1×；相对同 GPU 上最好的 PyTorch 配置快 1.7–3.7×（SmolVLA 1.7×、VLA-Adapter 与 X-VLA 各 1.8×、π0.5 3.4×、GR00T N1.7 3.7×）。
- 每次推理能耗比 vla.cpp 的引擎低 3–13×（SmolVLA 4.3 J vs 39.5 J / 32.7 J；π0.5 11.5 J vs 148.3 J / 34.2 J；GR00T N1.7 6.2 J，INT8 5.0 J，vs 52.0 J / 18.6 J）。
- 系统级：GEAR-SONIC 全负载下 GR00T N1.7 的 observation-to-action p50 为 64.6 ms（p99 66.0 ms），对照 PyTorch ROCm 123 ms（p99 177 ms）；30 分钟内 p99 只比 p50 高 1.3 ms。

**不能做 / 未验证（论文 §10 自述 + 本文提醒）**：

- **只有一个 ISA**：全部在 gfx1151 上构建与测试，CDNA 移植"计划中但未做"。
- **只在高功率档验证**：测试系统接近 45–120 W cTDP 的上沿，推理时 package power 平均 85–93 W；Ryzen AI Embedded X199 跑同一芯片在 45–55 W，其中 compute-bound 阶段（稠密前缀、视觉塔）会比 memory-bound 去噪步退化更多——这个预测尚未实测。
- **NPU 完全未用**：XDNA 2 NPU 在设计里被明确排除。
- **基线 workload 不完全对齐**：PyTorch 基线多数取自 VLA-HWBench，只有 SmolVLA 是本文重测；GR00T N1.7 的 PyTorch 基线是 16 action chunk 而 vla-hip 跑 40，π0.5 的 prompt 在 LeRobot 里被 padding。作者在跨平台对比（Jetson AGX Thor 上 FlashRT 的 π0.5 72.8 ms FP16 / 44.4 ms NVFP4，GR00T N1.7 80.7 / 45.6）处也主动声明"workload 不同，只是上下文，不是匹配比较"。
- **两个模型的参考偏弱**：LingBot-VLA-V2 与 LingBot-VA 的参考是 PyTorch CPU 策略，没有第二套 C++ 实现；LingBot-VLA-V2 的门槛（cos ≥ 0.999）也明显宽于 C++ 参考那一档（0.9999），作者的理由是它落在该策略自身 bf16 与 fp32 动作专家的散布（0.994–0.999）之内。
- **RoboTwin 只覆盖一个任务**，且去噪渲染只用彩色图。
- **自由运动演示样本极小**：每引擎 4–8 次运行。

### 6.1 隐含假设 (Hidden Assumptions)

1. **"CPU 参考引擎 = 数值真值"**。整套门控把 vla.cpp / Embodied.cpp 的 CPU 实现当作 ground truth，但这两个引擎本身也可能有偏差；论文用"逐位回归 + 噪声底"补强，却没有第三方交叉验证。
2. **动作余弦 ≥ 0.9999 就意味着闭环行为等价**。这个等价只在 LIBERO 上用"均值差 1.1 个百分点内、且落在 200 episode 的散布内"间接支持，没有做逐 episode 配对检验。
3. **package power 在测量窗口内平稳**。能耗结论建立在"任何引擎都 85–93 W"这一观察上；如果某个引擎在中途触发降频（论文提到稠密 GEMM 到约 117 W 后 GPU 频率从约 2.44 掉到 2.25 GHz），单次推理的能耗比就会偏离 E ≈ P̄·t。
4. **5 Hz 就是"实时"**。上游 GR00T-WholeBodyControl 栈是 2.5 Hz 跑 VLA、500 Hz 通过 DDS 发指令；本文改成 5 Hz 与 1 kHz 仿真总线，这个配置改动被当作系统案例的前提，而不是需要论证的选择。
5. **单会话测量可代表稳态**。vla-hip 所有延迟数字来自一次 v0.4.0 会话；虽然每 case 跑三进程取中位数，但跨天/跨温度的可重复性未报告。
6. **共享内存带宽的解耦是线性的**。§8 用"decoder 从 0.89 ms 涨到 1.44 ms"说明带宽竞争，但没做带宽占用率的定量归因。

## 7. 与相关工作对比 (Comparison)

| 方案 | 目标硬件 | kernel 策略 | 低比特 | 覆盖模型数 | 数值门控 | 本文是否在同芯片实测 |
|------|---------|------------|--------|-----------|---------|------------------|
| TensorRT | NVIDIA GPU | 融合 kernel + CUDA graph | FP8 / NVFP4 | 依模型而定 | 论文未述 | 否 |
| FlashRT | NVIDIA 优先；有 CDNA 与 RDNA 两个 ROCm 后端 | 融合 kernel | BF16（RDNA 后端） | RDNA 后端跑 π0.5、GR00T N1.7、LingBot-VLA-V2，BF16，PyTorch 前端 | 论文未述 | 否（本文未在 gfx1151 上测 FlashRT） |
| vla.cpp | CPU + GPU（含 ROCm） | ggml 通用 kernel | 依 ggml | 多模型 | 本文用作 CPU 参考 | **是**（ROCm 后端 2.4–8.1× 慢于 vla-hip） |
| Embodied.cpp | CPU + 异构 | 便携 C++ | — | 部分模型 | 本文用作 CPU 参考 | **是**（作 CPU 参考引擎） |
| PyTorch 基线（混合） | 通用 PyTorch | 编译 + 图捕获 | 无 | 多模型 | 无 | **是**（1.7–3.7× 慢于 vla-hip；其中 SmolVLA 为 LeRobot+torch.compile max-autotune，π0.5/VLA-Adapter/X-VLA 为 VLA-HWBench 同芯片最佳配置，GR00T N1.7 为 Isaac-GR00T compile recipe） |
| **vla-hip** | **AMD APU gfx1151（RDNA 3.5，40 CU）** | **按行数分档的 WMMA GEMM + 融合 epilogue + HIP graph** | **W8A16（INT8 权重 / BF16 激活）** | **11** | **余弦 + max\|Δ\| + 逐位回归 + 噪声底** | — |

补充两点上下文（均来自论文，非本人推断）：其一，VLA-HWBench 在该芯片上测 18 个 VLA，报告"只有编译存在"，且优化后与 Jetson AGX Thor 的差距从 2.0–2.5× 扩大到 5.7–7.8×，视觉阶段基本没用到矩阵单元——本文正是对这个诊断的回应。其二，作者为验证 PyTorch 基线可迁移，用 VLA-HWBench 的 SmolVLA 配置在本机复跑：torch.compile max-autotune 78.2 ms vs 其 77.7 ms，reduce-overhead 117.4 vs 109 ms，eager 179.3 vs 140 ms——编译档在 1% 内一致，eager 档差距较大。

🎤 **面试 Tip**：被问"AMD APU 上跑 VLA 该怎么做"，一句话答——**先算算术强度**：T ≤ 64 时 GEMM 远在 ridge point 之下，是权重带宽瓶颈，所以要做的是"每个权重只流一次"的 packed WMMA kernel 和精度只在内存受限处降；图捕获最多值 2%，别指望它；跨引擎正确性要用对独立参考的逐模型动作余弦门控（多数模型 ≥ 0.9999、max|Δ| ≤ 3e-2；X-VLA 更紧为 0.99999/1e-2（BF16）与 0.99998/2e-2（INT8）；LingBot-VLA-V2 更宽为 0.999/0.3（INT8 0.998/0.4））加逐位回归；系统层则把 50 Hz decoder 和 1 kHz 总线放到 CPU 核上，用 p99 和周期余量而不是 p50 来验收。

## 8. 精读建议 (Reading Guide)

- **值得精读原文的人**：
  1. 正在把 VLA 部署到边缘单板 / 异构 SoC 上的推理工程师——重点看 §3 的 roofline 论证、§4 的四档 GEMM 设计、§6 的消融阶梯；
  2. 需要为自家推理栈建立"数值验收流程"的工程负责人——重点看 §5 的五道关卡（门控阈值、图 vs eager 逐位一致、228 输出的逐位回归、噪声底、gripper 按符号比较）；
  3. 做 humanoid 全身控制、关心 VLA 与高频控制器共存的系统研究者——重点看 §8 的核心分区、p99 与 30 分钟稳定性、以及 decoder 在带宽竞争下的退化数据。
- **建议章节路径**：先读 §3（平台与 workload，理解为什么是内存瓶颈）→ 再看 §5（门控方法论，这是最可移植的部分）→ 然后 §6 的表 3 与消融 → 最后按兴趣读 §8。§2 相关工作、§11 可用性可略读（前者是定位，后者是 repo 指针）。
- **不值得精读的理由**：如果你不做边缘部署、或已熟悉"小 batch GEMM 是带宽瓶颈"这一常识，读摘要 + §6 的 Table 3 即可；本文没有新的模型结构、没有训练方法、也没有真机结果，对 VLA 学习算法本身没有贡献。另外，若你的目标硬件不是 gfx1151 且不在 85–93 W 功率档，§6 的所有绝对延迟数字只能当量级参考，不能当预算依据。

---

[← Back to Theory](./README.md)

**关键引用（仅本文论文链接）**：论文主页 https://arxiv.org/abs/2612.13120 ；正文证据 https://arxiv.org/html/2612.13120 （arXiv:2612.13120v2 [cs.RO]，2026-12-09）。文中所有指标均出自该正文 Table 1–5 与 §6–§8；标注为"本人验算"的除法与比例由上述论文数字推出，非论文额外实验。