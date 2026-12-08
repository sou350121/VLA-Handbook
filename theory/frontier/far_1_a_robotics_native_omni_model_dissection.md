# FAR-1：机器人原生的 any-to-any 全离散基座模型（FAR-1: a robotics-native omni-model）

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-08
>
> **论文**：FAR-1: a robotics-native omni-model
> **链接**: https://arxiv.org/abs/2612.06623
> **依据**：arXiv:2612.06623v1 PDF 正文；来源记录显示官方元数据摘要与 PDF 正文摘要不完全一致，本文不采用候选摘要补写，指标与主张只以 PDF 正文为证据。
> **核心定位**：用单一全离散自回归 MoE 把 text、RGB、depth map、segmentation mask、robot action 放进同一 token 预测框架，并以 fast、nothink、thinking 三档推理在感知、几何、理解与生成之间做算力-精度折中；它不是已经证明的真实机器人闭环策略。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|------|------|
| 核心结论 | 论文实测表明，FAR-1 在多视图深度、动态深度、3D reconstruction 等任务上有竞争力或 SOTA，并在 open-vocabulary segmentation 的 harness 设置下很强；但不是每个任务都 SOTA。 |
| 适合精读 | 如果你在做多模态机器人基座、VLA backbone、统一感知接口或推理算力调度，重点看 §2.2、§2.3、§3.1、§4.2、§4.5、§4.7。 |
| 可以跳过 | 如果你只关心单一任务专用模型，FAR-1 的通用架构与评测条件比绝对分数更值得看。 |
| 落地可行性 | 中。fast 模式可只跑 vision encoder 与 decoders，thinking 模式可调用自身解码器当 tool；但真实机器人闭环、控制频率与动作 chunk 未在本文验证。 |
| 主要风险 | 评测依赖工具、harness、reviewed benchmark 与 zero-shot 条件；世界模型 rollout 不等于策略成功率；权重与数据开放范围未声明。 |

💡 **X-Ray 开场**

这篇论文解决的是“机器人感知能力碎片化”：分割、深度、位姿、理解、生成各用一套模型。它提出的答案是：把多种模态都变成离散 token，用一个 any-to-any Transformer 预测，再用可调用的视觉解码器把 token 还原成 mask、depth、image 等输出。对 VLA 研究者而言，它更像一个“感知与生成的统一基座接口”，而不是已经完成真实机器人控制闭环的 VLA 策略。

📍 **研究全景时间线**

```
2023  SAM (ICCV) ── 提示分割成为通用接口
  → 2025  VGGT (CVPR) ── 前馈多视图几何基座
  → 2026  SAM 3 (ICLR) / DepthAnything3 (ICLR) ── 分割与几何专用基座继续强化
  → 2026  FAR-1 (arXiv v1, 12 月 3 日) ── 尝试把分割、深度、位姿、理解、生成、robot action 纳入一个离散 any-to-any 模型
```

> 时间线只列来源可确认的少量节点；不展开整张参考文献表。

## 1. 核心架构/方法总览

### 1.1 系统对比概览

论文给出的 FAR-1 总规模是 62B 参数：核心是 60B MoE Transformer，另有 1B vision encoder、learned discrete codebook，以及总计 1B 的 vision decoders。这里必须逐项归属，不能把“62B 全离散 MoE”混写成“60B 之外没有其他模块”。

| 模块 | 论文中的结构/规模 | 输入 | 输出 | 关键点 |
|------|------------------|------|------|--------|
| Vision Encoder | ViT-g，约 1.1B 参数 | 单图、多视图、视频、多视图视频 | continuous patch features | per-frame attention 与 multi-frame attention 交替；register token；支持任意分辨率与长序列 |
| Any-to-Any MoE Transformer | 60B MoE | 多模态离散 token | 下一 token | split codebook；RGB 高比特率 token 用 MBM head；其他模态用 cross-entropy |
| Image Decoder | ViT-B 风格 | 离散 RGB token | 图像/视频 patch | 3D axial sinusoidal embedding；可参考帧条件化；L1/L2、LPIPS、GAN 损失 |
| Segmentation Decoder | 两阶段 query-based | 单帧特征 + text/image/track prompt | mask、box、per-prompt score、instance embedding | 多 prompt 一次前向；track 作为 prompt embedding；不引入独立 memory bank |
| Geometry Decoder | 多视图 attention + Pairformer pose head | any-view images，可选 camera 参数 | depth、normal、confidence、intrinsics、pose | metric scale；无配置特定 inductive bias；camera conditioning 用 3D RoPE |
| Mini Text Decoder | 小型语言模型 | image features + text | OCR/caption/VQA 文本 | 与 vision encoder 联合训练，提升特征 |

> 注意：论文 §2.2 明确列出的离散 token 模态包括 text、RGB、depth map、segmentation mask、robot action；camera pose 主要由 geometry decoder 的 Pairformer pose head 输出，不应写成与上述模态完全相同的离散 token 序列。

### 1.2 关键机制

**（1）全离散 any-to-any，而不是 Transfusion 式连续扩散。**

论文明确说 FAR-1 是 fully discrete，而不是 Transfusion-style。好处是训练基础设施更接近 LLM：序列打包、document masking、variable-length FlashAttention-4、MoE 专家并行等可以复用。代价是离散 token 有信息瓶颈，于是论文用高比特率 RGB codebook 与 masked bit modeling head 缓解。

**（2）split codebook 让“模态”成为可调度的 token 区间。**

不同模态使用不同 token 范围，便于 structured generation。这对 RL 和 serving 有意义：可以在同一模型里按模态约束解码，而不是让所有模态共享一个无结构词表。

**（3）视觉解码器既是 fast mode 的输出头，也是 thinking mode 的 tool。**

fast 模式只跑 vision encoder 与 decoders，算力接近专用模型；nothink 模式跑 MoE 直接回答；thinking 模式可以让 MoE 调用自己的 segmentation decoder、geometry decoder 等作为 tool。论文 Figure 2 的示例是：先 `TOOL(SEGMENT, "bottle")`，再 `TOOL(DEPTH, intrinsics=null)`，用分割与深度结果做推理。

**（4）分割与跟踪的统一方式：track 就是 prompt。**

SAM 3 有独立的 detection、track propagation 与 memory bank；FAR-1 的 segmentation decoder 用同一套两阶段结构处理 text prompt、image prompt 与 track prompt。若实例在视频第 s 帧被检测到，就把第 s 帧的 instance embedding 作为第 t 帧的 prompt embedding。论文明确说 FAR-1 只存每个 track 的 prompt embeddings，不引入单独 memory bank。时序上下文来自 vision encoder 的 multi-frame attention。这是逐模型归属，不能把 SAM 3 的 memory bank 说成 FAR-1 的机制。

**（5）几何解码器刻意去掉配置特定 inductive bias。**

论文说 geometry decoder 不嵌入 cost volume、plane sweep 等配置特定结构，而是用多视图 attention 与大规模训练学习几何先验。它支持单目、rectified stereo、multi-view stereo、dynamic depth、3D reconstruction。camera conditioning 是可选的；若给定相机内外参，就用每个 patch 的 viewing ray 进入 global attention 的 3D RoPE。

**（6）世界模型：已观测历史帧是条件，未来帧是自回归生成目标。**

论文 §4.4 的 world-model rollout 以文本指令和每个相机的初始帧为条件，按 timestamp 自回归生成后续帧。图 7 中红框是 generated future frames，左侧 context 是已观测帧。这里的“未来 chunk”是预测区间，不是历史上下文，也不能直接当作 memory window。论文没有给出统一 Δt、动作 chunk 长度或控制频率，不能从单一设置外推。

⚡ **Eureka Moment**：把“理解”和“生成”都压到同一个离散 token 预测问题里，再用可调用的视觉解码器把 token 还原成 mask、depth、image 等结构化输出；算力档位因此从“换模型”变成“换推理模式”。

### 1.3 信息流/架构图

```
图像/视频/多视图
      │
      ▼
Vision Encoder (ViT-g, 1.1B)
      │  continuous patch features
      ├──────────────► Vision Decoders (fast mode)
      │                  ├─ Image Decoder
      │                  ├─ Segmentation Decoder
      │                  ├─ Geometry Decoder → depth / normal / pose
      │                  └─ Mini Text Decoder
      │
      ▼
Discrete Codebook (RGB: BSQ 高比特率；mask: 14-bit VQ；depth: 15-bit VQ)
      │
      ▼
Any-to-Any MoE Transformer (60B)
      │  autoregressive next-token
      ├─ text tokens
      ├─ RGB tokens
      ├─ depth tokens
      ├─ segmentation mask tokens
      └─ robot action tokens

thinking mode:
MoE ──TOOL(SEGMENT/DEPTH/...)──► Vision Decoders ──结果回填──► MoE
```

## 2. 数学核心

📌 **Napkin Formula**：FAR-1 把多模态监督写成同一个离散 next-token 目标，RGB 高比特率 token 另加 masked bit modeling。

```text
L_AR = - Σ_t log p_θ(x_t | x_<t, modality prefix)

L = L_AR(text / mask / depth / action) + L_MBM(RGB high-bit-rate tokens)
```

变量说明：

| 符号 | 含义 |
|------|------|
| x_t | 第 t 个离散 token，可属于 text、RGB、depth、mask 或 robot action |
| x_<t | 之前的 token 序列，包含跨模态上下文 |
| modality prefix | split codebook 提供的模态区间/前缀约束 |
| L_MBM | masked bit modeling 损失，只用于高比特率 RGB token |
| L_AR | 其他模态使用普通 cross-entropy |

直觉：模型不是为每个任务加一个专用 head，而是把所有输出都变成“下一个 token 属于哪个离散码”。视觉解码器负责把离散码还原成密集输出；MoE 负责跨模态推理。

几何解码器的 camera conditioning 用 3D RoPE。论文 §B.2 给出：

```text
p = o + z r
θ_i = ω_i · p = ω_i · o + z (ω_i · r)
ψ_i = z ||ω_i||
θ_i = ω_i · o + ψ_i (ω̂_i · r)
```

其中 o 是 ray origin，r 是 ray direction，z 是深度，ω_i 是第 i 个 plane wave 的频率向量，ψ_i 是相位。论文把每个 token 的深度参数化为 d/2 个相位，避免网络必须承诺单一深度值，并缓解梯度被频率尺度放大的训练不稳定。

> 符号与论文 §B.2 保持一致；这里只保留理解 camera conditioning 所需的最小形式。

## 3. 带数字走一遍：玩具例子

> 以下为假设例子，用于验算“历史帧跨度”和“未来预测终点”，不是论文实验设置。

假设视频以 Δt = 0.1 s 均匀采样。现在观察到 5 帧：

```text
t = 0.0, 0.1, 0.2, 0.3, 0.4 s
K = 5
```

按均匀间隔，首末跨度是：

```text
(K - 1) × Δt = (5 - 1) × 0.1 = 0.4 s
```

所以历史上下文覆盖 0.4 s，不是 5 × 0.1 = 0.5 s。

如果从当前参考 t = 0.4 s 预测接下来 H = 4 帧，即 0.5、0.6、0.7、0.8 s，则终点距当前参考是：

```text
H × Δt = 4 × 0.1 = 0.4 s
```

验算：未来 chunk 覆盖 0.4 s 的预测区间；它不能回填成 0.4 s 历史上下文，也不能把“未来 4 帧”说成“记忆窗口 4 帧”。历史帧是已观测条件，未来帧是生成目标，两者语义不同。

## 4. 工程视角

### 4.1 三档推理模式

| 模式 | 运行模块 | 适用场景 | 论文中的代价/收益 |
|------|----------|----------|------------------|
| fast | vision encoder + decoders | 低延迟、边缘部署、只需分割/深度等 | 论文称算力与 SAM 3、DepthAnything3 等专用模型相近 |
| nothink | 完整 MoE，直接回答 | 需要开放词汇理解但不需要显式推理 | 比 thinking 便宜，仍能处理多模态问答 |
| thinking | 完整 MoE + tool calls | 复杂分割、几何、需要多步检查 | 可调用自身解码器，成本更高；论文报告 FAR-1 thinking 在分割基准上用了 14.2 H200-hours，harness 约 85 H200-hours |

### 4.2 延迟与吞吐

论文的 segmentation decoder 设计让多 prompt 一次前向完成，因此延迟随 prompt 数近似常数；SAM 3 需要为每个 prompt 单独前向，延迟随 prompt 数线性增长。论文给出一个具体例子：LV-VIS 有 1,196 个 object categories，SAM 3.1 平均 240 s/frame，FAR-1 只需 0.8 s/frame。这是论文实测的运行时对比，不是所有任务的通用结论。

### 4.3 内存与部署

- FAR-1 的 tracking 不维护每 track 的 memory bank，只存 prompt embeddings；长视频能力依赖 vision encoder 的 multi-frame attention。这是机制差异，不应写成“FAR-1 没有时序记忆”。
- 论文说 expert 权重可存 FP8 或 NVFP4，并在 register 中反量化；NVFP4 可使专家权重适配单工作站级 GPU。具体部署仍取决于模型并行与服务栈。
- 论文没有报告统一控制频率、动作 chunk 长度或真实机器人闭环延迟；这些不能从 fast/thinking 模式直接外推。

### 4.4 时序口径

```text
已观测历史帧：输入上下文，可用于 track prompt、视频理解、世界模型条件
未来预测帧：生成目标，位于当前参考之后
```

均匀采样时，K 个历史帧的首末跨度是 `(K-1)×Δt`；从当前 t 预测 t+1 至 t+H，终点距当前参考是 `H×Δt`。连续未来 chunk 的预测区间不能直接当作历史上下文或记忆窗口，也不能把某一设置的步长写成所有实验共有的记忆窗口。

## 5. 数据与评测

### 5.1 预训练与训练阶段

论文把训练分成 5 个 stage：

| Stage | 内容 | 关键数字/单位 |
|------|------|--------------|
| Stage 1 | 训练 vision encoder 与 decoders，无 codebook | 任务包括分割、跟踪、单目/多视图深度、pose、对比学习、OCR、caption、VQA、重建 |
| Stage 2 | 冻结 encoder，插入 codebook，训练离散表示 | RGB 加 GAN 损失；最大视频联合解码长度扩展到 32 frames |
| Stage 3 | 预训练 MoE | 约 10T discrete tokens；数据含 text、image-text pairs、interleaved documents，以及 segmentation、depth、pose、reasoning、visual generation、world modeling、robot action prediction |
| Stage 4 | Mid-training | 约 100B tokens；教指令跟随、thinking/nothink toggle、调用 segmentation decoder 作为 tool |
| Stage 5 | Post-training | 单阶段多任务 RL；使用 GRPO；奖励为规则可验证奖励 |

> 论文没有报告 epoch 或训练轮次，只报告 token 数与阶段；不能把 10T tokens 写成 10T epochs。世界模型另有单独 mid-training，从最终预训练 checkpoint 开始，upweight robot video sequences。

### 5.2 仿真/渲染评测

论文在动态深度与相机位姿部分使用了 Sintel，以及 SpatialBench-dynamic 中的 RLBench、RoboLab、RoboTwin 等机器人数据集，并明确称这些场景为 rendered/simulated。这里要把“仿真/渲染”与“真实图像”分开：

- 仿真/渲染相关：Sintel、RLBench、RoboLab、RoboTwin 等。
- 真实图像基准：ETH3D、KITTI、ScanNet++、7-Scenes、NYUv2 等。
- 论文还使用 DA3-static、VGGT-Ω protocol、SpatialBench-dynamic sparse/medium 等分组；具体数据集归属以原文表格为准。

### 5.3 真实图像/真实场景评测

论文的几何评测大量使用真实图像基准，但很多 VLM 基线不是原生输出 dense depth，而是通过 sandboxed Python tool 写代码构造深度或位姿。因此：

- FAR-1 的 depth/pose 是模型前向输出。
- frontier VLM 的 depth/pose 很多是“模型 + Python 工具”的结果，成本与任务定义都不同。
- 分割评测中，VLM 的 with-tools 设置使用 SAM 3 的 box2mask 或类似 harness；SA-Co/Gold 上 SAM 3 还在完整 SA-Co 训练集上训练过，并见过 93% 的 benchmark prompts，因此不是严格 zero-shot。

### 5.4 真实机器人设置

本文没有报告真实机器人闭环实验。论文在结论中说，未来工作才会展示 FAR-1 在 locomotion、navigation、manipulation 等机器人应用中的效果。§4.4 的世界模型 rollout 使用 ABC-130k 场景，展示的是未来帧生成，不是策略成功率、抓取成功率或导航成功率。因此不能把论文的感知分数写成真实机器人任务分数。

### 5.5 关键评测数字（按任务拆开）

| 任务 | 设置 | FAR-1 | 关键对比 | 读法 |
|------|------|-------|----------|------|
| SA-Co/Gold open-vocab segmentation | cgF1 | fast 49.4；thinking 58.1；harness 62.5 | SAM 3 54.1；SAM 3 + Fable-5.2-reviewer 65.8 | harness 很强，但 reviewer 设置也不是 zero-shot |
| ReasonSeg | gIoU | fast 14.2；thinking 78.6 | SAM 3 13.2；Vision Banana 79.3；Claude Fable 5.2 with tools 81.3 | FAR-1 接近强 VLM，但并非最高 |
| RefCOCOg | cIoU | thinking 74.9 | X-SAM + Phi3-3.8B 83.8；Claude Fable 5.2 79.0 | 不是最强基线，不能写成 SOTA |
| Monocular depth | AbsRel ↓ | 0.099 | UniK3D 0.087；MoGe-3 0.104；DA3 0.101 | 第二，仅次于 UniK3D |
| Rectified stereo | EPE ↓ | 0.77 | FoundationStereo 0.63；WAFT-Stereo 0.61；Fast-FoundationStereo 0.83 | 有竞争力，但不是 SOTA |
| Multi-view stereo | AbsRel ↓ | 0.020 | MVSAnywhere 0.034；DA3 0.040；π3-X 0.041 | 论文称显著领先 |
| Dynamic depth | AbsRel ↓ | 0.105 | Claude Fable 5.2 0.135；Kosmo-GFM 0.157；DA3 0.165 | FAR-1 最低，但 VLM 有工具设置 |
| 3D reconstruction | F-score ↑ | 81.5 | DA3 81.2；Kosmo-GFM 76.5 | 论文称 SOTA |
| Camera pose | ATE-m ↓ | DA3-static 0.062 | 论文称该组最低；AUC@3 仍落后 Kosmo/π4 | 指标有分工，不能只看一个数 |
| Surface normal | mean angular error ↓ | DIODE 15.9 | StableNormal 12.6；Vision Banana 13.8；MoGe-3 14.1 | 不是最低 |
| Visual understanding | MMBench 1.1 | nothink 92.0；thinking 94.5 | Gemma-4-31B-it nonthink 94.8、think 94.9；Claude Fable 5.2 99.3 | FAR-1 强于 robot policy backbones，但低于 frontier API |

> 以上数字均来自论文表格；不同表格的 reviewed/original、tools/no-tools、zero-shot/non-zero-shot 条件不同，不能混表比较。

## 6. 能力与失败模式

### 6.1 能做什么

- **统一感知接口**：一个模型覆盖 segmentation、depth、normal、camera pose、VQA、OCR、caption、visual generation。
- **多视图与动态场景**：论文实测在多视图 stereo、dynamic depth、3D reconstruction 上很强，且不需要针对每种相机配置设计专用结构。
- **算力档位调度**：fast 模式接近专用模型，thinking 模式可调用自身解码器做多步检查。
- **分割/跟踪的 prompt 统一**：track 作为 prompt embedding，不需要额外 memory bank；多 prompt 一次前向，延迟随 prompt 数近似常数。
- **世界模型雏形**：可用同一 Transformer 自回归生成未来帧，且论文称高比特率离散 token 与联合训练 recipe 可避免明显损害理解。

### 6.2 不能做什么/失败模式

- **不是所有几何任务 SOTA**：rectified stereo 上落后 FoundationStereo、WAFT-Stereo；单目深度落后 UniK3D；surface normal 不是最低；camera pose 的 AUC@3 落后 Kosmo-GFM、π4。
- **视频分割略低于 SAM 3**：论文明确说 FAR-1 在 VOS 上略低于 SAM 3，但运行时随对象数扩展更好。
- **RefCOCOg 不是最强**：X-SAM + Phi3-3.8B 的 cIoU 83.8 高于 FAR-1 thinking 的 74.9。
- **frontier VLM 在通用 VQA/embodied reasoning 上仍领先**：Table 8 中 Claude Fable 5.2、Gemini 4 Carbon、GPT-6 Astra 在多个 benchmark 上高于 FAR-1。
- **真实机器人闭环未验证**：没有抓取、导航、操作成功率；世界模型 rollout 不是策略评估。
- **权重与数据开放范围未声明**：论文没有说 FAR-1 权重开放；不能把它写成“闭源”，只能写“未声明开放”。训练数据 mixture 也没有说成“Amazon 内部数据”。

### 6.3 隐含假设

1. **离散 token 不严重损害 dense perception**：论文用高比特率 RGB token、semantic+reconstruction 混合 tokenizer 与小规模受控实验支持，但 full 62B 的直接消融有限。
2. **无配置特定 inductive bias 也能学几何**：多视图 stereo 很强，但 rectified stereo 没有超过专用 stereo 模型，说明该假设有条件。
3. **VLM + Python tool 是公平的几何基线**：工具让 VLM 写 classical CV pipeline，成本高、任务定义不同；论文自己也强调成本差异。
4. **reviewed benchmark 的分数可解释**：论文修正了部分 answer key、重写问题、重画 mask；这些分数不能直接与公开榜单数字比较。
5. **世界模型生成质量可代表机器人未来预测能力**：论文展示的是视觉 rollout，不是闭环控制收益。

## 7. 与相关工作对比

| 模型/系列 | 论文中的定位 | 机制差异 | 评测条件 | 关键数字 |
|-----------|--------------|----------|----------|----------|
| FAR-1 | 全离散 any-to-any 机器人基座 | 60B MoE + 1B encoder + 1B decoders；split codebook；decoders 可作 tool | fast/nothink/thinking；部分 benchmark 用 harness | SA-Co/Gold harness 62.5；多视图 AbsRel 0.020；3D recon F-score 81.5 |
| SAM 3 | 专用 promptable segmentation | 独立 detection、track propagation、memory bank；每 prompt 单独前向 | SA-Co/Gold 非严格 zero-shot；VOS/VIS 专用 | SA-Co/Gold 54.1；ReasonSeg 13.2；RefCOCOg 41.2 |
| DepthAnything3 | 几何 foundation model | 前馈几何；论文评估 DA3-Nested/DA3-Giant | 几何基准，部分需 scale alignment | 多视图 AbsRel 0.040；3D recon F-score 81.2 |
| Claude Fable 5.2 | frontier VLM 示例 | 原生文本/多模态推理；几何任务用 Python tool 构造 dense output | no-tools / with-tools 分开 | ReasonSeg with tools 81.3；MMBench 99.3 |

**面试 Tip**：被问到 FAR-1 时，不要背“全面 SOTA”。一句话答：它的核心是把多模态感知与生成统一到全离散 any-to-any 预测，并用可调用解码器做算力档位；但评测强依赖工具与 harness，rectified stereo、surface normal、RefCOCOg、真实机器人闭环都不是它的强项。

## 8. 精读建议

- **值得精读原文的人**：做多模态具身基座的研究者；要设计 VLA backbone 感知接口的工程师；需要评估“统一模型 vs 专用模型”边界的系统架构师。
- **建议章节路径**：先读 §2.2 与 §2.3，理解 token 与 decoder 的职责边界；再看 §3.1 的训练 stage；然后看 §4.2、§4.3、§4.5 的带条件评测；最后看 §4.7 的离散 token 消融。附录 D 的 prompt 与 harness 很长，除非要复现评测，否则可跳。
- **不值得精读的理由**：如果你只关心单一分割或单目深度 SOTA，专用模型仍更直接；如果你需要真实机器人闭环证据，本文没有。

---

[← Back to Theory](./README.md)

**关键引用链接**：https://arxiv.org/abs/2612.06623