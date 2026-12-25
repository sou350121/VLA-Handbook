# 运动世界模型：用视频扩散做多模态未来预测与动作控制 (Motion World Models for Robot Control)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-25
>
> **论文**: Motion World Models for Robot Control
> **链接**: https://arxiv.org/abs/2612.41448
> **核心定位**: 把预训练 image-text-to-video 扩散模型改造成联合预测 RGB、稠密像素运动与相对深度的 Motion Dreamer，再用单次 DiT 内部特征驱动动作 chunk；相比 RGB-only 世界模型强调参数与数据更省的多模态适配。
>
> **版本说明**: 本笔记依据 arXiv:2612.41448v1 正文（来源为 HTML 呈现）。候选项摘要片段在“all three modaliti”处截断，正文摘要完整；二者无实质冲突，正文主张以正文为准。作者摘要称发布代码与模型，但本笔记未核验项目页或权重，不据此推断可复现性。

## ⚡ 快速判断

| 维度 | 判断 |
|------|------|
| 核心结论 | 在同一个预训练视频 DiT 上，用 view tiling 把多相机、RGB、运动、深度拼成图像网格，stage 1 做多模态未来预测、stage 2 用动作 CE 联合适配 LoRA 与 Action Expert；策略推理只取内部特征，不解码未来视频。 |
| 适合精读 | 做语言条件世界模型、视频扩散适配机器人、动作 chunk、多模态监督的人；重点看 §3.3–§3.5、§4.1 的 Table 2/3、§4.2 的真实机器人设置。 |
| 可以跳过 | 只关心大规模端到端 VLA 预训练、长时历史记忆或移动机器人泛化的人；这篇的证据主要在桌面操作和固定相机布局。 |
| 落地可行性 | 中：推理不需要视频解码，CALVIN 上单次 forward 可取特征；但仍是 5B 级视频 backbone，真实任务样本小，文本编码时 GPU 内存可达 21.43 GiB。 |
| 主要风险 | 固定 view-tiling 布局、默认只用当前观测而无显式历史记忆、相对深度非 metric depth、真实任务成功数仍有限。 |

💡 **X-Ray 开场**

这篇论文解决的是 RGB-only 世界模型“只学外观、运动和几何要另加分支”的痛点。它发现把 RGB、稠密像素运动和相对深度当作同一种三通道图像，排进一个固定网格，交给一个预训练视频 DiT 用 LoRA 联合适配；再由 Action Expert 读取 DiT 内部特征，就能同时改善策略学习和 RGB 预测。对 VLA 研究者意味着：多模态未来预测可以是很便宜的监督信号，不一定非要在推理时解码视频，也不一定需要独立模态分支；但当前证据仍集中在固定相机、桌面操作和有限任务集。

📍 **研究全景时间线**

```
[2017] 视觉前向预测用于机器人控制（Finn & Levine）
[2018] World Models 提出学习环境模型
[2025] VPP、Wan 等视频预测/视频生成基础
[2026] MWMs：view tiling 单视频 DiT 联合 RGB/运动/深度，内部特征驱动动作
        ← 本文位置；局限：固定布局、无显式历史记忆、桌面任务为主
```

## 1. 核心架构/方法总览

### 1.1 系统对比概览

| 组件/模型 | 输入 | 输出与时序 | 训练/推理 | 归属与边界 |
|---|---|---|---|---|
| Motion Dreamer | 当前 tiled conditioning frame：只填当前 RGB tiles；加语言指令 | 训练时预测 future tiled clip；正文设置为 17 帧窗口：1 个条件帧 + 16 个未来帧 | base VAE、DiT、text encoder 冻结；stage 1 只训 DiT 的 LoRA，做 latent flow matching | 属于 MWMs/MWMs-Plus；不是 Action Expert，也不是 RGB WM 基线 |
| Action Expert | 输入随图像网格和视图数变化；以 CALVIN 的 256×384 tiled frame 为例，为 16 个 pooled language tokens、480 个 DiT feature tokens（5×96 patches）、1 个 robot-state token、17 个 learned action queries | 17 步动作 chunk，每维 256 个 uniform bins 的分布 | 6 层 transformer、width 768、12 heads；stage 2 用动作 CE 联合训练 θ 与继续训练 LoRA φ | 本文 MWMs 与真实实验 RGB WM 基线使用同类 Action Expert；各基线自身实现另论 |
| View tiling | 多相机视图 × RGB/运动/深度 | 固定、非重叠 tile 组成的图像网格；条件帧只填 RGB，未来帧填所有模态 | 每个数据集的网格布局固定；CALVIN 为 2×3，DROID 为 3×3；真实 xArm7 为 2×3，A1X 为 3×3 | 这是 MWMs 的共享输入机制，不等于历史记忆 |
| RGB world model 基线 | 当前 RGB + 语言 + 状态 | 只预测未来 RGB；真实实验网格为 1×2 或 1×3 | 从 Wan2.2-TI2V-5B 起，无额外预训练；同 demonstrations；同 Action Expert 与 continued LoRA | 论文中的对照模型，不应把运动/深度目标归给它 |
| π0.5 基线 | RGB、语言、机器人状态 | 动作 horizon 16 | 从 pi05_base 用 rank-32 LoRA 微调 VLM 与 action expert；仅在 fruit alignment 和 pot-on-stove 比较 | 不是 MWMs 架构；作者明确说它用大规模 cross-embodiment robot data 预训练 |
| 历史/记忆机制 | 默认只看当前观测、语言和状态 | 16 个未来预测帧是训练目标；17 步动作 chunk 是输出 | 消融中尝试过“前两次观测”与“过去动作”，但最终 MWMs-Plus 仍保留当前观测与完整注意力 | 不能把未来预测区间或动作 chunk 当作历史记忆窗口 |

关键时序区别：在 CALVIN 中，17 帧窗口是“1 个条件帧 + 16 个未来帧”，动作 chunk 是 17 步动作、默认执行前 12 步再 replan。二者都出现 17，但不是同一个时间对象，也不是记忆窗口。

### 1.2 关键机制

- **把模态变成图像 tile**：RGB、稠密像素运动和相对深度都转成三通道图像。运动用 RAFT 在固定时间偏移上估计，再编码为 HSV-derived RGB；hue 表方向，saturation/value 表按帧归一化的幅值。深度可用录制深度，或用 Video Depth Anything 估计；每帧归一化后重复三通道。这样所有目标共享一个预训练 VAE 和视频 DiT，不需要模态专属分支。
- **共享 backbone，不额外做模态间 cross attention**：论文将这与 RynnWorld-4D 的 modality-specific branches 对比；作者称 MWMs 的共享处理在 CALVIN 消融中更好。注意这是该设置下的证据，不代表所有多模态世界模型都如此。
- **两阶段训练**：stage 1 在多模态 tiled clips 上只训 LoRA，学习未来 RGB、运动和深度的预测；stage 2 只保留动作 bin 的 cross-entropy，继续训练 stage-1 LoRA，并训练 Action Expert。论文 Table S8 显示，冻结 stage-1 adapter 或跳过 stage 1 都不如“继续训练 stage-1 rank-32 adapter”。
- **控制时不解码视频**：Action Expert 从 DiT block 29（最后一层）在 τ=1000 的一次 forward 取特征，绕过迭代去噪和 VAE decoding。可视化时才用 16 步去噪解码预测帧。
- **离散动作头**：动作按 Gato/RT-1/RT-2 风格离散到每维 256 个 uniform bins；Table 3 中 discrete classification 的均值高于 L1 regression 和 action diffusion。这是 CALVIN 设置下的结论，不应外推为所有机器人动作空间都最优。
- **MWMs-Plus 的附加正则**：在 stage 2 增加随机图像平移、两个增强视图之间的对称 KL 一致性、Fourier 状态编码、更高 LoRA rank（64 = 32 continued + 32 new）以及训练时 resample future latent noise。注意这些是 MWMs-Plus 的增量，不是 base MWMs 的默认属性。

⚡ **Eureka Moment**：**多模态未来预测不必靠“多分支”实现；把运动、深度和 RGB 排成同一个图像网格，让一个预训练视频 backbone 学会预测，再把它的内部特征直接接到动作头，就同时得到更丰富的监督和一次 forward 的控制接口。**

### 1.3 信息流/架构图

```text
当前多相机 RGB + instruction + robot state
        │
        ▼
view tiling：条件帧只填 RGB tiles；运动/深度 tiles 置黑
        │
        ▼
Wan2.2 VAE encoder → video DiT（LoRA φ；base 冻结）
        │  单次 forward，取 block 29 特征 F_t（CALVIN 下为 5 个 latent frames、480 tokens；其他网格/分辨率长度不同）
        ▼
语言 tokens L + F_t + state token S_t + 17 个 action queries Q
        │
        ▼
Action Expert θ（6 层 transformer）
        │
        ▼
17 步动作 chunk 的 256-bin 分布 → 按任务设置执行（如 CALVIN 与 pot-on-stove 执行 12 步后 replan；fruit alignment 执行完整 17 步）→ 新观测 replan
```

训练时的另一条路径：

```text
Stage 1: 17 帧 tiled clip（1 条件 + 16 未来）→ latent flow matching，仅训 LoRA φ
Stage 2: 同一 DiT 特征 + 动作标签 → 动作 CE，训 Action Expert θ 并继续训 LoRA φ
推理: 不 decode 未来 RGB/运动/深度；只取内部特征
```

## 2. 数学核心

📌 **Napkin Formula**：

```text
Stage 1 学“未来多模态 tiled clip”；Stage 2 学“动作为什么这样做”
L_Plus = 0.5·(L_CE^(1)+L_CE^(2)) + λ·L_cons
```

论文正文没有展开 latent flow matching 的完整噪声/速度参数化；可确认的是 stage 1 只训练 LoRA，stage 2 只使用动作 bin 的 cross-entropy。下面的符号与论文一致：

| 符号 | 含义 |
|---|---|
| φ | DiT 的 LoRA 参数 |
| θ | Action Expert 参数 |
| H | 动作 chunk 长度；CALVIN/真实视频模型设置为 17 |
| A | 动作维度 |
| p_{t,h,d}^{(j)} | 第 j 个增强观测、chunk offset h、动作分量 d 的 bin 分布 |
| λ | 一致性损失权重；MWMs-Plus 设为 1 |
| D_KL | KL divergence，对 bin 求和 |

```text
L_cons = (1 / (2 H A)) · Σ_{h=0..H-1} Σ_{d=1..A} Σ_{j∈{1,2}}
         D_KL( p_{t,h,d}^{(j)} || p_{t,h,d}^{(3-j)} )
```

直觉：两路图像增强后的动作分布应互相接近；对称 KL 避免只让一路迁就另一路。论文 Table S9 报告，4 px 静态相机平移 + λ=1 的一致性最好；16 px 平移变差。这个结果只说明该 CALVIN 设置下的正则甜点，不是通用超参。

## 3. 带数字走一遍：玩具例子

> 以下均为**假设演算**，不是论文实测；论文没有给出统一的图像采样 Δt，也没有给出 256-bin 动作的物理量化步长。

**例 1：view tiling 与时间跨度。**

假设 CALVIN 式 2×3 网格：静态/夹爪两行，RGB/运动/深度三列。每个 tiled frame 有 6 个 tile；条件帧只有 2 个 RGB tile，其余 4 个置黑。未来 16 帧每帧 6 个 tile，共 96 个未来 tile；整个 17 帧 clip 共 102 个 tile。

若 17 个采样帧均匀间隔、假设 Δt=0.2 秒，则首末跨度是：

```text
(K-1)·Δt = (17-1)·0.2 = 3.2 秒
```

若从当前参考 t 预测 t+1 至 t+16，终点距当前参考是 16×Δt = 3.2 秒；不是 17×Δt。动作 chunk 则是另一条时间轴：A1X 以 15 Hz 运行，每 12 个动作 replan，执行时长约为 12/15 = 0.8 秒。17 步 chunk 的剩余 5 步不执行就进入下一次规划，不应被误读成 17 帧历史记忆。

**例 2：一致性损失的数值验算。**

假设 H=2、A=1，只取 2 个 bin 做演示（实际为 256 bins）；两个增强视图在某个动作维上的分布为 p1=(0.75, 0.25)、p2=(0.50, 0.50)。则：

```text
KL(p1||p2) = 0.75·ln(1.5) + 0.25·ln(0.5)
           ≈ 0.3041 - 0.1733 = 0.1308 nats

KL(p2||p1) = 0.50·ln(2/3) + 0.50·ln(2)
           ≈ -0.2027 + 0.3466 = 0.1438 nats
```

若两个 h offset 的分布相同，按公式平均后 L_cons ≈ (0.1308+0.1438)/2 = 0.1373 nats。若再假设两路 CE 平均为 2.0、λ=1，则 L_Plus ≈ 2.1373。CE 数值只是演示，实际是 256-bin 上的交叉熵。

## 4. 工程视角

### 4.1 推理延迟与内存

论文在空闲 RTX 5090、合成 CALVIN 输入上测量：3 次 warm-up plans，2 次重复、每次 30 plans；报告每 plan 中位延迟、每执行动作均值延迟和峰值 GPU 内存。Table 4 的关键数字：

| 设置 | 每 plan | 每执行动作 | 峰值 GPU |
|---|---:|---:|---:|
| MWMs-Plus，缓存文本嵌入，执行 12 步 | 97.0 ms | 8.1 ms | 10.85 GiB |
| MWMs-Plus，每次 plan 重新编码文本，执行 12 步 | 136.5 ms | 11.4 ms | 21.43 GiB |
| VPP，缓存文本，执行 10 步 | 96.4 ms | 10.5 ms | 5.56 GiB |
| FLOWER，每次编码文本，执行 10 步 | 156.4 ms | 16.8 ms | 3.76 GiB |
| GeomVLA，每次编码文本，执行 10 步 | 310.6 ms | 31.1 ms | 5.68 GiB |

**工程含义**：缓存指令嵌入可同时降低延迟和内存；但这是空闲 GPU 与合成输入下的测量，不等于真实闭环最坏延迟。若按 15 Hz 控制，动作周期约 66.7 ms，8.1 ms/action 看似有预算余量；但真实部署还要考虑传感器、通信和动态语言编码。另一个约束是视频 backbone 仍然很大，单次 forward 不是“轻量模型”。

### 4.2 执行 horizon 与动作量化

- CALVIN 中 MWMs-Plus 在“执行 12 个动作”时达到 4.743；执行 6/7 个动作分别为 4.429/4.543，更频繁 replan 反而变差。MWMs (Linear) 在 12 步为 4.598。作者因此保留 12 步执行 horizon；这是该设置下的选择，不是所有任务通用。
- Action Expert 每维输出 256 个 uniform bins。若归一化范围是 [-1,1]，bin 宽约 2/256≈0.0078；但论文没有给出每一维的归一化范围，因此不能直接换算成厘米或关节角误差。
- View tiling 增加的是输入图像网格，不是历史上下文。CALVIN 的 2×3 网格产生 256×384 tiled frame；Wan2.2 VAE 将 17 帧压成 5 个 latent frames，Action Expert 读取 5×96=480 个 DiT feature tokens。这里的“5 latent frames”是预测/编码结构，不是记忆长度。

### 4.3 部署边界

**条件性分析**：这套方法适合“相机数固定、模态图像可拼成规则网格、任务可用当前观测近似”的场景。若相机数量变化、模态分辨率不一致或任务依赖长历史，固定 view tiling 和默认无历史输入会成为限制。作者用“两帧过去观测”消融过，但没有把它变成最终默认机制，也没有证明跨机器人统一布局。

## 5. 数据与评测

### 5.1 预训练与训练数据

- **视频 backbone**：Wan2.2-TI2V-5B 作为预训练 image-text-to-video 模型；base DiT、VAE、text encoder 冻结，只训练 DiT LoRA。CALVIN 和真实实验都从一个预训练视频模型开始，作者称没有额外机器人预训练。
- **CALVIN**：只使用 CALVIN ABC；stage 1 用 ABC 的全部序列（含未标注序列，占位指令 “complete the task”），stage 2 用标注数据。每个训练样本是 17 帧窗口、stride 1：1 个条件帧 + 16 个未来帧。
- **真实机器人**：xArm7 fruit alignment 使用 6,751 clips（4,622 个 per-fruit alignment + 2,129 个 lifting）；fruit packing 使用 8,770-clip 多任务集（含 4,622 alignment、2,109 basket-placement、2,039 take-out）；Galaxea A1X pot-on-stove 收集 376 个 episodes，裁掉 idle 后得到 397 clips（374 train / 23 val）。真实机器人数据均为 15 Hz。
- **DROID**：只在 §4.3 的预测质量实验中，用 DROID subset 训练单独的 stage-1 checkpoint，并在其 held-out validation split 上做预测评估；不要把它写成 CALVIN 或真实控制实验的训练数据。

### 5.2 仿真评测：CALVIN ABC → D

| 项目 | 设置 |
|---|---|
| 任务 | 语言条件长时操作；训练 A/B/C，测试 D |
| 评测规模 | 每个 seed 1,000 条 instruction chains，最多 5 个任务；指标为平均完成序列长度 |
| 观测 | 两个 RGB 视图、指令、机器人状态；不使用深度输入 |
| 动作 | 预测 17 步 chunk，执行前 12 步再 replan |
| 训练预算 | 消融为 20,000 optimizer steps（约 1.63 epochs），3 个 seeds：242/777/31337 |
| 验证频率 | 每 2,000 optimizer steps 用 960 个固定窗口的 action MSE 选 checkpoint |
| 主结果 | 作者报告最佳评估 checkpoint：MWMs 4.625，MWMs-Plus 4.743；Table 1 四舍五入为 4.63/4.74 |
| 多 seed | MWMs-Plus step 16,000：4.692±0.059；last：4.658±0.044；min val：4.428±0.312（Table S16） |

**Table 2 的关键消融**：在 Head + LoRA 下，完整 RGB+motion+depth 的 min val 为 4.528±0.113；RGB-only world model 为 4.353±0.124；motion-only 为 4.077±0.220；RGB+depth 为 4.414±0.064；RGB+motion 为 4.271±0.350。Dual branch（RynnWorld-4D-style，RGB+motion）为 3.742±0.096。这里的比较是同一 CALVIN 设置、同一动作解码器下的三 seed 结果，不应外推为所有任务。

**Table 3 的 decoder 消融**：discrete classification 的 min val/last 为 4.528±0.113 / 4.512±0.067；action diffusion 为 4.199±0.087 / 4.201±0.070；L1 regression 为 3.705±0.346 / 3.991±0.156。作者据此默认使用离散分类。

### 5.3 真实机器人设置

| 任务 | 机器人/相机 | 动作空间 | 评测 |
|---|---|---|---|
| Fruit packing | xArm7 单臂；static D435 + wrist D405 | 7-DoF TCP velocity + gripper；15 Hz | 10 episodes，匹配初始布局；最多放 5 个水果；首个失败即停止 |
| Fruit alignment | 同上 | 同上 | 10 个固定布局；5 个水果依次提示；最终测到目标 slot 的距离与 2 cm 内数量 |
| Pot on stove | Galaxea A1X 双臂；static ZED 2 + 两个 wrist D405 | 14-DoF joint + gripper；15 Hz | 10 trials；自动判定 left burner 水平 4 cm、高度 2.5 cm 内 |

真实实验策略都只读 RGB、指令和 proprioception；相机虽有深度，但策略不读深度。RGB world model 与 MWMs 从同一 Wan2.2-TI2V-5B 起、无额外预训练、用同一批 demonstrations；π0.5 只在 fruit alignment 和 pot-on-stove 比较，且使用其自身预训练权重。

**真实结果（论文实测）**：

- Fruit packing：MWMs 平均 3.30±1.83 个水果，33/50，4/10 次全放完；RGB world model 1.70±1.34，17/50，0/10。
- Fruit alignment：MWMs 平均误差 4.74±3.86 cm，2 cm 内 3.20±1.32（32/50），全五 0/10；RGB WM 5.19±4.40 cm，2.80±1.62（28/50），全五 0/10；π0.5 3.87±3.70 cm，2.90±1.79（29/50），全五 2/10。
- Pot on stove：MWMs 3/10，RGB WM 0/10，π0.5 1/10。

**条件性解读**：作者结论是“MWMs 在三项真实任务上优于同 demonstrations 训练的 RGB world models”。但 fruit alignment 中 π0.5 的平均误差更低，MWMs 只在 2 cm 容忍度计数上略高；pot-on-stove 的 3/10 仍是低成功率。不能把这三项桌面任务写成通用操作能力。

### 5.4 预测质量

- 协议：stage-1 checkpoint 从条件帧预测 16 个未来帧；CALVIN 用 ABC validation 的 static/gripper 视图，DROID 用 held-out split 的两个 exterior + wrist 视图；评分 frames 1–16。
- RGB 用 DreamSim（越低越好）；运动/深度用归一化图上的 PSNR，衡量图像外观，不是绝对位移或 metric depth。
- 运动目标用帧间 8 步偏移的光流；因此运动质量在 frames 1–8 上评分，深度在 frames 1–16 上评分。
- 结果：加入 motion/depth 后，RGB DreamSim 在所有 denoising budget 上更低；作者报告“4 步去噪的完整模型已优于 16 步的 RGB-only”。Table 9 中，CALVIN 直接预测深度 PSNR 20.58，对比从 RGB-only 预测再提取的 8.92；DROID 为 19.92 对 18.06。运动 PSNR 提升较小：CALVIN 18.88→19.96/20.03，DROID 17.26→17.41。

## 6. 能力与失败模式

### 6.1 能做什么

- 在 CALVIN ABC→D 上做语言条件长时操作；用当前 RGB、指令和状态预测动作 chunk。
- 用同一个视频 backbone 同时学习 RGB、稠密像素运动和相对深度目标；训练时多模态监督，推理时不解码未来视频。
- 在真实单臂 xArm7 和双臂 A1X 的桌面任务上，与同 demonstrations 的 RGB world model 比较；作者报告三项任务均更高。
- 消融显示：继续训练 stage-1 LoRA、共享 view-tiling backbone、完整三模态目标在该设置下优于冻结/adapter 替代/RGB-only 等变体。

### 6.2 不能做什么或尚未证明

- **没有显式历史记忆**：默认输入是当前观测；未来 16 帧是预测目标，不是历史上下文。过去观测消融未成为最终方案，不能声称具备长时记忆。
- **固定布局**：每个数据集固定 row/column 排列；更换相机数或模态数需要重设网格。论文未证明统一布局跨机器人迁移。
- **相对深度不是 metric depth**：深度是每帧归一化后的相对表示；不能直接用于精确 3D 控制或度量距离。
- **真实样本仍有限**：fruit packing 10 episodes、alignment 10 layouts、pot 10 trials；双臂 3/10 说明细线手柄抓取仍困难。
- **不是通用 VLA 预训练**：作者称没有额外机器人预训练；与 π0.5 的比较不是同数据、同架构的公平大模型对比。
- **代码/模型发布未核验**：摘要称发布，但本笔记只依据论文正文，不把项目页或权重可用性当作已验证事实。

### 6.3 隐含假设

1. 假设不同相机视图和模态可以排成固定 tile 后，预训练视频 DiT 的空间/时间先验仍可迁移；论文验证了若干 CALVIN/真实布局，但未穷举。
2. 假设当前 RGB + 指令 + 状态足以支撑这些桌面任务；没有历史输入仍能工作，但不等于所有长时任务都如此。
3. 假设 RAFT 运动与相对深度作为辅助监督足够有用；运动是 HSV 编码、深度是归一化图，丢失的绝对尺度是否影响其他任务未验证。
4. 假设 stage-1 预测适配与 stage-2 动作监督的联合训练收益可泛化；消融支持 CALVIN，但真实实验没有做同等规模的三 seed 消融。
5. 假设固定执行 12 步 replan 是合理折中；这是 CALVIN/部分真实设置的扫描结果，不是跨平台常量。

## 7. 与相关工作对比

| 方法/模型 | 预测目标/额外输入 | 架构与适配 | 训练/推理特点 | 本文中的证据 |
|---|---|---|---|---|
| MWMs / MWMs-Plus | RGB + dense pixel motion + relative depth；视觉条件仅 RGB | 单 Wan2.2-TI2V-5B，view tiling，无模态分支/交叉注意力；LoRA + Action Expert | 两阶段；stage 2 联合继续 LoRA；推理只取内部特征 | CALVIN、真实 xArm7/A1X、预测质量 |
| RGB world model 基线 | 仅 RGB | 同 Wan 起点、同 Action Expert、同 demonstrations；网格 1×2/1×3 | 无运动/深度目标 | CALVIN Table 2、真实 Table 6–8 |
| RynnWorld-4D（论文转述） | RGB + motion + depth | 增加 modality-specific branches 与 cross attention；作者称给 5B backbone 增加约 9.82B 参数 | 论文称训练 254.4M frames，policy learning 时冻结 world model；single head-camera；depth 可由 RGB 在线估计 | 作为 concurrent work 对比，不是本文实测 |
| DAWN / LangToMo（论文转述） | 单视图 motion map，在选定未来 offset 预测 | 图像扩散模型路线 | 本文将其视为早期单视图运动预测 | §3.3 与 Table 2 的 motion-only 对照 |
| FlowWAM（论文转述） | RGB/flow 生成器 + action expert | 共享预训练 transformer blocks；策略用迭代去噪 flow latents | 与 MWMs 的“内部特征直接动作”不同 | 相关工作对比，非本文实验 |
| GeomVLA（论文转述） | 3D scene flow / 轨迹 | 联合适配 3D 轨迹 denoiser 与 action policy；依赖 observed depth 与相机标定 | RGB-D 设置 | CALVIN Table 1 中作为 RGB-D 基线 |
| π0.5 | 通用 VLA 动作 | 大规模 cross-embodiment 机器人数据预训练；本文 rank-32 LoRA 微调 | 动作 horizon 16；仅真实两项任务 | 真实 Table 7/8 |

**面试 Tip**：被问“MWMs 和 RynnWorld-4D 有什么区别”时，先答“本文的核心是 view tiling + 单个预训练视频 DiT + RGB-only 视觉条件 + 无额外模态分支/交叉注意力；RynnWorld-4D 是论文转述的另一套分支式设计，且其 released policy 用单头相机、policy learning 时冻结世界模型。不要把两者的参数、数据和冻结策略混在一起。”

## 8. 精读建议

- **值得精读原文的人**：做视频世界模型/动作 chunk 的研究者；要把视频扩散模型适配到真实机器人、又不想在推理时解码视频的工程师；想复现 CALVIN 上多模态监督消融的人。
- **建议章节路径**：先读 §3.3–§3.5 建立 view tiling、两阶段训练和 Action Expert 的边界；再看 §4.1 的 Table 2/3 和 Table S8/S9，判断收益来自哪里；然后读 §4.2 的真实设置与样本量；最后看 §4.3 的预测质量协议。相关工作可后读。
- **不值得精读的理由**：如果你只关心大规模端到端 VLA 预训练、长时历史记忆、移动/人形机器人或毫米级 metric depth 控制，这篇的距离中等；读摘要和 Table 1/2 即可。

---

[← Back to Theory](./README.md)

**关键引用**：[论文正文 arXiv:2612.41448v1](https://arxiv.org/abs/2612.41448)