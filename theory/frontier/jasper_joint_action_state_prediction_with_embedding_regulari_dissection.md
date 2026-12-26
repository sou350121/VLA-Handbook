# JASPER：动作无条件未来预测与嵌入正则的端到端 WAM (JASPER: Joint Action–State Prediction with Embedding Regularization)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-26
>
> **论文**: JASPER: Joint Action–State Prediction with Embedding Regularization
> **链接**: https://arxiv.org/abs/2612.40588
> **核心定位**: 针对 WAM 把未来预测只当训练信号、测试时想象收益有限的问题，提出端到端可训练编码器 + 动作无条件未来流 + 联合去噪时让动作读取未来，并修复 flow-matching latent 塌缩。
>
> **依据版本**: 本稿以 arXiv:2612.40588v1 HTML 正文为准（页面标注 24 Dec 2026）。候选摘要为截断片段，候选标题用 “Action-State”，正文标题为 “Action–State”；本稿不依据截断摘要补写方法与指标。来源记录未给出独立官方 PDF；若后续 PDF 与摘要不同，仍应以可核验 PDF 正文为准。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|------|------|
| 核心结论 | 论文实测：动作流在每个去噪步读取“看不见动作的未来 latent”可提升部分任务的闭环成功率；但收益任务依赖，PushT、peg insertion、部分 DOMINO 明显，Square 基本无收益。 |
| 适合精读 | 做 WAM/JEPA、flow-matching 策略、latent collapse、测试时未来想象的读者；重点看 §3.2–3.3 与 Appendix E。 |
| 可以跳过 | 只关心 VLA 语言泛化、开放世界指令跟随或真机部署的读者；本文无语言模型、无真机闭环结果。 |
| 落地可行性 | 中：推理无需像素解码和 rollout search，模块边界清楚；但论文未报告延迟/吞吐，且依赖多相机同步与基准时序修正。 |
| 主要风险 | “动作无条件优于动作条件”只在特定 LeWAM 对照中被验证；错误未来会误导动作；DOMINO 使用了 5/3 计时修正。 |

💡 **X-Ray 开场**：多数 WAM 训练时预测未来、执行时却不看未来。JASPER 问：如果未来预测由可训练编码器产生、预测时完全不看动作，并让策略生成动作时持续读取这个未来，闭环控制会不会变好？论文的答案是“有条件地会”，但代价是要先解决端到端 flow matching 的特征塌缩。

📍 **研究全景时间线**

```
[2023] Diffusion Policy：反应式动作生成
   → [2025] FLARE：未来预测主要作训练信号
   → [2026] LeWAM / Fast-WAM：端到端或测试时想象，但动作条件或收益有限
   → [2026-12] JASPER：动作无条件未来 + 端到端编码器 + 联合去噪时读未来
```

## 1. 核心架构/方法总览 (Overview / Architecture)

### 1.1 系统对比概览 (System Component Comparison)

论文的时序定义必须拆开看：历史帧是**已观测**，未来 latent 是**预测帧**，动作 chunk 是**将执行的动作序列**。JASPER 的具体窗口值来自 Table 5，不能把动作长度当作记忆窗口。

| 模块/量 | 输入 → 输出 | 时序与配置 | 训练/推理差异 |
|---|---|---|---|
| 共享视觉编码器 fθ | 任意帧图像 → z∈R^192 | 每帧独立编码；训练随机裁剪 202×202，测试中心裁剪 | 从 scratch 端到端训练；无冻结骨干、无像素解码器 |
| 历史 h | 已观测帧 → L 个 latent | 单任务 L=2, δ_h=1；DOMINO L=4, δ_h=10 | 历史 token 只看历史 token |
| 未来 s | 未来帧 latent → K 个预测 token | 单任务 K=2, δ=5；DOMINO K=3, δ=10 | 训练时由编码器产生目标；推理时从噪声联合去噪 |
| 动作 a | 归一化动作 → H 个动作 token | 单任务 H=10；DOMINO H=30；每次执行 H_exec=5 或 8 后重规划 | 动作流读取历史与全部 K 个未来 token |
| SIGReg | latent 随机投影 → 高斯分布正则 | 1024 个随机方向、17 knots | 主 latent 与差异 latent 都使用；推理丢弃辅助模块 |
| 动作无条件未来流 | h, sτ, τ → v̂_s | 未来 token 永不看动作 token | 关键机制；使未来预测独立于候选动作 |
| 联合去噪 | h + 噪声 s,a → 更新 s,a | N=8 个 Euler 步；共享 flow time τ | 每步一次 MoT 前向，同时更新未来与动作；动作每步读未来 |

**窗口验算提醒**：均匀间隔下，K 个未来采样帧的首末跨度是 `(K-1)×δ`。单任务 K=2, δ=5 时，未来点是 t+5、t+10，首末跨度 5 步，终点距当前 t 是 10 步；DOMINO K=3, δ=10 时，未来点是 t+10、t+20、t+30，首末跨度 20 步，终点距当前 30 步。历史 L=2, δ_h=1 时已观测点是 t-1、t，跨度 1 步；DOMINO 历史 L=4, δ_h=10 的跨度是 30 步。动作 chunk 覆盖 t…t+H−1，不等于历史上下文或记忆窗口。

再逐模型说明属性，避免把 JASPER 的窗口和训练配方合并给所有对照：

| 模型/变体 | 编码器归属 | 未来预测归属 | 测试时策略是否读未来 | 训练配方/备注 |
|---|---|---|---|---|
| JASPER | 可训练共享编码器，端到端 | 动作无条件 flow-matching 未来流 | 是，每个去噪步读取 | clean-latent 重加权 + noised-input stop-gradient + SIGReg + DISReg；窗口仅按上行配置 |
| Masked future | 与 JASPER 相同 | 与 JASPER 相同，仍然训练未来损失 | 否，动作只 attend 历史 | 只移除“动作到未来”的注意力；用于隔离测试时想象收益 |
| Two-stage VAE | 同一编码器先训练 VAE 后冻结 | 在同一三流预测器中预测 | 是，但其 latent 为冻结重建 latent | 论文说明无 SIGReg、无 motion-difference loss；用于隔离端到端表示 |
| LeWAM | 本文对照中与 JASPER 共享编码器架构 | 动作条件未来预测；Table 7 标为 regressed future | 论文将其作为动作条件 WAM 对照 | DOMINO 上预测器加宽到 width 688 以匹配 JASPER 参数；不能把 JASPER 的动作无条件属性归给它 |
| Diffusion Policy | 反应式策略，无显式未来预测 | 无 | 无 | 动作预测 16、执行 8；小/全参数规模因基准不同；用于反应式对照 |
| Two-stage VAE 的 VAE | 编码器先做重建训练 | 不共享动作无条件未来训练的梯度 | 预测器读取冻结 latent | 与 JASPER 共用编码器架构、预测器和 flow-matching 目标；不等同于“所有冻结编码器” |
| Masked future 的注意力 | 与 JASPER 相同 | 保留未来预测损失 | 隐藏未来 | 用于隔离“训练表示”与“测试读取”两种作用 |

### 1.2 关键机制 (Key Mechanism)

- **动作无条件未来流**：未来 token 只 attend 历史和因果的未来 token，永不 attend 动作。因此未来不是“给定候选动作后的结果”，而是视觉历史下的独立预测。
- **动作流读取未来**：动作 token attend 历史、全部 K 个未来 token，并对动作自身因果 attend。论文强调是每个去噪步都读取“正在演化的未来”，不是只读一次最终未来。
- **共享 flow time 的联合生成**：未来和动作共享 τ，并同时从噪声去噪；动作看到的未来与动作自身处于相同噪声水平。推理无需像素解码，也无需搜索。
- **端到端编码器**：未来帧与历史帧由同一可训练编码器编码；未来损失的目标端梯度进入编码器，使 latent 适应预测和控制的动态。
- **两处塌缩修正**：标准 flow matching 会把不可预测方向线性拉向零，且噪声输入路径提供“缩小特征就可降损”的捷径；论文分别用 clean-latent 重加权和 noised-input stop-gradient 处理。
- **训练辅助正则**：SIGReg 约束 latent 分布；DISReg 从帧差学习运动信息，辅助编码器别丢动态物体。二者训练后丢弃。

作者主张：冻结编码器让表示受预训练目标支配，动作条件预测把想象限制在候选动作结果上。**条件性解读**：论文的直接证据是 Two-stage VAE（冻结重建 latent）、LeWAM（动作条件对照）与 Masked future（隐藏未来）三组特定消融，不能外推为“所有 WAM 的任何冻结编码器/动作条件设计都必然失败”。

⚡ **Eureka Moment**：让未来流在注意力上“看不见动作”，让动作流“看得见未来”；同时把 future loss 的梯度从目标端送回编码器、截断噪声输入端的捷径，从而既学到可预测表示，又在执行时用想象引导动作。

### 1.3 信息流/架构图 (Flow / Diagram)

```text
训练：
观测帧 + 未来帧 → 共享编码器 fθ → h（已观测历史）, s（未来目标）
                                   │
噪声 ε_s, ε_a, τ ──→ sτ=(1-τ)ε_s+τ·sg(s) ──┐
                    aτ=(1-τ)ε_a+τ·a ───────┤
                                           ▼
                    三流 MoT：[h | sτ | aτ]
                    history：只看 history
                    future：看 history + 因果 future，绝不被 action 看
                    action：看 history + 全部 future + 因果 action
                                           │
                              输出 v̂_s , v̂_a
                              L_fut 进入 fθ（经目标 s）
                              L_act 训练动作流

推理：
最近 L 帧 → fθ → h（编码一次）
噪声 s, a → 8 步联合 Euler 去噪
每步：future 从 h 与自身噪声更新；action 读取 h 和当前未来更新
→ 取动作 chunk 的前 H_exec 个执行 → 重新观测、重新规划
```

## 2. 数学核心 (Math Core)

📌 **Napkin Formula**：

```text
让 s 看不见 a，让 a 看得见 s；未来损失经目标端塑形编码器，噪声输入端只传 sg。
```

目标：从历史 h 预测未来 latent s，再由 h 和 s 生成动作 chunk a。

```text
p(s | h)       未来预测，不看动作
p(a | h, s)    动作生成，读取未来

sτ = (1-τ)·ε_s + τ·sg(s)
v_s = s - ε_s
aτ = (1-τ)·ε_a + τ·a
v_a = a - ε_a

L_fut = E[ 3(1-τ)² · ||v̂_s - (s - ε_s)||² ]
L_act = E[ ||v̂_a - (a - ε_a)||² ]
L     = λ_act·L_act + λ_fut·L_fut + λ_reg·L_SIGReg + L_diff
```

符号与配置要点：

| 符号 | 含义 |
|---|---|
| h | L 个已观测历史帧 latent |
| s | K 个未来采样帧 latent，从 t+δ 到 t+Kδ |
| a | H 个动作，论文配置满足 H≥Kδ；但动作长度不等于未来预测窗或记忆窗 |
| τ | 训练时均匀采样 τ∼U(0,1)，未来与动作共享；τ=0 为噪声，τ=1 为干净目标 |
| sg(s) | noised-input stop-gradient：s 在噪声输入处截断梯度，但在目标端保留梯度 |
| 3(1-τ)² | clean-latent 重加权；均值在 τ∼U(0,1) 上为 1 |
| SIGReg | 对 latent 的随机一维投影与标准高斯做 Epps–Pulley 统计比较 |
| DISReg | 用帧差编码器 gψ 和 MLP hψ 学习运动差异；训练后丢弃 |

**直觉**：无动作条件下同一个历史可能对应多模态未来，MSE 会把未来平均成不真实结果，所以未来与动作都用 flow matching 生成具体样本。但未来目标 s 来自 live encoder，标准 velocity 损失会产生两类塌缩：一是 τ≈1 附近形成线性于 σ 的损失地板，二是噪声输入路径提供捷径。重加权把损失变成隐含 clean latent 的误差，使地板恢复为二次；stop-gradient 只切断输入路径，保留目标端学习信号。

Appendix E 的一维理想化分析给出的核心结果是：

```text
不可预测方向的 naive flow-matching 损失地板：L_v(σ) = (π/2)·σ
回归损失地板：L_reg(σ) = σ²
clean-latent 重加权后：L_x(σ) ≤ 3σ²
```

作者明确说这是一维解释，不是完整网络证明；它忽略可预测部分、坐标耦合、正则器和有限容量。该分析用于解释塌缩方向，不能当作普遍定理。

## 3. 带数字走一遍：玩具例子 (Worked Example)

**以下均为假设数值，用于验算 Appendix E 与窗口公式，不是论文实测。**

### 3.1 一维不可预测方向

假设未来 latent 有一个历史无法预测的方向，编码器可调尺度 `σ=0.1`，均匀 τ，且不考虑可预测部分。按 Appendix E 的小 σ 近似：

```text
naive floor = (π/2)·σ ≈ 1.5708×0.1 = 0.1571
回归 floor  = σ² = 0.01
重加权上界  = 3σ² = 0.03

小 σ 近似“向零收缩的拉力”：
naive 两路径          ≈ π/2 = 1.571
只有 stop-gradient    ≈ 2σ·ln(1/σ) = 0.2×2.3026 = 0.4605
只有重加权            ≈ 6σ = 0.6
两者都用              ≈ 3σ = 0.3
回归对照              = 2σ = 0.2
```

验算含义：naive flow matching 的拉力在 σ 很小时仍约为 1.571，而回归的拉力随 σ 降到 0.2；因此固定权重正则很难压住 naive 的线性拉向零。两种修正把拉力变成随 σ 消失的项。论文 Table 7 的开发运行显示有效秩从 naive 的 4.0/192，恢复到只用 stop-gradient 的 11.7、只用重加权的 8.8、两者都用的 13.7；这是实测，但属于开发运行，不是最终 40 任务主表。

### 3.2 窗口与动作 chunk

假设采用单任务配置 `L=2, δ_h=1, K=2, δ=5, H=10, H_exec=5`：

```text
历史已观测：t-1, t                    → 首末跨度 1 步
未来预测：  t+5, t+10                 → 首末跨度 5 步，终点距 t 为 10 步
动作 chunk：t … t+9                   → 10 个动作；执行前 5 个后重规划
```

在论文说的 20 Hz arm 任务设置下，δ=5 的提前量是 0.25 s，两个未来点为 0.25 s 与 0.5 s 后；这是把环境步换算为时间，不表示推理耗时。DOMINO 配置 `L=4, δ_h=10, K=3, δ=10, H=30, H_exec=8` 时：

```text
历史跨度 = (4-1)×10 = 30 步
未来首末跨度 = (3-1)×10 = 20 步
未来终点距当前 = 3×10 = 30 步
动作 chunk = 30 个动作，执行 8 个后重规划
```

因此，“30 步动作 chunk”不是“30 步历史记忆窗口”，也不是“30 步未来预测跨度”；未来终点恰好是 30 步，但未来 token 只有 3 个采样点。不能把单一配置的 δ、K、H 写成所有实验共有的记忆窗口。

## 4. 工程视角 (Engineering View)

- **推理步数**：每个决策点先编码 L 帧历史一次，再对未来和动作做 N=8 个 Euler 步联合去噪。每步一次 MoT 前向同时更新两个模态；不是“先生成完整未来，再单独生成动作”的两段串行，但动作更新依赖当前未来 token。
- **动作执行**：单任务每个 chunk 执行 H_exec=5 个动作，DOMINO 执行 8 个后重新观测和规划。历史帧需按 δ_h 缓存；未来预测不会被像素解码。
- **模型规模**：单任务 JASPER 推理时 19.5M（编码器 11.3M、预测器与头 8.2M）；训练时另有 11.9M 的帧差辅助模块，训练后丢弃。DOMINO 总参数 125M，预测器 width 512、depth 8、8 heads，3 相机、14 维动作。
- **延迟与吞吐未知**：论文没有给出每步 MoT 前向的实测延迟、吞吐或端到端控制频率。条件性分析：每决策至少包含 1 次历史编码和 8 次 MoT 前向；若单步前向延迟为 d，则推理关键路径近似 `编码延迟 + 8d`，但论文未测，不能填数字。任务本身的 20 Hz/10 Hz 不是推理频率证明。
- **训练资源**：单任务基准每模型约 5.5 小时、1 张 NVIDIA H100；batch size 64；ToolHang/Square/PushT 训练 120 epochs（PushT 480 epochs），warm-up 10/40 epochs；EMA 用于评测。训练成本与推理延迟是两件事。
- **部署约束**：多相机时间同步、按任务固定 δ/K/H/H_exec、以及 DOMINO 的 5/3 动作重采样都会影响时序一致性。论文未给跨频率自适应策略或真机延迟预算。

## 5. 数据与评测 (Data & Eval)

### 5.1 预训练与数据组成

JASPER **从 scratch 训练**，论文明确无预训练、无语言模型、无冻结骨干；编码器是 ResNet-18 + GroupNorm + spatial softmax + MLP projector。DOMINO 上训练一个多任务模型 30 epochs；单任务基准按各自数据训练。PUMA/π0.5 是大规模 VLA 对照，论文强调 JASPER 参数少 25–35 倍且无语言模型；π0.5 在 DOMINO 演示上微调 30k steps，PUMA 使用 released checkpoint。

数据（论文 Appendix C）：

- ToolHang、Square(PH)：各 200 条 proficient-human 演示；Square(MH)：300 条混合质量演示；PushT：206 条；单前视相机，无腕相机和机器人状态（这些单任务任务）。
- Peg insertion：自采 100 条 scripted expert 演示，使用 front/top/wrist 三相机。
- DOMINO：35 个任务，每任务 50 条演示；head + 两腕相机，动作是 14 维绝对关节位置。每任务 100 episodes、35 任务配对评测。
- 标签稀缺实验：每任务 200 条演示，留 10 条验证，训练 190 条；只保留 N 条动作标签，其余 190−N 条作为无动作视频。JASPER+video 的未来损失和正则在全部 190 条上训练，动作损失只在 N 条上有标签；其他模型只用 N 条标注训练。
- **数据开放范围**：所给正文未提供代码仓库或统一数据发布声明；PUMA 为 released checkpoint，π0.5 为 DOMINO 微调模型。不能假定代码/数据可直接复现。

### 5.2 仿真评测设置

论文在 40 个仿真任务上评测：DOMINO 35 个动态双臂任务、Peg insertion、PushT、ToolHang、Square(PH/MH)。每个方法每任务 **3 个训练种子**，在最终 checkpoint 上闭环评测并报告均值与样本标准差。评测次数因基准不同：ToolHang/Square 每个训练模型用 **3 个评测种子 × 50 rollouts**；PushT 用 **100 个固定随机起始状态 × 2 个采样种子**；peg insertion 用 **50 episodes**、未见种子；DOMINO 按基准协议每任务 **100 episodes**。这些是评测次数，不是训练轮次。

论文还修正 DOMINO 计时：基准每策略步推进物体 0.1 s 的速度，而演示一帧为 0.06 s；作者将所有方法预测动作 chunk 重采样为“一个执行动作覆盖 5/3 个演示帧”，并让所有方法每查询执行 8 个动作。修正后 released PUMA 达 32.1%，其原发表为 17.2%。这是重要的条件性设置，比较数字必须带此说明。

Table 1 的关键均值（%，3 训练种子；DOMINO 每任务 100 episodes）：

| 任务 | JASPER | Masked future | Two-stage VAE | LeWAM | DP small | DP full |
|---|---:|---:|---:|---:|---:|---:|
| DOMINO 35 任务 | 31.1 | 30.9 | 27.6 | 24.3 | 13.7 | 12.7 |
| Peg insertion | 56.0 | 42.0 | 34.0 | 58.0 | 44.0 | 52.0 |
| PushT | 50.5 | 35.7 | 23.3 | 37.7 | 56.5 | 58.3 |
| ToolHang | 80.0 | 76.5 | 49.6 | 76.2 | 89.5 | 83.6 |
| Square PH | 91.8 | 92.2 | 74.4 | 91.1 | 80.4 | 85.1 |
| Square MH | 74.7 | 75.6 | 59.6 | 70.9 | 68.9 | 73.1 |
| 40 任务平均 | 36.1 | 35.1 | 30.2 | 29.6 | 20.5 | 19.9 |

解读必须条件化：

- **测试时读未来**：PushT 50.5 vs 35.7，差约 14.8 个百分点，摘要概括为 up to 15；peg 56.0 vs 42.0；DOMINO 平均 31.1 vs 30.9 几乎相同，但 Table 9 显示 JASPER 在 21/35 任务胜、13/35 任务负。Square 两个任务 masked future 略高，作者认为当前观测已足够决定动作，未来读取不必要也不有害。
- **端到端表示**：Two-stage VAE 将 40 任务平均降到 30.2%，但这是冻结重建 latent 的特定对照，不等于所有冻结编码器。
- **动作条件对照**：JASPER 相对 LeWAM 在 36/40 任务更高；DOMINO 上 32/35 任务更高。但 peg insertion 上 LeWAM 58.0 高于 JASPER 56.0；PushT/ToolHang 上 DP 更强。论文 §4.2 称同时超过 LeWAM 与两个 DP 的任务为 34/40。
- **消融**：Table 2 在 PushT 上移除 clean-latent 重加权降 10.0 点、移除 noised-input stop-gradient 降 11.8 点、移除 one-way mask 降 26.2 点；ToolHang 上移除未来流降 9.6 点。注意 ToolHang 移除 stop-gradient 反而 +4.7 点，但作者说在种子波动内，且想象未来精度下降；不能只看单一成功率。
- **未来内容敏感性**：ToolHang 单模型闭环成功率 80.7%；把未来 token 留在初始噪声，成功率降到 1.3%。这是作者实测，说明动作会跟随被给的未来；但也暴露错误未来的风险。

### 5.3 真实机器人设置

所给正文的闭环评测均在仿真基准中。论文致谢提到提供硬件用于 real-world experiments，但正文结论把 physical robots 与大规模无标签视频列为未来工作；**没有给出真实机器人任务的设置、成功率和安全恢复结果**。因此不能把本文结论外推到真机。

## 6. 能力与失败模式 (Capabilities & Failure Modes)

**能做**：

- 在动态双臂 manipulation（DOMINO）中，动作无条件未来流在测试时被读取，35 任务平均 31.1%，高于两个 Diffusion Policy 的 13.7/12.7，且论文称 35/35 任务都高于两个 DP。
- 在接触丰富 PushT 中，从 35.7 提升到 50.5，说明测试时读未来本身有控制价值；但 DP full 58.3 仍更高。
- 动作无条件未来允许动作标签稀缺时利用无标签视频：ToolHang 50 标签下 JASPER+video 48.9 vs JASPER 20.0、DP 263M 36.2；Square(PH) 25 标签下 47.5 vs 36.4、DP 39.1。这是作者实测。
- 提供可操作的防塌缩配方，尤其是“目标端保留梯度、噪声输入端 stop-gradient”的区别。

**不能/失败模式**：

- 不是所有任务都赢：PushT 和 ToolHang 上 Diffusion Policy 更强；Square 上隐藏未来不降；DOMINO 平均上 masked future 几乎追平，且若把 DOMINO 中单任务列出，JASPER 在 13/35 任务低于 masked future，例如 adjust bottle 58.3 vs 74.3、place shoe 51.3 vs 58.0、place empty cup 41.3 vs 49.0。
- 错误未来会伤害动作：Table 10 的开环动作误差显示“另一 episode 的未来”为 0.323，高于 real future 0.198、own imagined 0.230、masked 0.262、noise 0.266；这是单模型开环误差，不是闭环成功率，但说明策略确实跟随未来内容。
- 预测未来精度并非完美：线性探针从 imagined latent 读 end-effector state 的 R²=0.96，真实未来 latent 为 0.99；Appendix D 对 simulator state 的线性探针给 full model R²=0.75–0.77，二者探针对象不同，不能混为同一指标。
- 无真机、无延迟/吞吐报告；多相机与动作重采样增加工程条件。
- 无语言模型和无预训练既是轻量优势，也意味着不覆盖语言指令泛化。

### 6.1 隐含假设 (Hidden Assumptions)

1. 视觉历史足以预测与当前动作相关的未来；动作条件未来不是控制所必需。论文只在特定对照中支持这一点。
2. 未来 latent 与动作共享同一个 flow time，动作在每个去噪步读取“同等噪声水平”的未来，是训练和推理一致的必要条件。
3. 均匀采样的 K 个未来点能代表未来动态；单一 δ/K 能覆盖任务的关键时间尺度。
4. 随机裁剪可迫使编码器忽略相机小位移；但真实部署的相机抖动、遮挡和标定误差未验证。
5. SIGReg + DISReg + 两处损失修正足以避免塌缩；一维分析解释方向，但不是全网络保证。
6. 仿真基准成功率和任务谓词可代表真机操作；论文没有给出迁移证据。
7. DOMINO 的 5/3 计时修正对所有方法公平且不改变基准其他部分；但比较必须带此修正说明。

## 7. 与相关工作对比 (Comparison)

| 方法 | 未来预测在何时用 | 编码器归属 | 动作条件未来？ | 本文位置/证据 |
|---|---|---|---|---|
| FLARE | 训练时对齐 policy 特征；测试不预测未来 | 论文未在本文展开其编码器细节 | 不作为测试时动作生成输入 | Related：未来主要作训练信号 |
| JEPA-WAM | 训练时对齐；测试不预测未来 | 冻结 V-JEPA 2.1 | 论文描述为训练对齐 | Related；说明冻结自监督特征仍受预训练目标约束 |
| Fast-WAM | 可测试时生成未来，但报告收益有限 | 论文将其列在视频扩散 WAM、冻结 VAE 一类 | 生成未来，但未作为本文这种动作无条件读取 | Related；支持“测试想象收益有限”背景 |
| LeWAM | 测试时可用于 rollout/规划 | 本文对照中与 JASPER 共享编码器架构，端到端 | 是，动作条件；Table 7 为 regressed future | 40 任务平均 29.6，DOMINO 24.3；动作条件对照 |
| Diffusion Policy | 无未来预测 | 反应式 | 无 | PushT 58.3、ToolHang 89.5 等更强；反应式基线 |
| JASPER | 每个去噪步读取动作无条件未来 | 可训练端到端编码器 | 否；未来流不看动作 | 40 任务平均 36.1；动作无条件 + 测试读取 + 两修正 |

**面试 Tip**：被问“JASPER 和普通 WAM 辅助未来损失有什么区别”时，先答“未来流在注意力上不看动作，动作流在每步去噪看未来”；再补“防塌缩靠目标端保留梯度、噪声输入端 stop-gradient，而不是把目标 detach”；最后加条件“收益任务依赖，Square 无、PushT/ToolHang 的 DP 更强，且全是仿真结果”。

## 8. 精读建议 (Reading Guide)

- **值得精读原文的人**：做 WAM/JEPA 的研究者；要复现 flow-matching policy 的工程师；研究 end-to-end latent collapse 与无标签视频利用的人。
- **建议章节路径**：先读 §3.2–3.3（动作无条件 mask、两处修正、总损失）→ Appendix E（一维塌缩分析）→ Table 1/2（结果与消融）→ Appendix C（DOMINO 计时修正与评测次数）→ §4.5（标签稀缺）；可跳参考文献细节。
- **不值得精读的理由**：若只做语言条件 VLA、真机部署或大规模预训练，本文没有语言模块、没有真机闭环结果，也没有推理延迟数据；读摘要和 Table 1 即可。

**关键引用**：论文正文与表格均来自 [arXiv:2612.40588v1 HTML](https://arxiv.org/html/2612.40588)；论文记录见 [arXiv:2612.40588](https://arxiv.org/abs/2612.40588)。

---
[← Back to Theory](./README.md)