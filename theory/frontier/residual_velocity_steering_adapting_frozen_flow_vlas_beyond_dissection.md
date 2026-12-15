# 冻结流 VLA 的残差速度引导：在示教覆盖之外适配 (Residual Velocity Steering: Adapting Frozen Flow VLAs Beyond Demonstrations)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-15
>
> **论文**: Residual Velocity Steering: Adapting Frozen Flow VLAs Beyond Demonstrations
> **链接**: https://arxiv.org/abs/2612.18383
> **核心定位**: 用少量示教构建“相对冻结策略”的速度残差 bank，在冻结 flow VLA 的 ODE 解码内部或动作端点叠加修正；不改权重、不做 ODE 反演，试图让策略在场景偏移下仍响应当前观察。
> **依据**: 本稿依据 arXiv:2612.18383v1（2026-12-11）HTML 正文；候选摘要为截断片段，不用于补写正文。来源未给出代码仓库。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|------|------|
| 核心结论 | 论文实测：在 3 条示教、6 个未见 LIBERO-90 任务、9 种偏移、4,320 次 shifted rollout（每方法 540 次）中，RVS 的平均 OOD 成功率为 52.4%，是所测冻结方法中的最高点估计；但 LoRA-Dual 总体为 60.7%，且在 Out-of-Prior 任务上明显更强。 |
| 适合精读 | 如果你做 frozen flow VLA、few-shot adaptation、retrieval 或 ODE steering，重点看 §III 与 §IV-B/C。 |
| 可以跳过 | 如果你只关心从头预训练、跨机器人形态大规模泛化或在线 trial-and-error 记忆，这篇是单类冻结 π0.5 设置下的小样本适配。 |
| 落地可行性 | 中高：不改权重，在线模型评估次数与 Base-Flow 同为每次 replan 10 次；但依赖 layer-14 prefix key、演示 bank 和固定参考噪声，真实机器人仅 30 trials。 |
| 主要风险 | 外部相机旋转和 base prior 缺失时检索键漂移；RVS 相对 Res-Act 的平均增益 95% CI 含 0；跨 backbone、跨机器人未验证。 |

💡 **X-Ray 开场**

这篇论文问：示教动作在场景偏移后已经不合适，还能不能只检索“相对冻结策略的修正”？RVS 用固定噪声构造直桥，在 ODE 每一步缓存速度残差，部署时按当前观察检索并叠加。对 VLA 研究者，它的意义是把 few-shot 适配从“检索绝对动作”改成“检索模型相对的局部修正”，同时让当前场景继续参与解码。

📍 **研究全景时间线**

```
[2022] VINN / LoRA：非参数检索与参数高效适配
  → [2023] Flow Matching / Rectified Flow / LIBERO：流式动作生成与基准
  → [2025] π0.5 / LIBERO-Plus：通用 VLA 与鲁棒性评测
  → [2026] 本文 RVS / Res-Act：冻结流 VLA 的残差速度检索
```

局限：本文只在 π0.5-LIBERO 仿真与一个 π0.5-DROID 真实机器人任务上验证；相机旋转和 base prior 缺失是论文展示的边界。

## 1. 核心架构/方法总览 (Overview / Architecture)

### 1.1 系统对比概览 (System Component Comparison)

| 模块/方法 | 输入与输出 | 训练/推理差异 | 模型与数据归属 |
|---|---|---|---|
| 冻结 π0.5-LIBERO base | 输入观察 o（双 RGB、proprioception、语言），输出来来动作 chunk；论文中 LIBERO 的 chunk 为 H_a=10、d_a=32，7 个有效 DoF，其余零填充 | 不更新权重；Base-Flow 每次 replan 10 次模型评估 | 仿真主实验的 open-source π0.5-LIBERO checkpoint；3 条示教仅用于构建残差 bank |
| φ_L14 检索键 | o → unit-normalized key；来自冻结 VLM 第 14 层 valid visual-language prefix tokens 的 FP32 mean-pool | 不训练；只是前向提取 | 所有检索方法共享同一套 layer-14 key |
| Res-Act | 在冻结策略解码完动作 chunk 后加端点残差：`F_ε(o_q)+Σ w_i c_i` | 不更新权重；在线 10 次模型评估；4,830 次离线 forward NFE（六任务三示教 bank） | 与 RVS 共用演示窗口、检索权重、参考噪声和在线评估次数 |
| RVS | 在每个 ODE 去噪步把检索到的速度残差加到冻结速度预测中，得到 x_0 | 不更新权重；在线 10 次模型评估；4,830 次离线 forward NFE、0 inversion NFE | 同一 π0.5-LIBERO 设置；使用固定 ε_* 与 K=5、τ=0.02 |
| Noise-Inv | 对每个演示窗口先反演 latent，再按相同检索权重平均 latent 后解码 | 不更新权重；离线 fixed-point inversion，33,810 NFE，约 7.0× | 对照方法，不是 RVS 的组成部分 |
| LoRA-Dual | 在 VLM language tower（r=16）和 action expert（r=32）上训练低秩适配器，约 49.99M 可训练参数 | 更新权重；每任务 300 updates，batch size 16，cosine LR 10^-4→10^-5；适配器 599.9 MB | 与 RVS 使用相同的 3 条示教；需要梯度训练 |
| π0.5-DROID FR3 base | 真实机器人观察与指令 → 15 Hz joint-velocity receding-horizon 接口动作 | 先做 12k-step full fine-tune（150 条桌面示教，红/绿/白各 50 条），随后冻结；RVS 只用 3 条新示教建 bank | 真实机器人实验单独设置；不能与 LIBERO 基座合并归属 |

### 1.2 关键机制 (Key Mechanism)

- **检索“模型相对残差”，不是绝对动作。** 对演示窗口 `(o_i, a_i)`，先让冻结策略从共享噪声 `ε_*` 解码出 `F_ε(o_i)`，再存 `c_i = a_i − F_ε(o_i)`。这样即使演示中的抓取位置已经过时，抓取时机等局部修正仍可能迁移。
- **直桥把演示动作变成可前向计算的参考路径。** 对每个演示动作 chunk 构造 `b_i(t) = (1−t)a_i + tε_*`，其切线 `u_i = ε_*−a_i` 已知；在每个求解器时间 `t_k` 用冻结模型前向预测速度，存速度差 `Δv_{i,k}=u_i−v_θ(b_i(t_k),t_k|o_i)`。因此 bank 构建只需要 forward passes，不需要 ODE inversion。
- **在线检索保持当前场景条件。** 当前观察 `o_q` 生成 query key，按 cosine 相似度取 `K=5` 个最近演示窗口，`τ=0.02` 的 softmax 权重。每次 replan 中，观察、邻居和权重在 10 个 Euler steps 内固定；变化的是中间动作 chunk 的位置，因此早期残差会改变后续速度预测的输入。
- **Res-Act 与 RVS 的变量控制。** 两者使用相同演示窗口、检索权重、参考噪声和在线模型评估次数；差别只在残差进入的干预位置：端点后加，还是解码过程内部加。
- **记忆机制是静态演示 bank。** 不是在线 trial-and-error 记忆，也不是参数化记忆；RVS/Res-Act 不更新权重。论文的“检索”是检索演示窗口的残差，不是检索历史帧序列。

⚡ **Eureka Moment**：不要检索专家动作本身，而检索“专家动作相对冻结策略的残差”；把这个残差注入速度场，让当前观察继续重新条件化后续预测。

### 1.3 信息流/架构图 (Flow / Diagram)

```
离线 bank 构建（只用 forward）：
  (o_i, a_i) ──► key k_i = φ_L14(o_i)/||φ_L14(o_i)||₂
      │
      └──► b_i(t_k) = (1−t_k)a_i + t_k ε_*
                │
                ▼
       Δv_{i,k} = u_i − v_θ(b_i(t_k), t_k | o_i)
                │
                ▼
       存储每个窗口的 key 与 10 步 Δv

在线 replan：
  o_q ──► q = φ_L14(o_q)/||...||₂
      ──► top-K=5 neighbors，softmax(⟨q,k_i⟩/τ)，τ=0.02
      ──► x_N = ε_*
          for k=N,...,1:
              x_{k−1} = x_k − h·[ v_θ(x_k,t_k|o_q) + Σ_i w_i Δv_{i,k} ]
      ──► x_0 → 机器人动作
      ──► 仿真中执行前 5 个动作后取新观察；真实机器人走 15 Hz 接口
```

注意：`a_i` 是给定观察后的未来动作 chunk；`b_i(t)` 是动作 chunk 空间中的去噪路径；`t_k` 是 ODE 求解器时间，不是物理时间，也不是历史帧索引。

## 2. 数学核心 (Math Core)

📌 **Napkin Formula**：

```
残差 = 专家未来动作 chunk − 冻结策略从固定噪声解码的动作 chunk
RVS = 在每一步去噪速度上叠加检索到的该残差，而不是只改最终动作
```

目标：给定冻结 flow policy `v_θ(x,t|o)` 和少量演示窗口，学习一个无需权重更新的残差 bank，使部署时能按当前观察检索并修正动作 chunk。

端点残差与 Res-Act：

```
c_i = a_i − F_ε(o_i)
â_end(o_q) = F_ε(o_q) + Σ_{i∈N_K(q)} w_i(o_q) · c_i
w_i(o_q) = exp(⟨q,k_i⟩/τ) / Σ_{j∈N_K(q)} exp(⟨q,k_j⟩/τ)
```

RVS 的直桥与速度残差：

```
b_i(t_k) = (1 − t_k) · a_i + t_k · ε_*
u_i = ε_* − a_i
Δv_{i,k} = u_i − v_θ(b_i(t_k), t_k | o_i)
x_{k−1} = x_k − h · [ v_θ(x_k, t_k | o_q) + Σ_i w_i Δv_{i,k} ]
```

其中 `h=1/N`，论文设置 `N=10`、`K=5`、`τ=0.02`、`λ=1`；`x_N = ε_*`，`t_k=kh`。

残差迁移的局部误差分解（论文 Proposition 1）：

```
ê_end(o_q) − a*(o_q)
  = −(c(o_q) − c(o_ref)) + (Σ_i w_i c_i − c(o_ref))

||ê_end(o_q) − a*(o_q)||
  ≤ E_Jac(o_q, o_ref) + E_key(o_q, o_ref)

E_Jac = ||c(o_q) − c(o_ref)||
E_key = ||Σ_i w_i c_i − c(o_ref)||
```

连续偏移下，作者给出一阶方向判据：

```
⟨∇δ F_ε(o_ref) δ̂, ∇δ a*(o_ref) δ̂⟩
  > 1/2 · ||∇δ F_ε(o_ref) δ̂||²
```

| 符号 | 含义 |
|---|---|
| `o` | 观察：双 RGB、proprioception、语言指令 |
| `a_i` | 归一化专家动作 chunk；LIBERO 中 H_a=10、d_a=32，7 个有效 DoF，其余零填充 |
| `F_ε(o)` | 冻结策略从共享参考噪声 `ε_*` 解码出的动作 chunk |
| `c_i` | 演示窗口的端点残差：专家动作减冻结策略动作 |
| `b_i(t)` | 连接 `a_i` 与 `ε_*` 的直线桥，`t` 为求解器时间 |
| `Δv_{i,k}` | 第 k 个求解器时间上的速度残差 |
| `w_i` | top-K 邻居的 softmax 检索权重 |
| `E_Jac` / `E_key` | 残差随观察变化项 / 检索支持集失配项 |

直觉：论文的单示教解析检查表明，若 bank 中该窗口单独存在且 query 等于其演示观察（该窗口获得单位权重）、λ=1，则 RVS 的 `v_θ+Δv` 等于参考路径切线 `u_i`，从 `ε_*` 出发可精确恢复 `a_i`；这不是实测，也不能直接外推到默认 K=5 的 softmax 检索：即使 query 等于某个已存观察，其他邻居仍可能获得非零权重，残差混合后通常不再等于 `u_i`，因此不能据此精确恢复 `a_i`。对于一般场，早期注入会改变后续 `v_θ` 的输入，因此 RVS 与 Res-Act 可能不同；论文 Proposition 2 说明，若速度场是仿射桥 `v_θ(x,t|o)=(x−A(o))/t`，两者对所有 N、权重和 λ 都代数等价；一般 C¹ 场的差异由路径耦合 Jacobian 决定。

条件性分析：Eq. (3) 只是局部一阶判据，表示“所需残差沿扰动方向的变化小于专家动作自身变化”时，残差检索更可能占优；它不保证闭环成功。作者把 View 失败解释为 `E_key` 增大、把 Out-of-Prior 失败解释为 `E_Jac` 增大，但论文明确说二者的闭环贡献尚未分离，因此这是解释性主张，不是已测得的分解。

## 3. 带数字走一遍：玩具例子 (Worked Example)

> 以下为论文 Appendix A-C 的假设性解析例子，不是机器人实测；用来验算“端点修正 vs 解码内部修正”的差异。

假设一个一维系统，目标偏移为 `p`，专家目标为 `a*(p)=1+p`；标称演示 `p=0` 时 `a*(0)=1`。取 `N=2`、`h=1/2`、`t_2=1`、`t_1=1/2`，固定噪声 `ε_*=0`，并假设冻结速度场为：

```
v_θ(x, 1 | p) = 0
v_θ(x, 1/2 | p) = −4px
```

**标称演示 bank。** 演示动作 `a_i=1`，参考桥 `b(t)=1−t`，切线 `u_i=0−1=−1`。在 `p=0` 时两个求解器点的模型速度都为 0，所以：

```
Δv_{i,2} = −1
Δv_{i,1} = −1
```

**Base-Flow。** 从 `x_2=0` 开始：第 2 步速度 0，得 `x_1=0`；第 1 步速度 `−4p·0=0`，得 `x_0=0`。冻结策略在偏移下停在 0，完全看不到 `p`。

**Res-Act。** 缓存端点残差 `c=1−0=1`，部署时任取 `p` 都输出 `0+1=1`，漏掉 `1+p`。

**RVS。** 部署时仍从 `x_2=0` 出发，但每步加速速度残差 `−1`：

```
第 2 步：x_1 = 0 − 1/2 · (0 + (−1)) = 1/2
第 1 步：v_θ(1/2, 1/2 | p) = −4p·(1/2) = −2p
        x_0 = 1/2 − 1/2 · ((−2p) + (−1)) = 1+p
```

验算结果：RVS 精确恢复 `a*(p)=1+p`。关键不是“残差更早加就一定更好”，而是早期残差把中间状态从 `x=0` 推到 `x=1/2`，让冻结模型对 `p` 的观测响应被激活。对原速度场 `v_θ(x,1/2|p)=−4px`（`∂_x v_θ=−4p`），局部状态导数为 `1−h∂_x v_θ = 1+2p > 1`（p>0），说明中段残差注入可以在局部扩张动力学下激活当前观察响应，并不依赖收缩假设；若把速度场符号反过来取 `+4px`，第二步会得到 `1−p`，相应局部导数变为 `1−h∂_x v_θ = 1−2p`，并非 `1+2p`。

## 4. 工程视角 (Engineering View)

- **离线准备成本。** 论文在一张 H100 上串行准备六个三示教 bank：RVS 为 127.3 s、4,830 次 forward NFE、0 inversion NFE、10.5 MB cache；Res-Act 为 109.2 s、4.9 MB；Noise-Inv 为 244.8 s、33,810 NFE（约 7.0× NFE）；LoRA-Dual 为 3,169.5 s 训练 wall-clock、599.9 MB adapters。这里的 4,830 是离线 forward NFE 总量，不是在线每次 replan 的评估次数。
- **在线延迟与抖动。** RVS 与 Base-Flow 都执行每次 replan 10 次模型评估。同一 compact-prefix backend 上，RVS 相对 Base-Flow 的中位 replan 延迟增加 0.6 ms（95.3 vs 94.7 ms），P95 增加 18.8 ms（115.8 vs 97.0 ms）；Res-Act 为 95.8/119.5 ms。LoRA-Dual 在表 II 中 full-prefix 为 146.1/148.8 ms。工程含义是：RVS 的稳态吞吐接近 base，但尾部抖动和检索/缓存管理不可忽略。
- **缓存随支持集增长。** 三示教六任务 bank 中 RVS 为 10.5 MB、Res-Act 为 4.9 MB；在更大的 full demonstration bank 空间评测中，Res-Act 为 58.0 MB，RVS 为 128.2 MB，Res-Act 约为 RVS cache 的 45.3%。支持集越密，端点残差越有竞争力；稀疏三示教时 RVS 的 seed 稳定性更好。
- **部署约束。** 方法不是黑盒插件：需要访问冻结 VLM 的第 14 层 prefix tokens、冻结 action expert 的速度预测，并能注入 ODE 中间状态。还需要共享固定参考噪声 `ε_*`。真实机器人使用 π0.5-DROID 的 15 Hz joint-velocity receding-horizon 接口；论文只说明检索与 steering 超参与仿真相同，未在正文给出真实机器人动作 chunk/执行步数细节，不能把 LIBERO 的 H_a=10 外推到所有实验。
- **选型建议（条件性分析）。** 如果演示支持稀疏、且可接受更大 cache 与 P95 抖动，RVS 更像“默认的 solver-interior steered 版本”；如果支持集较密、端点修正已足够，Res-Act 更轻。二者平均差异的 95% CI 含 0，不能把“更早注入”宣称为无条件更优。

## 5. 数据与评测 (Data & Eval)

### 5.1 预训练与模型归属

- 仿真主实验使用冻结的 open-source **π0.5-LIBERO** checkpoint；RVS、Res-Act、VINN、Abs-Vel、Noise-Inv 都不更新权重，LoRA-Dual 在相同 3 条示教上训练低秩适配器（每任务 300 updates），LoRA-AE 只适配 action-expert MLPs（r=32，8.85M 参数）。
- 真实机器人使用 **π0.5-DROID** 的一个 12k-step full fine-tune checkpoint，先前在 150 条桌面示教上训练（红、绿、白物体各 50 条，目标物体位于工作区中心）；随后冻结，只用 3 条新示教建 RVS bank。真实机器人与 LIBERO 基座不是同一模型，不能合并归属。
- 开放范围：本次来源未给出代码仓库或权重发布链接，故不列代码链接；外部复现需自行确认 checkpoint、数据与许可证。

### 5.2 仿真评测

- 任务与示教：6 个未见 LIBERO-90 任务；每任务 3 条干净示教，采自 nominal 工作区一侧边缘；所有适配数据只来自 nominal 设置。
- 偏移：9 个 LIBERO-Plus 风格轴，包括 Goal、Clut、View、Pose、Lang、Light、Tex、Sens、Comp；每任务每条件 10 个官方初始状态。8 个方法 × 6 任务 × 9 偏移 × 10 初始状态 = 4,320 次 shifted rollout，每方法 540 次；rollout horizon 为 400 steps；配对 95% CI 来自 within-task bootstrap 10,000 次抽样。
- **时序区分必须明确。** 已观测的是当前观察 `o_q` 或演示观察 `o_i`；`a_i` 是给定 `o_i` 后的未来 10 个动作预测，不是过去 10 帧历史。`K=5` 是检索到的演示窗口数，不是 5 帧时间窗口。均匀间隔下，K 个采样帧的首末跨度是 `(K−1)×Δt`；若从当前参考 t 预测 t+1 至 t+H，终点距当前参考是 `H×Δt`。LIBERO 设置中动作 chunk 为 H_a=10、演示窗口 stride=5、在线执行前 5 个动作后重观察；这个 10 步未来 chunk 不能当作历史上下文或记忆窗口。
- 额外空间评测：30 paired states/task/shift，目标物体位移 6 或 10 cm；full demonstration bank 下 Res-Act 54.4%、RVS 53.1%，Noise-Inv 45.6%、Abs-Vel 44.2%、VINN 40.8%。稀疏三示教下改用 5 个独立参考 Gaussian 重建 bank（n=5 seeds，900 OOD episodes/method），RVS 36.8% vs Res-Act 31.0%，样本标准差 1.4 vs 5.1 个百分点；方差差异检验 p=0.144。上述数字与主表 52.4% 是不同评测设置，不能混用。

### 5.3 真实机器人设置

- 平台：7-DoF Franka Research 3，parallel gripper，wrist-mounted Intel RealSense D405，third-person Intel RealSense D435；通过默认 π0.5-DROID 15 Hz joint-velocity receding-horizon 接口控制。
- 任务与示教：指令为“pick the white object and put it in the plate”；3 条新示教只用于构建 RVS 速度残差 bank，目标物体位于左下区域。检索键、K=5、τ=0.02、10 Euler steps 与仿真相同。
- 评测：三种 placement 条件各 10 trials：adaptation placement、物体约 10 cm 位移、目标盘子约 10 cm 位移。论文实测 Base-Flow 为 5/10、3/10、1/10，共 9/30；RVS 为 8/10、8/10、6/10，共 22/30。作者称其为“对一个 task-trained policy 的硬件测试”，不能外推为广泛 OOD-Plus 真机验证。

## 6. 能力与失败模式 (Capabilities & Failure Modes)

**论文实测显示的能力：**

- 在三示教、九偏移设置下，RVS 平均 OOD 52.4%，高于 Base-Flow 24.3%、VINN 33.5%、Abs-Vel 36.3%、Noise-Inv 46.1%；Res-Act 49.3%。RVS 相对 Base-Flow 为 +28.15 pp（95% CI [23.15,32.96]），相对 VINN +18.89 pp（[12.96,25.00]），相对 Noise-Inv +6.30 pp（[2.22,10.19]）。
- RVS 与 Res-Act 的平均差异只有 +3.15 pp，95% CI [−0.56,+6.67]，含 0；因此“在解码内部修正”相对“端点修正”的总体增益仍不确定。
- Matched-KV 干预把 decoder 的双相机 prefix 换成最近演示窗口的 prefix，同时固定检索键、权重、proprioception 和残差；在 6/10 cm 位移合并条件下，RVS 成功率下降 20.6 pp（[15.6,25.6]），Res-Act 下降 26.9 pp（[21.7,32.2]）。这说明当前视觉特征确实仍参与解码，检索固定并不等于忽略场景。
- 权重保持的保留效应：把任务 bank 关闭后，RVS/Res-Act 回到冻结 base，在 8 个 LIBERO-4 任务上为 79/80；LoRA-Dual 在 Out-of-Prior 任务 071 上适配后保留 53/80（66.2%），LoRA-AE 为 27/80（33.8%），显示窄示教微调可能损伤先验技能。

**失败模式与边界：**

- **外部相机旋转。** 表 I 总体 View 轴上，RVS 25.0% 低于 LoRA-Dual 48.3%；作者认为 prefix key 在视角变化下漂移，`E_key` 增大。这是论文展示的冻结检索边界。
- **Out-of-Prior 任务。** 在 Base-Flow nominal 0.0%、shifted 1.9% 的三个任务上，RVS 35.6% 为冻结方法最高，但低于 LoRA-Dual 55.6%（差距 20.0 pp，95% CI [11.9,27.8]）；作者称差距集中在 View 与 Comp，即外部相机旋转与缺失 base prior 同时出现时。
- **RVS vs Res-Act 的条件性。** 稀疏三示教下 RVS 的 seed 均值更高（36.8% vs 31.0%，5/5 seeds 均高于 Res-Act），但样本方差差异检验 p=0.144，统计证据有限；full support 空间评测中 Res-Act 54.4% 反超 RVS 53.1%。因此不能把“内部注入”写成普遍更优。
- **真实机器人样本小。** FR3 每条件 10 trials，总计 30 trials；结果支持“该任务该基座上的三示教适配”，不支持对多任务、多机器人或强 OOD 的强泛化断言。

### 6.1 隐含假设 (Hidden Assumptions)

- 冻结 base 已经对当前场景有基本响应；若 base 在 nominal 下就接近 0（如 Out-of-Prior），残差检索无法凭空补出缺失的视觉先验。
- 检索 key 在部署偏移下仍能把 query 映射到 phase-aligned 的演示窗口；相机旋转会破坏这个假设。
- 残差在邻近观察间比专家动作更稳定；这是 Eq. (3) 的局部一阶条件，论文未证明对所有任务成立。
- 演示与查询属于同一任务、同一阶段，且共享同一个固定参考噪声 `ε_*`；跨任务或强相位错位时，直桥残差未必可迁移。
- 方法需要访问策略内部 layer-14 prefix 和速度场；论文没有提供代码仓库，复现依赖对 π0.5 内部结构的可访问性。
- 评测条件仍有限：仿真为 6 个任务、每方法 540 次 shifted rollout；真实机器人仅 30 trials；作者未来工作也提出扩展到全部 20 个官方状态和更多 flow VLA/WAM backbone，说明当前结论未覆盖这些范围。

## 7. 与相关工作对比 (Comparison)

| 方法 | 改什么 | 更新权重 | 需要 inversion | 成本与适用性 |
|---|---|---|---|---|
| Base-Flow | 不改，直接解码冻结策略 | 否 | 否 | 每次 replan 10 次模型评估；Table I 平均 OOD 24.3% |
| VINN | 检索并复用绝对专家动作 | 否 | 否 | 在线 0 NFE，但绑定演示姿态；平均 OOD 33.5% |
| Abs-Vel | 用相似度加权把速度吸引到检索到的绝对动作 | 否 | 否 | 在线 10 NFE；平均 OOD 36.3% |
| Res-Act | 在解码端点加模型相对残差 | 否 | 否 | 在线 10 NFE；三示教六任务 cache 4.9 MB；平均 OOD 49.3% |
| RVS | 在每个 ODE 步加模型相对速度残差 | 否 | 否 | 在线 10 NFE；cache 10.5 MB；平均 OOD 52.4% |
| Noise-Inv | 反演每个演示窗口的 latent，再平均后解码 | 否 | 是 | 离线 33,810 NFE，约 7.0×；平均 OOD 46.1% |
| LoRA-Dual | 训练低秩适配器 | 是 | 否 | 每任务 300 updates；总体 60.7%，但 Out-of-Prior 和保留性需分别看 |

**面试 Tip**：被问到“RVS 为什么可能有用”时，不要只说“无训练”。一句话回答：它把 few-shot 适配从“检索绝对动作”改成“检索冻结策略的相对残差”，因此可能在场景变化后保留局部修正；但它是否赢取决于残差局部稳定性和检索键稳定性，相机旋转或缺 base prior 时会输给 LoRA。

## 8. 精读建议 (Reading Guide)

- **值得精读原文的人**：做 frozen flow VLA few-shot adaptation 的研究者；做 retrieval、ODE steering 或 test-time adaptation 的工程师；需要判断“端点残差 vs 解码内部残差”干预位置的系统设计者。
- **建议章节路径**：先读 §III-A/III-B，理解“模型相对残差”和直桥构造；再看 §IV-B/C，核对九偏移与 Matched-KV/支持集实验；最后看 §IV-D/E，比较缓存、延迟、先验保留和真机边界。数学细节可回 Appendix A-C 验算。
- **不值得精读的理由**：如果你只关心从头预训练、跨机器人形态泛化或在线 trial-and-error 记忆，本文设置较窄；读摘要和表 I 即可。若你需要代码级复现，当前来源未提供代码仓库，应先确认可访问性。

---

[← Back to Theory](./README.md)

关键引用：[arXiv:2612.18383](https://arxiv.org/abs/2612.18383)