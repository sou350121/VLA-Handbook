# ORIGIN-0：以动作为中心的 Physical AI 预训练（ORIGIN-0: Embracing Action-Centric Physical AI Pretraining）

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-25
>
> **论文**: ORIGIN-0: Embracing Action-Centric Physical AI Pretraining
> **链接**: https://arxiv.org/abs/2612.40796
> **核心定位**: 作者主张用“动作中心、免像素生成”的 RAW 目标，把表征学习、潜在世界模型和策略预训练合并为一个 latent JEPA 目标，并从零训练 ORIGIN-0，在驾驶与操作基准上取得有竞争力的结果。
>
> 依据：arXiv:2612.40796v1 HTML 全文（2026-12-24）。候选 `abstract_snippet` 是截断摘要，未用于补写；来源记录未提供官方 PDF，本文依据的是 HTML 全文摘要与正文。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|------|------|
| 核心结论 | 作者主张：动作重建、潜在状态预测、潜在动作先验三项联合，可让 1.3B 总参数训练图（单 chunk 激活 0.9B）的 ORIGIN-0 从零学习跨域物理表征；论文报告 WOD-E2E RFS 8.22、AlpaSim 85.2、RoboTwin 2.0 平均 73.69% 等结果。 |
| 适合精读 | 做 VLA/世界模型预训练、跨具身动作接口、多域数据对齐的人，重点看 §3、§4.4、§5.2、§6.3。 |
| 可以跳过 | 只关心语言推理/System-2 规划，或只需要现成 VLA 微调配方的人。 |
| 落地可行性 | 中：目标函数和接口可复用，但需要约 2.8 万小时多域数据与复杂时空对齐；论文未给代码、权重或延迟数据。 |
| 主要风险 | 跨基准的训练数据、模型规模、后训练协议不一致；语言与开放词汇弱；真实机器人只有定性小样本。 |

💡 **X-Ray 开场**

它要解决的是 Physical AI 预训练路线碎片化：VLA 常继承 VLM，WAM 常继承视频生成，JEPA-AC 常继承冻结视觉编码器。它的答案是动作中心 RAW：不生成像素，只预测潜在状态与潜在动作，并把动作解码作为唯一显式输出。对 VLA 研究者，这意味着预训练目标可以从“看世界”改为“为动作压缩世界”；代价是语言/开放词汇与数据对齐更难。

📍 **研究全景时间线**

```
1988 Moravec 悖论（论文引用）
  → 2022 LeCun JEPA 蓝图（论文引用）
  → 2026-12 arXiv ORIGIN-0 v1（本文）
```

本文位置：把 JEPA 从“冻结编码器/玩具规划”推进到多域预训练与跨具身动作接口；局限：作者明确它仍是 System-1，语言与开放词汇能力弱。

## 1. 核心架构/方法总览

### 1.1 系统对比概览（只归属 ORIGIN-0）

| 模块 | 输入 → 输出 | 时序/频率 | 训练/推理差异 | 参数量 |
|------|-------------|-----------|----------------|--------|
| World Transformer (WoT) `fφ` | 观测历史 `x_{0:t}` → 潜状态 `s_t`，512×1024 | 帧级；物理时间戳驱动 temporal RoPE | 始终使用 | 270M |
| Inverse Dynamics Encoder `gψ` | `(s_t, s_{t+1})` → 潜动作 `a_t`，32×1024 | 相邻观测 transition | 仅训练 | 200M |
| Forward Dynamics Predictor | `(s_t, a_t)` → `s_{t+1}` 的 μ、σ，512×1024 | transition；解码器查询未来物理时间 | 仅多 chunk rollout | 210M |
| Latent Action Predictor | `s_t` → `a_t` 的 μ、σ，32×1024 | 当前状态；带目标时长 Δτ 条件 | 始终使用 | 210M |
| Flow-Matching Action Decoder | `(s_t, a_t)` → `K_t×G×10` 动作 chunk | 连续时间戳查询；推理 10 个 Euler 步 | 始终使用 | 430M |

论文表 2：训练图约 1.3B；丢弃 inverse dynamics 后，多 chunk rollout 为 1.1B，单 chunk 反应式控制为 0.9B。摘要的“1B-parameter scale”与表 2/表 9 的 1.3B 总参数口径不同；表 9 还注明 ORIGIN-0 的 1.3B 不含缓存文本嵌入所用的 text encoder。

### 1.2 关键机制

- **动作是中心监督**：`L_action` 只在有动作标签的 transition 上计算；`L_dynamics` 与 `L_policy` 可扩展到无动作视频。对次优动作，作者说明可关闭 `L_policy`，保留前向动态与动作接地。
- **逆动力学后验**：`a_t = gψ(s_t, s_{t+1})` 从状态转移推断“物理意图”，`N_a=32 < N_s=512` 形成瓶颈；再条件化动作解码与下一状态预测。
- **免像素生成**：训练不优化观测重建；stop-gradient 分别作用于 `s_{t+1}` 与 `a_t` 目标，作者称无需 EMA target network 或 SIGReg 等正则。
- **WoT**：ViT-free early fusion；固定 512 个 latent state queries，每层做 frame-local cross-attention 读原始多模态 token、按 slot 做 causal temporal self-attention、再做 intra-frame slot self-attention；视觉 token 带 Plücker ray，缺少标定时退化为 missing-calibration embedding。
- **通用动作接口**：动作是连续时间查询；位姿目标相对 chunk 起始位姿 `T_t^g` 表示 SE(3) 增量（3D 平移 + 6D 旋转 + 1D gripper），关节目标为绝对关节角；每个目标独立做 `q01/q99` 归一化，并用 target embedding 区分 EEF、移动底盘、高速/低速位姿与关节族。
- **记忆机制（仅 ORIGIN-0）**：WoT 用物理时间戳做 causal temporal attention，因此可变 Δt、多帧率和多相机可混合；RoboDojo 的记忆任务在 post-training 与推理时把“密集近期帧 + 稀疏长期历史”拼接，论文明确这是该基准的设置，不是所有实验共有的固定记忆窗口。预训练 15 帧窗口只是采样设置，不是记忆上限。

⚡ **Eureka Moment**：用逆动力学后验 `a_t` 同时条件化“动作解码”和“下一潜状态预测”，再蒸馏成只看当前状态的先验，让表征、世界模型和策略在一个 latent 目标里互相塑形，而不生成像素。

### 1.3 信息流/架构图

```
已观测历史帧 x_{0:t} ──WoT──> s_t
已观测下一帧 x_{0:t+1} ─WoT──> s_{t+1}（训练目标，stop-grad）
s_t, s_{t+1} ──gψ──> a_t（训练后验，stop-grad 目标）
s_t ──prior──> ahat_t
s_t, a_t ──forward──> shat_{t+1}（预测下一潜状态）
s_t, a_t ──decoder──> uhat_t（物理动作 chunk）

推理-单 chunk：x_{0:t} → s_t → prior 均值 ahat_t → decoder → u chunk
推理-多 chunk：s_t → prior → ahat_t → forward → shat_{t+1} → prior → ... → decoder
```

## 2. 数学核心

📌 **Napkin Formula**

```
L_RAW = 动作重建 + 潜状态预测 + 潜动作先验蒸馏
```

目标：用潜状态 `s_t` 与潜动作 `a_t` 近似原始联合分布 `p(x_{t+1}, u_t | x_{0:t})`，但只显式解码物理动作 `u_t`。

生成式分解：

```
pθ(u_t, s_{t+1}, a_t | s_t)
  = pθ(a_t | s_t)
    · pθ(u_t | s_t, a_t)
    · pθ(s_{t+1} | s_t, a_t)
```

变分上界与 RAW 目标：

```
L_action   = E_qψ[ -log pθ(u_t | s_t, a_t) ]
L_dynamics = E_qψ[ -log pθ(s_{t+1} | s_t, a_t) ]
L_policy   = D_KL( qψ(a_t | s_t, s_{t+1}) || pθ(a_t | s_t) )

L_RAW = L_action + L_dynamics + L_policy
```

实现中的 stop-gradient 形式：

```
L_dyn = -log pθ(sg(s_{t+1}) | s_t, a_t)
L_pol = -log pθ(sg(a_t) | s_t)
```

动作解码使用 x-prediction flow matching：

```
y_t^ρ = (1-ρ)·ε + ρ·ū_t
vhat_t^ρ = (Dθ(y_t^ρ, ρ | s_t, a_t) - y_t^ρ) / max(1-ρ, δ)
L_action,t = E_{ρ,ε}[ w(ρ) · || vhat_t^ρ - (ū_t - ε) ||²_valid ]
```

> 符号：`x_t=(v_t,p_t,I_t)` 为视觉、本体状态、指令；`u_t` 为动作 chunk；`s_t=fφ(x_{0:t})`；`a_t=gψ(s_t,s_{t+1})`；`qψ` 为逆动力学后验；`sg(·)` 为 stop-gradient；`ū_t` 为归一化动作；`valid` 表示掩码坐标。

直觉：动作重建把 latent 拉向可执行控制；潜状态预测让 latent 编码未来演化；潜动作先验把“事后推断”蒸馏成“事前可用”。三者相互约束，作者称这能经验性地避免表征坍塌。

## 3. 带数字走一遍：玩具例子（假设，非论文实测）

假设：15 个已观测帧，均匀间隔 `Δt=0.5s`，动作采样 10Hz，当前参考为最后一帧 `t`。

```
历史首末跨度 = (K-1)×Δt = (15-1)×0.5 = 7s
```

这对应论文驾驶域的 7s 窗口。若从当前参考 `t` 预测 `t+1`，终点距当前是 `1×0.5=0.5s`；若假设预测 `H=4` 步到 `t+4`，终点距当前是 `4×0.5=2s`。因此 2s 是未来预测区间，不是 7s 历史上下文。

```
每个 transition 的动作时间戳数 = 0.5s × 10Hz = 5
4 个连续 transition = 4 × 5 = 20 个动作步
```

验算：论文 Figure 7 也给出 10Hz 下 0.5s、1.0s、1.5s 间隔分别含 5、10、15 个动作步。这里每个 5-step chunk 是“该 transition 的未来执行查询”，不能当作历史帧数或记忆窗口。论文设置中 RoboTwin 输出 1s chunk、15Hz 执行，即 `1s×15Hz=15` 个查询步，同样不是记忆窗口。

## 4. 工程视角

- **参数与模式**：训练 1.3B；多 chunk rollout 1.1B（含 forward dynamics）；单 chunk 反应式控制 0.9B（只需 WoT、latent action prior、action decoder）。单 chunk 不调用 inverse dynamics，也不调用 forward dynamics；多 chunk 才在 latent 空间迭代。
- **延迟**：论文未报告 ms、吞吐或显存。可确认的结构约束是：动作解码器推理做 10 个 Euler 步；多 chunk 通过 latent rollout 避免“渲染未来图像再重编码”，但每多一个 chunk 仍要跑 prior、forward 与 decoder。实时性需外部实测，不能由“无像素生成”直接推出。
- **吞吐/序列**：WoT 每帧只让 512 个 latent queries 读原始 token；空间 self-attention 固定在 `O(N_s²)`，加相机或提高分辨率主要增加线性 cross-attention 读入，不拉长 latent 序列。论文称时序复杂度从 `O(N_s|X_t|T)+O(N_s²T²)` 降到 `O(N_s|X_t|T)+O(N_sT²)+O(N_s²T)`。
- **训练配置**：global batch 1,536 个 15 帧窗口，无梯度累积；AdamW，`β1=0.9, β2=0.95`，weight decay 0.01，梯度范数上限 30；BF16 + DeepSpeed ZeRO-2；EMA 最大衰减 0.999；学习率 warmup 1,000 步后恒定，latent action predictor 为 `2e-4`，其余 `2e-5`。
- **时间采样**：每窗口 15 帧、14 个间隔；基间隔 manipulation 1s、其他域 0.5s；乘子 1/2/3 概率 50%/25%/25%，因此跨度 manipulation 14/28/42s，其他域 7/14/21s。这是预训练采样，不是统一记忆窗口。
- **评测频率**：目标消融每 2,000 步评一次，覆盖前 100,000 步；闭环操作在 740k–1.34M 步间评 61 个 checkpoint；AlpaSim 在 200k 与 800k 步有观测。不要把这些频率写成“每步评测”。
- **部署约束**：物理时间 RoPE 与逐目标 `q01/q99` 归一化依赖准确时间戳和统计量；时间戳漂移或跨平台尺度统计错配会直接改变动作坐标。论文未做量化误差/抖动专项，需工程侧补测。

## 5. 数据与评测

先区分：`x_{0:t}` 是已观测历史帧；`s_{t+1}`、`a_t`、`u_t` 是预测或监督目标；动作 chunk 是未来执行区间。连续未来 chunk 不能反推为历史上下文或记忆窗口。

### 5.1 预训练数据（仅 ORIGIN-0）

| 域 | 总时长 | 组成（论文表 3） |
|----|--------|------------------|
| Driving | 8,741h | 车辆驾驶日志 3,242h + 内部互联网视频 IVPA-Driving 5,498h |
| Navigation | 1,769h | 自我中心互联网视频 1,516h + 移动机器人遥操作 47h + 仿真 206h |
| Manipulation | 17,378h | 单臂遥操作 946h + 单臂仿真 1,567h + 双臂遥操作 8,776h + 双臂仿真 6,090h |
| 合计 | 约 27,888h | 论文按四舍五入给出，分量可能有 1 小时差异 |

开放范围：论文列出公开数据来源与内部 IVPA 视频，但未声明完整预训练语料、代码或权重整体开放；正文未给出代码仓库或权重发布链接。该开放范围只属于 ORIGIN-0 的记录，不归给任何基线。

### 5.2 仿真评测（设置分开）

| 基准 | 训练/后训练条件 | 评测设置与结果 |
|------|------------------|----------------|
| WOD-E2E | 在预训练权重上做 open-loop 微调：两步 rollout，50% 用自预测 latent action；另有 5s 全预测轨迹损失 | 1,505 个测试片段；RFS 总体 8.22、spotlight 7.50；ADE 3s/5s 为 1.11/2.56m；推理自回归 10 个 0.5s chunk，重采样 4Hz 得 20 个 waypoint。基线 Poutine RFS 7.99。 |
| AlpaSim | 冻结除 action decoder 外全部模块，仅用驾驶数据微调 decoder 为 yaw/delta-speed 动作空间；后训练数据不含 AlpaSim 场景 | 441 个场景，20s、10Hz 物理步；预填 2s 历史（2Hz），预测 5s 轨迹，1Hz 重规划。Pretrain 80.5；Post-Train 85.2；collision 4.1%、offroad 4.5%、corridor 2.7%、progress 88.5。作者称对模拟器 zero-shot，但不是对驾驶数据 zero-shot。 |
| LIBERO-Plus | 仅用四个标准 LIBERO 套件的未扰动示范微调；在 10,030 个扰动实例上零样本评测 | 每实例 1 次 rollout；总体 78.1%，低于 π0.5 的 84.4%；light 97.4%、noise 96.3%，但 language 仅 26.4%。 |
| RoboTwin 2.0 | 仅用干净示范微调，共 2,450 条轨迹；输入三视角 RGB、本体、标定、语言；输出 1s chunk、15Hz 执行 | 50 任务；clean/random 各每任务 100 次，共 10,000 次；平均 73.69%（clean 85.76%、random 61.62%），N80=37。 |
| RoboDojo | 在示范回合上微调；记忆任务扩展为密集近期 + 稀疏长期历史 | 42 个双臂任务，双 ARX X5、25Hz、Isaac Sim；3 个随机种子平均；总体 21.75%/27.07；memory 48.44%/48.77；open-vocabulary 仅 0.67%/0.74%。作者称接近 GPT-6 Astra 的 22.48%/28.97。 |

另有 Table 11：1.3M-step checkpoint 不做基准专用后训练，在五个基准子集上直接评测，平均 59.12%；这与上表各基准的后训练结果不是同一协议。

### 5.3 真实机器人设置

- **移动导航**：Unitree Go2-W 轮腿机器人；机载 RTX 5090；Insta360 X5 全景切成左/前/右三视图；指令为 goal point 与 navigation map；输出 agent-centric 未来轨迹，由 onboard controller 执行。论文在 6.6 将部署统称为 zero-shot transfer；导航段未单独说明训练数据，只给出室外/室内定性案例。
- **机械臂操作**：AgileX PiPER 六轴 + DAS Gripper V4；仅腕部鱼眼相机 1600×1296、30FPS，输入缩到 320×400；输出 6 维绝对关节角 + 1 维 gripper；RTX 5090 PC。作者明确未在平台数据训练，零样本完成 3 个任务；论文未给成功率数值。

## 6. 能力与失败模式

**论文实测能力**：跨域共享表征在 29 个验证集上随预训练改善；在 100k 训练步时，移除相机参数后，Argoverse 2 的 zero-shot ADE 5s 从 4.04m 升至 6.51m（Figure 14），说明显式 ray 编码对未见相机配置重要；分辨率/长宽比增强后，三个数据集跨六种分辨率的 ADE 范围降到 0.15 以下（Figure 15）。在 WOD-E2E 验证集子集（平均 479 帧）上，latent rollout 相对重复初始 chunk 在 5s 端点误差从 8.19m 降到 5.27m（作者报告 35.7% 降低；这不是表 6 的 WOD-E2E test 结果）。RoboDojo memory 维度 48.44% 高于其 open-vocabulary 0.67%，显示长时状态保持与语言开放泛化是两种能力。

**失败模式**：
- **语言与开放词汇弱**：LIBERO-Plus language 26.4%，RoboDojo open 0.67%/0.74%；作者归因于从零训练、无预训练 VLM，需 System-2 互补。
- **闭环驾驶仍会犯错**：AlpaSim 后训练后仍有 4.1% collision、4.5% offroad、2.7% corridor；不是“零失误”。
- **真实部署证据小**：导航为定性场景，操作为 3 个任务且无数值统计；不能外推到所有人形/移动操作。
- **比较条件不齐**：各基线的参数量、预训练数据、后训练与 leaderboard 提交协议不同；表 6–10 是有条件对比，不是同算力同数据受控实验。
- **无动作视频的监督边界**：无动作视频关闭 `L_action`，靠逆动力学推断潜动作；若视频中的状态变化与可控动作无关，潜动作可能学到“被动变化”而非控制意图。这是条件性分析，论文未量化此风险。

### 6.1 隐含假设

- stop-gradient 足以在更大规模下防止坍塌；论文只给出经验消融（前 100k 步）与作者判断，未给理论保证。
- 逆动力学能从纯状态转移中恢复对控制有用的潜动作；在有动作标签时由 decoder 梯度塑形，在无动作视频中缺少该接地。
- 多域空间对齐（FLU base、RDF camera、TCP、抓取开口度归一化）能保留跨具身语义；若 URDF、标定或 TCP 定义错误，统一动作张量会系统性偏移。
- 物理时间 RoPE 能吸收异构帧率，但前提是时间戳可信；时间同步误差不会被模型自动消除。
- 评测中的“zero-shot”常指对某分布/模拟器未见，不等于对驾驶或操作任务完全零样本；需逐条读后训练条件。

## 7. 与相关工作对比

| 路线 | 核心建模 | 像素生成 | 动作条件动态 | 直接策略 | 轨迹 rollout | 说明 |
|------|----------|----------|--------------|----------|--------------|------|
| VLA | `p(u_t | v_t, I_t)` | 否 | 否 | 是 | 否 | 可继承 VLM；不显式建模动作条件动力学 |
| WAM | `p(v_{t+1}, u_t | v_t, I_t)` | 是 | 否 | 是 | 否 | 视频生成先验强；作者称像素/外观开销大 |
| JEPA-AC | `p(s_{t+1} | s_t, u_t)` | 否 | 是 | 否 | 是 | 常依赖冻结编码器；需动作标注或测试时搜索 |
| RAW / ORIGIN-0 | `p(u_t | s_t, a_t)`、`p(s_{t+1} | s_t, a_t)`、`p(a_t | s_t)` | 否 | 是 | 是 | 本文范式；ORIGIN-0 是其 1.3B 实例 |

注：上表取自论文表 1 的概念对比，不等于对每个具体 VLA/WAM/JEPA-AC 模型的逐模型复测；RAW 的属性不自动归给这些具体模型。

**面试 Tip**：被问到时先答——它不是“用视频生成替代 VLA”，而是把动作重建、潜状态预测、潜动作先验压进一个 latent JEPA 目标；优势是跨域共享和免像素生成，代价是语言/开放词汇与数据对齐。

## 8. 精读建议

- **值得精读原文的人**：做 VLA/世界模型预训练的研究者；要设计跨具身动作接口的工程师；做多域机器人数据时空对齐的工程团队。
- **建议章节路径**：先读 §3 RAW 目标 → §4.4 通用动作接口 → §5.2 时空对齐 → §6.3 基准结果 → §6.4/6.5 消融与探针；可跳 §2 相关工作与 §5.3 的细粒度清洗规则。
- **不值得精读的理由**：若你只关心现成 VLA 微调、不做预训练，或不处理多域机器人数据管线，读摘要与表 6–10 即可。

---

[← Back to Theory](./README.md)

关键引用：[ORIGIN-0 arXiv HTML v1](https://arxiv.org/html/2612.40796)