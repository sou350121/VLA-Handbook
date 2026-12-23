# 世界-动作模型需要稠密世界上下文吗？面向 Action DiT 的 Progressive Sparse Forcing (Do World-Action Models Need Dense World Context? Progressive Sparse Forcing for Action DiTs)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-23
>
> **论文**：Do World-Action Models Need Dense World Context? Progressive Sparse Forcing for Action DiTs
> **链接**: https://arxiv.org/abs/2612.30683
> **核心定位**：质疑 WAM 中“每层动作 token 都稠密看全部视觉 token”的默认做法，提出 PSF：用动作状态学习路由视觉 token，并随 DiT 深度渐进收紧可见集合。

**证据范围说明**：本次来源记录提供的是链接页 HTML 正文，页眉标记为 arXiv:2612.30683v1、18 Dec 2026、cs.AI；候选摘要片段为截断文本且来源标注 cs.RO。本文只以链接页正文为证据，不用候选摘要补写；若后续核验官方 PDF 与正文有差异，应以 PDF 正文为准。正文出现代码链接，但本笔记不引用额外 URL，也不据此推断权重或数据开放范围。

## ⚡ 快速判断（30 秒读完）

| 维度 | 判断 |
|---|---|
| 核心结论 | 作者主张：稠密 action-to-world conditioning 会在深度和任务阶段上同质化，并出现 A-to-V attention sinks；PSF 用深度递减稀疏和可学习路由，把“被动全看”变成“主动选看”。 |
| 适合精读 | 做 WAM、Action DiT、扩散策略效率、视觉 grounding 的研究者；重点看 §3、Table 1/4/5/6、Appendix A.3 与 D.3。 |
| 可以跳过 | 只关心 VLA 语言推理、跨本体泛化或真实机器人部署细节的人，本文距离中等。 |
| 落地可行性 | 中：不改主干和训练目标即可插入，但小视觉上下文会因路由开销变慢，且需要按模型布局改 attention 路径。 |
| 主要风险 | 增益在 LIBERO 总体仅约 0.4–1.0 个百分点；消融多为单训练种子；没有真实机器人实验；注意力可视化不等同于对象级语义 grounding。 |

💡 **X-Ray 开场**：WAM 通常让带噪动作 token 在每一层都稠密关注视觉 token，默认模型会自己学会看哪里。本文检查后发现，深层注意力容易反复落在相似显著区域，甚至背景或机器人底座；于是提出 PSF，在浅层保持稠密，在深层逐步只保留动作状态选出的少量视觉 token，并让原始去噪损失训练路由器。对 VLA/WAM 研究者而言，这意味着“视觉上下文不是越多越好，关键是让动作表示在不同深度获得不同的视觉可见性”。

📍 **研究全景时间线**

```
[2023] DiT 将 Transformer 作为扩散主干
   → [2024] 视频 DiT 的注意力冗余/压缩分析
   → [2026] FastWAM、IDM-WAM、JD-WAM、DriveWAM 等 WAM 布局
   → [本文 2026] PSF：把 dense action-to-world attention 改为深度渐进稀疏
```

## 1. 核心架构/方法总览

### 1.1 系统对比概览

| 模型/布局 | 候选视觉集合 V_c | 未来视觉帧的处理 | PSF 的位置 | 记忆/缓存说明 | 数据开放范围（正文） |
|---|---|---|---|---|---|
| FastWAM | 仅观测视觉 V_o | 无未来 V_f，first-frame conditioning | 在动作 DiT 深层替换 A-to-V attention | 正文未描述跨时间循环记忆；动作 horizon 1.6s、replan 间隔 10 action steps 不是记忆窗口 | 未明确权重/训练数据开放范围 |
| IDM-WAM | V_o ∪ V_f | future-state conditioning；训练中未来视觉为 teacher-forced，且按 Lingbot-VA 设计加噪 | 同一 PSF 路径，路由候选为观测+未来视觉 | 无跨时间记忆声明；未来帧是该次去噪的视觉条件 | 未明确 |
| JD-WAM | V_o ∪ V_f | joint video-action denoising；未来视觉与动作共同去噪 | PSF 路由随当前层、timestep-modulated 状态变化 | 无跨时间记忆声明；未来 token 是协同去噪状态 | 未明确 |
| DriveWAM | inverse-dynamics 风格，使用未来视觉 latent 与 ego trajectory | 联合预测未来视觉 latent 和轨迹 | 在 DriveWAM 动作 DiT 中集成 PSF | 评测每 4s chunk 后用 GT 观测刷新 visual K/V cache；这是 chunk 级刷新，不是 PSF 记忆机制 | 使用 PhysicalAI-AV 的 4K/20K/100K splits；开放范围未明确 |
| PSF | 不改变 V_c，只改变可见子集 | 保留原布局的时序/因果约束 | 深度感知路由器 DAAR + 渐进稀疏表 PSS | PSF 本身不是记忆模块；不增加历史窗口 | 方法层，不涉及独立数据开放声明 |

### 1.2 关键机制

- **先诊断，再稀疏**：作者在图 1 中观察两类现象：一是跨层、跨执行阶段的 A-to-V attention 模式高度相似；二是深层注意力常落在背景、机器人底座等 task-agnostic 区域，形成 A-to-V attention sinks。这里应视为作者基于可视化的诊断，而不是形式化因果证明。
- **DAAR**：Depth-Aware Action-World Router 从当前层、当前去噪状态的动作和视觉隐藏状态计算相关性；多头 log-sum-exp 聚合相当于软投票，再由 Top-K 选视觉子集。
- **PSS**：Progressive Sparsity Schedule 在边界层逐步降低保留率。默认三阶段边界为 {10,20,25}，保留率为 {0.8,0.6,0.4}，配置在 manipulation 和 driving 中共享；DriveWAM 只调整 forcing strength λ 初始化与 warmup。
- **端到端但不放松 Top-K**：选中的路由分数 Ŝ 被注入主 attention logits，去噪损失可经 Ŝ 反传到路由器；但 Top-K 索引本身按确定性选择处理，论文明确没有把 Top-K 做可微松弛。
- **不引入外部 grounding 标签**：没有对象 mask、语言 grounding 标注或辅助重建损失，训练目标仍是原 WAM 损失。

⚡ **Eureka Moment**：与其让每层动作 token 被动地稠密看完整世界，不如在更接近 velocity readout 的深层，用当前动作状态主动选择更少的视觉证据，并让原去噪目标直接训练这种选择。

### 1.3 信息流/架构图

```text
动作 token A + 视觉 token V_c + 条件 C
        │
        ▼
浅层 DiT：dense A-to-V attention（保持原布局）
        │
        ▼  到达边界 b_k
DAAR：由当前层动作/视觉状态算 S_l
        │
        ▼
Top-K：每个动作 token 选 K_i = floor(r_k·|V_i|) 个视觉 token
        │
        ▼
稀疏 forcing attention：只 gather 选中 K/V，并注入 λ·Ŝ
        │
        ▼
在 [b_k, b_{k+1}) 复用同一索引与路由分数
        │
        ▼
更深层继续收紧保留率，最后输出去噪动作
```

## 2. 数学核心

📌 **Napkin Formula**：

```text
浅层全看；深层按动作状态选 Top-K 视觉子集，并用原去噪损失学习路由
```

**目标**：把固定的稠密可见性 mask 改为随层变化、由动作状态路由的稀疏 mask。先看原 WAM 的稠密 attention：

```text
Attn_dense(A, V_c) = Softmax((A W_Q)(V_c W_K)^T / √d_k + M_dense)(V_c W_V)
```

变量：A 为动作 token，V_c 为候选视觉 token；M_dense 是原布局的有效候选 mask，非法 token 置为负无穷。

**路由器**：DAAR 对每个动作 token i 和视觉 token j 计算相关性：

```text
S_l,ij = log Σ_h exp(⟨q^h_l,i, k^h_l,j⟩ / √d_r + ω^h_l,i)
```

变量：q、k 为多头路由投影，ω 为动作相关的 head 权重；log-sum-exp 让不同头按动作状态加权。

**稀疏选择**：

```text
K_l,i = TopK_{j∈V_i}(S_l,ij, floor(r_l·|V_i|))
Ŝ_l,i = S_l,i[K_l,i]
```

**稀疏 forcing attention**：

```text
Attn_PSF(a_i, V_c) =
Softmax((h^a_l,i W_Q)(Ĥ^v_l,i W_K)^T / √d_k + λ·Ŝ_l,i)(Ĥ^v_l,i W_V)
```

这里 Ĥ 是只收集到的选中视觉隐藏状态；λ 是可学习的 forcing strength。动作注意力代价从 O(N_a·|V_c|) 降为 O(N_a·K)。

**跨层复用**：

```text
r_l = ρ_k, K_l,i = K_{b_k,i}, Ŝ_l,i = Ŝ_{b_k,i}
l ∈ [b_k, b_{k+1})
```

**训练目标与 warmup**：

```text
L_WAM = L_a + β_v·L_v
r_k(τ) = (1−α_τ)·1 + α_τ·r_k, α_τ ∈ [0,1]
```

warmup 让训练初期接近稠密，再逐步进入目标稀疏率。

**深度动机**：Appendix A.3 给出条件界：

```text
(E[||x̂_1,l − x_1||² | t])^(1/2)
≤ (1−t)(ε_t + L_P Σ_{k=l}^{L−1} d_{k,t})
```

它表示越深的动作状态离最终 velocity readout 越近，剩余残差项越少；但论文明确说这不是“每层预测单调变好”的保证。另一个 preservation bound 用被丢弃注意力的质量 μ 限制稀疏输出与 full-score 参考输出的差异，也不是训练后 grounding 的保证。

> 记忆口径：本文没有给出统一视觉采样帧数 K 和帧间隔 Δt，因此不能把动作 horizon、动作 chunk 或 replan 间隔当作历史记忆窗口。若均匀采样，首末跨度是 (K−1)×Δt；若从当前参考 t 预测 t+1 至 t+H，终点距当前参考是 H×Δt。论文中 DriveWAM 的 120 个未来 action steps（10Hz、12s、三个 40-step chunks）是未来动作预测组织方式，不是历史上下文窗口。

## 3. 带数字走一遍：玩具例子

以下为**假设算例**，不是论文实测；用来验算三层保留率如何影响动作-视觉注意力边际成本。

假设：|V_c|=100，N_a=32；边界 {10,20,25}，30 层；浅层 10 层稠密，随后三阶段分别覆盖 10、5、5 层；每层保留率 {0.8,0.6,0.4}。每个动作 token 的保留数为：

```text
阶段1：floor(0.8×100)=80
阶段2：floor(0.6×100)=60
阶段3：floor(0.4×100)=40
```

按 N_a×K 算每阶段单层动作-视觉注意力项：

```text
稠密浅层：32×100=3200；10层合计 32000
阶段1：32×80=2560；10层合计 25600
阶段2：32×60=1920；5层合计 9600
阶段3：32×40=1280；5层合计 6400
总项数：32000+25600+9600+6400=73600
全稠密30层：30×3200=96000
节省比例：1−73600/96000≈23.3%
```

论文的 D.1 说三阶段在 routed layers 上层加权平均保留率为 65%：验算为 (10×0.8+5×0.6+5×0.4)/20=13/20=65%；若把 10 层稠密也算进全部 30 层，则总体保留率为 (10×1+10×0.8+5×0.6+5×0.4)/30=23/30≈76.7%。这说明“稀疏”是 routed layers 的口径，不宜误说成全网络只保留 65%。

再假设均匀采样 5 帧、Δt=0.2s，则首末跨度为 (5−1)×0.2=0.8s，而不是 5×0.2=1.0s；若从当前 t 预测 H=10 个未来步、Δt=0.1s，则终点距 t 为 10×0.1=1.0s。此例只帮助区分帧跨度与动作预测窗口，不能反推论文使用了这些采样参数。

## 4. 工程视角

- **去噪步数是“次数”，不是时间**：Table 3 中 (v,a) 表示 video steps 和 action steps。默认 DriveWAM 为 (3,10)，延迟 1285.6ms；PSF (1,2) 为 436.7ms，比默认快约 2.94×，FDE@4s 从 2.483 降到 2.239，改善约 9.8%。但 PSF (1,2) 相比稠密 (1,2) 的 409.1ms 反而更慢，说明路由与选择有额外开销。
- **视觉上下文越大，稀疏越划算**：Table 6 的固定前向测量中，480p×1 从 96.7ms 变为 106.8ms（0.91×，变慢）；1080p×1 为 135.1→119.3ms（1.13×）；720p×3 为 145.4→122.5ms（1.19×）；1440p×1 为 184.5→129.9ms（1.42×，节省 73.6 GFLOPs）。这是“动作分支固定前向”的口径，不等于完整闭环延迟。
- **部署边界**：PSF 不改变主干深度、隐藏维度、tokenizer、动作 horizon 或数据管线；但需要实现按动作 token 的 gather/scatter、Top-K 和路由分数注入。索引按边界复用有利于稳定，但也意味着选择可能跨多个 DiT block 变旧。
- **内存机制边界**：PSF 是单次去噪 forward 内的深度稀疏，不是跨时间记忆。DriveWAM 每 4s chunk 用 GT 观测刷新 visual K/V cache 属评测协议；不能据此说 IDM-WAM、JD-WAM 或 FastWAM 共享同一记忆窗口。

## 5. 数据与评测

**预训练/初始化**：机器人实验的三个 WAM 布局都使用预训练 Wan2.2-5B DiT 主干，并由 FastWAM codebase 实现；DriveWAM 从预训练 Lingbot-VA 主干初始化。训练目标均为 flow matching，PSF 版保持对应基线的主干、tokenizer、优化器、训练目标和推理协议不变。

**仿真评测（机器人操作）**：LIBERO 闭环执行，每个任务 50 trials；主比较中每个 baseline 与其 PSF 变体各自独立训练 3 个种子，报告均值和标准差。LIBERO-Plus 在不额外训练/适配的情况下，用同一 checkpoint 做 zero-shot OOD 测试，每 checkpoint 10,030 个 evaluation episodes、七个扰动轴。动作 horizon 1.6s，replan 间隔 10 action steps；这些是控制设置，不是视觉记忆窗口。

**真实机器人设置**：正文**没有报告真实机器人闭环实验**。自动驾驶部分是在 PhysicalAI-Autonomous-Vehicles 数据集上做轨迹规划，使用 1,700 小时数据中的 4K、20K、100K training clips，报告 3s/4s 的 ADE/FDE；它是数据评测，不是实车部署结果。

**主要实测结果**（来源：[论文](https://arxiv.org/abs/2612.30683)）：

| 评测 | 结果（论文实测） | 条件/口径 |
|---|---|---|
| LIBERO 总体 | IDM-WAM 98.1→98.5（+0.4pp）；JD-WAM 98.3→98.7（+0.4pp）；FastWAM 96.3→97.3（+1.0pp） | Table 1，3 个独立训练种子均值±SD |
| LIBERO Long | JD-WAM 96.1→97.5；FastWAM 92.9→95.0 | 同上 |
| LIBERO-Plus 总体 | FastWAM 51.4→58.9（+7.5pp）；IDM-WAM 66.7→68.0（+1.3pp）；JD-WAM 66.2→66.7（+0.5pp） | Table 4，10,030 episodes/checkpoint；总体提升不等于每个扰动轴都提升 |
| 驾驶 4s FDE | 100K split：DriveWAM 2.48→2.39；4K：2.95→2.69；20K：2.65→2.42 | Table 2，不同 training clips |
| 稀疏组件消融 | 单种子下 PSF 97.6/62.4（LIBERO/LIBERO-Plus），constant sparsity 96.7/52.7，random Top-K 97.6/54.1 | Table 5，仅单训练种子，不能等同主表均值结论 |
| 视觉特征干预 | 10 tokens、1.0× RMS 噪声时，selected-token L1 增加 16.55%，unselected 为 1.19% | Table 8，16 个 LIBERO 序列×3 个 evaluation seeds；不是独立训练重复 |

## 6. 能力与失败模式

**能做什么**：在作者测试的三个操作布局和 DriveWAM 驾驶布局中，PSF 带来总体性能提升；在 LIBERO-Plus 的 camera、layout 等空间扰动轴上，FastWAM+PSF 的相机轴从 18.3% 到 35.9%，是较明显的能力信号；在驾驶中，较少 action denoising steps 仍能保持较好 ADE/FDE；视觉上下文变大时，稀疏 attention 可带来净加速。视觉特征干预显示，扰动路由器选中的 token 比未选中的 token 更影响动作预测，这是行为层面的支持证据。

**不能做什么/风险**：

- 不能声称已实现对象级语义 grounding。注意力图和 selected-vs-unselected 扰动只说明模型更依赖选中信息，不证明它理解了“杯子”“接触点”等语义。
- 不能声称所有扰动轴都改善。Table 4 中 IDM-WAM 的 sensor 轴 57.6→56.8、init states 63.8→62.2；JD-WAM 的 language 轴 92.5→92.2，说明总体收益伴随局部回退。
- 不能忽略绝对水平：FastWAM+PSF 在 LIBERO-Plus 总体仍为 58.9%，camera 轴 35.9%，zero-shot 鲁棒性仍有明显空间。
- 消融受单训练种子限制；论文没有给出所有组件在 3 个种子下的稳定性。
- 小上下文部署可能变慢；路由分数注入和 Top-K 的工程实现复杂度不低；Top-K 索引不可微，路由更新依赖选中分数和边界刷新。
- 没有真实机器人闭环，也不能外推到移动、双臂、人形或未测试的 WAM 布局。

### 6.1 隐含假设

1. **“稠密注意力同质化”可诊断**：图 1 的可视化提示冗余，但作者没有证明这种模式是性能瓶颈的充分原因。
2. **深层动作状态是更好的路由信号**：深度界依赖 Lipschitz readout 与有界残差假设，且不保证每层预测单调改善。
3. **边界复用不会严重过期**：同一组索引和路由分数跨多个 block 使用，可能错过层间变化；默认三阶段在实验中有效，但不是普遍保证。
4. **Top-K 之外的 token 可以安全丢弃**：preservation bound 是相对 full-score 参考的充分条件，依赖被丢弃注意力质量 μ 小；训练后的行为仍需评测。
5. **评测条件可代表部署**：LIBERO/LIBERO-Plus 与 PhysicalAI-AV 的设置不能直接代表真实机器人闭环；DriveWAM 的 GT 观测刷新 K/V cache 也属于特定评测协议。

## 7. 与相关工作对比

| 方法/基线 | 关注点 | 动作-视觉条件 | 训练方式 | 适用场景 |
|---|---|---|---|---|
| FastWAM | first-frame 动作策略 | 只访问 V_o，稠密 A-to-V | 原 WAM flow matching | 操作；无未来视觉条件 |
| IDM-WAM | inverse dynamics | V_o∪V_f，未来视觉 teacher-forced/加噪 | 原 WAM 目标 | 操作；依赖未来状态条件 |
| JD-WAM | 联合视频-动作去噪 | V_o∪V_f，未来视觉 noisy、协同去噪 | 联合 denoising 目标 | 操作；需要协同视觉-动作建模 |
| DriveWAM | 驾驶 inverse-dynamics | 未来视觉 latent + ego trajectory | flow matching | 驾驶轨迹规划 |
| PSF（本文机制） | 动作条件视觉聚焦 | 保留原 V_c，但深层只暴露选中子集 | 原 WAM 损失端到端训练，无辅助 grounding 损失 | 可插入上述 A-to-V 路径；本文只验证操作与驾驶 |

**面试 Tip**：被问“PSF 是不是剪枝省算力”时，答：它不只是推理剪枝，而是把稀疏可见性作为训练机制，用当前动作状态路由视觉 token，并在深层渐进收紧；关键是路由分数进入 attention logits，让原去噪目标直接塑造“看哪里”。

## 8. 精读建议

- **值得精读原文的人**：做 WAM/Action DiT 的研究者；需要把稀疏视觉条件插入现有多模态控制模型的工程师；研究 OOD 空间鲁棒性和动作-视觉 grounding 的读者。
- **建议章节路径**：先读 §3 的 DAAR、PSS 与 Eq. 3–6，再看 Table 1/4/5/6 判断收益和条件，最后读 Appendix A.3 的深度界与 D.3 的干预实验；Appendix B 可快速看相关工作定位。
- **不值得精读的理由**：如果你只关心语言指令泛化、真实机器人部署或已熟悉视频 DiT 稀疏注意力，本文核心可压缩为“深层动作条件 Top-K 路由 + 渐进稀疏 + 原损失训练”，读摘要即可。

---

[← Back to Theory](./README.md)

**关键引用**：[论文](https://arxiv.org/abs/2612.30683)｜核心证据：§3、Table 1/2/3/4/5/6/8、Appendix A.3、Appendix D.3。