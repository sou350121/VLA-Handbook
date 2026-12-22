# 视觉语言奖励模型把“差一点成功”误判为成功 (Vision–Language Reward Models Confuse Near-Misses with Successes in Robot Manipulation)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-22
>
> **论文**: Vision–Language Reward Models Confuse Near-Misses with Successes in Robot Manipulation
> **链接**: https://arxiv.org/abs/2612.30279
> **核心定位**: 用模拟器 success predicate 为每个示范二分出“成功边界”，再按边界倍数构造 near-miss/gross failure，证明 VLM reward model 在“差一点成功”上远差于“明显失败”，并量化其对 best-of-3 重排的伤害。
>
> **版本说明**: 本文依据 arXiv:2612.30279v1 的 HTML 全文（页面标注 v1，2026-12-18，cs.RO）。候选元数据标题为截短题名，摘要片段在 “To measure t” 处截断；以下数字与主张均取自全文正文与表格，不用候选摘要补写。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|------|------|
| 核心结论 | 在 LIBERO 四个 suite 上，所有通过 functionality screen 的 judge 对 near-miss 的区分都差于 gross failure；单阶段 suite 的 best-of-3 优势平均被抹掉 30–61% |
| 适合精读 | 做 reward model benchmark、test-time reranking、VLA rollout 过滤与仿真评测的人，重点看 §3、§4、§5、§6 |
| 可以跳过 | 只关心 VLA 网络架构、真实机器人闭环控制或在线控制频率的人；本文没有真实机器人实验，也没有策略训练闭环 |
| 落地可行性 | 中：有模拟器 success predicate 时可低成本构造 near-miss 评测；真实机器人上如何求 boundary 仍未验证 |
| 主要风险 | 全部为 MuJoCo 渲染仿真；replay 非精确、标签有修订；任务方差大；fine-tuning 不能可靠迁移到未见 suite |

💡 **X-Ray 开场**：这篇论文问：当 VLM 被当作机器人 reward model，用来过滤或重排 policy 的 rollout 时，它能不能分清“成功”和“差一点成功”？作者用模拟器自带的 success check 为每个示范找到边界，再把物体推过边界一点点，造出 near-miss；结果是功能正常的 judge 在 near-miss 上一致更差。对 VLA 研究者，关键不是再报告一个混合失败的 AUROC，而是把 near-miss 单独评测，并检查 judge 是否只是在惩罚“物体动了”。

📍 **研究全景时间线**

```
2023 LIBERO 基准 → 2024 OpenVLA → 2026 RoboReward / TOPReward → 2026 本文
                                                          ↑ 当前位置
本文位置：把 near-miss 从“失败”中拆出来，按每个任务的物理边界度量
局限：仿真、无真实机器人、无闭环策略学习；fine-tuning 迁移不可靠
```

## 1. 核心架构/方法总览 (Overview / Architecture)

### 1.1 系统对比概览 (System Component Comparison)

| 模块 | 输入 | 输出 | 时点/单位 | 训练/推理差异 |
|------|------|------|-----------|----------------|
| Boundary bisection | 示范的完整 MuJoCo 状态与 +x 推动偏移 | 每个示范的边界 b_i、按倍数重放的带标签 rollout | 每个示范离线二分 6 步；宽度 0.018；bracket [0.05, 1.2] | 脚本化仿真，不是学习模块 |
| Judge scoring | 轨迹 τ 的 K 帧 + 任务文本；编码器另给 goal image | 标量分数 f(τ) | 每个 rollout 一次前向；不是控制回路 | 除 Qwen2.5-VL-7B LoRA 外均为推理/冻结 |
| AUROC 与 resolution | 分数与模拟器标签 | A_near、A_gross、r* | 离线统计；isotonic regression | 无训练 |
| Best-of-3 | 1 个 verified success + 2 个 verified failures | acc_near、acc_gross、kept | 对所有 distractor 子集精确计算 | 固定池重排，不是闭环策略学习 |
| Fine-tuning | 生成的失败/成功 rollout | LoRA 后的 Qwen2.5-VL-7B judge | 提交版 1 run；修订版每条件 3 seeds | 训练后推理评测 |

### 1.2 关键机制 (Key Mechanism)

- **边界不是固定厘米数**：LIBERO 的任务 success check 是逻辑公式，例如 bowl 在 plate 上要求接触、在上方且中心距离在 3 cm 内。作者对每个示范二分出“刚好失败”的推动量 b_i，再用 δ = m·b_i 生成 rollout。
- **两个失败带**：near-miss 为 m ≤ 1.35；gross failure 为 m ≥ 2.5。另保留 m < 1 但 task 仍成功的 perturbed success（P_ok），用来检查 judge 是否只是在惩罚位移。
- **两类失败族**：几何失败来自 +x 推动；结构失败只在 LIBERO-Long 的两段式任务上，做完第一段就停止，场景看起来接近完成但任务失败。
- **功能筛选**：judge 只有在 gross AUROC ≥ 0.55 时才算 functional；否则 near AUROC 只是噪声。
- **为什么不是固定厘米**：同一个“边界倍数”在不同任务上对应不同物理距离；论文报告 Spatial 的 near-miss 中位 3.7 cm，Object 为 10.9 cm。作者也明确说，边界倍数不是“视觉上同样近”。

⚡ **Eureka Moment**：THE 关键洞见是——用模拟器自己的 success predicate 为每个实例定义“失败边界”，把 near-miss 变成相对该边界可复现的负样本；这样才知道 reward model 是“看懂了任务完成条件”，还是只会区分“物体掉没掉”。

### 1.3 信息流/架构图 (Flow / Diagram)

```
LIBERO demo state
   │
   ├─ 二分寻找 b_i = min{δ>0 : s_i(δ)=0}
   │
   ├─ 重放 δ = m·b_i, m ∈ M
   │     ├─ m ≤ 1.35 → near-miss
   │     ├─ m ≥ 2.5 → gross failure
   │     └─ m < 1 且仍成功 → perturbed success
   │
   └─ simulator 给标签
          │
Judge: K 帧 + task → f(τ)
          │
          ├─ AUROC_near / AUROC_gross
          ├─ resolution r*
          └─ best-of-3: acc_near, acc_gross, kept
```

## 2. 数学核心 (Math Core)

📌 **Napkin Formula**：

```
b_i = min{δ>0 : s_i(δ)=0}；near-miss 是刚过边界，gross 是远离边界
```

先给目标：把“差一点成功”定义在任务自己的成功边界上，再测 judge 的排序能力与选择损失。

```text
b_i = min{ δ > 0 : s_i(δ) = 0 }

F_near = { failures with m ≤ 1.35 }
F_gross = { failures with m ≥ 2.5 }

A_band = Pr[ f(τ_S) > f(τ_F) ],  τ_F ∈ F_band

r* = min{ m ∈ M : A(m) ≥ 0.75 }

kept = (acc_near − 1/3) / (acc_gross − 1/3)
```

变量说明：

| 符号 | 含义 |
|------|------|
| s_i(δ) | 示范 i 在推动量 δ 下，模拟器 success check 是否为 1 |
| b_i | 该示范的最小失败推动量，即 boundary |
| m | 边界倍数；M = {0.25, 0.5, 0.75, 1.0, 1.15, 1.35, 1.7, 2.5, 4.0} |
| f(τ) | judge 给轨迹 τ 的分数 |
| A_band | success 分数高于该类 failure 的概率；ties 计 0.5 |
| r* | 平滑后的 A(m) 首次达到 0.75 的最小倍数；未达到记 NR |
| acc | best-of-3 选中唯一 success 的概率；随机为 1/3 |
| kept | near-miss 下仍保留的“超过随机”的优势比例 |

直觉：AUROC 看排序，resolution 看“离边界多近还能工作”，kept 把排序差异翻译成重排决策中的实际损失。公式来自论文 §3、§5；表 1 的 kept 用均值计算。

> 帧与记忆边界说明：本文 judge 输入是**已观测轨迹**的均匀采样帧，基线 8 帧，变体有 1/2/4/16 帧；它不是未来预测帧，也没有动作 chunk 或记忆窗口。若 K 帧均匀采样，首末跨度是 (K−1)×Δt，8 帧为 7Δt；若从当前 t 预测 t+1 至 t+H，终点距当前参考是 H×Δt，但本文没有这种未来预测设置。不能把 8/16 帧写成 8/16 步记忆窗口。

## 3. 带数字走一遍：玩具例子 (Worked Example)

> **以下为假设例子，不是论文实测**，只用于验算 AUROC 与 kept 的关系。

假设某实例的 boundary b = 0.20（归一化推动单位）：

- m = 0.75 → δ = 0.15，模拟器仍判成功；
- m = 1.15 → δ = 0.23，判失败，属于 near-miss；
- m = 2.5 → δ = 0.50，判失败，属于 gross failure。

再假设 judge 给 untouched success 分数 0.90；四个 near failure 分数 0.95、0.85、0.80、0.70；两个 gross failure 分数 0.10、0.20。

验算 AUROC：

- near：success 0.90 高于 0.85、0.80、0.70，不高于 0.95 → 3/4 = 0.75；
- gross：success 0.90 高于 0.10 和 0.20 → 2/2 = 1.00；
- gap = 1.00 − 0.75 = 0.25。

验算 best-of-3：gross 池中 success 0.90 对 0.10、0.20，选对概率 1；near 池按论文规则对所有两两 distractor 子集精确平均：4 个 near failure 共 6 对，success 0.90 只在两个失败分都低于 0.90 时选对（即从 0.85、0.80、0.70 三个分数中任取两个，共 3 对），因此 acc_near = 3/6 = 0.50。

```text
kept = (0.50 − 1/3) / (1.00 − 1/3)
     = (1/6) / (2/3)
     = 1/4 = 25%
```

也就是说，gross 下超过随机的 2/3 优势，在 near 下只剩 1/6，保留 25%，被抹掉 75%。这个例子说明：即使 gross AUROC 完美，near-miss 也可能把重排优势吃掉大半。论文实测的单阶段 suite 抹掉 30–61%，方向一致但数值是真实实验值。

## 4. 工程视角 (Engineering View)

- **离线评测成本**：boundary bisection 每个示范做 6 步二分，再重放 9 个倍数；论文总计 6,637 个 rollout。这个成本适合 benchmark 构建，不适合在线控制回路。
- **judge 调用**：本地 open-weight VLM 每个 rollout 一次前向，读答案 token 概率；若答案 token 概率和低于 20%，停止该 run，防止把非答案 token 当分数。API 模型每个 rollout 一次文本调用并解析；论文没有报告延迟、吞吐或内存数字，不能据此推断实时性。
- **重排部署**：best-of-3 是固定池重排，不是策略从 judge 分数中学习；作者明确说闭环策略训练是未来工作。因此工程上可把它当作“test-time verifier 的离线验收”，不能直接当作 RL 训练稳定性证明。
- **边界构建依赖**：必须有可执行的成功谓词和可重放模拟器；真实机器人上要先求 boundary，论文未做。重放也非精确：Spatial/Goal 的 reset 会重采样 fixture 位置，最大 2.6 cm；修订版因此引入 corrected labels。
- **帧预算 trade-off**：8 帧到 16 帧在 Long 六任务 pilot 上 AUROC 变化最多 +0.097，所有 VLM 仍接近 chance；论文只存了最多 16 帧，不能外推更大帧预算。它没有“记忆窗口”超参。

## 5. 数据与评测 (Data & Eval)

### 5.1 预训练与模型来源（逐模型归属）

| Judge/模型 | 类型与输入 | 读出方式 | 训练/微调 | 数据开放范围（论文可见） | 记忆机制 |
|------------|------------|----------|-----------|--------------------------|----------|
| RoboReward-8B（as released / our prompt） | 已发布 reward model；8 帧 + task | 离散 progress score | 论文评测 released 版本；our prompt 只换提示 | 已发布 reward model；训练数据未在本文展开 | 无显式记忆；固定帧集合 |
| TOPReward | 已发布 reward model；主 backbone；8 帧 + task | 读 yes 概率 | 评测 released | 训练数据未在本文展开 | 无显式记忆 |
| Qwen3-VL-8B | open-weight VLM；8 帧 + task | 强制答案，读 token 概率 | 推理；未微调 | 权重开放；训练数据未披露 | 无显式记忆 |
| Qwen2.5-VL-7B | open-weight VLM；8 帧 + task | 强制答案，读 token 概率 | 推理；另做 LoRA 微调实验 | 权重开放；训练数据未披露 | 无显式记忆 |
| GPT-5.5（graded/binary） | 前沿 API；8 帧 + task | 文本答案解析；无 token 概率 | 推理 | 闭源；训练数据未披露 | 无显式记忆 |
| Claude Opus 5.5（graded/binary） | API；8 帧 + task | 文本答案解析 | 推理 | 闭源；训练数据未披露 | 无显式记忆 |
| Gemini 4 Argon（graded/binary） | API；8 帧 + task | 文本答案解析 | 推理 | 闭源；训练数据未披露 | 无显式记忆 |
| DINOv2 goal-distance | 冻结图像编码器；final frame + goal image | 嵌入空间 goal distance | 无进一步训练 | 预训练编码器；训练数据未披露 | 无；只看 final frame 与 goal |
| SigLIP goal-distance | 冻结图像编码器；final frame + goal image | 嵌入空间 goal distance | 无进一步训练 | 预训练编码器；训练数据未披露 | 无；只看 final frame 与 goal |

论文主结果称测试 13 个 judges（含 prompt/配置变体）；附录另构造 33 个 LIBERO-Spatial ladder 配置，用于检查 near/gross AUROC 的相关性，不作为主结论的独立证据。

### 5.2 仿真评测设置

- **数据**：LIBERO 四个 suite（Spatial、Object、Goal、Long）加 Meta-World；总计 6,637 个 rollout。提交版计数：Spatial 541（55 示范）、Object 510（51）、Goal 321（51）、Long 几何/结构各 930（93）；另有 1,940 个 Long 结构失败、620 个早期 Long、360 个 OpenVLA rollout、Meta-World 485（53）。修订后全任务、corrected labels 的实例数为 171/109/101（Spatial/Object/Goal）。
- **失败构造**：几何失败用 +x 推动；结构失败只在两段式 Long 任务中停止于第一段完成之后；perturbed success 是推了但仍成功，用来检验“位移惩罚”。
- **指标**：near/gross AUROC；resolution r*；best-of-3 的 acc 与 kept；still-successful branch 的 AUROC。主结果用 2000 次 instance bootstrap。
- **人类对照**：4 名独立 rater，71 个实例；在 judge 同款 8 帧、256 px 输入下，人类 near AUROC 为 Spatial 0.85、Object 0.99、Goal 0.98，功能本地 judge 为 0.66/0.64/0.66。Spatial 上两名 rater 都只把 16% 的 near-miss 叫失败，说明部分 near-miss 是阈值边界而非可见失败。
- **OpenVLA 自产失败**：在 LIBERO-Long 跑 360 次，成功 226 次；134 个失败中 88 个可按任务进度分入 near/gross，46 个落在带间或无法放置。功能 judge 对 OpenVLA near-miss 仍差于 gross；例外是 Qwen2.5-VL-7B 认为 OpenVLA near 比作者构造的 near 容易 0.21。
- **Meta-World 复现**：5 个放置任务，485 条轨迹，146 个 near-miss；两个 encoder 的 gap 为 0.13–0.18，95% 区间排除 0；VLM judge 在 Meta-World 的 gross AUROC 仅约 0.51–0.57，说明场景外观影响很大。

### 5.3 真实机器人设置

**没有真实机器人实验**。作者在 Limitations 明确：两个模拟器都基于 MuJoCo，judge 看到的都是渲染图像；OpenVLA 的 rollout 也在仿真中；真实机器人测试是主要开放问题。因此本文不能证明真实机器人上的 near-miss 结论。

## 6. 能力与失败模式 (Capabilities & Failure Modes)

**能做**：构造带模拟器标签的 near-miss/gross/perturbed-success 三类样本；测 near/gross AUROC gap；测 resolution 与 best-of-3 选择损失；比较任务方差与 judge 方差；做人类可见性对照；测试 LoRA 微调是否修复。论文报告：单阶段 suite 的 best-of-3 优势抹掉 30–61%（Table 1：Spatial 抹 46%、Object 61%、Goal 30%；提交版 Spatial 只抹 24%）；修正标签后，单阶段三个 suite 的 gap 中位数为 0.17、0.19、0.06，且 6/6、8/8、6/8 个 judge 的区间高于 0。长程 Long 上，所有 VLM judge 在 near/gross 两带都接近 chance，而两个 encoder 可达 0.929；16 帧仍不救。

**不能做/失败模式**：

- **near-miss 混淆**：Qwen2.5-VL-7B 在 LIBERO-Object 的提交版（submitted tasks and labels）gross AUROC 0.865、near 0.477（低于 chance）；在 all tasks + corrected labels 下为 gross 0.761、near 0.506（Table 28），在 best-of-3 中几乎不保留优势（修正标签下优势被抹掉 99%）。
- **位移惩罚**：在满足 success 的 perturbed success 上，5 个 VLM judge 的 penalty 在 23 个 judge–suite 对中 19 个为正、9 个显著、从不显著为负；修正标签后显著为 8/13，集中在 Spatial/Goal；API 模型仅 1/18。作者强调这不能证明 judge 忽略完成条件，因为“不知道阈值在哪”的 judge 也会随物体接近阈值而降分。
- **阈值步进弱**：Spatial 上 10 个 functional judge 中只有 Qwen3-VL-8B 有显著步进（+0.024）；更大步进被排除到 25–40% 的 success-to-gross 降幅以内。
- **任务主导**：14 个单阶段任务、7 个 judge 中，任务解释 41% 的 near AUROC 方差，judge 只解释 6%；27 任务修正标签后为 43% 与 4%；加入 API 后为 40% 与 5%。同一物体放到 basket 还是 bowl，难度不同。
- **长程结构失败**：VLM judge 在作者构造的两段式 Long 失败上崩溃；但在 OpenVLA 自己造成的 gross 失败上可达 0.79–0.91，说明它对“明显坏掉”仍有能力，对“做对一段后停住/被推偏”不行。
- **微调不迁移**：LoRA Qwen2.5-VL-7B 在训练 suite 的 held-out 任务上把 near AUROC 从 0.563 提到 0.736（binary）或 0.589 到 0.745（calibrated）；但在未见 Object 上只 +0.052（区间含 0）/+0.013，第二 split 未见 Goal 为 −0.05（0/3 seeds 高于 0）。作者预设的“near 增益 > gross 增益”门槛未达成，且微调后对 perturbed success 的惩罚更大。
- **可见性混杂**：把 near/gross 按图像位移匹配后，三个 suite 的 mean gap 从 0.19/0.20/0.11 降到 0.08/0.14/0.03；部分差距来自“看得见多少”，不是纯任务理解。

### 6.1 隐含假设 (Hidden Assumptions)

1. **模拟器 success predicate 是任务完成的真值**；但人类在 Spatial 上只把 16% 的 near-miss 叫失败，说明“模拟器失败”不等于“人类可见失败”。
2. **+x 推动产生的几何失败代表 near-miss 族**；论文换了方向/时机（+y、−x、早/晚 ramp）做敏感性，9/12 个 cell 仍为正 gap，但仍不是所有失败类型。
3. **边界倍数是跨任务可比单位**；作者自己承认它不带来同等可见性，且任务间像素位移不同。
4. **固定池 best-of-3 能代表 reranking 部署**；它不是闭环策略学习，作者明确说用 judge 分数训练 policy 是后续工作。
5. **MuJoCo 渲染图像能外推到真实机器人**；本文没有真实机器人验证，且 RoboReward-8B 在 LIBERO-Spatial near chance，作者怀疑与 real-robot 训练数据域差有关。
6. **replay 与标签足够稳定**；修订说明重置会重采样 fixture、成功读数从 any-step 改为 last-step + 25 idle steps 一致，并报告了标签修正。

## 7. 与相关工作对比 (Comparison)

| 工作 | 负样本来源 | 每实例边界 | still-success 控制 | 预训练 encoder 基线 | best-of-N 成本 | 任务方差 |
|------|------------|------------|-------------------|---------------------|----------------|----------|
| RoboReward (2026) | relabel + clip | 无 | 无 | 无 | 无 | 无 |
| FailBench (2026) | 公共 corpora | 无 | 无 | 无 | 无 | 无（论文 Table 25 归类） |
| Sudhakar et al. (2026) | policy rollouts（仅 RoboCasa 评测由模拟器给标签，part.†） | 无 | 无 | 无 | 无 | 无 |
| 本文 | predicate bisection | 有 | 有 | 有 | 有 | 有 |

这张表按论文 Table 25 的归类压缩；它不是说其他工作没有价值，而是本文把“负样本相对任务边界的距离”和“选择成本”单独显式化。面试 Tip：如果被问 VLM reward model 为什么在 competent policy 上失效，先答“混合失败 AUROC 会掩盖 near-miss 盲区；要用 per-instance success boundary 造 near-miss，并把 best-of-3 的 kept 与位移惩罚一起看”，再补“目前只在仿真验证，真实机器人未测”。

## 8. 精读建议 (Reading Guide)

- **值得精读原文的人**：做 reward model benchmark 的研究者；用 VLM 做 test-time reranking 的 VLA 工程师；需要设计仿真 near-miss 数据集的评测人员。
- **建议章节路径**：先读 §3 的 boundary bisection 与公式 → §4 的 near/gross gap 与人类对照 → §5 的 best-of-3 kept → §6 的位移惩罚、任务方差与微调迁移；§2 相关工作可后读，§8 Limitations 必读。
- **不值得精读的理由**：如果只关心 VLA 网络结构、真实机器人控制频率或闭环 RL 训练，本文不是架构论文，也没有真实机器人结果；读摘要与 §8 即可。

---

[← Back to Theory](./README.md)

关键引用：[论文全文](https://arxiv.org/html/2612.30279)