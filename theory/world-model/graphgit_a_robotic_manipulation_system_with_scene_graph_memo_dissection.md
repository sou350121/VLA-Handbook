# GraphGit：用场景图提交日志做可核验世界模型的操作系统 (GraphGit: A Robotic Manipulation System with Scene-Graph Memory and Checkable World Modeling)

> ⚙️ 本文由 Moltbot 自动生成 | 2026-12-10
>
> **论文**: GraphGit: A Robotic Manipulation System with Scene-Graph Memory and Checkable World Modeling
> **链接**: https://arxiv.org/abs/2612.13192
> **核心定位**: 把机器人记忆写成 append-only 的 4D scene graph 提交日志，让 world model 预测“下一组带作者标签的 signed facts”，并用同一组 facts 做精确完成检查，而不是训练单独的 verifier。

> 来源说明：本文依据 arXiv:2612.13192v1 全文（HTML 版，标注 08 Dec 2026）整理。候选摘要片段在 “ne” 处截断，来源记录未标记官方 PDF 与元数据摘要冲突；本文不使用截断摘要补写正文主张。论文未给出代码仓库链接，本文也不引用额外 URL。

## ⚡ 快速判断（30 秒读完这段就够了）

| 维度 | 判断 |
|------|------|
| 核心结论 | 用“场景图变更日志”同时承担记忆、下一子目标预测和完成检查；在 RoboMME 七个非视频任务上，GraphGit 七任务均值 66.5%，高于无记忆 π0.5 的 23.0% 和 MemER† 的 51.3% |
| 适合精读 | 做长时程操作记忆、scene graph、VLA 外部记忆、可核验 world model 的研究者；重点看 §II-A 至 §II-C、Table I、§IV-B |
| 可以跳过 | 只关心端到端 VLA 预训练、视频生成 world model、或需要开源代码直接复现的读者，这篇距离中等 |
| 落地可行性 | 中：表示与检查接口清晰，但主仿真实验依赖 privileged graph updates，真实机器人只测了 3 个任务、样本较小 |
| 主要风险 | 感知前端是瓶颈；论文未摄入 demonstration videos，9 个视频型 RoboMME 任务未评测；代码/数据开放范围未说明 |

💡 **X-Ray 开场**

想象机器人往不透明箱子里放方块：放完第二块后，相机画面和放完第一块时几乎一样，但“已经放了几块”只存在于历史里。GraphGit 的答案是：不要只存当前画面，也不要用自由文本记忆，而是把每次场景变化写成带作者标签的 signed fact 提交记录。对 VLA 研究者来说，这意味着记忆不只是“给策略看的上下文”，还可以直接变成可检查的子目标和完成判据。

📍 **研究全景时间线**

```
2025  π0 / π0.5：强低层 VLA 技能，但依赖较短观测窗
2025  LLaDA：双向 masked-diffusion LM，为集合式 diff 解码提供骨干
2026  RoboMME：把“记忆”做成机器人策略基准
2026  GraphGit：把场景图提交日志同时用于记忆、预测、检查  ← 本文
```

## 1. 核心架构/方法总览

### 1.1 系统对比概览

GraphGit 不是单一端到端网络，而是“外部记忆 + 任务条件 world model + 确定性 grounding + 精确检查 + 现成 executor”的系统。各模块的模型归属、数据来源和记忆机制必须分开看。

| 模块/模型 | 输入 | 输出/时序 | 训练与数据归属 | 记忆机制 |
|---|---|---|---|---|
| 4D scene graph 与 commit log（GraphGit，确定性组件） | 观测、图更新、事件 | `G_t=(V_t,E_t)`、append-only `H_t`；每个 decision 更新 | 主仿真用 simulator state 的 privileged graph updates；另有 camera-only RGB-D 前端消融 | 不覆盖旧状态；边关闭不删除；每 10 次 commit 缓存 snapshot，作者声称使 checkout/diff/log 为常数时间 |
| World model（LLaDA 8B + LoRA） | 序列化 prompt `x_t`：任务、节点、active relations、最近 12 条 diffs/events、计数器/flag、DONE | 预测 signed fact set `Δ̂_t` 与 horizon `τ̂_t`；推理 0.35–0.55 s/decision | 在 15,718 个 decision points 上训练 3 epochs，lr `10^-4`；LoRA rank 32、scaling 64，83.9M 参数 | 读取历史 prompt 做“下一变更”预测；不是 future RGB/video 预测器 |
| 确定性 renderer / grounding | `Δ̂_t`、任务 `ℓ`、目标节点位置 `μ_v` | 文本子目标 `g_t`，含 `<y,x>` 图像位置 | 无训练；lexicon 拟合 demonstration templates | 无独立记忆；依赖当前图与投影 |
| 完成检查器 | `Δ̂_robot`、`F(G_t)`、`F(G_t_last)` | DONE / stall 记录 | 无学习式 verifier；精确集合比较 | 把已完成 diff 追加到 DONE，并移动 `t_last` |
| 仿真 executor：GroundSG | 子目标 `g_t`、front/wrist RGB `o_t`、joint state `q_t` | action chunk `[s_t, s_t+20)`，执行前 16 个 control steps | 论文称其为随 RoboMME 发布的 π0.5 checkpoint，已微调为跟随含图像位置的子目标；GraphGit 仿真中冻结使用 | executor 本身不携带 GraphGit 记忆；记忆在外部 |
| 真实 executor：π0.5 + LoRA | 同一子目标与观测 | 同一动作 chunk 形式 | 每个任务在 teleoperated demonstrations 上 LoRA 微调 10k steps；baseline 用同样 demonstrations、仅任务指令 | 同上，记忆外置 |
| 感知前端 | 相机/仿真状态 | 图更新 | 主仿真：privileged simulator state；消融：camera-only RGB-D + identifier-free masks；学习式 RGB-D U-Net segmenter | 图更新质量决定系统上限；不是 world model 的一部分 |

> 数据开放范围：论文使用 RoboMME 官方 test episodes 0–49 与 Piper X 真实 demonstrations；但来源未说明 GraphGit 代码或数据是否释放，不能推断开源。

### 1.2 关键机制

- **只追加、不覆盖**：`G_t` 仍表示当前场景，但每条变化以 typed commit 写入 `H_t`；关系边用 validity interval 关闭，不删除。这样“当前状态”和“变化历史”同时存在。
- **作者标签**：commit 的 diff 分为 `robot` 与 `env`。涉及 gripper 或最近四次 decision 内被持有的物体，标为 robot-authored；其余（高亮、人物换箱等）标为 env。这个标签是后续“机器人自己移动的”与“人移动的”区分基础。
- **瞬态事件显式记录**：按钮帽下压超过 4 mm 记一次 press；highlight disk 距物体 2.5 cm 内记 highlight；方块接近目标记 visit；物体离开场景记 removal。计数器与 `was_highlighted` 写入节点属性。
- **事实集 `F(G)` 只取特定关系**：active `held_by`、`on`、`in`，每个物体只保留最具体的支撑关系；位置与 `near` 不进入 `F(G)`。事件作为 event facts 进入；若窗口内没有 robot-authored 状态变化，则加入 motion facts，保证 target 非空。
- **world model 条件于任务与历史，而不是候选动作**：它预测“任务下一步需要发生的变更”，输出形式与记忆记录相同，因此可检查。
- **集合式 diff 用 masked diffusion 解码**：`Δ*` 是无序集合，LLaDA 的双向 masked-diffusion 比从左到右解码更合适；推理用 16 步 low-confidence remasking。
- **grounding 是确定性的**：lexicon 把任务与 diff 映射成子目标模板，相机投影把目标节点投到 front camera 的 256×256 图像，坐标取整并转成 GroundSG 需要的 row-first `<y,x>`。
- **检查不是 learned verifier**：预测的 robot facts 与后续 commit 做精确集合比较；第二项要求“此前未成立”，防止把早已成立的事实重复记为完成。

⚡ **Eureka Moment**：把“记忆、下一子目标、完成检查”压成同一种 typed signed fact，因此检查可以退化为集合比较，而不需要再训练一个 verifier。

### 1.3 信息流/架构图

```
任务 ℓ，观测 o_t（front/wrist RGB），joint q_t
        │
        ├─> 场景图更新 ──> commit c_k=(t_k, Δ_k) ──> G_t, H_t（append-only）
        │                                      │
        │                                      ├─> serializer x_t
        │                                      │   任务 + 节点 + active relations
        │                                      │   + 最近 12 条 diffs/events
        │                                      │   + 最近 12 条已发 subgoal + DONE
        │                                      │
        │                                      └─> world model（LLaDA 8B+LoRA）
        │                                           -> Δ̂_t（signed facts）+ τ̂_t
        │                                                │
        │                                                ├─> lexicon + 投影 -> g_t
        │                                                │
        │                                                └─> checker Eq.6 <- 后续 commits
        │
        └─> executor（仿真：GroundSG；真实：π0.5+LoRA）
             -> action chunk [s_t, s_t+20)，执行前 16 个 control steps
```

**先区分已观测历史帧与未来预测帧**：GraphGit 的“历史”是已发生的图 commit、事件、active relations 与 DONE；它的“未来”是下一组 signed facts 与 horizon，不是未来 RGB 帧或视频 chunk。论文没有 future frame prediction 分支，因此不能把 action chunk 的 20 步或 decision interval 的 16 步当作历史上下文窗口或记忆窗口。

## 2. 数学核心

📌 **Napkin Formula**：

```
记忆 = 追加式场景图提交日志；预测 = 下一组带作者标签的 signed facts；检查 = 同一组 facts 的精确集合比较。
```

先看场景图与提交日志：

```
G_t = (V_t, E_t)
v = (id_v, c_v, a_v, μ_v, Σ_v, s_v)
s_v ∈ {active, occluded, missing, removed}
e = (u --r--> w, [t_s, t_e)),  r ∈ {on, in, near, held_by}
```

```
H_t = (c_1, ..., c_k_t)
c_k = (t_k, Δ_k)
Δ_k = Δ_k^robot ∪ Δ_k^env
```

- `id_v`：持久、不复用的节点 id。
- `a_v`：颜色等属性；`μ_v, Σ_v`：Gaussian 位置均值与协方差。
- `s_v`：track state；`[t_s,t_e)`：关系有效期，关系终止时关闭而非删除。
- `Δ_k`：signed facts，可新增/关闭边、新增/移除节点、更新属性；robot/env 作者标签按 gripper 与最近四次 decision 的持有关系判定。
- snapshot 每 10 次 commit 缓存一次，作者声称使 `checkout`、`diff`、`log` 为常数时间。

训练标签来自 demonstration 的子目标区间 `(t0,t1]`：

```
Δ* = {+f : f ∈ F(G_t1) ∖ F(G_t0)}
   ∪ {-f : f ∈ F(G_t0) ∖ F(G_t1)}
   ∪ E_(t0,t1]
τ* = min(t_c - t, 16)   # 单位：decisions
```

- `F(G)`：active `held_by`、`on`、`in`，每个物体保留最具体支撑；位置与 `near` 排除。
- `E_(t0,t1]`：窗口内记录的 pressed、removed、highlighted、visit 等 event facts。
- `t_c`：该 segment 的所有 facts 首次全部成立的 decision；否则取 `t1`。
- `τ*` 是 world model 的预测 horizon，最多 16 个 decisions；它不是 action chunk 长度。

world model 用 LLaDA 8B + LoRA，只在 answer tokens 上训练：

```
L(θ) = -E[ (1/γ) Σ_{i∈M_γ} log p_θ(z*_{t,i} | x_t, z~_γ) ]
γ ~ U(0,1)
```

- `M_γ`：以概率 `γ` 独立 mask 的 answer positions；prompt 不被 mask。
- `z~_γ`：被 mask 的 answer；推理用 16 步 low-confidence remasking。
- exact match：解析后的 signed、author-tagged fact set 与 label set 完全相等；horizon 单独评分。
- 序列化有 canonical order：robot facts 在前，再按 relation type、addition 先于 deletion、argument names 排序；例如 `+held_by cube_1 gripper ; -on cube_1 table @2`，env facts 带 `env` 前缀，无 robot facts 的变化写成 `wait`。

grounding 用相机投影：

```
λ [x, y, 1]^T = K [R | t] [μ_v^T, 1]^T
g_t = R_lex(ℓ, Δ̂_t, <y, x>)
```

- `K`、`[R|t]`、`λ`：内参、world-to-camera、深度。
- 像素在 256×256 图像中取整，并 swap 成 row-first `<y,x>`；目标离开图像时丢弃 location clause。
- 给定 true diff，renderer 在 98.8% validation decisions 上复现 reference subgoal；median reprojection error 1.0–2.4 pixels，落在训练 GroundSG 用的 ±8 pixel noise 内。

完成检查：

```
Δ̂_robot ⊆ F(G_t)  ∧  Δ̂_robot ⊄ F(G_t_last)
```

- `t_last`：上一次 DONE 更新的 decision。
- `Δ̂_robot`：预测中的 robot facts。
- 删除事实在边关闭时成立；事件事实必须在 `(t_last, t]` 内被记录。
- 检查覆盖自 `t_last` 以来最多四次预测；BinFill 把同色方块视为可互换。
- env fact 不能提前命名对象，因此用同 sign、同 relation 的 logged event 确认，或在最近两次 decision 的 horizon 都耗尽时过期；纯 `wait` 在过期时完成。
- 每次完成追加到 DONE，并把 `t_last` 移到 `t`，因此同一事件不能支撑两条 DONE。若同一 diff 反复预测而 DONE 不前进，日志就指出 executor 未完成的变更。

**直觉**：第一项说“已经达成”，第二项说“此前尚未达成”。缺第二项会把早已成立的事实误判为本次新完成；这也是检查接口比“看当前图”更强的地方。

## 3. 带数字走一遍：玩具例子

> 以下数值均为假设，仅用于验算 Eq.6 与 horizon 单位，不代表论文实验设置。

**A. 检查接口验算**

```
假设 t_last=10：
F(G_10) = {on(cube1, table), in(cube2, boxA)}
预测 Δ̂_robot = {-on(cube1, table), +held_by(cube1, gripper)}

在 t=11：
- on 边被关闭 => -on 按论文文字语义成立
- held_by 边打开 => +held_by 成立
第一项：Δ̂_robot ⊆ F(G_11) 成立
第二项：Δ̂_robot ⊄ F(G_10) 成立，因为 t=10 时 held_by 未出现、on 未关闭
=> DONE 追加，t_last=11

若 t=12 重复同一预测：
+held_by 已在 F(G_11) 中，第二项失败；
同一变更不会被重复记 DONE。
```

这里的“集合写法”是按论文的文字语义理解的：删除事实看边是否关闭，事件事实看是否在区间内记录；不是把负事实直接塞进 active fact set。验算说明第二项不是装饰，它防止重复计数。

**B. horizon 与 action chunk 不是一回事**

```
decision 间隔 = 16 control steps
若 t_c = t+3：τ* = 3 decisions = 48 control steps
若 t_c = t+20：τ* = min(20,16) = 16 decisions = 256 control steps
```

这是 world model 的预测 horizon，不是 executor 的 action chunk。executor 输出 `[s_t, s_t+20)`，只执行前 16 个 control steps；不能把 20 或 16 写成所有实验共有的记忆窗口。

**C. 历史帧跨度与未来终点距离（仅单位自检）**

```
假设 Δt=0.1s，且不是论文设置：
K=5 个均匀历史帧：首末跨度 = (5-1)×0.1 = 0.4s
从当前参考 t 预测 t+1..t+H，H=4：终点距当前参考 = 4×0.1 = 0.4s
```

两者都是时间量，数值相同但语义不同：一个是已观测历史跨度，一个是未来预测终点距离。不能把连续未来 chunk 的预测区间直接当作历史上下文或记忆窗口。

## 4. 工程视角

| 项 | 论文数值/约束 | 工程含义 |
|---|---|---|
| decision 节奏 | 每 16 个 low-level control steps 一次 decision，`s_t=16t` | 控制层比决策层快；不要把 decision 间隔当成记忆窗口 |
| action chunk | `[s_t, s_t+20)`，执行前 16 个 control steps | executor 有 20 步预测、16 步执行；与 world model horizon 不同 |
| world model 延迟 | 0.35–0.55 s/decision，GPU 与 π0.5 共享 | 论文未给 control frequency，不能直接换算成 Hz 或实时性结论 |
| prompt 历史 | 最近 12 条 diffs/events、最近 12 条已发 subgoal、计数器/flag | “full-history”是相对 snapshot prompt 的消融，不是无限长上下文；底层 commit log 才是完整历史 |
| snapshot | 每 10 次 commit 缓存 | 作者声称 checkout/diff/log 常数时间；属于系统实现主张 |
| 投影误差 | median 1.0–2.4 px，训练噪声 ±8 px；256×256 | renderer 可直接驱动 frozen GroundSG；真实机器人标定 4.3 mm RMS |
| 训练成本 | world model 15,718 decision points ×3 epochs；instruction variants 15.5k、1.7 h、1 H100 | 不是从零预训练；主要是 LoRA 适配 |
| 真实 executor | 每任务 LoRA 10k steps on teleoperated demos | 每个任务单独微调；baseline 同数据、仅任务指令 |

工程 trade-off 很清楚：typed facts 让检查精确、日志可查询，但表示能力集中在 `held_by/on/in` 与四类事件上；外观细节、连续几何和 `near` 关系不进入 `F(G)`，节点位置仍用于投影。感知前端一旦出现 identity switch，后续图更新和检查都会受牵连。作者也承认主仿真用 privileged graph updates，真实系统受感知上限约束。

## 5. 数据与评测

### 5.1 预训练/训练设置

- GraphGit 没有报告端到端预训练；它复用 LLaDA 8B 与 π0.5/GroundSG 检查点，只训练 world model 的 LoRA 适配器、instruction-prediction 变体，以及真实机器人上的 π0.5 LoRA。
- 仿真 executor：GroundSG，论文称其为随 RoboMME 发布的 π0.5 checkpoint，已微调为跟随含图像位置的子目标；GraphGit 在仿真中冻结使用。
- 真实 executor：π0.5 在每个任务上用 teleoperated demonstrations LoRA 微调 10k steps；baseline 用同样 demonstrations，仅给任务指令。

### 5.2 仿真评测

设置：RoboMME 七个非视频任务，BinFill、PickXtimes、SwingXtimes、StopCube 用于 counting，ButtonUnmask、ButtonUnmaskSwap 用于 permanence，PickHighlight 用于 reference。每个任务跑官方 test episodes 0–49，1300-step limit，三个 model seeds 7、13、42，共 150 runs/task；validation split 只用 seed 7 跑一次。主结果使用 simulator state 的 privileged graph updates；observable view 下容器内物体保留最后可见位置，节点按首次出现命名，避免 simulator ID 泄露任务角色。

| 方法 | 记忆/执行器 | 七任务均值 | 95% CI | 备注 |
|---|---|---:|---|---|
| π0.5, no memory | 无记忆 π0.5 | 23.0 | 20.5–25.6 | Val 20.3 |
| GroundSG + QwenVL† | RoboMME 报告 | 29.3 | – | † 非本文实测 |
| FrameSamp + Modul† | RoboMME 报告 | 46.7 | – | † 非本文实测 |
| MemER† | RoboMME 报告 | 51.3 | – | † 非本文实测 |
| GraphGit | 冻结 GroundSG，privileged graph updates | 66.5 | 63.7–69.5 | Val 60.9 |
| Oracle-subgoal reference | 同一 executor，oracle 子目标 | 80.5 | 78.0–82.8 | 不是基线，是参考上界 |

任务层面，收益集中在“下一步依赖过去”的地方：BinFill 82.7% 对 28.7%，ButtonUnmask 80.7% 对 27.3%。但 StopCube 只有 10.0%，与 π0.5 的 9.3% 接近；SwingX 72.7%，远低于 oracle 的 99.3%。这说明系统并非全面解决七类任务。

历史消融：同一 backbone、executor 和数据下，full-history prompt 64.7% 对 snapshot 33.0%，discordant pairs 381 对 49；validation 60.9% 对 30.0%；只限制到 observable view 仍有 58.2% 对 33.0%；去掉图后降到 10.3%，低于无记忆 π0.5，因为子目标失去图像位置。离线 2,703 个 validation decisions 上，history 把 template-and-node accuracy 从 79.3% 提到 90.8%，提升 11.5 点，95% interval 9.4–13.6。diff 预测的 exact match 为 92.9%，fact F1 94.4%；在 subgoal switch 处复制上一标签只有 11.0%。instruction 变体 64.7% 与 diff 变体 66.5% 的闭环差异不显著（p=0.27），但 diff 变体让每个子目标可检查。

检查与感知消融：world model 观看 2,513 个 held-out demonstration replay decisions，DONE 条目与离线标签一致率 97.5%，在线预测 exact 90.5%。stall 定义为最后 10 个 decisions 反复预测同一 diff 而 DONE 不变；stall 占 GraphGit 闭环失败的 29.2%，且日志能指出未完成的 transition。把 privileged updater 换成 camera-only RGB-D 前端，使用 identifier-free renderer masks 时 validation success 为 51.7%；换学习式 RGB-D U-Net segmenter 后降到 46.9%，下降 4.9 点，95% CI `-9.1` 到 `-0.9`，p=0.027；前端实体召回 84.4%、关系召回 89.7%、event F1 0.912，主要损失来自 2,536 个 decisions 中的 32 次 identity switch。注意：51.7% 是 camera-only 前端的验证成功率，不是 privileged GraphGit 的 60.9%。

### 5.3 真实机器人设置

Piper X 固定 RealSense D435i scene camera，标定 4.3 mm RMS，另有 wrist fisheye。BinFill 成功条件是恰好 `n∈{1,2,3}` 个目标颜色方块进入不透明箱，且没有其他方块；ButtonUnmask 成功是机器人抬起三只杯子中藏有目标方块的那一只；UndoMine 中机器人把 X 放入一个箱子，人把 Y 放入另一个，并在半数 trials 中交换箱子，成功要求只取回 X。Paired trials 共享 layout、color、count，方法交替先跑；统计用 Wilson intervals 与 exact McNemar。

| 任务 | 技能 | π0.5 | GraphGit | GraphGit 95% CI | p |
|---|---|---:|---:|---|---:|
| BinFill | Counting | 8/20 | 17/20 | 64–95 | 0.035 |
| ButtonUnmask | Permanence | 6/18 | 17/18 | 74–99 | 0.001 |
| UndoMine | Authorship, swap | 5/12 | 11/12 | 65–99 | 0.031 |

BinFill 中 GraphGit 没有放多，18 次自行停止；baseline 有 9 次 overfill，尤其请求单块时。ButtonUnmask 中 baseline 只抬中间杯子，GraphGit 把隐藏方块保持附着在其杯子上。UndoMine 中机器人放 X 记为 robot author，人的放置与换箱记为 env change；GraphGit 在 11/12 trials 返回 X 且没有拿错块，baseline 只有 5/12，且在 6 个 swap trials 中有 5 次返回了人的块。GraphGit 的失败 trial 日志均显示子目标正确，失败来自低层执行。

## 6. 能力与失败模式

**能做什么**

- 不透明容器计数：靠 commit log 数已放入的方块，而不是靠当前画面。
- 物体永久性：隐藏方块在图中保持身份与附着关系，杯子换位后仍可追踪。
- 机器人/人 authorship：robot facts 与 env facts 分开，换箱后仍能只取回机器人放的块。
- stall 定位：反复预测同一 diff 而 DONE 不前进时，日志指出 executor 未完成的变更。
- 历史价值可量化：full-history prompt 明显优于 snapshot；离线决策准确率也提升，不只是 rollout 稳定性。

**不能做什么/边界**

- StopCube 几乎没提升（10.0% 对 9.3%），SwingX 仍远低于 oracle；说明并非所有长时程任务都被这套 fact 接口覆盖。
- 主仿真用 privileged graph updates；真实系统受感知限制。学习式 segmenter 使 validation 从 51.7% 降到 46.9%，identity switch 是主要损失。
- 论文明确说 GraphGit 还不摄入 demonstration videos，因此 9 个以视频呈现任务的 RoboMME 任务未评测；结果只覆盖 7 个非视频任务。
- `F(G)` 只覆盖 active `held_by/on/in` 与四类事件，位置和 `near` 不进入 world model/检查的事实词汇表；需要连续几何或 `near` 关系的任务，这套接口表达力有限。节点位置 `μ_v` 仍用于投影，不能说“连续量都不在表示里”。
- robot/env 作者判定用 gripper 与最近四次 decision 的持有关系，是启发式；复杂多主体场景下可能误归属。
- 真实机器人只有 3 个任务、样本 12–20 个 paired trials，Wilson interval 较宽；不能外推到更多机器人、更多任务域。
- 论文未给出代码仓库；不能假设可直接复现。

### 6.1 隐含假设

1. 场景变化可以离散成 typed facts，且物体身份在遮挡/换位后仍能保持；identity switch 会直接破坏后续检查。
2. robot 与 environment 的因果作者可由 gripper/held_by 启发式分开；人机交替操作时这个假设未必总成立。
3. 图更新足够及时，事件阈值（4 mm、2.5 cm）可靠；否则 DONE 会在错误时间触发。
4. demonstration 可按“参考子目标变化”切成 `(t0,t1]`，并从中提取净 signed diff；子目标分段质量影响 world model 标签。
5. frozen GroundSG 能跟随带图像位置的文本子目标；真实 π0.5 经 LoRA 后也能跟随同类子目标。
6. 精确集合比较足以判断完成；env facts 可由同 sign/relation 事件确认或 horizon 过期处理。
7. 主仿真 privileged graph updates 的结论可部分迁移到相机前端；论文用 camera-only 消融支持这一点，但学习式 segmenter 仍有明显下降。

## 7. 与相关工作对比

| 方向 | 代表思路 | 记忆/子目标形式 | 检查方式 | 与 GraphGit 的差异 |
|---|---|---|---|---|
| 分层 VLA/agent | 语言子任务给低层策略 | 自由语言、keyframe 或 latent | 通常无显式检查，或靠另一模型 | GraphGit 用 typed facts，子目标与记忆同构 |
| 记忆增强策略 | 检索 keyframes、时空视觉记忆 | 视觉/特征检索 | 无精确完成判据 | GraphGit 保留 author-tagged 变更历史，不只存外观 |
| World action models | 预测未来帧、视频、点轨迹或视觉 delta | 图像/视频/轨迹 | 常需 learned verifier 或不检查 | GraphGit 不预测 future RGB，而预测下一组 signed facts |
| 机器人 scene graph | 3D/4D scene graph、change-aware graph memory、provenance log | 图结构状态 | 多用于感知/规划 | GraphGit 把 versioned provenance 同时作为记忆、预测、检查的共同表示；作者声称这是首个以 4D scene graph 表示世界的操作 world model |

**面试 Tip**：被问 GraphGit 的核心，不要只说“场景图记忆”；要答“它把记忆、子目标、完成检查统一成带作者标签的 signed fact，所以检查是精确集合比较而不是 learned verifier”。同时主动交代：主仿真用 privileged graph updates，真实机器人只有 3 个任务，视频型 RoboMME 任务未测。

## 8. 精读建议

- **值得精读原文的人**：做长时程操作记忆/外部记忆的 VLA 研究者；做 scene graph 与 world model 可核验接口的研究者；要评估“把记忆外置到图结构”在真实机器人上可行性的系统工程师。
- **建议章节路径**：先读 §II-A 至 §II-C，抓住 `G_t/H_t/F(G)/Eq.6`；再看 Table I、Table II 和 §IV-B 的感知消融；最后读 §VI 局限。Related Work 可在熟悉背景后跳读。
- **不值得精读的理由**：如果你只关心端到端 VLA 架构、大规模视频预训练或视频生成 world model，这篇的重点不在那些方向；如果你需要开源代码和完整视频任务复现，当前来源也没有给出这些条件。

---

[← Back to Theory](./README.md)

**关键引用链接**：论文 https://arxiv.org/abs/2612.13192