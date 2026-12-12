# 关键论文时间线 (Paper Timeline · 2021-2026)

<a id="cup-2026"></a>

## 一只杯子，八道关

**2026 年度图解 · 截至 12 月 12 日**　[直接看第 7 关的计数实验](#cup-clock) · [跳到历年论文](#paper-history)

想象让机器人拿一只橙色杯子。起初，你得教它怎么拿。后来，你还得说清杯柄朝哪边，确认杯壁有没有打滑，最后检查它是否记得上一次到底拿没拿到。

<a href="../assets/vla_2026_cup.svg">
  <picture>
    <source media="(max-width: 680px)" srcset="../assets/vla_2026_cup_mobile.svg">
    <img src="../assets/vla_2026_cup.svg" width="100%" alt="一只杯子，八道关。2026 年 VLA 与世界模型研究时间线，从双臂真机示范、视频预测、指令引导，到失败评测、人类视频、触觉、记忆和执行反馈。">
  </picture>
</a>

[手机长图](../assets/vla_2026_cup_mobile.svg) · [回到手册首页](../README.md#vla-2026)

<a id="cup-evidence"></a>

### 八关怎么读

橙杯是串起八项研究的插画道具，各团队使用的任务和设备不同。日期按 arXiv 首次提交或团队公告排列，箭头表示阅读顺序。下面的数字均来自作者报告。

#### 01 → 02　示范里有什么，视频又能预测什么？

**01.26 · [LingBot-VLA](https://arxiv.org/abs/2601.18692)**　团队用约 2 万小时真机数据训练基础策略，覆盖 9 种双臂配置。如果你只想教一台机械臂拿杯子，不能拿整个训练集的规模倒推单个任务需要多少示范。[手册解读](../theory/vla-core/lingbot_vla_pragmatic_vla_foundation_model_2026.md)

**02.17 · [DreamZero](https://arxiv.org/abs/2602.15922)**　这项世界动作模型（WAM）工作让模型同时预测未来画面和动作。如果模型画出了杯子被举起的画面，实际执行的动作也能把它举起来吗？[手册解读](../theory/world-model/world_action_models_are_zero_shot_policies_dissection.md)

#### 03 → 04　先说清怎么放，再看错在哪一步

**04.16 · [π0.7](https://www.pi.website/blog/pi07)**　把“摆好杯子”换成“杯柄朝右”，再给出中间目标图，说明你想要的状态。这个例子演示了如何给策略补充条件。团队报告中的提示还包括回合信息，换一种提示也可能改变结果。[技术报告](https://www.pi.website/download/pi07.pdf) · [手册解读](../theory/vla-core/pi0_7_steerable_compositional_generalization_2026.md)

**06.07 · [SO-101 真机评测](https://arxiv.org/abs/2606.08881)**　在四项操作任务上比较 π0.5、SmolVLA、Wall-X 和 ACT。选错杯子与选对却没抓稳都算失败，改进方向却不同。研究者区分语义与执行失误，还记录失败后的恢复情况。[怎么记录首次成功和重试](../system-design/evaluation.md#failure-recovery-evaluation)

#### 05 → 06　借人的眼睛学动作，用指尖检查接触

**08.03 · [Ego2Robot](https://arxiv.org/abs/2608.02580)**　团队把第一视角视频中的动作映射到机器人，合成机械臂画面，再筛选质量，报告了覆盖 15 种机器人形态的 18,561 小时合成数据。第 1 关统计的是真机采集时间，两者不能相加当作实机训练时长。[数采验收表](../deployment/robot_data_collection_acceptance.md#collection-acceptance-record)

**10.20 · [PhysCanvas](https://arxiv.org/abs/2610.28613)**　把多视角画面、光学触觉、标记点位移和任务状态放进一张“画布”，再用世界模型评估策略。杯壁被夹爪挡住时，触觉补充了接触线索。要检验模型预测是否可靠，还得对照真实执行结果。[手册解读](../theory/tactile/physical_canvas_a_vision_tactile_world_model_for_robot_polic_dissection.md)

<a id="cup-clock"></a>

#### 07 → 08　停了几秒，算做完了几步？

**11.10 · [记忆模型的计数实验](https://arxiv.org/abs/2611.14488)**　研究者在 RoboMME 的 PickXtimes **仿真任务**中，让同一个 FrameSamp-Modul 策略经历不同的暂停条件。三组结果来自相同的 50 个测试回合。

| 测试条件 | 成功回合 |
|---|---:|
| 正常执行 | 47 / 50 |
| 中途暂停两次，每次 5 秒 | 16 / 50 |
| 保留暂停，让记忆模块看不到暂停片段 | 45 / 50 |

第三行最值得看。机器人同样停了两次，改变的是记忆接收的内容。这说明在这个设置中，模型可能把经过的时间误当成完成的工作量。换模型、换任务，仍需重新测量。[原论文表 6](https://arxiv.org/html/2611.14488v1) · [手册解读](../theory/vla-core/is_your_robots_memory_just_a_clock_temporal_shortcuts_in_mem_dissection.md)

**12.01 · [InSync](https://arxiv.org/abs/2612.04415)**　如果杯子仍然在桌上，规划器却发出“倒水”，问题出在计划没有跟上执行结果。InSync 在训练时用状态验证器评估每一轮计划，检查下一条指令有没有考虑上一轮的实际结果。推理时不需要这个训练验证器。论文报告的是具身基准结果，不能据此估计厨房真机的成功率。

**把八关串起来试一遍**　让同一台机器人做三次取放，保持目标和初始摆位一致，一组正常执行，另一组在两次取放之间分别暂停。记录它在哪一步停下、实际完成几次、下一条指令是什么。这是供读者设计对照的例子，和上表的论文实验分开看。

[回到橙杯路线图](#cup-2026) · [更多真机失败复盘](../deployment/community_field_notes_xiaohongshu.md#xhs-replay) · [阅读 12 月 10 日的 MiDiVLA 视频预训练解读](../theory/foundation/midivla_pretraining_vision_language_action_models_with_multi_dissection.md)

---

<a id="paper-history"></a>

## 🏛️ 1. 基础期 · 2021-2023：VLA 范式的前身

| 时间 | 论文/项目 | 机构 | 唯一重要的一件事 |
|:---:|------|------|------------------|
| **2021.01** | **CLIP** | OpenAI | 图文对齐——几乎所有 VLA 的视觉编码器起点 |
| **2022.04** | **Flamingo** | DeepMind | 视觉 × 语言融合范式（Perceiver Resampler + Gated Cross-Attention） |
| **2022.05** | **Gato** | DeepMind | "Generalist Agent"——Transformer 统一 text / image / action token |
| **2022.12** | **RT-1** | Google | 工业级标杆——TokenLearner + Transformer + 大规模真机 |
| **2023.03** | **ACT** | Stanford | 动作分块（action chunking）的开山 · ALOHA 标配 |
| **2023.03** | **PaLM-E** | Google | 多模态 LLM 吃机器人 state 做控制 |
| **2023.07** | **RT-2** | Google | **VLA 范式确立**——co-fine-tuning 让 VLM 的语义能迁到控制 |
| **2023.10** | **Octo** | Berkeley | Diffusion Policy 通用策略开源 |
| **2023.12** | **Diffusion Policy** | Columbia | 扩散生成动作的奠基工作（Cheng Chi 等） |

## 🔧 2. 扩张期 · 2024：开源 VLA 爆发

| 时间 | 论文/项目 | 机构 | 唯一重要的一件事 |
|:---:|------|------|------------------|
| **2024.06** | **OpenVLA** | Stanford | **开源 SOTA 第 1 代**——Llama 2 7B + SigLIP · LoRA 微调 · 社区标杆 |
| **2024.07** | **RDT** | 清华 | 1B 参数 diffusion transformer · 双臂操作 |
| **2024.10** | **π0** | Physical Intelligence | Flow Matching 动作头 + PaliGemma 3B · 开启高频控制路线 |
| **2024.12** | **RT-H** | Google | 动作层次化（language motion 中间层） |
| **2024.12** | **WALL-OSS** | X-Square | 双分支（Flow + FAST）+ CoT 推理 · [官方页](https://x2robot.com/en/research/68bc2cde8497d7f238dde690) |

## 🚀 3. 加速期 · 2025 H1：VLA 工程化

| 时间 | 论文/项目 | 机构 | 唯一重要的一件事 |
|:---:|------|------|------------------|
| **2025.01** | **FAST** | PI | 动作 tokenization 新方案（频域） |
| **2025.02** | **VLA-Touch** | — | 双层触觉反馈 |
| **2025.02** | **ICLR Scaling Law** (Oral) | — | 📎 [data-scaling-laws](https://data-scaling-laws.github.io/) · **多样性 > 数量**的实证 |
| **2025.03** | **OmniVTLA** | — | 视觉-触觉-语言-动作统一 |
| **2025.03** | **RoboEngine** | — | **+210%** ROI 的背景替换增强 · [arXiv:2503.18738](https://arxiv.org/abs/2503.18738) |
| **2025.04** | **π0.5** | PI | **Open-world Generalization** · 分层推理（高层规划 + 底层控制统一） |
| **2025.04** | **OpenVLA-OFT** | — | Online Fine-Tuning |
| **2025.05** | **SmolVLA** | HuggingFace | 小尺寸（450M）开源 VLA · 消费级 GPU 可跑 |
| **2025.06** | **RSS'25 RoboMIND 2.0** | — | **310K 轨迹** · 含 5K 失败案例 · 739 任务 |
| **2025.07** | **FAVLA** | — | Force-Adaptive Fast-Slow VLA · 接触操作 80.8% |

## 🔬 4. 深化期 · 2025 H2：从"跑通"到"可信"

| 时间 | 论文/项目 | 机构 | 唯一重要的一件事 |
|:---:|------|------|------------------|
| **2025.09** | **AgiBot World 2026** | OpenDriveLab | **1M+ 轨迹 · 2976 hrs** · 最大多模态 · IROS'25 Best Paper 提名（⚠️ CC BY-NC-SA 禁商用）|
| **2025.10** | **LIBERO-PRO** | — | 📎 [arXiv:2510.03827](https://arxiv.org/abs/2510.03827) · **LIBERO 90%→0.0%** 记忆化实证 |
| **2025.10** | **LIBERO-Plus** | — | 📎 [arXiv:2510.13626](https://arxiv.org/abs/2510.13626) · 扰动鲁棒性 |
| **2025.11** | **π0.6 / π*0.6** | PI | **RL (RECAP) + 5B backbone** · Advantage Conditioned Policy · 迭代成功率爬升 |
| **2025.11** | **VGA** | — | Vision-Geometry-Action · 挑战 VLM backbone |
| **2025.12** | **WVA** | — | **World-Value-Action** · 价值函数隐式规划 · 真机 75.6%（75.6% on dual-arm Piper） |

## 🌌 5. 前沿期 · 2026 Q1-Q2：新范式涌现

| 时间 | 论文/项目 | 机构 | 唯一重要的一件事 |
|:---:|------|------|------------------|
| **2026.01** | **[LingBot-VLA](https://arxiv.org/abs/2601.18692)** | Robbyant | 约 2 万小时真机预训练，覆盖 9 种双臂配置 · [手册解读](../theory/vla-core/lingbot_vla_pragmatic_vla_foundation_model_2026.md) |
| **2026.02** | **LIBERO-X** | — | 📎 [arXiv:2602.06556](https://arxiv.org/abs/2602.06556) · 更多扰动维度 |
| **2026.02** | **[DreamZero](https://arxiv.org/abs/2602.15922)** | NVIDIA 等 | 联合预测视频与动作 · [手册解读](../theory/world-model/world_action_models_are_zero_shot_policies_dissection.md) |
| **2026.02** | **EgoScale** | NVIDIA GEAR | 📎 [arXiv:2602.16710](https://arxiv.org/abs/2602.16710) · **20,854 hrs 人类视频** log-linear scaling (R²=0.9983) · 22-DoF 手 **+54%** |
| **2026.02** | **OXE-AugE** | — | **4.4M 轨迹** · OXE 3x 增强（CC BY 4.0 商用安全） |
| **2026.03** | **[GR00T N1.7](https://investor.nvidia.com/news/press-release-details/2026/NVIDIA-and-Global-Robotics-Leaders-Take-Physical-AI-to-the-Real-World/)** | NVIDIA | 3 月 16 日公告披露早期访问及灵巧操作能力 · [手册解读](../theory/vla-core/groot_n1_7_nvidia_open_foundation_model_2026.md) |
| **2026.03** | **Spark 2.0** | World Labs | 3DGS web renderer 具身表征 |
| **2026.03** | **Latent Space Survey** | — | 潜空间作为具身基础模型的统一接口 |
| **2026.04** | **VLOA** | — | Embodied World Model 3D 点云轨迹 |
| **2026.04** | **HAMLET** | CMU | **历史感知 VLA**——解决即时映射缺陷 |
| **2026.04** | **HazardArena** | — | VLA 语义安全评估 · 填补执行成功率以外的维度 |
| **2026.04** | **π0.7** | PI | **Steerable + Compositional Generalization** · 5B 主体 + 14B BAGEL 世界模型旁路 · KI + FAST + RECAP strategy-metadata 蒸馏 · [深度](../theory/vla-core/pi0_7_steerable_compositional_generalization_2026.md) |
| **2026.04** | **DockAnywhere** | — | 移动操作数据增强（TAMP + 3D 点云编辑 · 0.02s/样本） |
| **2026.04** | **Danfei Xu 访谈**（To Summon a Sensorimotor Ghost） | GT / NVIDIA | **"人类数据 = 伪装的机器人数据"** · 非语言 System 2 · [深度](../theory/foundation/human_data_sensorimotor_ghost_danfei_xu_interview_2026.md) |
| **2026.06** | **[SO-101 真机评测](https://arxiv.org/abs/2606.08881)** | Yi Yu、Xinchuan Qiu | 把任务失败按语义、执行与恢复拆开记录 |

## 🧭 6. 2026 下半年选读

| 时间 | 工作 | 读论文时追问什么 |
|:---:|---|---|
| **2026.08** | [Ego2Robot](https://arxiv.org/abs/2608.02580) | 从人手视频转出的动作，目标机器人能否实际执行？ |
| **2026.10** | [PhysCanvas](https://arxiv.org/abs/2610.28613) | 模拟接触的预测能否对上真机结果？ |
| **2026.11** | [Is Your Robot’s Memory Just a Clock?](https://arxiv.org/abs/2611.14488) | 计数策略能否区分等待和工作？[对照数据](#cup-clock) |
| **2026.12** | [InSync](https://arxiv.org/abs/2612.04415) | 规划器能否根据执行结果修改下一步？ |
| **2026.12** | [MiDiVLA](https://arxiv.org/abs/2612.16918) | 互联网视频提供哪些动作伪标签，微调时还用了什么真机数据？ |

## 📜 综述（值得一读）

- **2025.01**: *Vision-Language-Action Models for Robotics: A Review Towards Real-World Applications* (IEEE Access)
- **2025.05**: *Vision-Language-Action Models: Concepts, Progress, Applications and Challenges*
- **2026.03**: *Latent Space Survey* — 前沿潜空间统一接口

---

## 🎯 学习路径建议（三条路线）

### A. 入门 → 工程落地
1. **CLIP → RT-1 → RT-2**（VLA 范式起源）
2. **OpenVLA**（开源代码必读）
3. **ACT / Diffusion Policy**（小规模能跑通）
4. **π0.5 / π0.6**（当前生产路线）

### B. 研究 → 跟踪前沿
1. **π 系列**（π0 → π0.5 → π0.6 → π0.7）
2. **EgoScale + Danfei Xu 系列**（人类数据路线）
3. **WVA / LIBERO-PRO**（架构 × benchmark 双线演进）
4. **HAMLET**（历史感知突破 = 即时映射的第一次认真反驳）

### C. 基础模型 × 跨形态
1. **GR00T-N1.7**（NVIDIA 路线）
2. **OXE + OXE-AugE**（数据基础）
3. **LingBot-VLA**（20K 小时真机路线）
4. **Pi 的跨形态 + 人类迁移**（["Emergence of Human to Robot Transfer"](https://faculty.cc.gatech.edu/~danfei/)）

## 📈 VLA 演进的 3 个关键转折点

1. **2023 RT-2**：VLA 范式确立（VLM + 动作）
2. **2024 π0**：Flow Matching 高频控制路线（脑子慢手快矛盾的第一个答案）
3. **2026 EgoScale**：人类视频 scaling law 实证（数据源从"遥操作"扩到"人类自然行为"）

---

[← Back to Cheat Sheet](./README.md)
