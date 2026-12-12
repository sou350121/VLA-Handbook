<a id="vla-handbook"></a>
<p align="center"><img src="docs/readme-cover.svg" width="100%" alt="VLA Handbook · 视觉、语言与动作"></p>

<a id="全中文--工程实战导向的-vla-知识库"></a>
<a id="三句话说清楚这个-handbook-的价值"></a>

<a id="快速导航"></a>

# 对准杯子，为什么抓空？

从相机拍到杯子，到夹爪松开，看视觉–语言–动作模型（VLA）怎样把指令变成动作。跟着这次抓取，学会验收示教数据、排查真机故障、设计重试测试。

**[理论地图](theory/README.md)** · **[论文索引](theory/foundation/paper_index.md)** · **[真机部署](deployment/README.md)** · **[评测设计](system-design/evaluation.md)** · **[行业日档](memory/blog/archives/industry-radar/)**

1. **模型输出的是什么？** 沿着[架构总览](theory/vla-core/vla_arch.md)追踪图像和指令，再看[动作表示](theory/diffusion-flow/action_representations.md)如何描述机器人下一步的运动。
2. **示教录像能直接拿来训练吗？** 用[批次验收表](deployment/robot_data_collection_acceptance.md#collection-acceptance-record)核对时间戳、动作坐标系和相机顺序，回放模型实际收到的输入。
3. **夹爪为什么总慢半拍？** 按[真机排查流程](cheat-sheet/failure-modes.md#real-world-diagnosis)分别测量观测、推理、排队和执行的耗时，再对照[多模态同步](deployment/multimodal_data_synchronization.md)检查时钟。
4. **第一次抓空，重试成功怎么算？** 参照[失败恢复评测](system-design/evaluation.md#failure-recovery-evaluation)，用同一批任务分别报告首次成功率和允许重试后的完成率。

<a id="vla-2026"></a>

## 2026 年度发展图

教机器人拿一次杯子，要示范怎么抓。让它连续拿三次，还得让它记住哪次抓空了、哪次真拿到了。**中途让它停两次，它还数得清吗？** 沿橙色编号走到第 7 关，看看研究者怎么测。

<a href="cheat-sheet/timeline.md#cup-evidence">
  <picture>
    <source media="(max-width: 680px)" srcset="assets/vla_2026_cup_mobile.svg">
    <img src="assets/vla_2026_cup.svg" width="100%" alt="一只杯子，八道关。2026 年 VLA 与世界模型研究时间线，从双臂真机示范、视频预测、指令引导，到失败评测、人类视频、触觉、记忆和执行反馈。">
  </picture>
</a>

[八关原文与实验条件](cheat-sheet/timeline.md#cup-evidence) · [手机长图](assets/vla_2026_cup_mobile.svg) · [回看 2021 年以来的关键论文](cheat-sheet/timeline.md#paper-history)

## 近期内容选读

- **[MiDiVLA](theory/foundation/midivla_pretraining_vision_language_action_models_with_multi_dissection.md)** 从没有动作标注的视频中提取预训练用的动作伪标签。读到真机实验时，留意微调还用到了哪些遥操作数据。
- **[机器人数据采集选型](deployment/robot_data_collection_landscape_2026.md)** 比较手持采集、第一视角视频、自动真机采集和触觉数据。沿[研究目录](deployment/robot_data_collection_research_catalog_2026.md)查原文，再用[验收与有效成本](deployment/robot_data_collection_acceptance.md)估算实际可用的数据量。
- **[PhysCanvas](theory/tactile/physical_canvas_a_vision_tactile_world_model_for_robot_polic_dissection.md)** 把相机画面、触觉图像和任务状态放在同一张“画布”上。对照 [VLA-Touch](theory/tactile/vla_touch_dual_level_tactile_feedback_2025.md) 和 [N0-VTLA](theory/tactile/n0_vtla_latent_tactile_tokens_2026.md)，看触觉反馈如何进入动作决策。

<a id="先看这几篇30-分钟内建立正确框架"></a>

## 从架构读到实现

先读[架构总览](theory/vla-core/vla_arch.md)，沿 RT-1、RT-2、OpenVLA 到 π0 看视觉、语言与动作头怎么衔接。再按你想弄清的问题选一条路线。

- **动作怎么生成**　用[动作生成三范式](theory/diffusion-flow/action_representations.md)比较离散 token、扩散和流匹配，再到 [π0 的 Flow Matching](theory/diffusion-flow/pi0_flow_matching.md) 看速度场怎样生成一段动作。
- **代码怎么读**　对照 [Spirit-v1.5](theory/vla-core/spirit_v1_5_dissection.md) 跟踪张量形状，沿 [UnifoLM-VLA-0](theory/vla-core/unifolm_vla_0_unitree_2026.md) 查训练入口和配置。
- **基线怎么选**　从[研究主线](theory/vla-core/vla_research_mainline.md)看 ACT 和 Diffusion Policy 的作用，再读 [DreamZero](theory/world-model/world_action_models_are_zero_shot_policies_dissection.md) 的零样本迁移实验，核对各自的训练数据和任务条件。

<a id="和这些方式相比"></a>
<a id="-社区实战笔记--论文不会告诉你的事"></a>

## 社区实战笔记

- [中文社区 · 小红书](deployment/community_field_notes_xiaohongshu.md)有训练参数、标定失误、硬件选型案例和术语对照。
- [英文社区 · Hugging Face、厂商博客与 LeRobot Discord](deployment/community_field_notes_english.md)收录训练配方、推理延迟和真机部署记录。
- [GitHub Issues](deployment/community_field_notes_github.md)按仓库整理 GPU 兼容性、显存、微调和训练不收敛等问题。复用解决办法前，先对照原帖中的硬件和软件版本。

## 2026 前沿深度解析（专题选读）

[HexaShell](theory/frontier/hexashell_a_thin_harness_for_exploring_the_limits_of_vlm_age_dissection.md) 探索视觉语言模型编写代码控制机器人的边界，[VLDA](theory/frontier/vision_language_delta_action_learning_compact_deltas_as_acti_dissection.md) 研究怎样用紧凑的状态变化连接观测和动作。按方向查找更多文章，见[完整理论目录](theory/README.md#theory-complete-index)。

<details>
<summary>架构与范式、世界模型、强化学习后训练</summary>

**架构与范式**

- [Figure Helix 0.2](theory/vla-core/figure_helix_02_full_body_autonomy_2026.md) · S1 + S2 双系统人形 VLA
- [SimVLA](theory/vla-core/simvla_simple_vla_baseline_robotic_manipulation_2026.md) · 极简 VLA 基线
- [ABOT-M0](theory/vla-core/abot_m0_action_manifold_learning_vla_foundation_2026.md) · 动作流形学习
- [StarVLA](theory/vla-core/starvla_lego_like_vla_codebase_2026.md) · 模块化架构
- [LingBot](theory/vla-core/lingbot_vla_pragmatic_vla_foundation_model_2026.md) · 语言引导 VLA
- [ViTRA](theory/vla-core/vitra_scalable_vla_pretraining_human_activity_videos_2026.md) · 人类视频预训练

**世界模型**

- [DreamZero](theory/world-model/dreamzero_world_action_models_zero_shot_policies_2026.md) · 零样本迁移
- [AtomVLA](theory/world-model/atomvla_offline_post_training_predictive_latent_world_models_2026.md) · 离线后训练
- [VLAW](theory/world-model/vlaw_iterative_co_improvement_vla_world_model_2026.md) · VLA 与世界模型协同
- [WAM](theory/world-model/wam_three_routes_video_pretraining_vs_vla_2026.md) · 视频预训练路线
- [机器人视频生成综述](theory/world-model/video_generation_models_in_robotics_survey_2026.md) · 视频生成模型在机器人研究中的应用

**强化学习后训练**

- [GigaBrain](theory/world-model/gigabrain_0_5m_star_world_model_based_rl_ramp_2026.md) · 世界模型 RL
- [Evo-RL](theory/rl/evo_rl_open_real_world_rl_recap_pistar06_so101_2026.md) · 真机 RL 闭环

</details>

<details>
<summary>触觉与感知、效率与部署</summary>

**触觉与感知**

- [TAF-VLA](theory/tactile/taf_vla_tactile_force_alignment_2026.md) · 触觉力控对齐
- [TacRefineNet](theory/tactile/tacrefinenet_tactile_only_grasp_refinement_2026.md) · 纯触觉抓取
- [TouchGuide](theory/tactile/touchguide_inference_time_steering_touch_guidance_2026.md) · 推理时触觉引导
- [视觉与触觉联合预训练](theory/tactile/visual_tactile_pretraining_online_multitask_learning_2026.md) · 在线多任务学习

**效率与部署**

- [Shallow-Pi](theory/foundation/shallow_pi_knowledge_distillation_flow_vla_2026.md) · VLA 知识蒸馏
- [QVLA](theory/foundation/qvla_action_centric_quantization_2026.md) · 动作量化
- [RDT2-UMI](theory/foundation/rdt2_umi_zero_shot_cross_embodiment_2026.md) · 跨具身零样本
- [RoboPocket](theory/deployment/robopocket_robot_free_instant_policy_iteration_phone_2026.md) · 手机端策略迭代

</details>

<details>
<summary>训练栈与基础设施、视觉与推理</summary>

**训练栈与基础设施**

- [UnifoLM](theory/vla-core/unifolm_vla_0_unitree_2026.md) · 开源训练栈
- [RynnBrain](theory/vla-core/rynnbrain_open_embodied_foundation_models_2026.md) · 开源基础模型
- [Physical Intelligence Layer](theory/deployment/physical_intelligence_layer_robot_api_2026.md) · PI Robot API
- [NVIDIA Physical AI](theory/deployment/nvidia_physical_ai_autonomous_driving_2026.md) · 物理 AI 与自动驾驶
- [NVIDIA AI 五层架构](theory/deployment/nvidia_ai_5_layer_cake_infrastructure_2026.md) · NVIDIA 基建

**视觉与推理**

- [Thinker-VLM](theory/planning/thinker_vlm_embodied_intelligence_2026.md) · VLM 具身推理
- [WaveFormer](theory/perception/waveformer_wave_equation_vision_2026.md) · 波动方程视觉
- [FAST Foundation Stereo](theory/perception/fast_foundation_stereo_real_time_zero_shot_stereo_matching_2026.md) · 零样本立体匹配
- [GeOPT](theory/world-model/geopt_lifted_geometric_pretraining_physics_simulation_2026.md) · 几何预训练

</details>

## 项目结构

- **模型与实验**　[理论与算法](theory/) · [真机与部署](deployment/) · [系统设计](system-design/README.md) · [评测结果索引](theory/benchmark_tracker.md)
- **硬件与行业**　[机器人与传感器](product/README.md) · [公司档案](companies/README.md) · [行业判断地图](companies/industry_mainline.md) · [行业日档](memory/blog/archives/industry-radar)
- **学习与面试**　[速查表](cheat-sheet/) · [面试题库](question-bank/) · [电子书](book/)
- **研究归档**　[双周报告与反思](reports/biweekly/) · [历史周报](reports/weekly/README.md) · [社区资料](memory/blog/archives/) · [变更记录](CHANGELOG.md)

### 相关专题与历史补录

<details>
<summary>查阅文章改版、重复稿合并和行业事件补录</summary>

- [CFG-Policy](theory/diffusion-flow/cfg_policy_unified_diffusion_policy_learning_framework_via_c_dissection.md) 原稿生成于 2026 年 10 月 15 日，10 月 20 日重新核查后发布。[NativeMEM](theory/planning/nativemem_native_memory_compression_for_long_horizon_robotic_dissection.md) 保留已有发布版。
- [StaMo](theory/frontier/stamo_unsupervised_learning_of_generalizable_robot_motion_fr_dissection.md) 和 [Embodied-R1.5](theory/foundation/embodied_r15_evolving_physical_intelligence_via_embodied_fou_dissection.md) 分别合并了同一论文的重复稿。[GR00T-N1.6](theory/vla-core/gr00t_n1_6.md) 按官方模型卡的固定版本重建，移除了缺乏依据的频率和参数。
- 2026 年 10 月 18 日的[行业日档](memory/blog/archives/industry-radar/2026-10-18.md)与[历史事件补录](memory/blog/archives/industry-radar/backfill-2026-10-18.md)分开存放。引用时请用事件的原始日期。

</details>

<a id="-订阅让新内容主动找到你"></a>

## 研究动态与订阅

[Daily Pulse](PULSE.md) 按方法统计论文数量和变化趋势。[双周报告](reports/biweekly/README.md) 汇集各期研究要点和后续反思。按主题查原始出处和日期，可浏览 [PULSAR 照见](https://sou350121.github.io/pulsar-web/)。

<details>
<summary>查看近 30 天的论文趋势图</summary>

[![各类 VLA 方法的论文数量与变化趋势，统计日期见图内](assets/method-family-trends.svg)](assets/method-family-trends.md)

[查看数据表与统计口径](assets/method-family-trends.md)

</details>

[RSS 订阅](https://sou350121.github.io/pulsar-web/subscribe) · [导入全部订阅源（OPML）](https://sou350121.github.io/pulsar-web/rss/opml.xml) · [阅读器设置指南](docs/SUBSCRIBE.md)

也可以单独订阅 [VLA 新文章](https://sou350121.github.io/pulsar-web/rss/vla-theory.xml)、[VLA 每日信号](https://sou350121.github.io/pulsar-web/rss/vla-daily.xml)、[AI 每日](https://sou350121.github.io/pulsar-web/rss/ai-daily.xml)或[周报与双周报告](https://sou350121.github.io/pulsar-web/rss/weekly.xml)。

<a id="-让-ai-编程助手变成-vla-专家"></a>

## 配套项目

- [Spatial Intelligence Handbook](https://github.com/sou350121/Spatial-Intelligence-Handbook) 侧重三维场景表示、深度估计与跨本体比较，适合配合 3D VLA 文章阅读。
- [Agent Playbook](https://github.com/sou350121/Agent-Playbook) 收录智能体相关实践。[VLA Expert Skill](https://github.com/sou350121/VLA-expert-skill) 提供论文评估与部署指南，支持的编程助手和安装方式见项目说明。

## 内容与来源说明

- 读论文解读时，请区分作者报告、编者推断和已复现实验。复用代码或参数前，先核对版本、运行环境和未验证项。
- 社区记录和公司演示可帮助定位问题。比较结果时，先查原帖或公告，确认机器人、任务、样本量及成功判据是否一致。
- 报告与反思分别归档。文章收录、历史补录和论文首发各有日期，引用时以原始来源为准。

## 贡献

欢迎通过 [GitHub Issues](https://github.com/sou350121/VLA-Handbook/issues) 或 PR 补充论文、真机经验和面试题。请附原始出处，涉及复现时写明环境、操作步骤与观察结果。提交前请阅读[贡献指南](CONTRIBUTING.md)。

## 许可证

本手册采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.zh) 许可。引用请署名 [sou350121, *VLA-Handbook*](https://github.com/sou350121/VLA-Handbook)，并保留[许可链接](LICENSE)。
