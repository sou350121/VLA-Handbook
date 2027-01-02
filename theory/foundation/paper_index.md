# VLA 论文索引 (Paper Index)

> **快速查找**: 多维度索引系统，帮助快速定位相关论文
> **最后更新**: 2026-02-11

---

## 📋 使用指南

> **Industry Note**: Jim Fan 2025 年度复盘（硬件可靠性 / 评测可复现 / VLM→VLA 路线反思）见 [`./frontier/jim_fan_2025_robotics_lessons.md`](../frontier/jim_fan_2025_robotics_lessons.md)
> **Industry Note**: NVIDIA AI 五层蛋糕（Energy / Chips / Infrastructure / Models / Applications）见 [`./frontier/nvidia_ai_5_layer_cake_infrastructure_2026.md`](../deployment/nvidia_ai_5_layer_cake_infrastructure_2026.md)

| 查找方式 | 跳转链接 |
|:---|:---|
| 按技术分类 | [技术分类索引](#技术分类索引) |
| 按公司/机构 | [公司分类索引](#公司分类索引) |
| 按时间线 | [时间线索引](#时间线索引) |
| 完整综述 | [literature_review.md](./literature_review.md) |

---

## 🎯 快速索引表

### 按技术分类索引

| 技术类别 | 论文 | 链接 |
|:---|:---|:---|
| **Diffusion** | Diffusion Policy | [详细](#diffusion-policy) |
| | RDT-1B | [详细](#rdt) |
| | RDT2 | [深度解读](rdt2_umi_zero_shot_cross_embodiment_2026.md) |
| | DKT Perception | [深度解析](../perception/dkt_transparency_perception.md) |
| **Tactile / Visuotactile** 🆕 | VT Pretraining + Online Multitask (SciRobotics 2026) | [深度解析](../tactile/visual_tactile_pretraining_online_multitask_learning_2026.md) |
|  | GenForce (Nat Commun 2026) | [深度笔记](../tactile/genforce_tactile_force_transfer_2026.md) |
|  | TaF-VLA (Tactile-Force Alignment) | [深度解读](../tactile/taf_vla_tactile_force_alignment_2026.md) |
|  | TacRefineNet (Tactile-Only Grasp Refinement) | [深度笔记](../tactile/tacrefinenet_tactile_only_grasp_refinement_2026.md) |
|  | TouchGuide (Inference-Time Steering) | [深度解读](../tactile/touchguide_inference_time_steering_touch_guidance_2026.md) |
| **Physics-Inspired Vision** 🆕 | WaveFormer (Wave Equation) | [深度解读](../perception/waveformer_wave_equation_vision_2026.md) |
| **3D Reconstruction / View Synthesis** 🆕 | Zero-1-to-3 | [深度解读](../perception/zero_1_to_3_zero_shot_one_image_to_3d_object_2023.md) |
| **Evaluation / World Model** 🆕 | WorldEval | [深度解读](../world-model/worldeval_world_model_policy_evaluator_2025.md) |
|  | ENACT | [深度解读](../planning/enact_embodied_cognition_world_modeling_egocentric_interaction_2025.md) |
|  | DreamZero (WAM) | [深度解析](../world-model/dreamzero_world_action_models_zero_shot_policies_2026.md) |
|  | AtomVLA (Offline Post-training) | [深度解读](../world-model/atomvla_offline_post_training_predictive_latent_world_models_2026.md) |
| **Embodied Task Planning / Video Reasoning** 🆕 | Thinker | [深度解读](../planning/thinker_vlm_embodied_intelligence_2026.md) |
|  | RynnBrain | [深度笔记](../vla-core/rynnbrain_open_embodied_foundation_models_2026.md) |
|  | VITRA | [深度解读](../vla-core/vitra_scalable_vla_pretraining_human_activity_videos_2026.md) |
| **Generative Science / Biomolecular Structure** 🆕 | IntelliFold 2 | [深度解读](../frontier/intellifold_2_surpassing_alphafold3_structural_consistency_2026.md) |
| **Quantization / Compression** 🆕 | QVLA | [深度解读](qvla_action_centric_quantization_2026.md) |
| **Graph ML / GNN 基线** 🆕 | Classic GNNs are Strong Baselines | [深度解读](../frontier/classic_gnns_strong_baselines_node_classification_2024.md) |
| **Multimodal Fusion** 🆕 | Policy Consensus (Multi-Modal Manipulation) | [深度解读](../tactile/policy_consensus_multimodal_manipulation_2025.md) |
| **Embodied Data / Policy Iteration** 🆕 | RoboPocket | [深度解读](../deployment/robopocket_robot_free_instant_policy_iteration_phone_2026.md) |
| **Flow Matching** | π0 | [深度解析](../diffusion-flow/pi0_flow_matching.md) |
| | π0.5 | [深度解析](../vla-core/pi0_5_dissection.md) |
| | π0.6 | [深度解析](../vla-core/pi0_6_dissection.md) |
| | LingBot-VLA | [深度解析](../vla-core/lingbot_vla_pragmatic_vla_foundation_model_2026.md) |
| | Shallow-π | [深度解读](shallow_pi_knowledge_distillation_flow_vla_2026.md) |
| **Tokenization** | RT-2 | [深度解析](#rt-2) |
| | OpenVLA | [深度解析](#openvla) |
| | FAST | [详细](#fast) |
| **RL 训练** | GR-RL | [深度解析](../rl/gr_rl_dissection.md) |
| | π*0.6 Recap | [深度解析](../vla-core/pi0_6_dissection.md#recap) |
| | RLinf（VLA+RL Infra） | [工具解读](../rl/rlinf_vla_rl_training.md) |
| **Online RL / Replay** 🆕 | U2O RL (Unsupervised-to-Online) | [深度解读](../rl/unsupervised_to_online_reinforcement_learning_u2o_2024.md) |
|  | PGR (Prioritized Generative Replay) | [深度解读](../rl/prioritized_generative_replay_pgr_2025.md) |
| **架构创新** | WALL-OSS | [深度解析](../vla-core/wall_oss.md) |
| | Galaxea G0 | [详细](#galaxea-g0) |
| **训练技术** | Knowledge Insulation | [摘要](#knowledge-insulation) |
| **Latent Action** | UniVLA | [详细](#univla) |
| | EvoVLA | [详细](#evovla) |
| | MemoryVLA | [详细](#memoryvla) |
| **VLM × 推理/表征** 🆕 | Embodied CoT (ECoT) | [深度解读](../planning/embodied_chain_of_thought_robotic_control_2024.md) |
|  | PR2L (Promptable Representations) | [深度解读](../planning/vlm_promptable_representations_for_rl_pr2l_2025.md) |
| **Reasoning / Test-time Scaling** 🆕 | DAC-RL (Divide-and-Conquer) | [深度解读](../planning/dac_rl_divide_conquer_reasoning_2026.md) |
|  | TinyLoRA (13 params) | [深度解读](../planning/tiny_lora_13_params_reasoning_2026.md) |
| **NeurIPS 2025** 🆕 | Artificial Hivemind | [详细](./neurips_2025_insights.md#1-artificial-hivemind-语言模型的同质化问题) |
| | Gated Attention | [详细](./neurips_2025_insights.md#2-gated-attention-门控注意力机制) |
| | 1000 Layer Networks | [详细](./neurips_2025_insights.md#3-1000-layer-networks-深层自监督-rl) |
| | Diffusion Generalization | [详细](./neurips_2025_insights.md#4-diffusion-models-的泛化机制) |
| | Superposition Scaling | [详细](./neurips_2025_insights.md#5-superposition-表示叠加与神经缩放) |
| | RL Reasoning Limits | [详细](./neurips_2025_insights.md#6-rlvr-的局限性rl-真的能扩展推理能力吗) |

### 按公司分类索引

| 公司/机构 | 论文 | 链接 |
|:---|:---|:---|
| **Google DeepMind** | RT-2 | [深度解析](#rt-2) |
| | RT-1 | [详细](#rt-1) |
| **Physical Intelligence** | π0 | [深度解析](../diffusion-flow/pi0_flow_matching.md) |
| | π0.5 | [深度解析](../vla-core/pi0_5_dissection.md) |
| | π0.6 | [深度解析](../vla-core/pi0_6_dissection.md) |
| | FAST | [详细](#fast) |
| | Knowledge Insulation | [摘要](#knowledge-insulation) |
| **ByteDance Seed** | GR-RL | [深度解析](../rl/gr_rl_dissection.md) |
| | RDT-1B | [详细](#rdt) |
| **NVIDIA** 🆕 | DreamZero (WAM) | [深度解析](../world-model/dreamzero_world_action_models_zero_shot_policies_2026.md) |
| **RDT Team / 清华大学 MARS Lab** 🆕 | RDT2 | [深度解读](rdt2_umi_zero_shot_cross_embodiment_2026.md) |
| **Stanford** | OpenVLA | [深度解析](#openvla) |
| | ACT | [详细](#act) |
| **X² (自变量)** | WALL-OSS | [深度解析](../vla-core/wall_oss.md) |
| **Galaxea AI** | G0 | [详细](#galaxea-g0) |
| **Robbyant Team** 🆕 | LingBot-VLA | [深度解析](../vla-core/lingbot_vla_pragmatic_vla_foundation_model_2026.md) |
| **优必选（UBTECH Robotics）** 🆕 | Thinker | [深度解读](../planning/thinker_vlm_embodied_intelligence_2026.md) |
| **阿里达摩院（DAMO Academy）** 🆕 | RynnBrain | [深度笔记](../vla-core/rynnbrain_open_embodied_foundation_models_2026.md) |
| **Xiaomi Robotics** 🆕 | TacRefineNet | [深度笔记](../tactile/tacrefinenet_tactile_only_grasp_refinement_2026.md) |
| **IntelliGen-AI** 🆕 | IntelliFold 2 | [深度解读](../frontier/intellifold_2_surpassing_alphafold3_structural_consistency_2026.md) |
| **Samsung Research** 🆕 | Shallow-π | [深度解读](shallow_pi_knowledge_distillation_flow_vla_2026.md) |
| **UCLA / Microsoft** 🆕 | DAC-RL | [深度解读](../planning/dac_rl_divide_conquer_reasoning_2026.md) |
| **Microsoft Research Asia** 🆕 | VITRA | [深度解读](../vla-core/vitra_scalable_vla_pretraining_human_activity_videos_2026.md) |
| **北航 / 香港理工大学** 🆕 | Classic GNNs are Strong Baselines | [深度解读](../frontier/classic_gnns_strong_baselines_node_classification_2024.md) |
| **Columbia** | Diffusion Policy | [详细](#diffusion-policy) |
| | Zero-1-to-3 | [深度解读](../perception/zero_1_to_3_zero_shot_one_image_to_3d_object_2023.md) |
| **WorldEval Team** 🆕 | WorldEval | [深度解读](../world-model/worldeval_world_model_policy_evaluator_2025.md) |
| **SJTU AutoLab / Anyverse / CAS / Ant Group** 🆕 | QVLA | [深度解读](qvla_action_centric_quantization_2026.md) |
| **Meta FAIR** 🆕 | TinyLoRA | [深度解读](../planning/tiny_lora_13_params_reasoning_2026.md) |
| **UIUC / Harvard / MIT / Columbia** 🆕 | WaveFormer | [深度解读](../perception/waveformer_wave_equation_vision_2026.md) |
| **UIUC / Harvard / MIT / Columbia** 🆕 | Policy Consensus | [深度解读](../tactile/policy_consensus_multimodal_manipulation_2025.md) |
| **上海交大 / Xense Robotics / 中山大学 / Oxford / UCSD** 🆕 | TouchGuide | [深度解读](../tactile/touchguide_inference_time_steering_touch_guidance_2026.md) |
| **浙江大学** 🆕 | DKT Perception | [深度解析](../perception/dkt_transparency_perception.md) |
| | VT Pretraining + Online Multitask (SciRobotics 2026) | [深度解析](../tactile/visual_tactile_pretraining_online_multitask_learning_2026.md) |
| **华盛顿大学** 🆕 | Artificial Hivemind | [详细](./neurips_2025_insights.md#1-artificial-hivemind-语言模型的同质化问题) |
| **阿里千问** 🆕 | Gated Attention | [详细](./neurips_2025_insights.md#2-gated-attention-门控注意力机制) |
| **普林斯顿** 🆕 | 1000 Layer Networks | [详细](./neurips_2025_insights.md#3-1000-layer-networks-深层自监督-rl) |
| **巴黎 PSL** 🆕 | Diffusion Generalization | [详细](./neurips_2025_insights.md#4-diffusion-models-的泛化机制) |
| **MIT** 🆕 | Superposition Scaling | [详细](./neurips_2025_insights.md#5-superposition-表示叠加与神经缩放) |
| **清华大学** 🆕 | RL Reasoning Limits | [详细](./neurips_2025_insights.md#6-rlvr-的局限性rl-真的能扩展推理能力吗) |

### 按时间线索引

| 年份 | 论文 | 链接 |
|:---|:---|:---|
| **2023** | Diffusion Policy | [详细](#diffusion-policy) |
| | RT-2 | [深度解析](#rt-2) |
| | ACT | [详细](#act) |
| | Zero-1-to-3 | [深度解读](../perception/zero_1_to_3_zero_shot_one_image_to_3d_object_2023.md) |
| **2024** | OpenVLA | [深度解析](#openvla) |
| | π0 | [深度解析](../diffusion-flow/pi0_flow_matching.md) |
| | RDT-1B | [详细](#rdt) |
| | DKT Perception | [深度解析](../perception/dkt_transparency_perception.md) |
| | Galaxea G0 | [详细](#galaxea-g0) |
| | Knowledge Insulation | [摘要](#knowledge-insulation) |
| | Classic GNNs are Strong Baselines | [深度解读](../frontier/classic_gnns_strong_baselines_node_classification_2024.md) |
| | UniVLA | [详细](#univla) |
| | Embodied CoT (ECoT) | [深度解读](../planning/embodied_chain_of_thought_robotic_control_2024.md) |
| | PR2L (Promptable Reps for RL) | [深度解读](../planning/vlm_promptable_representations_for_rl_pr2l_2025.md) |
| | U2O RL (Unsupervised-to-Online) | [深度解读](../rl/unsupervised_to_online_reinforcement_learning_u2o_2024.md) |
| **2025** | π0.5 | [深度解析](../vla-core/pi0_5_dissection.md) |
| | VITRA | [深度解读](../vla-core/vitra_scalable_vla_pretraining_human_activity_videos_2026.md) |
| | π0.6 | [深度解析](../vla-core/pi0_6_dissection.md) |
| | FAST | [详细](#fast) |
| | GR-RL | [深度解析](../rl/gr_rl_dissection.md) |
| | WALL-OSS | [深度解析](../vla-core/wall_oss.md) |
| | EvoVLA | [详细](#evovla) |
| | MemoryVLA | [详细](#memoryvla) |
| | TTF-VLA | [详细](#ttf-vla) |
| | OmniVLA | [详细](#omnivla) |
| | MergeVLA | [详细](#mergevla) |
| | PGR (Prioritized Generative Replay) | [深度解读](../rl/prioritized_generative_replay_pgr_2025.md) |
| | Policy Consensus (Multi-Modal Manipulation) | [深度解读](../tactile/policy_consensus_multimodal_manipulation_2025.md) |
| | WorldEval | [深度解读](../world-model/worldeval_world_model_policy_evaluator_2025.md) |
| | **NeurIPS 2025 Best Papers** 🆕 | [专题解读](./neurips_2025_insights.md) |
| **2026** 🆕 | LingBot-VLA | [深度解析](../vla-core/lingbot_vla_pragmatic_vla_foundation_model_2026.md) |
| | DreamZero (WAM) | [深度解析](../world-model/dreamzero_world_action_models_zero_shot_policies_2026.md) |
| | RDT2 (UMI Zero-shot) | [深度解读](rdt2_umi_zero_shot_cross_embodiment_2026.md) |
| | Shallow-π (Distillation) | [深度解读](shallow_pi_knowledge_distillation_flow_vla_2026.md) |
| | DAC-RL (Divide-and-Conquer) | [深度解读](../planning/dac_rl_divide_conquer_reasoning_2026.md) |
| | TinyLoRA (13 params) | [深度解读](../planning/tiny_lora_13_params_reasoning_2026.md) |
| | Thinker (Embodied Planning VLM) | [深度解读](../planning/thinker_vlm_embodied_intelligence_2026.md) |
| | RynnBrain (Embodied Foundation Model) | [深度笔记](../vla-core/rynnbrain_open_embodied_foundation_models_2026.md) |
| | TacRefineNet (Tactile-Only Grasp Refinement) | [深度笔记](../tactile/tacrefinenet_tactile_only_grasp_refinement_2026.md) |
| | AtomVLA (Offline Post-training) | [深度解读](../world-model/atomvla_offline_post_training_predictive_latent_world_models_2026.md) |
| | RoboPocket (Instant Policy Iteration) | [深度解读](../deployment/robopocket_robot_free_instant_policy_iteration_phone_2026.md) |
| | IntelliFold 2 (Generative Science) | [深度解读](../frontier/intellifold_2_surpassing_alphafold3_structural_consistency_2026.md) |
| | QVLA (Quantization) | [深度解读](qvla_action_centric_quantization_2026.md) |
| | TaF-VLA (Tactile-Force Alignment) | [深度解读](../tactile/taf_vla_tactile_force_alignment_2026.md) |
| | TouchGuide (Inference-Time Steering) | [深度解读](../tactile/touchguide_inference_time_steering_touch_guidance_2026.md) |
| | VT Pretraining + Online Multitask (SciRobotics 2026) | [深度解析](../tactile/visual_tactile_pretraining_online_multitask_learning_2026.md) |
| | Video Generation Models in Robotics (Survey) | [前沿笔记](../world-model/video_generation_models_in_robotics_survey_2026.md) |
| | WaveFormer (Wave Equation) | [深度解读](../perception/waveformer_wave_equation_vision_2026.md) |

---

## 🔍 详细分类索引

### 技术分类索引

#### 0. 图学习基线与评测 (Graph ML Baselines)

- **Classic GNNs are Strong Baselines** (NeurIPS 2024)
  - 主题: 经典 GNN 基线再评估、超参敏感性、评测公平性
  - [深度解读](../frontier/classic_gnns_strong_baselines_node_classification_2024.md)

#### 0.1 3D 重建与新视角合成 (3D Reconstruction / View Synthesis)

- **Zero-1-to-3** (arXiv 2023)
  - 主题: 单图像新视角合成 + 3D 重建先验
  - [深度解读](../perception/zero_1_to_3_zero_shot_one_image_to_3d_object_2023.md)

#### 0.2 评测与世界模型 (Evaluation / World Model)

- **WorldEval** (arXiv 2025)
  - 主题: 世界模型评估机器人策略、生成式 rollout
  - [深度解读](../world-model/worldeval_world_model_policy_evaluator_2025.md)

- **ENACT** (arXiv 2025 / ICLR 2026)
  - 主题: 用 egocentric interaction world modeling 测 VLM 是否具备具身认知、action-effect reasoning 与长时程 memory
  - [深度解读](../planning/enact_embodied_cognition_world_modeling_egocentric_interaction_2025.md)

- **2025 BEHAVIOR Challenge 冠军方案** (arXiv 2025)
  - 主题: benchmark 驱动的 system recipe；在 Pi0.5 上加入 correlated noise、System 2 stage tracking、action compression 与 correction rules
  - [深度解读](../planning/behavior_challenge_2025_first_place_solution_task_adaptation_vla_2025.md)

- **IS-Bench** (arXiv 2025 / AAAI 2026)
  - 主题: 交互式 embodied safety benchmark；测风险识别与 risk mitigation 是否在正确时机发生，而不是只看终局是否安全
  - [深度解读](../planning/is_bench_interactive_safety_vlm_embodied_agents_household_tasks_2025.md)

- **DreamZero** (2026)
  - 主题: World Action Model (WAM)，联合预测视频 + 动作，基于 video diffusion 的零样本策略
  - [深度解析](../world-model/dreamzero_world_action_models_zero_shot_policies_2026.md)

- **AtomVLA** (arXiv 2026)
  - 主题: 原子子任务分解 + predictive latent world model + offline GRPO；把 VLA 后训练从真机试错推进到离线 latent evaluator
  - [深度解读](../world-model/atomvla_offline_post_training_predictive_latent_world_models_2026.md)

#### 0.25 数据采集与即时策略迭代 (Data Collection / Instant Policy Iteration)

- **RoboPocket** (arXiv 2026)
  - 主题: 用手机 AR 直接可视化策略意图，在没有真实机器人在场的情况下做 DAgger-like corrective data collection 与分钟级在线微调
  - [深度解读](../deployment/robopocket_robot_free_instant_policy_iteration_phone_2026.md)

#### 0.3 量化与模型压缩 (Quantization / Compression)

- **QVLA** (arXiv 2026)
  - 主题: 动作空间敏感量化、通道级比特分配与剪枝一体化
  - [深度解读](qvla_action_centric_quantization_2026.md)

#### 0.4 具身任务规划与 Ego-view 视频理解 (Embodied Task Planning / Ego-view Video)

- **RynnBrain** (Release 2026)
  - 主题: 物理现实锚定的具身基础模型（定位/指向/轨迹/规划统一输出）+ RynnBrain-Bench（Object/Spatial/Grounding/Pointing）
  - [深度笔记](../vla-core/rynnbrain_open_embodied_foundation_models_2026.md)

- **Thinker** (arXiv 2026)
  - 主题: 具身 VLM 任务规划、第一视角空间理解、视频末帧关键帧增强（keyframe + video）
  - [深度解读](../planning/thinker_vlm_embodied_intelligence_2026.md)

- **VITRA** (arXiv 2025)
  - 主题: 无标注人类手部 egocentric 视频 → VLA 同构 episode（指令 + 3D 手部运动 + 相机运动），可扩展预训练
  - [深度解读](../vla-core/vitra_scalable_vla_pretraining_human_activity_videos_2026.md)

#### 0.5 生成式科学智能与生物结构预测 (Generative Science / Biomolecular Structure)

- **IntelliFold 2** (Release Note 2026)
  - 主题: Ab-Ag / Protein-Ligand 共折叠；latent space scaling、随机原子化（stochastic atomization）、（Pro）PPO 稳采样与难例损失加权
  - [深度解读](../frontier/intellifold_2_surpassing_alphafold3_structural_consistency_2026.md)

#### 1. 动作生成策略

##### Diffusion 系列
- **Diffusion Policy** (2023)
  - 技术: DDPM, U-Net/DiT
  - 动作空间: 连续
  - [详细内容](./literature_review.md#1-diffusion-policy)

- **RDT-1B** (2024)
  - 技术: DiT, 十亿参数
  - 动作空间: 连续
  - [详细内容](../vla-core/rdt.md)

- **RDT2** (2026)
  - 技术: Residual VQ + Flow Matching + 单步蒸馏
  - 动作空间: 连续
  - [深度解读](rdt2_umi_zero_shot_cross_embodiment_2026.md)

##### Flow Matching 系列
- **π0** (2024)
  - 技术: Flow Matching, ODE Solver
  - 动作空间: 连续
  - [深度解析](../diffusion-flow/pi0_flow_matching.md) | [代码解析](../vla-core/pi0_code_analysis.md)

- **π0.5** (2025)
  - 技术: Flow Matching + 隐式推理
  - 动作空间: 连续
  - [深度解析](../vla-core/pi0_5_dissection.md)

- **π0.6** (2025)
  - 技术: Flow Matching + Action Expert
  - 动作空间: 连续
  - [深度解析](../vla-core/pi0_6_dissection.md)

- **LingBot-VLA** (2026)
  - 技术: Flow Matching + VLM + Action Expert（共享 attention）；可选 depth distill
  - 动作空间: 连续
  - [深度解析](../vla-core/lingbot_vla_pragmatic_vla_foundation_model_2026.md)

##### Tokenization 系列
- **RT-2** (2023)
  - 技术: Action Tokenization, 256-bins
  - 动作空间: 离散
  - [详细内容](./literature_review.md#2-rt-2)

- **OpenVLA** (2024)
  - 技术: Action Tokenization + LoRA
  - 动作空间: 离散
  - [详细内容](./literature_review.md#3-openvla)

- **FAST** (2025)
  - 技术: DCT + BPE Tokenization
  - 动作空间: 离散（压缩）
  - [详细内容](../vla-core/fast.md)

##### 其他
- **ACT** (2023)
  - 技术: CVAE + Action Chunking
  - 动作空间: 连续
  - [详细内容](../vla-core/act.md)

##### Latent Action 系列 🆕
- **UniVLA** (IJRR 2024)
  - 技术: Task-centric Latent Actions
  - 核心: 从视频学习机器人无关的动作表示
  - [详细内容](./literature_review.md#univla-ijrr-2024)

- **EvoVLA** (2025)
  - 技术: Self-Evolving + Stage-Aligned Reward
  - 核心: 解决长时程"阶段幻觉"问题
  - [详细内容](./literature_review.md#evovla-2025)

- **MemoryVLA** (2025)
  - 技术: Perception-Cognition Memory
  - 核心: 感知-认知记忆系统
  - [详细内容](./literature_review.md#memoryvla-2025)

- **TTF-VLA** (2025)
  - 技术: Temporal Token Fusion
  - 核心: 训练无关的多帧融合

- **OmniVLA** (2025)
  - 技术: Multi-sensor Perception
  - 核心: 红外/雷达/麦克风多传感器融合

- **MergeVLA** (2025)
  - 技术: Cross-skill Model Merging
  - 核心: 跨技能知识迁移

#### 2. 训练方法

##### BC (Behavior Cloning)
- **RT-2** - Co-fine-tuning
- **OpenVLA** - LoRA Fine-tuning
- **π0** - Flow Matching Training

##### RL (Reinforcement Learning)
- **GR-RL** (2025)
  - 技术: Offline + Online RL
  - [深度解析](../rl/gr_rl_dissection.md)

- **π*0.6 Recap** (2025)
  - 技术: Offline RL
  - [深度解析](../vla-core/pi0_6_dissection.md#recap)

- **RLinf** (2025)
  - 定位: Reinforcement Learning Infrastructure（面向 Embodied / Agentic AI）
  - 关联: VLA+RL 训练框架（RLinf-VLA）、真机 RL、分布式 rollout 与可复现评估
  - [项目主页](https://github.com/RLinf/RLinf) | [手册解读](../rl/rlinf_vla_rl_training.md)

##### 轨迹优化 / Guided Policy Search（经典）
> 注：这些是 VLA 之前的“真机学习底座”，但它们解释了为什么高精度任务往往需要“可控老师 + 可泛化学生 + 闭环”。

- **Optimal Feedback Control as a Theory of Motor Coordination** (Todorov & Jordan, Nat Neurosci 2002)
  - 技术: stochastic optimal feedback control + minimal intervention principle + task-relevant correction
  - 手册解读（笔记已下线） | [论文 DOI](https://doi.org/10.1038/nn963)

- **Guided Policy Search under Unknown Dynamics** (Levine & Abbeel, NeurIPS 2014)
  - 技术: local linear dynamics + KL trust region + distillation
  - 手册解读（笔记已下线） | [论文 PDF](https://proceedings.neurips.cc/paper_files/paper/2014/file/6766aa2750c19aad2fa1b32f36ed4aee-Paper.pdf)

- **End-to-End Training of Deep Visuomotor Policies** (Levine et al., JMLR 2016)
  - 技术: GPS 把 RL 转写成监督学习，学习像素→扭矩策略
  - 手册解读（笔记已下线） | [arXiv](https://arxiv.org/abs/1504.00702)

##### 混合方法
- **π0.5** - Co-training (Robot + Internet + Sim)

#### 3. 架构创新

##### 单模型架构
- **RT-2** - VLM + Action Tokens
- **OpenVLA** - VLM + Action Head
- **π0** - VLM + Flow Matching

##### 双系统架构
- **Galaxea G0** (2024)
  - G0-VLM (大脑) + G0-VLA (小脑)
  - [详细内容](../vla-core/galaxea_g0.md)

- **π0.6** - VLM (大脑) + Action Expert (小脑)
  - [深度解析](../vla-core/pi0_6_dissection.md#action-expert)

##### 层级架构
- **WALL-OSS** (2025) - A级
  - Hierarchical CoT + Dual Heads
  - [详细内容](../vla-core/wall_oss.md)

#### 4. 应用场景

##### 操作任务
- RT-2, OpenVLA, π0, GR-RL

##### 导航任务
- (待补充)

##### 灵巧手
- GR-RL (穿鞋带), RDT-1B (双臂操作)
- UniTacHand (2025): MANO UV Map 统一触觉表征，实现人手→机器人灵巧手策略迁移（零样本/小样本）
  - [手册解读](../tactile/unitachhand.md)
  - [论文（HTML）](https://arxiv.org/html/2512.21233v2)

##### 触觉 / 视触觉 (Tactile)
- 触觉为什么不可替代（行业/研究盘点）：[笔记](../tactile/tactile_irreplaceable.md)
- **Grip Force Classic** (Brain 2004): 在长期去传入感觉条件下，抓取力会退化为高力、滞后、低精度兜底；说明 predictive grip-force control 需要至少间歇性的 somatosensory feedback 来校准 internal model
  - 经典笔记（笔记已下线）
  - [论文 DOI](https://doi.org/10.1093/brain/awh016)
- **TacRefineNet** (arXiv 2025 / 索引归入 2026 前沿): 多指触觉 + 本体融合的目标驱动微调，迭代回归 wrist 6DoF 增量，面向抓取执行“最后一公里”误差补偿
  - [深度笔记](../tactile/tacrefinenet_tactile_only_grasp_refinement_2026.md)
  - [论文 PDF](https://arxiv.org/pdf/2509.25746)
  - [Project Page](https://sites.google.com/view/tacrefinenet)
- **TouchGuide** (2026): 在动作采样末段用 Contact Physical Model 做触觉引导，不重训 base policy；配套 TacUMI 解决高质量 contact-rich 示教采集
  - [深度解读](../tactile/touchguide_inference_time_steering_touch_guidance_2026.md)
  - [论文 HTML](https://arxiv.org/html/2601.20239v3)
- **SuperTac + DOVE** (Nature Sensors, 2025): 多模态电子皮肤（多光谱+摩擦电+IMU+温度/接近/振动）+ 触觉语言模型
  - [论文页](https://www.nature.com/articles/s44460-025-00006-y)
  - [手册笔记](../../deployment/perception/supertac_dove_biomimetic_multimodal_tactile_sensing.md)
- **VLA-Touch** (2025): Dual-Level Tactile Feedback
  - [论文](https://arxiv.org/abs/2507.17294)
- **OmniVTLA** (2025): Semantic-Aligned Tactile Sensing
  - [论文](https://arxiv.org/abs/2508.08706)
- **GelSLAM** (2025): Real-time High-Fidelity 3D Tactile SLAM
  - [论文](https://arxiv.org/abs/2508.15990)
- **Tactile Robotics: An Outlook** (2025): 触觉机器人综述与路线图
  - [论文](https://arxiv.org/abs/2508.11261)

---

### 公司分类索引

#### Google DeepMind
- **RT-2** (2023)
- **RT-1** (2022)

#### Physical Intelligence
- **π0** (2024)
- **π0.5** (2025)
- **π0.6** (2025)
- **FAST** (2025)
- **Knowledge Insulation** (2024)

#### ByteDance Seed
- **GR-RL** (2025)
- **RDT-1B** (2024) (与清华合作)

#### RDT Team / 清华大学 MARS Lab
- **RDT2** (2026)

#### Stanford
- **OpenVLA** (2024)
- **ACT** (2023)

#### X² (自变量)
- **WALL-OSS** (2025)

#### Galaxea AI
- **G0** (2024)

#### 阿里达摩院（Alibaba DAMO Academy） 🆕
- **RynnBrain** (Release 2026)
  - [深度笔记](../vla-core/rynnbrain_open_embodied_foundation_models_2026.md)

#### Xiaomi Robotics 🆕
- **TacRefineNet** (arXiv 2025 / 索引归入 2026 前沿)
  - [深度笔记](../tactile/tacrefinenet_tactile_only_grasp_refinement_2026.md)

#### WorldEval Team
- **WorldEval** (2025)
  - [深度解读](../world-model/worldeval_world_model_policy_evaluator_2025.md)

#### SJTU AutoLab / Anyverse / CAS / Ant Group
- **QVLA** (2026)
  - [深度解读](qvla_action_centric_quantization_2026.md)

#### 上海交大 / Xense Robotics / 中山大学 / Oxford / UCSD
- **TouchGuide** (2026)
  - [深度解读](../tactile/touchguide_inference_time_steering_touch_guidance_2026.md)

#### 原力无限
- **AtomVLA** (2026)
  - [深度解读](../world-model/atomvla_offline_post_training_predictive_latent_world_models_2026.md)

#### 上海交大 MVIG / 上海创智学院 / Noematrix
- **RoboPocket** (2026)
  - [深度解读](../deployment/robopocket_robot_free_instant_policy_iteration_phone_2026.md)

#### Columbia / Toyota Research Institute
- **Zero-1-to-3** (2023)
  - [深度解读](../perception/zero_1_to_3_zero_shot_one_image_to_3d_object_2023.md)

#### 北航 / 香港理工大学
- **Classic GNNs are Strong Baselines** (2024)
  - [深度解读](../frontier/classic_gnns_strong_baselines_node_classification_2024.md)

---

### 时间线索引

#### 2023（早期探索）
- Diffusion Policy (RSS 2023)
- RT-2 (ICRA 2023)
- ACT (2023)
- Zero-1-to-3 (arXiv 2023)
  - [笔记](../perception/zero_1_to_3_zero_shot_one_image_to_3d_object_2023.md)

#### 2024（爆发期）
- OpenVLA (2024.06)
- π0 (2024.10)
- RDT-1B (2024.10)
- Galaxea G0 (2024.09)
- Knowledge Insulation (2024)
- Classic GNNs are Strong Baselines (NeurIPS 2024)
  - [笔记](../frontier/classic_gnns_strong_baselines_node_classification_2024.md)

#### 2025（最新进展）
- π0.5 (2025.01)
- π0.6 (2025.11)
- FAST (2025.01)
- GR-RL (2025)
- WALL-OSS (2025)
- WorldEval (2025): 世界模型评测器
  - [笔记](../world-model/worldeval_world_model_policy_evaluator_2025.md)

#### 2026（世界模型 / 视频生成综述）
- RynnBrain (Release 2026): 物理现实锚定的具身基础模型（定位/指向/轨迹/规划）+ RynnBrain-Bench  
  - [笔记](../vla-core/rynnbrain_open_embodied_foundation_models_2026.md)
- TacRefineNet (arXiv 2025 / 索引归入 2026): 仅触觉的抓取执行末端微调框架，目标驱动回归 wrist 6DoF 增量  
  - [笔记](../tactile/tacrefinenet_tactile_only_grasp_refinement_2026.md)
- TouchGuide (arXiv 2026): 推理期触觉引导框架；用 Contact Physical Model 在动作采样末段纠偏，并配套 TacUMI 做高质量视触觉示教采集  
  - [笔记](../tactile/touchguide_inference_time_steering_touch_guidance_2026.md)
- AtomVLA (2026.03): 原子子任务分解 + predictive latent world model 评分 + offline GRPO，把 VLA 后训练从真机试错推进到离线 latent evaluator  
  - [笔记](../world-model/atomvla_offline_post_training_predictive_latent_world_models_2026.md)
- RoboPocket (2026.03): 手机端 AR 可视化策略意图 + 远程推理 + 在线微调，把 DAgger 式纠错推进到 robot-free instant policy iteration  
  - [笔记](../deployment/robopocket_robot_free_instant_policy_iteration_phone_2026.md)
- RDT2 (2026.02): UMI 数据规模化与跨本体零样本部署  
  - [笔记](rdt2_umi_zero_shot_cross_embodiment_2026.md)
- Shallow-π (2026.01): Flow-based VLA 层深蒸馏（18→6）  
  - [笔记](shallow_pi_knowledge_distillation_flow_vla_2026.md)
- DAC-RL (2026.02): 分治推理训练提升测试时可扩展性  
  - [笔记](../planning/dac_rl_divide_conquer_reasoning_2026.md)
- QVLA (2026.02): 动作空间敏感量化与通道级比特分配  
  - [笔记](qvla_action_centric_quantization_2026.md)
- Video Generation Models in Robotics (Survey, arXiv 2026): 视频生成模型在机器人中的应用、挑战与未来方向  
  - [笔记](../world-model/video_generation_models_in_robotics_survey_2026.md)
  - [论文](https://arxiv.org/abs/2601.07823)

---

## 📝 论文添加指南

### 如何添加新论文？

1. **确定文档类型**
   - 深度解析: 开创性、影响大 → 创建独立 `*_dissection.md`
   - 详细章节: 有创新点 → 在 `literature_review.md` 详细章节
   - 简短摘要: 参考价值 → 简短摘要
   - 仅索引: 保持关注 → 仅列标题+链接

2. **分类标记**
   - 技术分类: Diffusion/Flow/Tokenization/RL/架构
   - 公司分类: 按机构归类
   - 时间分类: 按年份

3. **更新索引**
   - 在 `paper_index.md` 相应分类中添加
   - 更新 `literature_review.md`（如需要）
   - 更新 `README.md`（如创建新文档）

### 分类标准

**技术分类**:
- 动作生成: Diffusion, Flow Matching, Tokenization, CVAE, 其他
- 训练方法: BC, RL (Offline/Online), 混合
- 架构: 单模型, 双系统, 层级
- 应用: 操作, 导航, 灵巧手

---

## 🔗 相关资源

- [完整文献综述](./literature_review.md) - 详细技术归纳
- [模型深度解析](./README.md#-part-5-模型详解-model-zoo) - 独立深度解析文档
- [理论总览](./README.md) - 返回理论目录

---

**最后更新**: 2026-02-08
**维护者**: VLA Handbook Team

## 📄 Daily Papers (Auto)

> 本节由日报任务自动追加（只追加，不改动其他内容）。
> 若你要手动维护索引，请在上方既有结构中编辑；此处仅作为每日入口与追踪。


### VLA 架构

| 论文 | 链接 | 备注 |
|:---|:---|:---|
| EverydayVLA: Cost-Effective 6-DOF Manipulator with Unified VLA Model | [link](https://arxiv.org/abs/2511.05397) | 🔧 daily 2026-02-10 \| repo: https://github.com/EverydayRobotics/EverydayVLA |
| TaF-VLA | [link](https://arxiv.org/abs/2601.20321) | 🎯 tactile \| 📖 daily 2026-02-11 |
| TIC-VLA | [link](https://arxiv.org/abs/2602.02459) | 📖 daily 2026-02-11 |
| CAPER: Constrained and Procedural Reasoning for Robotic Scientific Experiments | [link](https://arxiv.org/abs/2602.09367) | 📖 daily 2026-02-12 |
| Sci-VLA: Agentic VLA Inference Plugin for Long-Horizon Tasks in Scientific Experiments | [link](https://arxiv.org/abs/2602.09430) | 📖 daily 2026-02-12 |
| Say, Dream, and Act: Learning Video World Models for Instruction-Driven Robot Manipulation | [link](https://arxiv.org/abs/2602.10717) | 📖 daily 2026-02-13 |
| JEPA-VLA: Video Predictive Embedding is Needed for VLA Models | [link](https://tldr.takara.ai/p/2602.11832) | ⚡ daily 2026-02-14 |
| ABot-N0: Technical Report on the VLA Foundation Model for Versatile Embodied Navigation | [link](https://tldr.takara.ai/p/2602.11598) | ⚡ daily 2026-02-15 |
| UniManip: General-Purpose Zero-Shot Robotic Manipulation with Agentic Operational Graph | [link](https://arxiv.org/abs/2602.13086) | 📖 daily 2026-02-17 |
| Self-Refining Vision Language Model for Robotic Failure Detection and Reasoning | [link](https://arxiv.org/abs/2602.12405) | 📖 daily 2026-02-17 |
| AsyncVLA: An Asynchronous VLA for Fast and Robust Navigation on the Edge | [link](https://arxiv.org/abs/2602.13476) | 📖 daily 2026-02-18 |
| BPP: Long-Context Robot Imitation Learning by Focusing on Key History Frames | [link](https://arxiv.org/abs/2602.15010) | 📖 daily 2026-02-18 |
| Selective Perception for Robot: Task-Aware Attention in Multimodal VLA | [link](https://arxiv.org/abs/2602.15543) | 🔧 daily 2026-02-19 |
| FUTURE-VLA: Forecasting Unified Trajectories Under Real-time Execution | [link](https://arxiv.org/abs/2602.15882) | 📖 daily 2026-02-20 |
| HARP-VLA: Human-Robot Aligned Representation Learning for Vision-Language-Action Model | [link](https://arxiv.org/abs/2605.31234) | 📖 daily 2026-10-13 |
| Beyond Reconstruction: What Matters in Action Tokenization for Robot Policies? | [link](https://arxiv.org/abs/2610.09170v1) | 🔧 daily 2026-10-07 |
| Juno: Taming Predictive Latents for Vision-Language-Action Models | [link](https://arxiv.org/abs/2610.09940v1) | 🔧 daily 2026-10-08 |
| Rephrase Before You Act: Characterizing and Mitigating Language Sensitivity in Vision-Language-Action Models | [link](https://arxiv.org/abs/2610.10526v1) | 🔧 daily 2026-10-08 |
| REACT: Rolling Denoising and Dual Decoupling for Reactive Robot Control with VLA Models | [link](https://arxiv.org/abs/2610.12007v1) | 🔧 daily 2026-10-09 |
| REKI: Registering Knowledge in VLAs | [link](https://arxiv.org/abs/2610.22178) | 🔧 daily 2026-10-16 |
| LTM: Latent Transition Based In-Context Memory for Vision-Language-Action Models | [link](https://arxiv.org/abs/2610.21362) | [VLA后训] 🔧 daily 2026-10-16 |
| Human Demonstrations as Post-Training Data for Any Robot Body: Retargeting the Object, Not the Hand | [link](https://tldr.takara.ai/p/2610.20351) | [VLA后训] 🔧 daily 2026-10-16 |
| EmbodiedMidtrain: Bridging the Gap between Vision-Language Models and Vision-Language-Action Models via Mid-training | [link](https://arxiv.org/abs/2604.20012) | 🔧 daily 2026-10-17 |
| MambaAct: Efficient Mamba Action Experts for Flow-Matching Vision-Language-Action Models | [link](https://arxiv.org/abs/2610.22951) | 🔧 daily 2026-10-19 |
| Relational Spatial Alignment for Vision-Language-Action Models | [link](https://arxiv.org/abs/2610.24705) | 🔧 daily 2026-10-20 |
| AutoPruner: Agentic Depth Pruning for Vision-Language-Action Models | [link](https://arxiv.org/abs/2610.23880) | [VLA后训] 🔧 daily 2026-10-20 |
| Beyond Imitation: Reinforcement Learning-Based Sim-Real Co-Training for VLA Models | [link](https://arxiv.org/abs/2602.12628) | [RL] 🔧 daily 2026-10-23 |
| Progress Probes $P^2$: Lightweight Runtime Monitoring for Vision-Language-Action Models | [link](https://arxiv.org/abs/2610.31613) | 🔧 daily 2026-10-23 |
| HuGe: Scaling Humanoid Generalist Vision-Language-Action Models with Egocentric Experience | [link](https://arxiv.org/abs/2610.34186) | 🔧 daily 2026-10-27 |
| RoboDuo: Attempt, Check and Atomic Recovery through Code for Vision-Language-Action Models | [link](https://arxiv.org/abs/2610.34108) | 🔧 daily 2026-10-27 |
| EXE: Egocentric Cross-Embodiment Pretraining via Factorized Latent Actions for VLA Models | [link](https://arxiv.org/abs/2610.33685) | 🔧 daily 2026-10-27 |
| STAR: Steering Action Representations during Inference | [link](https://arxiv.org/abs/2610.41009) | 🔧 daily 2026-11-02 |
| From Pixels to Actions - Towards Native Vision-Language-Action Policies | [link](https://arxiv.org/abs/2611.06918) | 🔧 daily 2026-11-05 |
| Where Is VLA Inference Time Spent? Bottlenecks and Optimization Interactions Across GPUs | [link](https://arxiv.org/abs/2611.06710) | [VLA后训] 🔧 daily 2026-11-05 |
| Real-Time Execution with Autoregressive Policies | [link](https://arxiv.org/abs/2606.13355) | 🔧 daily 2026-11-09 |
| ActPrune: Action-Grounded Visual Token Pruning for Efficient Vision-Language-Action Models | [link](https://arxiv.org/abs/2611.08827) | [VLA后训] 🔧 daily 2026-11-09 |
| VICTR: Value-Informed In-Context Learning for Vision-Language-Action Models | [link](https://arxiv.org/abs/2611.08698) | [VLA后训] 🔧 daily 2026-11-09 |
| Recursive Belief Vision Language Action Models | [link](https://arxiv.org/abs/2602.20659) | 🔧 daily 2026-11-16 |
| D-VLA: A High-Concurrency Distributed Asynchronous Reinforcement Learning Framework for Vision-Language-Action Models | [link](https://arxiv.org/abs/2605.13276) | [RL] 🔧 daily 2026-11-16 |
| E0: Expressive Fine-Grained Discrete Action Prediction for Vision-Language-Action Models via Tweedie Discrete Diffusion | [link](https://arxiv.org/abs/2511.21542) | 🔧 daily 2026-11-16 |
| VSpark: Speculative Decoding for Autoregressive Vision-Language-Action Models | [link](https://arxiv.org/abs/2611.22666) | 🔧 daily 2026-11-18 |
| SimVLA: Attributing Gains in VLA Models Through Controlled Ablation | [link](https://arxiv.org/abs/2602.18224) | 🔧 daily 2026-11-21 |
| FreshVLA: Frequency-Regularized Time Scale Hierarchical Latent Actions for Vision-Language-Action Models | [link](https://arxiv.org/abs/2611.33635) | 🔧 daily 2026-11-26 |
| Best-of-$N$ Test-Time Steering Can Lead to Reward Hacking in Vision-Language-Action Models | [link](https://arxiv.org/abs/2611.33398) | [RL] 🔧 daily 2026-11-26 |
| A Failure-Driven Data Flywheel for Post-Training Vision-Language-Action Models | [link](https://arxiv.org/abs/2611.34698) | [VLA后训] 🔧 daily 2026-11-27 |
| FurnitureVLA: Learning Long-Horizon Bimanual Furniture Assembly with Vision-Language-Action Model | [link](https://arxiv.org/abs/2607.01212) | [世界模型] 🔧 daily 2026-12-01 |
| CogACT2: Pretraining Simple Vision-Language-Action Models for Strong and Generalizable Robotic Manipulation | [link](https://arxiv.org/abs/2611.37948) | 🔧 daily 2026-12-01 |
| PONIX: Pseudo-Task-Free Continual Adaptation of Vision-Language-Action Models | [link](https://arxiv.org/abs/2612.01467) | [VLA后训] 🔧 daily 2026-12-02 |
| MIKU: Training-Free Adaptation of Vision-Language-Action Models via Retrieval-Augmented Flow Steering | [link](https://arxiv.org/abs/2612.00519) | [VLA后训] 🔧 daily 2026-12-02 |
| LongContextVLA: Scaling Robot Memory to Hundreds of Images via Reasoning | [link](https://arxiv.org/abs/2612.03534) | 🔧 daily 2026-12-03 |
| Scaling Gain Estimator: Learning to Allocate Test-Time Compute Dynamically for Vision-Language-Action Models | [link](https://arxiv.org/abs/2612.02941) | 🔧 daily 2026-12-03 |
| JPT-Pruner: Joint Patch-Token Pruning for Vision-Language-Action Models | [link](https://tldr.takara.ai/p/2612.05108) | [VLA后训] 🔧 daily 2026-12-04 |
| Sight-RLT: Control-Oriented RL Tokens from Vision-Language-Action Models | [link](https://arxiv.org/abs/2612.07033) | [RL] 🔧 daily 2026-12-07 |
| GRACE-VLA: Geometry-Guided Rapid and Adaptive Contact-Aware Execution for Flow-Matching Vision-Language-Action Models | [link](https://arxiv.org/abs/2612.06802) | [VLA后训] 🔧 daily 2026-12-07 |
| ${\Psi}_{0.1}$: A Steerable Humanoid VLA Model for Long-Horizon Loco-Manipulation | [link](https://arxiv.org/abs/2612.06431) | [世界模型] 🔧 daily 2026-12-07 |
| Never Stop Learning: Test-Time Reinforcement Learning for Vision-Language-Action Models | [link](https://arxiv.org/abs/2612.12304) | [RL] 🔧 daily 2026-12-09 |
| GPS-VLA: Grounded Perceptual and Symbolic Memory for Vision-Language-Action Models | [link](https://arxiv.org/abs/2612.14078) | 🔧 daily 2026-12-10 |
| Real-Time VLAs with World Model Foresight | [link](https://arxiv.org/abs/2612.17132) | [世界模型] 🔧 daily 2026-12-11 |
| MiDiVLA: Pretraining Vision-Language-Action Models with Multi-Scale Decoupled Latent Actions from Internet Videos | [link](https://arxiv.org/abs/2612.16918) | [VLA后训] 🔧 daily 2026-12-11 |
| Knowing Where to Go: Generalizing Mobile Manipulation to Unseen Environments from a Single Video | [link](https://arxiv.org/abs/2612.24470) | 🔧 daily 2026-12-16 |
| Web-VLA: Pretraining Generalist Vision-Language-Action Models on In-the-Wild Internet Videos | [link](https://arxiv.org/abs/2612.25745) | 🔧 daily 2026-12-17 |
| DirectAct: Action Experts Can Just Predict the Action Chunk without Denoising | [link](https://arxiv.org/abs/2612.29037) | 🔧 daily 2026-12-18 |
| PlanSpan: Learning Adaptive Execution Horizons for Vision-Language-Action Models | [link](https://arxiv.org/abs/2612.36206) | 🔧 daily 2026-12-23 |
| ProbeFlow: Training-Free Adaptive Flow Matching for Vision-Language-Action Models | [link](https://arxiv.org/abs/2603.17850) | 🔧 daily 2026-12-24 |
| NUDGE: Efficient Structured Action Correction for Vision-Language-Action Models under Latency | [link](https://arxiv.org/abs/2612.38437) | 🔧 daily 2026-12-24 |
| WAM Beats VLA on Most Tasks in a Controlled Comparison | [link](https://arxiv.org/abs/2612.41454) | [世界模型] 🔧 daily 2026-12-25 |
| When the Gate Does Not Gate: Bounded Memory Injection with Normalized Direction for Vision-Language-Action Models | [link](https://tldr.takara.ai/p/2612.46477) | 🔧 daily 2026-12-31 |
| Lifted Bellman Linear Programming for Offline RL over Action Chunks: Steering and Policy Extraction for VLA Models | [link](https://arxiv.org/abs/2611.39337) | [RL] 🔧 daily 2027-01-02 |

### 動作生成

| 论文 | 链接 | 备注 |
|:---|:---|:---|
| StreamVLA: Breaking the Reason-Act Cycle via Completion-State Gating | [link](https://arxiv.org/abs/2602.01100) | 📖 daily 2026-02-10 |
| From Knowing to Doing Precisely: A General Self-Correction and Termination Framework for VLA models | [link](https://arxiv.org/abs/2602.01811) | 📖 daily 2026-02-10 |
| Vlaser: Coupling VLM for Embodied Reasoning with Flow-Matching Action Expert | [link](https://openreview.net/forum?id=8xTDnj39Ti) | 🔧 daily 2026-02-10 \| repo: https://github.com/vlaser-team/vlaser |
| MVISTA-4D: View-Consistent 4D World Model with Test-Time Action Inference for Robotic Manipulation | [link](https://tldr.takara.ai/p/2602.09878) | 📖 daily 2026-02-12 |
| Preference Aligned Visuomotor Diffusion Policies for Deformable Object Manipulation | [link](https://arxiv.org/abs/2602.09583) | 📖 daily 2026-02-12 |
| AutoFly: Vision-Language-Action Model for UAV Autonomous Navigation in the Wild | [link](https://arxiv.org/abs/2602.09657) | 📖 daily 2026-02-12 |
| Rethinking Visual-Language-Action Model Scaling: Alignment, Mixture, and Regularization | [link](https://arxiv.org/abs/2602.09722) | 📖 daily 2026-02-12 |
| RISE: Self-Improving Robot Policy with Compositional World Model | [link](https://arxiv.org/abs/2602.11075) | 🔧 daily 2026-02-13 |
| OAT: Ordered Action Tokenization | [link](https://arxiv.org/abs/2602.04215) | 📖 daily 2026-02-13 |
| Olaf-World: Orienting Latent Actions for Video World Modeling | [link](https://tldr.takara.ai/p/2602.10104) | ⚡ daily 2026-02-15 |
| Flow-Enabled Generalization to Human Demonstrations in Few-Shot Imitation Learning | [link](https://tldr.takara.ai/p/2602.10594) | 🔧 daily 2026-02-15 |
| CausalGDP: Causality-Guided Diffusion Policies for Reinforcement Learning | [link](https://tldr.takara.ai/p/2602.09207) | ⚡ daily 2026-02-16 |
| What Matters in Building Vision-Language-Action Models for Generalist Robots | [link](https://arxiv.org/abs/2412.14058) | 📖 daily 2026-02-17 |
| SteerVLA: Steering Vision-Language-Action Models in Long-Tail Driving Scenarios | [link](https://arxiv.org/abs/2602.08440) | 📖 daily 2026-02-17 |
| Imitating What Works: Simulation-Filtered Modular Policy Learning from Human Videos | [link](https://arxiv.org/abs/2602.13197) | 📖 daily 2026-02-17 |
| DM0: An Embodied-Native Vision-Language-Action Model towards Physical AI | [link](https://arxiv.org/abs/2602.14974) | 📖 daily 2026-02-18 |
| FlowHOI: Flow-based Semantics-Grounded Generation of Hand-Object Interactions for Dexterous Robot Manipulation | [link](https://arxiv.org/abs/2602.13444) | 📖 daily 2026-02-18 |
| ActionCodec: What Makes for Good Action Tokenizers | [link](https://arxiv.org/abs/2602.15397) | ⚡ daily 2026-02-19 |
| World Action Models are Zero-shot Policies | [link](https://arxiv.org/abs/2602.15922) | ⚡ daily 2026-02-20 |
| Scaling Verification Can Be More Effective than Scaling Policy Learning for Vision-Language-Action Alignment | [link](https://arxiv.org/abs/2602.12281) | ⚡ daily 2026-02-20 |
| BrickCraft: Visuomotor Skill Composition with Situated Manual Guidance for Long-Horizon Interlocking Brick Assembly | [link](https://arxiv.org/abs/2605.07605) | 📖 daily 2026-10-13 |
| Imagine the Future, Internalize the Gist: Efficient VLA Reasoning via Internalized Spatiotemporal Imagination | [link](https://arxiv.org/abs/2610.02626) | [世界模型] 📖 daily 2026-10-13 |
| Commit While Futures Agree: Consequence-Aware Adaptive Action Chunking for Robot Manipulation | [link](https://arxiv.org/abs/2610.07949v1) | 🔧 daily 2026-10-07 |
| EgoLAP: Learning from Egocentric Human Data through Language-Action Reasoning | [link](https://arxiv.org/abs/2610.08726v1) | 🔧 daily 2026-10-07 |
| Co-Evolving Robot Orchestrators and Policies through Deployment | [link](https://arxiv.org/abs/2610.09228v1) | 🔧 daily 2026-10-07 |
| Many Ways to Succeed: Diversity-Driven RL Fine-Tuning for VLA Generalization | [link](https://arxiv.org/abs/2610.09943v1) | [RL] 🔧 daily 2026-10-08 |
| PLaW-VLA: Predictive Latent World Modeling for Vision-Language-Action Policies | [link](https://arxiv.org/abs/2610.12285v1) | [世界模型] 🔧 daily 2026-10-09 |
| VersaCamVLA: Camera-Configurable VLA Policies for Robotic Manipulation | [link](https://arxiv.org/abs/2610.12451v1) | 🔧 daily 2026-10-09 |
| VLMs are Native Action Models: Unleashing the Manipulation Capabilities of VLMs with Explicit Action-Space Grounding | [link](https://arxiv.org/abs/2610.12832v1) | 🔧 daily 2026-10-10 |
| Forward Dynamics Models | [link](https://arxiv.org/abs/2610.13117v1) | [世界模型] 🔧 daily 2026-10-10 |
| Dual-Stream Memory for Vision-Language-Action Policies | [link](https://arxiv.org/abs/2610.13262v1) | 🔧 daily 2026-10-10 |
| Noise Space Learning for VLA Adaptation | [link](https://arxiv.org/abs/2610.13943v1) | 🔧 daily 2026-10-10 |
| Splat2Act: From Captured Scenes to Personalized VLA Manipulation | [link](https://arxiv.org/abs/2610.13945v1) | 🔧 daily 2026-10-10 |
| PRISM: Precision Forcing for Generalist Vision-Language-Action Policies | [link](https://arxiv.org/abs/2610.14704) | 🔧 daily 2026-10-15 |
| RAIN: Robotic Task Generalization with Region-Aware Interaction Networks | [link](https://arxiv.org/abs/2610.14039) | 🔧 daily 2026-10-15 |
| Box-WAM: Box Trajectories as Compact State Representations for World Action Models | [link](https://tldr.takara.ai/p/2610.17526) | [世界模型] 🔧 daily 2026-10-15 |
| ACCRUE: Continual Off-Policy Reinforcement Learning for Robot Foundation Models | [link](https://tldr.takara.ai/p/2610.18596) | [RL] 🔧 daily 2026-10-15 |
| Fast-VLA: You Only Think Once for Robot Manipulation | [link](https://arxiv.org/abs/2610.21389) | 🔧 daily 2026-10-16 |
| Embodiment-Classifier Guidance: Transferring Frozen VLAs Across Robot Dynamics without Demonstrations | [link](https://arxiv.org/abs/2610.22576) | 🔧 daily 2026-10-19 |
| Dream What I Can: Sparse Visual Planning for Long-Horizon Robot Manipulation | [link](https://arxiv.org/abs/2610.24981) | 🔧 daily 2026-10-20 |
| Retrieval-triggered Action Projection Adjustment for Frozen VLA Policies: An Empirical Study and Failure Analysis | [link](https://arxiv.org/abs/2610.24573) | 🔧 daily 2026-10-20 |
| Reconstruction-Augmented Visuomotor Pre-Training of 3D-Grounded Bimanual Dexterity from RGB-Only Human Videos | [link](https://arxiv.org/abs/2610.29716) | 🔧 daily 2026-10-22 |
| SimPT: An Automated Simulation Framework for Intervention-Based VLA Post-Training | [link](https://arxiv.org/abs/2610.29161) | [VLA后训] 🔧 daily 2026-10-22 |
| FastHarness: Experience-Driven Review Scheduling for Vision-Language-Action Policies | [link](https://arxiv.org/abs/2610.31427) | 🔧 daily 2026-10-23 |
| When One Step Is Enough: An Empirical Study of Euler Integration in Flow-Matching Policies | [link](https://arxiv.org/abs/2610.30735) | 🔧 daily 2026-10-23 |
| Multi-View Latent Action Pretraining for Cross-Embodiment Robot Learning from Videos | [link](https://arxiv.org/abs/2610.27794) | 🔧 daily 2026-10-21 |
| DRILL: Training World Models to Improve Policies, Not Predict Pixels | [link](https://tldr.takara.ai/p/2610.30814) | [RL] 🔧 daily 2026-10-24 |
| WAM-TTT: Steering World-Action Models by Watching Human Play at Test Time | [link](https://arxiv.org/abs/2607.06988) | [VLA后训] 🔧 daily 2026-10-26 |
| When to Stop Penalizing Actions? Martingale GRPO for VLA Reinforcement Learning | [link](https://arxiv.org/abs/2610.32431) | [RL] 🔧 daily 2026-10-26 |
| Semantic Anchoring for Robotic Action Representations | [link](https://arxiv.org/abs/2607.13597) | [VLA后训] 🔧 daily 2026-10-26 |
| Full-Weight VLA Fine-Tuning Without an fp32 Master Copy Silently Erases Most Updates | [link](https://arxiv.org/abs/2610.31859) | [VLA后训] 🔧 daily 2026-10-26 |
| TRIAGE: Efficient Vision-Language-Action Inference Needs Both Reuse and Pruning | [link](https://arxiv.org/abs/2610.34519) | [VLA后训] 🔧 daily 2026-10-27 |
| RynnVLA-Latent: Scaling Robotic Manipulation Foundation Models with 3D-Grounded Latent Actions | [link](https://arxiv.org/abs/2610.34356) | 🔧 daily 2026-10-27 |
| Retrieve to Act: Motion Primitive Graph Retrieval for Robust VLA Execution | [link](https://arxiv.org/abs/2610.37215) | 🔧 daily 2026-10-28 |
| Adapting Video Models for Robot Control via Motion-guided Asymmetric Prediction | [link](https://arxiv.org/abs/2610.36624) | 🔧 daily 2026-10-29 |
| Learning Safe Flow Matching Robot Policies from Binary Feasibility Oracles | [link](https://arxiv.org/abs/2610.40075) | 🔧 daily 2026-10-31 |
| What Actually Matters? A Paired Evaluation of Inference Settings for $\pi_{0.5}$ on BEHAVIOR-1K | [link](https://arxiv.org/abs/2610.37917) | 🔧 daily 2026-10-31 |
| $\pi$-StepNFT: Wider Space Needs Finer Steps in Online RL for Flow-based VLAs | [link](https://arxiv.org/abs/2603.02083) | [RL] 🔧 daily 2026-11-02 |
| Nexus-VLA: Bridging Human and Robot Experiences via a Shared Hierarchical Semantic Latent Space | [link](https://arxiv.org/abs/2610.42021) | 🔧 daily 2026-11-02 |
| Should the Action Expert Train the VLM? Action-Token Supervision and Gradient Routing in Mixture-of-Transformer VLAs | [link](https://arxiv.org/abs/2611.05249) | 🔧 daily 2026-11-04 |
| Asynchronous Robot Policies | [link](https://arxiv.org/abs/2611.05155) | 🔧 daily 2026-11-04 |
| Future Representation Distillation for Imagination-Free World Action Models | [link](https://arxiv.org/abs/2611.04527) | [VLA后训] 🔧 daily 2026-11-04 |
| RAFT: Reasoning-Aligned Fine-Tuning Improves Robustness of VLA Post-Training | [link](https://arxiv.org/abs/2611.04368) | [VLA后训] 🔧 daily 2026-11-04 |
| WoVR: World Models as Reliable Simulators for Post-Training VLA Policies with RL | [link](https://arxiv.org/abs/2602.13977) | [RL] 🔧 daily 2026-11-06 |
| Concertina: Embodying Manipulation and Cognition in One Diffusion Vision-Language Model | [link](https://arxiv.org/abs/2611.07513) | 🔧 daily 2026-11-06 |
| OopsieRecover: Learning Transferable VLA Corrections from Semantic Interventions | [link](https://arxiv.org/abs/2611.08462) | [VLA后训] 🔧 daily 2026-11-06 |
| ODEAction: From Predicting Chunks to Evolving Actions | [link](https://arxiv.org/abs/2611.09672) | 🔧 daily 2026-11-09 |
| Is Your Robot's Memory Just a Clock? Temporal Shortcuts in Memory-Augmented VLA Policies | [link](https://arxiv.org/abs/2611.14488) | 🔧 daily 2026-11-11 |
| How Much of Your VLA Is kNN | [link](https://arxiv.org/abs/2611.13160) | [世界模型] 🔧 daily 2026-11-11 |
| What Can a VLA Learn from the Agent That Calls It? Task-Level Experience Distillation for Embodied Navigation | [link](https://tldr.takara.ai/p/2611.16246) | [VLA后训] 🔧 daily 2026-11-14 |
| Agentic-Teacher: An Agentic Data Engine for Failure-Driven VLA Post-Training | [link](https://arxiv.org/abs/2611.17394) | [VLA后训] 🔧 daily 2026-11-16 |
| Outcome-Balanced PPO and Policy-Induced Flow Rectification for Flow-Based VLA Policies | [link](https://arxiv.org/abs/2611.22878) | [RL] 🔧 daily 2026-11-18 |
| Future Prediction as Training-Only Video Supervision for Pretrained VLA Policies | [link](https://arxiv.org/abs/2610.34593) | 🔧 daily 2026-11-18 |
| CoBoVLA: Decoupling Language from Action with Discrete Codes for Robust and Interpretable Robot Manipulation | [link](https://arxiv.org/abs/2611.22395) | 🔧 daily 2026-11-18 |
| Homeward: No Place Like the Training View | [link](https://arxiv.org/abs/2611.24455) | [VLA后训] 🔧 daily 2026-11-19 |
| BiCAT: Bimanual Coordination Action Tokenization | [link](https://arxiv.org/abs/2611.23499) | 🔧 daily 2026-11-19 |
| One View, One Action: Spatially Generalizable VLAs through Observation-Aligned Experts and Cross Graph Consistency | [link](https://arxiv.org/abs/2611.26161) | 🔧 daily 2026-11-20 |
| UniVEP: Unifying Velocity and Endpoint Prediction for Robot Manipulation | [link](https://arxiv.org/abs/2611.26103) | [世界模型] 🔧 daily 2026-11-20 |
| WEVO: World Model-Enabled VLA Optimization for Whole-Body Loco-Manipulation | [link](https://arxiv.org/abs/2611.25251) | [RL] 🔧 daily 2026-11-20 |
| GroundingPI: A Grounding Foundation Model towards Physical Intelligence with Visual Primitives | [link](https://arxiv.org/abs/2609.39601) | 🔧 daily 2026-11-21 |
| ActMem: From Latent Memory Reasoning to Grounded Robotic Action | [link](https://arxiv.org/abs/2611.25461) | 🔧 daily 2026-11-21 |
| Learning from Incomplete Actions: Interval Motion Supervision for Vision-Language-Action Policies | [link](https://arxiv.org/abs/2611.27171) | 🔧 daily 2026-11-23 |
| EgoLoAF: Learning Humanoid Loco-Manipulation from Egocentric Demonstrations with Hand-Object Affordances | [link](https://arxiv.org/abs/2611.32260) | [VLA后训] 🔧 daily 2026-11-25 |
| KeyMemVLA: Subtask-Guided Key Memory for Long-Horizon Robotic Manipulation | [link](https://arxiv.org/abs/2611.32081) | 🔧 daily 2026-11-25 |
| Hi3R-VLA: Grounding Semantics and Actions in 3D | [link](https://arxiv.org/abs/2611.31535) | 🔧 daily 2026-11-25 |
| HoloBrain-0.5 Technical Report | [link](https://arxiv.org/abs/2611.34449) | 🔧 daily 2026-11-26 |
| Escapingthe instruction blackhole of vision-language-action policies via optimal-transport wormholes | [link](https://arxiv.org/abs/2611.34280) | 🔧 daily 2026-11-26 |
| Entangle: Scaling Human-Video In-Context World-Action Models across Unseen Tasks and Contexts | [link](https://arxiv.org/abs/2611.28732) | 🔧 daily 2026-11-27 |
| RePace: Reasoning about Demonstration Speedup for Faster Vision-Language-Action Policies | [link](https://arxiv.org/abs/2611.34864) | [VLA后训] 🔧 daily 2026-11-27 |
| Keep or Roll Back? Out-of-Loop Judges for Self-Improving VLA and End-to-End Embodied Policies | [link](https://arxiv.org/abs/2611.33794) | 🔧 daily 2026-11-27 |
| DriftWAM: Faster World-Action Models via Action-Aware Video Drifting | [link](https://tldr.takara.ai/p/2611.33797) | [VLA后训] 🔧 daily 2026-11-27 |
| The Geometry of Flow-Matching Uncertainty: A Cost-free Uncertainty Proxy and Its Application in Flow-based VLA Failure Detection | [link](https://arxiv.org/abs/2607.27933) | 🔧 daily 2026-12-01 |
| A Policy That Has Never Seen Its Robot: Action Fields for Visuomotor Imitation | [link](https://arxiv.org/abs/2612.01430) | 🔧 daily 2026-12-02 |
| CrossWAM: Imagine, Execute, Refine for Zero-Shot Cross-Embodiment Manipulation | [link](https://arxiv.org/abs/2612.05268) | 🔧 daily 2026-12-04 |
| Dual-Channel Human Intervention Learning and Variable Residual Authority for Frozen-VLA Residual RL | [link](https://arxiv.org/abs/2612.05206) | [RL] 🔧 daily 2026-12-04 |
| Continual Imitation Learning in World Action Models: Understanding Forgetting Across Modules | [link](https://tldr.takara.ai/p/2612.04886) | 📖 daily 2026-12-05 |
| CoRGI: Collision-Aware VLA Replanning via Adaptive Guidance and Tail-to-Latent Initialization | [link](https://arxiv.org/abs/2612.06850) | 🔧 daily 2026-12-07 |
| WrenchVLA: Learning Direct Wrench Control from Motion Demonstrations | [link](https://arxiv.org/abs/2612.12116) | 🔧 daily 2026-12-09 |
| Loss Goes Down, the Robot Picks the Wrong Bowl: Embodied Priors Make Coding Agents Lifelong Robot Learners | [link](https://arxiv.org/abs/2612.14682) | [VLA后训] 🔧 daily 2026-12-10 |
| ViewLA: Recovering Frozen VLA Performance through Active Camera Control | [link](https://arxiv.org/abs/2612.14488) | 🔧 daily 2026-12-10 |
| Physical-Action Distillation: Learning VLA Policies from Heterogeneous Black-Box Teachers | [link](https://arxiv.org/abs/2612.14407) | [VLA后训] 🔧 daily 2026-12-10 |
| Bind-and-Reconstruct Post-Training for VLA In-Context Learning | [link](https://arxiv.org/abs/2612.14355) | [VLA后训] 🔧 daily 2026-12-10 |
| Beyond Linear Decodability: Understanding and Improving Instruction Following in World Action Models | [link](https://arxiv.org/abs/2611.27401) | [世界模型] 🔧 daily 2026-12-12 |
| Learn, Then Edit: LLM-Agent Weight-Space Programming for Continual VLA Learning | [link](https://arxiv.org/abs/2612.16706) | [VLA后训] 🔧 daily 2026-12-11 |
| How Far Next: Interaction-Guided Adaptive Action Chunking for Vision-Language-Action Policies | [link](https://arxiv.org/abs/2612.16123) | 🔧 daily 2026-12-11 |
| WorldMemory: Unifying Recall and Prediction in World Action Models | [link](https://arxiv.org/abs/2612.18403) | [世界模型] 🔧 daily 2026-12-14 |
| Rethinking Exploration in Online RL with Diffusion-Based Robot Policies | [link](https://arxiv.org/abs/2612.17766) | [RL] 🔧 daily 2026-12-14 |
| LAXE: Learning a Unified Latent Action Space across Embodiments | [link](https://arxiv.org/abs/2612.17745) | [世界模型] 🔧 daily 2026-12-14 |
| A Few Minutes of Robot Motion Make Location Words Usable for a VLA | [link](https://arxiv.org/abs/2612.23524) | [VLA后训] 🔧 daily 2026-12-16 |
| Leaping Beyond the Teacher via Reinforced On-Policy Distillation for Robotic Manipulation | [link](https://arxiv.org/abs/2612.26675) | [RL] 🔧 daily 2026-12-17 |
| Demonstration-Free VLA Adaptation by Inferring Actions from Task-Agnostic Probing | [link](https://arxiv.org/abs/2612.25949) | 🔧 daily 2026-12-17 |
| Rethinking High-Fidelity View Synthesis: Simple Homography Augmentation for Viewpoint-Robust VLAs | [link](https://arxiv.org/abs/2612.25825) | 🔧 daily 2026-12-17 |
| ADAPT-M: Adaptive Observation-Conditioned Priors for Multi-Task Robotic Manipulation | [link](https://arxiv.org/abs/2612.25728) | 🔧 daily 2026-12-17 |
| What Your Policy Cannot See: Robot Data Curation via Observability Estimation | [link](https://arxiv.org/abs/2612.29411) | 🔧 daily 2026-12-18 |
| One Space, Dynamically Many Detectors: OOD and Few-Shot Detection of Adversarial Inputs to VLA Policies, Toward Self-Evolving Robot Defenses | [link](https://arxiv.org/abs/2612.28459) | 🔧 daily 2026-12-18 |
| WAMology: What Matters in World Action Modeling | [link](https://tldr.takara.ai/p/2612.29375) | 🔧 daily 2026-12-19 |
| SpikeWAM: Spiking World-Action Model for Efficient Closed-Loop Planning | [link](https://tldr.takara.ai/p/2612.28804) | 📖 daily 2026-12-20 |
| One Advantage, Many Denoising Steps: Credit Assignment in Flow-VLA Reinforcement Learning | [link](https://arxiv.org/abs/2612.30083) | [RL] 🔧 daily 2026-12-21 |
| ManiCycle: Closing the Loop on Policy Self-Improvement with Weight Editing | [link](https://arxiv.org/abs/2612.30834) | [VLA后训] 🔧 daily 2026-12-21 |
| RoLT: Robot Learning with Text | [link](https://arxiv.org/abs/2612.30082) | 🔧 daily 2026-12-21 |
| PipeKV: Low-Latency Inference for Flow-Matching Robot Policies via Progressive KV Refresh | [link](https://arxiv.org/abs/2612.37657) | 🔧 daily 2026-12-23 |
| ReCycle: Training Visuomotor Diffusion Policies on Unlabeled Data with Cycle-Consistency | [link](https://arxiv.org/abs/2612.38769) | 🔧 daily 2026-12-24 |
| MF-OPD: On-Policy Distillation for Multi-Task Flow VLAs | [link](https://arxiv.org/abs/2612.41128) | [RL] 🔧 daily 2026-12-25 |
| EquiKey: Object-Centric SE(3)-Equivariant Keypose Guidance for One-Shot VLA Adaptation | [link](https://arxiv.org/abs/2612.40587) | 🔧 daily 2026-12-25 |
| SplatWorlds: Scaling Visual Environment Diversity with 3D Gaussian Splatting World Model for Generalizable Robot Manipulation | [link](https://tldr.takara.ai/p/2612.40948) | [世界模型] 🔧 daily 2026-12-26 |
| JASPER: Joint Action-State Prediction with Embedding Regularization | [link](https://tldr.takara.ai/p/2612.40588) | [世界模型] 📖 daily 2026-12-26 |
| Why Does Action Chunking Improve Behavioral Cloning Performance in Robotic Control? | [link](https://arxiv.org/abs/2608.02547) | 🔧 daily 2026-12-30 |
| Resume, Don't Restart: Replanning without Progress Regression in Action-Chunked Robot Policies | [link](https://arxiv.org/abs/2612.46317) | 🔧 daily 2026-12-30 |
| Idle-Frame Removal Can Erase Gripper Events: A Data-Export Pitfall in Vision-Language-Action Fine-Tuning | [link](https://arxiv.org/abs/2612.46019) | [VLA后训] 🔧 daily 2026-12-30 |
| Data, Training Duration and Repeatability: Real-Trained SO-101 Policies Evaluated in a Digital Twin | [link](https://arxiv.org/abs/2612.45470) | 🔧 daily 2026-12-30 |
| BasisMerge: Continual Merging of Vision-Language-Action Policies with Protected Singular Subspaces | [link](https://arxiv.org/abs/2612.47872) | 🔧 daily 2026-12-31 |
| CFG-DAgger: Learning from Corrections, Steering Away from Mistakes | [link](https://arxiv.org/abs/2612.51021) | 🔧 daily 2027-01-01 |
| MemoWrist: Spatial Memory for Real-Time Robot Manipulation with a Single Wrist Camera | [link](https://arxiv.org/abs/2612.49995) | [VLA后训] 🔧 daily 2027-01-01 |
| OpenLAM: A Latent Action Foundation Model for World Modeling and Robot Control | [link](https://arxiv.org/abs/2612.49308) | [世界模型] 🔧 daily 2027-01-01 |
| Pretrain the Editor: Towards Generalizable Action Editing for Robot Foundation Models | [link](https://arxiv.org/abs/2611.38517) | [RL] 🔧 daily 2027-01-02 |

### 數據

| 论文 | 链接 | 备注 |
|:---|:---|:---|
| MIND: Benchmarking Memory Consistency and Action Control in World Models | [link](https://tldr.takara.ai/p/2602.08025) | ⚡ daily 2026-02-15 |
| EgoScale: Scaling Dexterous Manipulation with Diverse Egocentric Human Data | [link](https://arxiv.org/abs/2602.16710) | 🔧 daily 2026-02-20 |
| Benchmarking the Effects of Object Pose Estimation and Reconstruction on Robotic Grasping Success | [link](https://tldr.takara.ai/p/2602.17101) | 🔧 daily 2026-02-21 |
| SAGE: Scalable Agentic 3D Scene Generation for Embodied AI | [link](https://arxiv.org/abs/2602.10116) | 🔧 daily 2026-03-26 \| repo: https://github.com/NVlabs/sage |
| BayesFP: Posterior Estimation for Flow-Based Policies via Feynman-Kac Sampling | [link](https://arxiv.org/abs/2606.21014) | 📖 daily 2026-10-13 |
| ARC: A Reasoning Recipe for Robot Foundation Models | [link](https://arxiv.org/abs/2610.12386v1) | 🔧 daily 2026-10-09 |
| HiPHI: A Large-Scale Benchmark for High-Precision Human Motion and Object Interaction | [link](https://content.knowledgehub.wiley.com/hiphi-a-large-scale-benchmark-for-high-precision-human-motion-and-object-interaction/) | 📖 daily 2026-10-12 |
| Test-Time Compute for Humanoid Behavior Foundation Models | [link](https://arxiv.org/abs/2610.14896v1) | 历史补收；公开日期未核定 \| 🔧 daily 2026-10-17 |
| Design and Evaluation of a Collaborative Teleoperation Interface for Multi-Operator Multi-Robot Systems in Challenging Environments | [link](https://arxiv.org/abs/2610.15001v1) | 历史补收；公开日期未核定 \| 📖 daily 2026-10-17 |
| Remembering What Matters for Long-Horizon Robotic World Models | [link](https://arxiv.org/abs/2610.14583v1) | 历史补收；公开日期未核定 \| 🔧 daily 2026-10-17 |
| EgoLive: A Large-Scale Egocentric Dataset from Real-World Human Tasks | [link](https://arxiv.org/abs/2604.23570v1) | 📖 数据采集专题补录 2026-10-25；首发 04-26；摘要／元数据核对 |
| AutoDex: An Automated Real-World System for Dexterous Grasping Data Collection | [link](https://arxiv.org/abs/2606.23689v1) | 📖 数据采集专题补录 2026-10-25；首发 06-22；公开代码／数据尚未在本批验收 |
| Scalable Behavior Cloning with Open Data, Training, and Evaluation (ABC) | [link](https://arxiv.org/abs/2606.27375v1) | 📖 数据采集专题补录 2026-10-25；首发 06-25；论文与当前数据卡规模分别记录 |
| EgoVerse: An Egocentric Human Dataset for Robot Learning from Around the World | [link](https://arxiv.org/abs/2604.07607v2) | 📖 数据采集专题补录 2026-10-25；首发 04-08、v2 07-07；不计为窗口内新首发 |
| HiFi-UMI: Learning Deployable Manipulation Policies from High-Fidelity UMI Data Alone | [link](https://arxiv.org/abs/2607.25895v1) | 📖 数据采集专题补录 2026-10-25；首发 07-28；公开子集与内部总库不混算 |
| Ego2Robot: Scalable Robot Data Synthesis from Egocentric Human Data | [link](https://arxiv.org/abs/2608.02580v1) | 📖 数据采集专题补录 2026-10-25；首发 08-03；合成／转化量不当作真机实采量 |
| Whole-Body UMI: Transferring UMI Manipulation Skills to Humanoid Whole-Body Manipulation via Real-Time Motion Generation | [link](https://arxiv.org/abs/2609.22829v2) | 📖 数据采集专题补录 2026-10-25；首发 09-19、v2 09-22；摘要／元数据核对 |
| PolyUMI: Accessible Visual-Tactile-Audio Data Collection for Object Inference and Manipulation | [link](https://arxiv.org/abs/2609.29760v2) | 🎯 tactile \| 📖 数据采集专题补录 2026-10-25；首发 09-24、v2 10-20；摘要与官方硬件入口核对 |
| Open-AoE: An Open Egocentric Manipulation Dataset and Toolchain for Embodied Learning | [论文](https://arxiv.org/abs/2607.14183) | 🔧 数据采集专题补录 2026-10-25；首发 2026-07-15；公开代码入口已读，未复现 \| repo: https://github.com/ant-research/Open-AoE |
| EgoExplorer: A Vision-Motion-Touch Observatory for Human Loco-Manipulation In Situ | [论文](https://arxiv.org/abs/2610.18872) | 🔧 数据采集专题补录 2026-10-25；首发 2026-10-13；公开代码入口已读，未复现 \| repo: https://github.com/InternRobotics/EgoExplorer |
| ModPack: Extensible Teleoperation Interface for Bimanual Mobile Manipulation | [论文](https://arxiv.org/abs/2607.19479) | 🔧 数据采集专题补录 2026-10-25；首发 2026-07-21；公开代码入口已读，未复现 \| repo: https://github.com/real-stanford/modpack |
| HumanNet: Scaling Human-centric Video Learning to One Million Hours | [论文](https://arxiv.org/abs/2605.06747) | 🔧 数据采集专题补录 2026-10-25；首发 2026-05-07；公开代码入口已读，未复现 \| repo: https://github.com/DAGroup-PKU/HumanNet |
| RCT: A Robot-Collected Touch-Vision-Language Dataset for Tactile Generalization | [论文](https://arxiv.org/abs/2606.31694) | 🔧 数据采集专题补录 2026-10-25；首发 2026-06-30；公开代码入口已读，未复现 \| repo: https://github.com/faerber-lab/RCT |
| RoboSTD: Zero-Shot Single-to-Dual Transfer via Sagittal Mirroring for Bimanual Learning | [link](https://arxiv.org/abs/2610.36685) | 🔧 daily 2026-10-28 |
| UMI-Live for In-The-Wild Bimanual Robotics Data Collection | [link](https://arxiv.org/abs/2610.39385) | 🔧 daily 2026-10-31 |
| AIRoA-0: Long-Horizon, Precise, Cross-Embodiment Manipulation from Handheld Data | [link](https://arxiv.org/abs/2611.03815) | 🔧 daily 2026-11-04 |
| EgoX: Egocentric Cross-Embodiment Manipulation with Embodiment Dreaming | [link](https://tldr.takara.ai/p/2611.16728) | 🔧 daily 2026-11-14 |
| RoboHarness-RL: Agentic Reinforcement Learning for VLM-Based Robot Manipulation | [link](https://arxiv.org/abs/2611.32016) | [RL] 🔧 daily 2026-11-25 |
| Neso: Unlocking Robot-Use Capability in LLMs Efficiently via Reinforcement Learning | [link](https://arxiv.org/abs/2612.02557) | [RL] 🔧 daily 2026-12-03 |
| EmbodiX: Robot morphology bridges task intent and robot-native action for embodied intelligence | [link](https://arxiv.org/abs/2612.07456) | 🔧 daily 2026-12-08 |
| Live Imitation: Robot Learning in Minutes | [link](https://arxiv.org/abs/2612.16126) | [RL] 🔧 daily 2026-12-11 |
| HWM-0 Technical Report: Scaling Robot Learning through Unified World Modeling | [link](https://arxiv.org/abs/2612.24933) | [世界模型] 🔧 daily 2026-12-16 |
| Semi-Supervised Inverse Dynamics Models: Labeling Human Videos with Robot Actions | [link](https://arxiv.org/abs/2612.40520) | [世界模型] 🔧 daily 2026-12-25 |
| MEMI: Reverse-Engineering What Robots Should Remember | [link](https://arxiv.org/abs/2612.48606) | 🔧 daily 2026-12-31 |

### 部署

| 论文 | 链接 | 备注 |
|:---|:---|:---|
| Efficient Long-Horizon Vision-Language-Action Models via Static-Dynamic Disentanglement | [link](https://arxiv.org/abs/2602.03983) | 📖 daily 2026-02-10 |
| FreqPolicy: Efficient Flow-based Visuomotor Policy via Frequency Consistency | [link](https://arxiv.org/abs/2506.08822) | 🔧 daily 2026-02-20 |
| EdgeNav-QE: QLoRA Quantization and Dynamic Early Exit for LAM-based Navigation on Edge Devices | [link](https://arxiv.org/abs/2602.15836) | 🔧 daily 2026-02-20 |
| Decoupled Latent Dynamics for Reconstruction-Free World Models | [link](https://tldr.takara.ai/p/2612.28582) | [世界模型] 📖 daily 2026-12-19 |

### Sim2Real

| 论文 | 链接 | 备注 |
|:---|:---|:---|
| LAP: Language-Action Pre-Training Enables Zero-shot Cross-Embodiment Transfer | [link](https://arxiv.org/abs/2602.10556) | ⚡ daily 2026-02-13 |
| RADAR: Benchmarking Vision-Language-Action Generalization via Real-World Dynamics, Spatial-Physical Intelligence, and Autonomous Evaluation | [link](https://arxiv.org/abs/2602.10980) | ⚡ daily 2026-02-13 |
| Sample-Efficient Real-World Dexterous Policy Fine-Tuning via Action-Chunked Critics and Normalizing Flows | [link](https://tldr.takara.ai/p/2602.09580) | 🔧 daily 2026-02-15 |
| Sim2real Image Translation Enables Viewpoint-Robust Policies from Fixed-Camera Datasets | [link](https://arxiv.org/abs/2601.09605) | 📖 daily 2026-02-17 |
| Direction Matters: Learning Force Direction Enables Sim-to-Real Contact-Rich Manipulation | [link](https://arxiv.org/abs/2602.14174) | 📖 daily 2026-02-18 |
| Dex4D: Task-Agnostic Point Track Policy for Sim-to-Real Dexterous Manipulation | [link](https://arxiv.org/abs/2602.15828) | ⚡ daily 2026-02-19 |
| RoboGene: Boosting VLA Pre-training via Diversity-Driven Agentic Framework for Real-World Task Generation | [link](https://arxiv.org/abs/2602.16444) | ⚡ daily 2026-02-20 |
| RobotZero: Learning Embodiment-Agnostic Action-Contact World Modeling from Human Videos | [link](https://arxiv.org/abs/2612.03019) | [世界模型] 🔧 daily 2026-12-03 |

### 觸覺

| 论文 | 链接 | 备注 |
|:---|:---|:---|
| Semantic-Contact Fields for Category-Level Generalizable Tactile Tool Manipulation | [link](https://arxiv.org/abs/2602.13833) | 📖 daily 2026-02-18 |
| TactAlign: Human-to-Robot Policy Transfer via Tactile Alignment | [link](https://arxiv.org/abs/2602.13579) | 📖 daily 2026-02-18 |
| Symmetry-Aware Fusion of Vision and Tactile Sensing via Bilateral Force Priors for Robotic Manipulation | [link](https://arxiv.org/abs/2602.13689) | 📖 daily 2026-02-18 |
| PEARS: Physical-Prior-Guided Efficient Adaptation via Failure Reasoning and Diffusion Steering for Tactile Manipulation | [link](https://arxiv.org/abs/2610.08784v1) | 🎯 tactile \| 🔧 daily 2026-10-07 |
| TouchScale: 500 Hours of Human Vision and Touch for Visual-Tactile Learning | [link](https://arxiv.org/abs/2610.10288v2) | 🎯 tactile \| 🔧 daily 2026-10-08 |
| OpenViTac: Learning and Benchmarking Visuo-Tactile Policies in a Unified Sim-and-Real Framework | [link](https://arxiv.org/abs/2610.10384v1) | 🎯 tactile \| 🔧 daily 2026-10-08 |
| TACROSS: An Efficient and Low-Cost Scalable Human Touch System Across Heterogeneous Tactile Sensors for Dexterous Robot Learning | [link](https://arxiv.org/abs/2610.11945v1) | 🎯 tactile \| 🔧 daily 2026-10-09 |
| DEFT-VLA: Stage-Localized Force Specialization for Contact-Rich Robotic Manipulation | [link](https://arxiv.org/abs/2610.14854) | 🎯 tactile \| 🔧 daily 2026-10-15 |
| Spark-0: Scaling Spatially Aligned Tactile Pretraining for Robot Dexterous Manipulation | [link](https://arxiv.org/abs/2610.22342) | 🎯 tactile \| 🔧 daily 2026-10-16 |
| N0-VTLA: Scaling Vision-Tactile-Language-Action Model with Latent Tactile Tokens | [论文 v1](https://arxiv.org/abs/2607.23782v1) | 🎯 tactile \| 🔧 补录 2026-10-18 \| [深度解读](../tactile/n0_vtla_latent_tactile_tokens_2026.md) |
| Ego2Contact: Predicting Touch from Egocentric Human Video for Contact-Rich Robot Manipulation | [link](https://arxiv.org/abs/2610.22932) | 🎯 tactile \| 🔧 daily 2026-10-19 |
| Touch Where It Matters: Learning Local Tactile Policies for Fine-Grained Gripper Control | [link](https://arxiv.org/abs/2610.24485) | 🎯 tactile \| 🔧 daily 2026-10-20 |
| Multi-Resolution Tactile Imitation Learning for Contact-Rich Robotic Manipulation | [link](https://arxiv.org/abs/2606.06281) | 🎯 tactile \| 🔧 daily 2026-10-22 |
| Training in Deployment: Human-in-the-loop Online Post-Training for Robot Manipulation | [link](https://arxiv.org/abs/2610.29264) | 🎯 tactile \| 🔧 daily 2026-10-22 |
| T-WLA: Bridging Slow Vision and Fast Touch | [link](https://arxiv.org/abs/2610.28814) | 🎯 tactile \| 🔧 daily 2026-10-22 |
| ForeTac: Predictive Contact Guidance for Generative Robot Policies | [link](https://arxiv.org/abs/2610.18118) | 🎯 tactile \| 🔧 daily 2026-10-21 |
| Physical Canvas: A Vision Tactile World Model For Robot Policy Evaluation And Learning | [link](https://arxiv.org/abs/2610.28613) | 🎯 tactile \| 🔧 daily 2026-10-21 |
| Reasoning as a Distribution: Generative Plan Latents for Vision-Language-Action Models | [link](https://arxiv.org/abs/2610.28166) | 🎯 tactile \| 🔧 daily 2026-10-21 |
| FORCA: A Force-Aware Coding Agent for Contact-Rich Robot Manipulation | [link](https://arxiv.org/abs/2610.31841) | 🎯 tactile \| 🔧 daily 2026-10-26 |
| RePO-VLA: Recovery-Driven Policy Optimization for Vision-Language-Action Models | [link](https://arxiv.org/abs/2605.09410) | 🎯 tactile \| 🔧 daily 2026-10-28 |
| Learning to Feel the Future: DreamTacVLA for Contact-Rich Manipulation | [link](https://arxiv.org/abs/2512.23864) | 🎯 tactile \| 🔧 daily 2026-10-28 |
| Tactus: Tactile & Pose Sensing Glove for Natural Dexterity Data Collection | [link](https://arxiv.org/abs/2610.39076) | 🎯 tactile \| 🔧 daily 2026-10-31 |
| This Disembodied Hand Is All the Robot You Need | [link](https://spectrum.ieee.org/walking-robotic-hand) | 🎯 tactile \| 📖 daily 2026-11-01 |
| TacClaw-Infinity: A Large-Scale Vision-Tactile-Language-Action Dataset for Dexterous Manipulation | [link](https://arxiv.org/abs/2610.20320) | 🎯 tactile \| 🔧 daily 2026-11-02 |
| Bridging the Morphology Gap: Adapting VLA Models to Dexterous Manipulation via Intent-Conditioned Fine-Tuning | [link](https://arxiv.org/abs/2606.12109) | 🎯 tactile \| 🔧 daily 2026-11-05 |
| Which Physical Tactile Cues Matter for Contact-Rich Imitation Learning? A Controlled Real-Robot Study | [link](https://arxiv.org/abs/2611.06673) | 🎯 tactile \| 🔧 daily 2026-11-05 |
| VTAM: Efficient Visuo-Tactile World-Action Models for Contact-Rich Manipulation without Tactile Pretraining | [link](https://arxiv.org/abs/2603.23481) | 🎯 tactile \| 🔧 daily 2026-11-06 |
| TactileLab: Sim-to-Real Dexterous Robot Manipulation with Efficient Shear-Sensitive Tactile Simulation | [link](https://arxiv.org/abs/2611.07881) | 🎯 tactile \| 🔧 daily 2026-11-06 |
| MDF++: Visuo-Tactile World Action Model with End-to-end Representation Learning | [link](https://arxiv.org/abs/2611.09293) | 🎯 tactile \| 🔧 daily 2026-11-09 |
| DexSeed: Expanding Human Hand-Object Interactions into Robot Demonstrations for Dexterous Policy Learning | [link](https://arxiv.org/abs/2611.14092) | 🎯 tactile \| 🔧 daily 2026-11-11 |
| TouchTwin: Scaling Human Touch Data via Real-to-Sim-to-Real | [link](https://arxiv.org/abs/2611.17619) | 🎯 tactile \| 🔧 daily 2026-11-16 |
| TouchBridge: Tactile-Conditioned Human-to-Robot Transfer for Dexterous Manipulation | [link](https://arxiv.org/abs/2610.40349) | 🎯 tactile \| 🔧 daily 2026-11-18 |
| CoRA-VTLA: Contact-Guided Attention and Queryable Response Memory for Tactile Post-Training | [link](https://arxiv.org/abs/2611.23963) | 🎯 tactile \| 🔧 daily 2026-11-19 |
| 3DTouch: A Tactile-aware VLA Model with 3D Geometric Relations for Dexterous Manipulation | [link](https://arxiv.org/abs/2611.23961) | 🎯 tactile \| 🔧 daily 2026-11-19 |
| Finetuning VLAs for Dexterous Manipulation: The Right Checkpoint Is All You Need | [link](https://arxiv.org/abs/2611.23676) | 🎯 tactile \| 🔧 daily 2026-11-19 |
| TacInno: Teaching Vision-Language-Action Models the Contact Dynamics Beyond Vision and Action | [link](https://arxiv.org/abs/2611.26405) | 🎯 tactile \| 🔧 daily 2026-11-20 |
| Coherent Moment Propagation: Epistemic Uncertainty for Pre-trained Robot Policies | [link](https://arxiv.org/abs/2611.26855) | 🎯 tactile \| 🔧 daily 2026-11-23 |
| FORTH: Grounding Tactile VLA Execution via Forward-Only Proxy-Control Pairing | [link](https://arxiv.org/abs/2611.26744) | 🎯 tactile \| 🔧 daily 2026-11-23 |
| ViTacLab: Physically Consistent Visuo-Tactile Simulation, Benchmarking, and Representation Learning for Robotic Manipulation | [link](https://arxiv.org/abs/2611.32476) | 🎯 tactile \| 🔧 daily 2026-11-25 |
| CoTacWAM: Joint Modeling of Vision and Touch for Robotic Manipulation | [link](https://arxiv.org/abs/2611.34117) | 🎯 tactile \| 🔧 daily 2026-11-26 |
| COMPASS: Bridging Agentic Reasoning and Dexterous Policies via Compiled Task Fields | [link](https://arxiv.org/abs/2611.37941) | 🎯 tactile \| 🔧 daily 2026-12-01 |
| TouchMem: Improving Embodied Coding Agents with Tactile Memory | [link](https://arxiv.org/abs/2612.01109) | 🎯 tactile \| 🔧 daily 2026-12-02 |
| TickTac: Long-Context Tactile Diffusion Policy | [link](https://arxiv.org/abs/2612.00926) | 🎯 tactile \| 🔧 daily 2026-12-02 |
| UA-WAM: Unified Action Representation For World Action Model | [link](https://arxiv.org/abs/2612.03374) | 🎯 tactile \| 🔧 daily 2026-12-03 |
| Act with Sight, Verify by Touch: Adapting VLAs to Object Insertion via Tactile Memory Retrieval | [link](https://arxiv.org/abs/2612.05625) | 🎯 tactile \| 🔧 daily 2026-12-04 |
| Learning Task Completion: Unified Training for VLA and Egocentric Video | [link](https://tldr.takara.ai/p/2612.05789) | 🎯 tactile \| 🔧 daily 2026-12-06 |
| TRACE: Tracking Intra- and Inter-Chunk Evolution via Action-to-Action Attention for VLA Failure Detection | [link](https://arxiv.org/abs/2612.06941) | 🎯 tactile \| 🔧 daily 2026-12-07 |
| ViTacDex: Visuo-Tactile Policy Learning for Dexterous In-hand Object Reorientation | [link](https://arxiv.org/abs/2612.12760) | 🎯 tactile \| 🔧 daily 2026-12-09 |
| Bridging the Near-Field Blind Spot: Phase-Selective Geometric Guidance for Dexterous VLAs | [link](https://arxiv.org/abs/2612.12606) | 🎯 tactile \| 🔧 daily 2026-12-09 |
| Game Agents Are Zero-Shot Robot Agents: Gamified Embodiment Alignment for Contact-Rich Manipulation | [link](https://tldr.takara.ai/p/2612.10228) | 🎯 tactile \| 🔧 daily 2026-12-09 |
| GeoRefiner: Geometry-Conditioned Plug-and-Play Action Refinement for Vision-Language-Action Models | [link](https://arxiv.org/abs/2612.16438) | 🎯 tactile \| 🔧 daily 2026-12-12 |
| Dataset as Policy: Generalizing Dexterity through Agentic Composition | [link](https://tldr.takara.ai/p/2612.14378) | 🎯 tactile \| 🔧 daily 2026-12-11 |
| Camera is All You Need: Teaching VLA Contact-rich Manipulation without Force Sensors | [link](https://arxiv.org/abs/2612.24864) | 🎯 tactile \| 🔧 daily 2026-12-16 |
| UViP: Learning Action-Aligned Sensor Utility for Adaptive Visuotactile Manipulation | [link](https://arxiv.org/abs/2612.23979) | 🎯 tactile \| 🔧 daily 2026-12-16 |
| Acoustic-Video Perception for Robot Manipulation with Occluded Contact Dynamics | [link](https://arxiv.org/abs/2612.28126) | 🎯 tactile \| 🔧 daily 2026-12-18 |
| TacFRS: Plug-in Flow Reversal for High-Frequency Tactile Revision of VLA Models | [link](https://arxiv.org/abs/2612.30045) | 🎯 tactile \| 🔧 daily 2026-12-21 |
| DexPrism: Decoupling Demonstration Futures into Latent Anticipation and Flow Correction for Dexterous VLAs | [link](https://arxiv.org/abs/2612.29869) | 🎯 tactile \| 🔧 daily 2026-12-21 |
| ForceSteer: Force-Guided Noise and Compliance Steering for Real-World VLA Reinforcement Learning | [link](https://arxiv.org/abs/2612.37085) | 🎯 tactile \| 🔧 daily 2026-12-23 |
| TouchICL: Efficient and Evolving Tactile In-Context Learning for Contact-Rich Robot Manipulation | [link](https://arxiv.org/abs/2612.37035) | 🎯 tactile \| 🔧 daily 2026-12-23 |
| CAFT: Unified Tactile Encoding with Contact-Anchored Force over Time | [link](https://arxiv.org/abs/2612.36765) | 🎯 tactile \| 🔧 daily 2026-12-23 |
| PrintTac: Reproducible Tactile Fingertips for Scalable Robot Learning | [link](https://arxiv.org/abs/2612.39576) | 🎯 tactile \| 🔧 daily 2026-12-24 |
| SuTaR: Surrogate-Guided Tactile Residual Learning for Vision-Language-Action Models | [link](https://arxiv.org/abs/2612.40558) | 🎯 tactile \| 🔧 daily 2026-12-25 |
| Virtual Hand: Test-Time Grasp Canonicalization for Sim-Trained VLAs in Precision Insertion | [link](https://arxiv.org/abs/2612.40013) | 🎯 tactile \| 🔧 daily 2026-12-25 |
| Digitizing force-assisted clinical manipulation and procedure via a wireless, multimodal tactile glove | [link](https://www.nature.com/articles/s41467-026-79749-2) | 🎯 tactile \| 📖 daily 2026-12-28 |
| High-accuracy Braille interaction through synaptic tactile visualization and optical neural network processing | [link](https://www.nature.com/articles/s41467-026-80330-0) | 🎯 tactile \| 📖 daily 2026-12-28 |
| Where and When to Steer: Training-Free Dual-Space Guidance for Vision-Language-Action Policies | [link](https://arxiv.org/abs/2612.45862) | 🎯 tactile \| 🔧 daily 2026-12-30 |
| When the Robot's Eye is Captured: Diagnosing and Suppressing Object-Anchored Visual Shortcuts in Deployed Robot Foundation Models | [link](https://arxiv.org/abs/2612.48454) | 🎯 tactile \| 🔧 daily 2026-12-31 |
| PiVLA: Physical-Interaction-aware Vision-Language-Action Policy for Force-Sensitive Manipulation | [link](https://arxiv.org/abs/2612.49205) | 🎯 tactile \| 🔧 daily 2027-01-01 |

### 其他

| 论文 | 链接 | 备注 |
|:---|:---|:---|

| SCALE | [link](https://www.arxiv.org/abs/2602.04208) | 📖 daily 2026-02-11 |
| SceneSmith: Agentic Generation of Simulation-Ready Indoor Scenes | [link](https://arxiv.org/abs/2602.09153) | 📖 daily 2026-02-12 |
| NavDreamer: Video Models as Zero-Shot 3D Navigators | [link](https://arxiv.org/abs/2602.09765) | 📖 daily 2026-02-12 |
| Scaling World Model for Hierarchical Manipulation Policies | [link](https://arxiv.org/abs/2602.10983) | ⚡ daily 2026-02-13 |
| From Representational Complementarity to Dual Systems: Synergizing VLM and Vision-Only Backbones for End-to-End Driving | [link](https://arxiv.org/abs/2602.10719) | 📖 daily 2026-02-13 |
| Towards Learning a Generalizable 3D Scene Representation from 2D Observations | [link](https://arxiv.org/abs/2602.10943) | 📖 daily 2026-02-13 |
| The Observer Effect in World Models: Invasive Adaptation Corrupts Latent Physics | [link](https://tldr.takara.ai/p/2602.12218) | ⚡ daily 2026-02-14 |
| Agent World Model: Infinity Synthetic Environments for Agentic Reinforcement Learning | [link](https://tldr.takara.ai/p/2602.10090) | ⚡ daily 2026-02-16 |
| Real-to-Sim for Highly Cluttered Environments via Physics-Consistent Inter-Object Reasoning | [link](https://arxiv.org/abs/2602.12633) | 📖 daily 2026-02-17 |
| Scaling Single Human Demonstrations for Imitation Learning using Generative Foundational Models | [link](https://arxiv.org/abs/2602.12734) | 📖 daily 2026-02-17 |
| CLOT: Closed-Loop Global Motion Tracking for Whole-Body Humanoid Teleoperation | [link](https://arxiv.org/abs/2602.15060) | ⚡ daily 2026-02-19 |
| MeshMimic: Geometry-Aware Humanoid Motion Learning through 3D Scene Reconstruction | [link](https://arxiv.org/abs/2602.15733) | 🔧 daily 2026-02-19 |
| Feasibility-aware Imitation Learning from Observation with Multimodal Feedback | [link](https://arxiv.org/abs/2602.15351) | 🔧 daily 2026-02-19 |
| One Agent to Guide Them All: Empowering MLLMs for Vision-and-Language Navigation via Explicit World Representation | [link](https://arxiv.org/abs/2602.15400) | 📖 daily 2026-02-19 |
| Continual uncertainty learning | [link](https://tldr.takara.ai/p/2602.17174) | 🔧 daily 2026-02-21 |
| USER: A Unified and Extensible System for Real-World Online Policy Learning in Embodied AI | [link](https://arxiv.org/abs/2602.07837) | [世界模型] 📖 daily 2026-10-13 |
| UniWALM: Unified World Action Language Model for Embodied Robot Control | [link](https://arxiv.org/abs/2610.28626) | 🔧 daily 2026-10-21 |
| TOPS: Reshaping Flow Source and Transport for Multi-Task Robot Manipulation | [link](https://arxiv.org/abs/2610.36694) | 🔧 daily 2026-10-28 |
| DRIFT: A Residual Flow Adapter for Decoding Continuous Outputs in Vision-Language Models | [link](https://arxiv.org/abs/2606.05758) | [VLA后训] 🔧 daily 2026-10-29 |
| EgoGeneralist: Unifying Egocentric Action-Video Tasks through Video-Native Modeling | [link](https://tldr.takara.ai/p/2611.08477) | [世界模型] 📖 daily 2026-11-07 |
| InSync: Aligning System 1 and System 2 in Agentic Robotics via Reinforcement Learning | [link](https://arxiv.org/abs/2612.04415) | [RL] 🔧 daily 2026-12-04 |
| Support-Constrained RL Enables Real-World Policy Improvement without Real-World Experience | [link](https://arxiv.org/abs/2606.27475) | [RL] 🔧 daily 2026-12-14 |
| Improving Generalist Policies via Contrastive Flow at Test-Time | [link](https://arxiv.org/abs/2612.27445) | 🔧 daily 2026-12-18 |
| Small drones: From agile flight to embodied autonomy | [link](https://www.science.org/doi/abs/10.1126/scirobotics.ael8602?af=R) | 📖 daily 2026-12-27 |
| WorldShop: Training-Free Scene Editing for Interactive World Models | [link](https://tldr.takara.ai/p/2612.41455) | [世界模型] 📖 daily 2026-12-26 |
| Exploring nonlinear body oscillations for natural quadruped gaits | [link](https://www.nature.com/articles/s42256-026-01320-x) | 📖 daily 2026-12-29 |
| Soft yet effective robots via holistic co-design | [link](https://www.nature.com/articles/s42256-026-01357-y) | 📖 daily 2026-12-29 |
| PreMo: Decoding Motion Trajectory from Frozen Vision Language Models for Robot Manipulation | [link](https://arxiv.org/abs/2612.47921) | 🔧 daily 2026-12-31 |
