# 🔧 Workshop — 部署与硬件

> 从仿真到真机，从 paper 到产品。

📚 下方为导读选编；[完整目录与当前文档数](#theory-complete-index)见文末。

**阅读建议**：本目录偏重论文与方法解读。准备动手时，先到[真机部署目录](../../deployment/README.md)查硬件、标定、数据与调试，再回来对照[部署研究主线](./deployment_mainline.md)。

## 🚀 从哪里开始？

| 你是谁 | 推荐 | 为什么 |
|--------|------|--------|
| 🆕 新手 | [Robot Hardware Selection Pricing](../../deployment/robot_hardware_selection_pricing.md) | 硬件选型 + 成本 |
| 🛠️ 工程师 | [RViz 调试指南](../../deployment/rviz_for_vla_engineering.md) | 观察坐标系、感知与执行状态 |
| 🔬 研究者 | [Agent 架构部署指南](../../deployment/agent_architecture_deployment_guide.md) | 对照规划、策略与控制的职责边界 |

## 📚 主线 / 工具文章

- [**Deployment Mainline**](./deployment_mainline.md)

---

## 🗂️ 深度文章（按主题分组）

### 跨本体 / 边缘部署 <code>1</code>

- [Roboecc Multi Factor Aware Edge Cloud Collaborative Deployme](./roboecc_multi_factor_aware_edge_cloud_collaborative_deployme_dissection.md)

### 仿真平台 <code>1</code>

- [Isaac Lab](./isaac_lab.md)

### Dexterous / 灵巧手 <code>8</code>

- [Blada Bridging Language To Functional Dexterous Actions With](./blada_bridging_language_to_functional_dexterous_actions_with_dissection.md)
- [Dexterous Hand Industry Cicc 05](./dexterous_hand_industry_cicc_05.md)
- [Dexterous Hand Mechanics](./dexterous_hand_mechanics.md)
- [Dexterous Hands Open Can Cards Data Pyramid](./dexterous_hands_open_can_cards_data_pyramid.md)
- [Gr Dexter Bimanual Dexterous VLA](./gr_dexter_bimanual_dexterous_vla.md)
- [Handful Sequential Grasp Conditioned Dexterous Manipulation](./handful_sequential_grasp_conditioned_dexterous_manipulation_dissection.md)
- [House Of Dextra Cross Embodied Co Design For Dexterous Hands](./house_of_dextra_cross_embodied_co_design_for_dexterous_hands_dissection.md)
- [Lightning Grasp Contact Fields Procedural Dexterous Grasp Synthesis 2025](./lightning_grasp_contact_fields_procedural_dexterous_grasp_synthesis_2025.md)

### 🗃️ 其他深度文章 <code>14</code>

- [Dexgrasp Zero A Morphology Aligned Policy For Zero Shot Cros](./dexgrasp_zero_a_morphology_aligned_policy_for_zero_shot_cros_dissection.md)
- [Dockanywhere Data Efficient Visuomotor Policy Learning For M](./dockanywhere_data_efficient_visuomotor_policy_learning_for_m_dissection.md)
- [Equibim Learning Symmetry Equivariant Policy For Bimanual Ma](./equibim_learning_symmetry_equivariant_policy_for_bimanual_ma_dissection.md)
- [Grasp Algorithms](./grasp_algorithms.md)
- [Industry Paths To Generalization](./industry_paths_to_generalization.md)
- [Iterative Compositional Data Generation For Robot Control](./iterative_compositional_data_generation_for_robot_control_dissection.md)
- [Nvidia Ai 5 Layer Cake Infrastructure 2026](./nvidia_ai_5_layer_cake_infrastructure_2026.md)
- [Nvidia Physical Ai Autonomous Driving 2026](./nvidia_physical_ai_autonomous_driving_2026.md)
- [Physical Intelligence Layer Robot Api 2026](./physical_intelligence_layer_robot_api_2026.md)
- [Robopocket Robot Free Instant Policy Iteration Phone 2026](./robopocket_robot_free_instant_policy_iteration_phone_2026.md)
- [Robot Control](./robot_control.md)
- [Robot Dynamics Classification](./robot_dynamics_classification.md)
- [Robotics Open Source Infrastructure](./robotics_open_source_infrastructure.md)
- [Towards Deploying VLA Without Fine Tuning Plug And Play Infe](./towards_deploying_vla_without_fine_tuning_plug_and_play_infe_dissection.md)

---

## 🔗 跨 Realm 導航

[← Back to Theory Index](../README.md) · [↑ VLA-Handbook 主頁](../../README.md)

[🏛️](../vla-core/README.md) · [🌍](../world-model/README.md) · [🧠](../planning/README.md) · [🎮](../rl/README.md) · [🤚](../tactile/README.md) · [👁️](../perception/README.md) · [🏗️](../foundation/README.md) · [🌊](../diffusion-flow/README.md) · [🔬](../frontier/README.md)

---

<!-- VLA:THEORY-NAV:BEGIN -->
<a id="theory-complete-index"></a>
## 完整目录（自动更新）

> 上方保留人工导读与主题分组。本节列出本目录内全部 Git 已追踪 Markdown 文件，包含综述与索引，不含 README。按文件路径排序。

**共 59 份文档。**

- [MoGAP：用运动引导的非对称预测把视频扩散模型适配成机器人策略（Adapting Video Models for Robot Control via Motion-guided Asymmetric Prediction）](./adapting_video_models_for_robot_control_via_motion_guided_as_dissection.md)
- [AEGIS：物理 AI 的備份反射機制 (A Backup Reflex for Physical AI)](./aegis_a_backup_reflex_for_physical_ai_dissection.md)
- [AnyViewDex：純 RGB 觀測下的視角不變靈巧操作 (AnyViewDex: View-Invariant Dexterous Manipulation from RGB Observations)](./anyviewdex_view_invariant_dexterous_manipulation_from_rgb_ob_dissection.md)
- [AutoBio+：真实生物实验室中动态实验现象的灵巧操作基准 (AutoBio+: Benchmarking Dexterous Manipulation with Dynamic Experimental Phenomena in Realistic Laboratories)](./autobio_benchmarking_dexterous_manipulation_with_dynamic_exp_dissection.md)
- [BLaDA：在 3DGS 场中桥接语言与功能性灵巧动作 (BLaDA: Bridging Language to Functional Dexterous Actions within 3DGS Fields)](./blada_bridging_language_to_functional_dexterous_actions_with_dissection.md)
- [近场盲区补全：面向灵巧 VLA 的相位选择性几何引导 (Bridging the Near-Field Blind Spot: Phase-Selective Geometric Guidance for Dexterous VLAs)](./bridging_the_near_field_blind_spot_phase_selective_geometric_dissection.md)
- [免费的柔顺：用双边遥操作学习可辨识阻抗 (Compliance for Free: Learning Identifiable Impedance via Bilateral Teleoperation)](./compliance_for_free_learning_identifiable_impedance_via_bila_dissection.md)
- [数据投毒加速硬件疲劳：数据中心机器人学习的安全盲点 (Data Poisoning That Accelerates Hardware Fatigue in Data-Centric Robot Learning)](./data_poisoning_that_accelerates_hardware_fatigue_in_data_cen_dissection.md)
- [🔧 部署与硬件 — 实战落地主线总纲](./deployment_mainline.md)
- [DexCanvas：把人类演示补成带接触力的灵巧操作数据 (DexCanvas: Bridging Human Demonstrations and Robot Learning for Dexterous Manipulation)](./dexcanvas_bridging_human_demonstrations_and_robot_learning_f_dissection.md)
- [DexGrasp-Zero：形态对齐的零样本跨本体灵巧抓取策略 (DexGrasp-Zero: A Morphology-Aligned Policy for Zero-Shot Cross-Embodiment Dexterous Grasping)](./dexgrasp_zero_a_morphology_aligned_policy_for_zero_shot_cros_dissection.md)
- [DexSeed：把人类手–物交互扩展成灵巧机器人示范 (DexSeed: Expanding Human Hand–Object Interactions into Robot Demonstrations for Dexterous Policy Learning)](./dexseed_expanding_human_hand_object_interactions_into_robot_dissection.md)
- [中金人机系列05（灵巧手）→ VLA/控制/硬件的“可计算约束”框架（理论侧整理）](./dexterous_hand_industry_cicc_05.md)
- [灵巧手机械学深度解析 (Dexterous Hand Mechanics) — 修订整合版 v2](./dexterous_hand_mechanics.md)
- [机器人开可乐/发牌有多难？灵巧手：硬件路线 × 接触数学 × 数据金字塔（访谈摘录整理）](./dexterous_hands_open_can_cards_data_pyramid.md)
- [DexWAC：把世界模型、Actor 与 Critic 绑进一个共享前缀 (DexWAC: A Unified World–Actor–Critic Model for Dexterous Robot Manipulation)](./dexwac_a_unified_world_actor_critic_model_for_dexterous_robo_dissection.md)
- [DITTO-X：面向灵巧操作的正向与反向遥操作及人类干预 (DITTO-X: Forward and Reverse Teleoperation for Dexterous Manipulation and Human Intervention)](./ditto_x_forward_and_reverse_teleoperation_for_dexterous_mani_dissection.md)
- [DockAnywhere: 通过演示生成提升移动操作数据效率 (DockAnywhere: Data-Efficient Visuomotor Policy Learning for Mobile Manipulation via Novel Demonstration Generation)](./dockanywhere_data_efficient_visuomotor_policy_learning_for_m_dissection.md)
- [EchoVLA：协同声明式记忆赋能移动操作 (EchoVLA: Robotic Vision-Language-Action Model with Synergistic Declarative Memory for Mobile Manipulation)](./echovla_robotic_vision_language_action_model_with_synergisti_dissection.md)
- [EquiBim：双臂操作中的对称等变策略学习 (EquiBim: Learning Symmetry-Equivariant Policy for Bimanual Manipulation)](./equibim_learning_symmetry_equivariant_policy_for_bimanual_ma_dissection.md)
- [EquiDexFlow：接触约束的 SE(3) 等变灵巧抓取生成流 (EquiDexFlow: Contact-Grounded SE(3)-Equivariant Dexterous Grasp Generative Flows)](./equidexflow_contact_grounded_se_equivariant_dexterous_grasp_dissection.md)
- [FlashDexRetarget：多動作重定向加速靈巧操作資料生成 (FlashDexRetarget: Accelerating Dexterous Manipulation Data Generation through Multi-Motion Retargeting)](./flashdexretarget_accelerating_dexterous_manipulation_data_ge_dissection.md)
- [让行为流起来：Koopman 行为模型作为视觉运动灵巧操作的伪规划器 (Going with the Flow: Koopman Behavioral Models as Pseudo Planners for Visuo-Motor Dexterity)](./going_with_the_flow_koopman_behavioral_models_as_pseudo_plan_dissection.md)
- [GR-Dexter（ByteDance Seed）：把 VLA 扩展到高自由度灵巧手的“硬件-数据-模型”全栈框架](./gr_dexter_bimanual_dexterous_vla.md)
- [抓取算法与仿真平台 (Grasp Algorithms &amp; Simulation Platforms)](./grasp_algorithms.md)
- [跨具身灵巧操作中的 Robot-Use Agent 能力边界：GrimoDex 拆解 (GrimoDex: How Far Can Robot-Use Agents Reach in Cross-Embodiment Dexterous Manipulation?)](./grimodex_how_far_can_robot_use_agents_reach_in_cross_embodim_dissection.md)
- [手在环中：通过无缝手-臂干预改善 VLA 灵巧操作策略 (Hand-in-the-Loop: Improving VLA Policies for Dexterous Manipulation via Seamless Hand-Arm Intervention)](./hand_in_the_loop_improving_vla_policies_for_dexterous_manipu_dissection.md)
- [HANDFUL：资源感知的序列灵巧操作 (Sequential Grasp-Conditioned Dexterous Manipulation with Resource Awareness)](./handful_sequential_grasp_conditioned_dexterous_manipulation_dissection.md)
- [人类-机器人对齐表征学习：用配对桥接把人类视频变成 VLA 监督 (HARP-VLA: Human-Robot Aligned Representation Learning for Vision-Language-Action Model)](./harp_vla_human_robot_aligned_representation_learning_for_vis_dissection.md)
- [House of Dextra: 灵巧手机器人形态 - 控制协同设计 (House of Dextra: Cross-embodied Co-design for Dexterous Hands)](./house_of_dextra_cross_embodied_co_design_for_dexterous_hands_dissection.md)
- [以腕部视角人类演示构建跨灵巧手可复用数据接口 (Human2Dex: Dexterous Robot Learning from Wrist-Centric Human Demonstrations)](./human2dex_dexterous_robot_learning_from_wrist_centric_human_dissection.md)
- [产业视角：通用性与“元学习”路径（从一张路线图说起）](./industry_paths_to_generalization.md)
- [Isaac Lab: GPU 加速的多模态机器人学习仿真框架](./isaac_lab.md)
- [迭代组合式数据生成用于机器人控制 (Iterative Compositional Data Generation for Robot Control)](./iterative_compositional_data_generation_for_robot_control_dissection.md)
- [JitterVLA：面向 VLA 驱动机器人操作运动质量的回放基准 (JitterVLA: A Replay Benchmark for Motion Quality in VLA-Driven Human-Robot Manipulation)](./jittervla_a_replay_benchmark_for_motion_quality_in_vla_drive_dissection.md)
- [从单条视频学习“去哪里”：未见多房间布局中的移动操作泛化 (Knowing Where to Go: Generalizing Mobile Manipulation to Unseen Environments from a Single Video)](./knowing_where_to_go_generalizing_mobile_manipulation_to_unse_dissection.md)
- [学习真实杂乱场景中的接触表示以实现通用机器人抓取 (Learning Contact Representations in Real-World Clutter for Universal Robotic Grasping)](./learning_contact_representations_in_real_world_clutter_for_u_dissection.md)
- [用接触力旋量把人类示范迁移到灵巧操作策略 (Learning Dexterous Manipulation Using Contact Wrench Guidance From Human Demonstration)](./learning_dexterous_manipulation_using_contact_wrench_guidanc_dissection.md)
- [仅凭本体感知实现灵巧手内操作：本体感知 Transformer (Learning Robust Dexterous In-Hand Manipulation from Joint Sensors with Proprioceptive Transformer)](./learning_robust_dexterous_in_hand_manipulation_from_joint_se_dissection.md)
- [Lightning Grasp：Contact Field 驱动的超高速灵巧手抓取合成 (Lightning Grasp: Procedural Grasp Synthesis with Contact Fields)](./lightning_grasp_contact_fields_procedural_dexterous_grasp_synthesis_2025.md)
- [Mana：铰接工具的灵巧操作 (Dexterous Manipulation of Articulated Tools)](./mana_dexterous_manipulation_of_articulated_tools_dissection.md)
- [MAVP：地圖感知視運動策略 — 讓移動操作機器人「知道自己站在哪」 (MAVP: Map-Aware Visuomotor Policies for Mobile Manipulation)](./mavp_map_aware_visuomotor_policies_for_mobile_manipulation_dissection.md)
- [混合帧策略：双臂移动操作的多帧动作去噪 (Mixture of Frames Policy: Multi-Frame Action Denoising for Bimanual Mobile Manipulation)](./mixture_of_frames_policy_multi_frame_action_denoising_for_bi_dissection.md)
- [MobiAgent：长时程移动操作的双环递归策略自改进 (MobiAgent: Dual-Loop Recursive Policy Self-Improvement for Long-Horizon Mobile Manipulation)](./mobiagent_dual_loop_recursive_policy_self_improvement_for_lo_dissection.md)
- [MobileEgo Anywhere：用消费级手机采集长视界第一人称数据 (MobileEgo Anywhere: Open Infrastructure for long horizon egocentric data on commodity hardware)](./mobileego_anywhere_open_infrastructure_for_long_horizon_egoc_dissection.md)
- [无接触，无担忧：通过视觉和本体感估计灵巧操作中的接触力 (NoContactNoWorries: Estimating Contact through Vision and Proprioception for In-Hand Dexterous Manipulation)](./nocontactnoworries_estimating_contact_through_vision_and_pro_dissection.md)
- [NVIDIA 的 AI 五层蛋糕：从能源到机器人应用的基础设施观 (AI Is a 5-Layer Cake)](./nvidia_ai_5_layer_cake_infrastructure_2026.md)
- [英伟达物理 AI 的第一刀：为什么先砍向汽车 (Why NVIDIA's First Physical AI Wedge Hits Cars First)](./nvidia_physical_ai_autonomous_driving_2026.md)
- [Physical Intelligence Layer：机器人基础模型 API 的产品化范式 (The Physical Intelligence Layer)](./physical_intelligence_layer_robot_api_2026.md)
- [RoboECC: VLA 模型的多因素感知云边协同部署框架 (RoboECC: Multi-Factor-Aware Edge-Cloud Collaborative Deployment for VLA Models)](./roboecc_multi_factor_aware_edge_cloud_collaborative_deployme_dissection.md)
- [RoboPocket：把“机器人博士”装进口袋的无本体即时策略迭代 (RoboPocket: Improve Robot Policies Instantly with Your Phone)](./robopocket_robot_free_instant_policy_iteration_phone_2026.md)
- [机械臂运动学、动力学与控制 (Robot Arm Kinematics, Dynamics &amp; Control)](./robot_control.md)
- [机器人动力学系统分类 (Classification of Robot Dynamical Systems)](./robot_dynamics_classification.md)
- [机器人“开源基建”三分法：成果展示 / 生态绑定 / 基础设施（以 RoboParty Roboto\_Origin 为例）](./robotics_open_source_infrastructure.md)
- [T(R,O) Grasp++：杂乱场景下的跨本体灵巧抓取规模化 (T(R,O) Grasp++: Cross-Embodiment Dexterous Grasping in Cluttered Environments at Scale)](./t_grasp_cross_embodiment_dexterous_grasping_in_cluttered_env_dissection.md)
- [无需微调部署 VLA：即插即用推理时策略引导 (Towards Deploying VLA without Fine-Tuning: Plug-and-Play Inference-Time VLA Policy Steering via Embodied Evolutionary Diffusion)](./towards_deploying_vla_without_fine_tuning_plug_and_play_infe_dissection.md)
- [高自由度灵巧手的 VLA 后训练四段式流程 (Towards High-DoF Dexterous Manipulation through VLA Post-Training)](./towards_high_dof_dexterous_manipulation_through_vla_post_tra_dissection.md)
- [VisForce：以視覺接地當前與期望力，實現目標條件式靈巧操作 (VisForce: Visual Grounding of Current and Desired Forces for Goal-Conditioned Dexterous Manipulation)](./visforce_visual_grounding_of_current_and_desired_forces_for_dissection.md)
- [边缘 VLA 的时间去哪了：VLA-HWBench 七阶段延迟解剖 (VLA-HWBench: Where the Time Goes When VLA Models Run on Edge Hardware)](./vla_hwbench_where_the_time_goes_when_vla_models_run_on_edge_dissection.md)

<!-- VLA:THEORY-NAV:END -->
