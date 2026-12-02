🤔 *双周反思* | 2026-11-19 – 2026-12-02

_读完没立场 = 这两周在消费而不在研究_

━━━ 趋势与判断 ━━━

1️⃣ 本期 264 篇热点论文里，标题带 *WAM / World-Action Model* 的有 23 篇，几乎是同一周里「又出了一个 WAM」。但 SOTA 追踪里 CALVIN/LIBERO/RoboCasa 的领先条目，模型名分别是 *Xiaomi-Robotics-0*、*LaST-R1*、*WorldBridge*、*Phoenix-MWA*——后半段基本不是 WAM。你押的是「WAM 是新范式」，还是「WAM 是 arXiv 上最便宜的增量论文格式」？

2️⃣ 14 天里只有 11-27 和 12-02 两次 SOTA 观测快照，40 条记录是同一批数据被存了两遍，*MMaDA-VLA* 的 CALVIN 4.78 和 *LaST-R1* 的 LIBERO 99.8 都没动过。这意味着这两周榜单输入为零。你接下来看新论文的 SOTA 数字时，凭什么是"更高"而不是"换了个 split"？

3️⃣ 本期 *TickTac*、*3DTouch*、*CoRA-VTLA*、*TacInno*、*FORTH*、*ViTacLab*、*LuxTac* 扎堆出现，触觉论文数量是这两周最密的一条线；但本地方法统计把 *tactile* 标成 declining，校准里 V-002（触觉从附属变成必要模态）也只是微弱 strengthening 0.755→0.78。你的领域主攻是触觉+VLA——这两个信号矛盾时，你信计数还是信论文？

4️⃣ 工具侧只有两个版本事件：*Genesis v1.5.0*（11-23，动态视觉纹理 + 第三方渲染后端）和 *MuJoCo 4.1.0*（12-01，x86-64/ARM64 步进约 1.4x）。如果这 14 天只允许你改一个工具链投资，你是投 Genesis 的渲染泛化，还是 MuJoCo 的步进速度？说出你的成本模型。

5️⃣ 社交面这期几乎是空的：5 天有条目，全为二级转述，*AutoVLA-D* 是唯一带技术细节的（1D-Brohan 动作码本 768 词表、NAVSIM PDMS 92.0），*SenseNova-RoboRSI-27B* 和 *Awaken-HI* 的"90% 未见指令成功率"只有通稿。你打算继续把二手通稿当信号读，还是下次遇到这种数字直接标记为不可用？

━━━ 技术追问 ━━━

🔬 本期 13 篇论文标题带 *flow matching*，V-001（diffusion/flow 动作头继续主导）却只有 13 篇带 *diffusion* 且被标为 strengthening（校准 A-001 0.875→0.90）。你能用一句话说清 *flow matching* 和 *diffusion policy* 在训练目标和推理采样上的差别吗？说不清就去读 *Flow Matching from Non-Gaussian Sources*（2601 期 read-only 条目）和 pi0 的 action expert 实现——这是动作头选型的基本盘。

🔬 *DriftWAM*（2611.33797）、*Sparse-WAM*、*Looped-WAM*、*DyWAM*、*WAtcher* 这五篇全在解决同一个问题：world-action model 太慢。但"动作感知的视频漂移""动作引导的稀疏想象""循环 WAM"是三种不同假设。挑一篇，把它和 *MuJoCo 4.1.0* 的 1.4x 步进提升放在同一个延迟预算里算：你真的解决了瓶颈，还是只是把瓶颈从推理挪到了渲染？

🔬 *FlipVLA*（2611.33810）证明只靠 bit flip 就能给 VLA 装后门，同期 *SteerTrace* 在追 world-action model 被目标攻击的路径，而 *Physical Prompt Injection against VLM Planners* 已经在打 planner 层。你的流水线里有没有任何一步验证过"权重文件从哪来"？没有的话，这是这两周最该补的课——读 *FlipVLA* 的威胁模型，然后写下你自己的攻击面清单。
