# 国际头部机器人公司

> 本页面整理了全球领先的机器人公司（不含中国、亚洲），包括融资信息和求职参考。

## 公司概览

| 公司 | 核心产品 | 领域 | 融资/规模 (Est.) | 地点 (HQ/Branches) | 备注 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tesla (US)** | Optimus (Gen 2) | 人形 | **上市巨头** | Palo Alto, CA / Austin, TX (HQ) | 拥有最强的量产制造能力和 FSD 数据闭环，行业风向标。 |
| **Figure AI (US)** | Figure 01/02 | 人形 | **B轮 ($675M)** | Sunnyvale, CA (HQ) | OpenAI/Microsoft/NVIDIA 投资，端到端模型能力强，落地 BMW 工厂。 |
| **Boston Dynamics (US)** | Atlas (Electric) | 人形, 四足 | **Hyundai 收购** | Waltham, MA (HQ) | 运动控制 (Control) 的天花板，液压转电驱后更适合商业化。 |
| **Agility Robotics (US)** | Digit | 人形 (双足) | **B轮+ ($150M+)** | Corvallis, OR (HQ) / Pittsburgh / Palo Alto | Amazon 投资，专注物流场景，Digit 已在亚马逊仓库试运行。 |
| **1X Technologies (Norway)** | Eve, Neo | 人形 (轮式/双足) | **B轮 ($100M)** | Moss, Norway (HQ) / Sunnyvale, CA | OpenAI 投资，Eve 是轮式人形，Neo 是双足。强调安全与家庭应用；近期提出 **1X World Model（视频世界模型+逆动力学 IDM）** 路线（见 [1X 官方](https://www.1x.tech/discover/world-model-self-learning)）。 |
| **Sanctuary AI (Canada)** | Phoenix | 人形 | **B轮 ($140M+)** | Vancouver, Canada (HQ) | 强调通用智能 (General Purpose)，Phoenix 拥有极强的灵巧手操作能力。 |
| **Apptronik (US)** | Apollo | 人形 | **A轮 ($14.6M+)** | Austin, TX (HQ) | NASA 背景，Apollo 设计紧凑，与 Mercedes-Benz 合作。 |
| **DYNA Robotics (US)** | DYNA-1 / DYNA-1i（机器人基础模型 + 商用机器人系统） | 商用通用机器人（工厂/餐饮/洗衣等） | **A轮 ($120M)** | Redwood City, CA | 主打“部署驱动的持续学习”：在真实环境训练 VLA，并引入 Reward Model 支撑长时无干预运行与自我纠错。 |

## 求职建议

### 算法岗位热门方向
- **端到端 VLA**: Figure AI, Tesla
- **强化学习/运动控制**: Boston Dynamics, Agility Robotics
- **安全与通用智能**: 1X Technologies, Sanctuary AI
- **工业落地**: Apptronik

---

## DYNA Robotics：产品与技术路线分析

> 结论一句话：DYNA 不是“只做模型”，而是把 **VLA + Reward Model + 真实部署数据闭环** 做成一个商用系统，核心指标不是单次成功率，而是 **长时（小时级/24h）无干预 + 吞吐 + 质量**。

### 1) 他们在卖什么（产品形态）

- **商用机器人系统（DYNA-1 作为核心 AI）**：官网明确把 DYNA-1 描述为“commercial AI system”，面向工厂、餐饮、洗衣等真实行业场景（Factory / Restaurant / Laundry）。  
  参考：DYNA 官网首页的行业描述与 “DYNA-1 is powering real output today” 表述（见 [DYNA 官网](https://www.dyna.co/)）。
- **DYNA-1（Dynamism v1）**：强调“round-the-clock, high-throughput dexterous autonomy”，并给出一个非常工程化的展示任务：**24 小时连续折餐巾（850+），~60% 人类速度，99.4% 成功率，0 干预**。  
  参考：[DYNA-1 Research](https://www.dyna.co/dyna-1/research)。
- **DYNA-1i（DYNA-1 improved / Open-world generalization）**：用“tens of hours post-training data（全部在办公室采集）”来把能力扩展到 **完全未见环境**；并用“30 分钟连续 trial、统计 30 分钟内连续折叠数量”这种更贴近部署的评测方式呈现泛化。  
  参考：[Open-World Dexterity and Live Demos](https://www.dyna.co/dyna-2/research)。

### 2) 他们的关键技术抓手：Reward Model (RM) + 连续部署数据

DYNA 的公开叙述里，RM 是“生产级鲁棒性”的核心，因为它让系统能在没有明确 episode 边界的连续流数据里：
- **估计任务进度（progress estimation）**、提供细粒度反馈  
- **支持“Intentional Error Recovery”（有目的的错误恢复）**  
- **把部署数据变成高质量训练数据（自动分段、subtask 标注）**  

这类能力在“无重置、长时运行”的商用任务里很关键：不是做到一次成功，而是 **遇到极小概率 bad state 还能自救并继续跑**。  
参考：[DYNA-1 Research](https://www.dyna.co/dyna-1/research)。

### 3) 他们的“落地指标”选得很对（对 VLA/具身团队的启发）

DYNA 的公开指标设计非常“部署导向”，值得当作你评估任何 VLA 产品的 checklist：
- **长时无干预**：从“demo-run 30 分钟就漂移崩溃”这个行业通病出发，直接用 8h/24h 连续运行证明稳定性（见 DYNA-1 逐周改进叙述）。  
  参考：[DYNA-1 Research](https://www.dyna.co/dyna-1/research)。
- **吞吐（throughput）+ 质量（quality）**：不仅看成功率，还强调“生产级质量”差异可能只在初始折痕的 \(< 1/3\) inch 精度。  
  参考：[DYNA-1 Research](https://www.dyna.co/dyna-1/research)。
- **跨环境泛化（open-world）**：用 seen vs unseen 的 30 分钟连续表现对比，而不是只做离线 benchmark。  
  参考：[DYNA-1i / dyna-2](https://www.dyna.co/dyna-2/research)。

### 4) 商业化与融资信息（用来判断“是不是在真落地”）

- **A 轮 $120M（2025-09-15）**：PRNewswire 的新闻稿明确提到 DYNA-1、24 小时非停运行 99%+ 成功率、以及在酒店/餐厅/洗衣店/健身房等场景的部署叙述。  
  参考：[PRNewswire 120M Series A](https://www.prnewswire.com/news-releases/dyna-robotics-raises-120-million-to-advance-robotic-foundation-models-on-the-path-to-physical-artificial-general-intelligence-302556817.html)。
- **公司“第一性原理”文章**：CEO 文章把“Distribution is King / ROI is PMF / Iteration Speed”写得非常直白，并把 DYNA-1 的“60% human throughput at stringent quality bar”作为里程碑。  
  参考：[DYNA 120M Series A 博文](https://www.dyna.co/blog/dyna-robotics-closes-120m-series-a)。

### 5) 风险与疑点（面向面试/尽调的提问清单）

- **公开技术细节仍有限**：他们描述了 RM、自动分段/进度估计、持续部署，但对数据格式、模型结构、训练/推理延迟、硬件规格等披露不多（这很符合商用公司风格）。  
- **任务分布与泛化边界**：公开 demo 主要是折叠（餐巾/衣物）与杯子填充；这些任务很适合展示长时鲁棒性，但你在评估时仍应追问：新 SKU、新抓取物、不同光照/相机位姿、桌面变化等情况下的失败模式是什么、恢复策略是什么。  
- **“RM-in-the-loop”可能带来的工程成本**：RM 需要标注/监督信号或自监督 proxy，且要与部署数据流强耦合；你可以追问它在不同任务、不同 robot station 之间怎么迁移。

---
[← Back to Companies](./README.md)

---

## 🤖 Moltbot Updates

> ⚙️ 本节由 industry-radar 自动追加 | 人工内容止于上方分隔线 | 协议见 AGENTS.md

| 日期 | 标记 | 公司 | 事件 | 影响 | 来源 |
|---|---|---|---|---|---|
| 2026-06-10 | 🔧 | Boston Dynamics | 首席财务官Amanda McMaster临时接任Boston Dynamics首席执行官职务 | 保障量产交付与商业化节奏下的治理连续性，未出现管理层真空 | [来源](https://www.163.com/dy/article/KRJ82P8605568W0A.html) |
| 2026-06-10 | ⚡ | Boston Dynamics | 现代汽车宣布投资260亿美元在美国建设新工厂，目标年产3万台Boston Dynamics Atlas机器人 | 形成全球最大规模人形机器人制造基础设施，深度绑定Boston Dynamics产能与技术输出 | [来源](https://www.163.com/dy/article/KRJ82P8605568W0A.html) |
| 2026-06-10 | 🔧 | Boston Dynamics | Boston Dynamics Atlas机器人已集成物理AI能力，并通过Orbit软件实现自主导航与换电功能 | 提升工业场景连续作业能力，支撑现代汽车等客户产线级规模化部署需求 | [来源](https://www.163.com/dy/article/KRJ82P8605568W0A.html) |
| 2026-06-10 | 🔧 | Boston Dynamics | Boston Dynamics与谷歌DeepMind持续推进Orbit软件集成及物理AI联合研发 | 加速具身智能底层模型与硬件闭环迭代，强化Atlas在复杂任务泛化能力 | [来源](https://www.163.com/dy/article/KRJ82P8605568W0A.html) |
| 2026-04-22 | ⚡ | Boston Dynamics | 截至2026年4月22日，Boston Dynamics估值被重估至约210亿美元 | 反映其从研发阶段迈入商业化拐点，显著提升市场与产业界对其商业可行性的认可 | [来源](https://www.163.com/dy/article/KUVMD0PU05198NMR.html) |
| 2026-05-07 | ⚡ | Agility Robotics | CEO Peggy Johnson在2026年丰盛峰会炉边谈话中宣布公司当前估值约20亿美元，并计划于2026年晚些时候启动新一轮融资。 | 释放明确资本扩张信号，支撑Robofab工厂产能提升至年产10,000台，强化商业化落地节奏。 | [来源](https://www.cet.com.cn/xwsd/10392643.shtml) |
| 2026-05-07 | 🔧 | Agility Robotics | CEO Peggy Johnson在2026年丰盛峰会披露第五代双足机器人Digit载重能力达50磅，当前运营成本为10–25美元/小时，目标降至2–3美元/小时。 | 明确成本收敛路径，为物流仓储等B端场景规模化部署提供关键经济性依据。 | [来源](https://www.cet.com.cn/xwsd/10392643.shtml) |
| 2026-05-07 | ⚡ | Agility Robotics | CEO Peggy Johnson在2026年丰盛峰会宣布将扩充Robofab机器人工厂产能至年产10,000台。 | 标志从原型验证转向工业化量产阶段，是人形机器人硬件制造能力的关键里程碑。 | [来源](https://www.cet.com.cn/xwsd/10392643.shtml) |
| 2026-05-11 | ⚡ | Apptronik | 2026年5月11日，专注于机器人及物理人工智能的封闭式投资基金RoboStrategy Inc.（NASDAQ: BOT）在其上市当日将Apptronik列为投资组合中的核心高增长企业。 | 标志Apptronik获得专业机器人主题资本市场的正式认可，提升其在AI具身智能领域的机构能见度与背书层级。 | [来源](https://blog.csdn.net/techforward/article/details/161819392) |
| 2026-05-15 | ⚡ | Tesla Optimus | 特斯拉Optimus V3进入量产前夜，绿的谐波、拓普集团人形机器人相关订单显著放量，供应链已启动加班生产 | 标志Optimus从概念验证正式迈入工程化量产阶段，验证技术可行性与商业节奏 | [来源](https://www.163.com/dy/article/KUJDTUOM0534A4SC.html) |
| 2026-06-01 | 🔧 | Tesla Optimus | 特斯拉就Optimus核心技术机密遭非法获取一事，对一名前工程师提起法律诉讼 | 凸显项目保密等级升级及商业化临界点敏感性，预示知识产权保护机制全面启动 | [来源](https://guba.sina.com.cn/?s=thread&bid=21046&tid=197586) |
| 2026-06-02 | ⚡ | Tesla Optimus | 特斯拉在AWE 2026展会上公开展示Optimus Gen3，并宣布将于2026年夏季开始生产、2027年大规模量产并面向公众销售 | 首次明确Gen3量产时间表与商业化路径，确立行业量产基准线 | [来源](https://caifuhao.eastmoney.com/news/20250515142551617713680) |
| 2026-06-04 | ⚡ | Tesla Optimus | 特斯拉确认Optimus V3量产临近，得州超级工厂建设专属制造设施，弗里蒙特工厂试点产线已启动，样机已在自有工厂执行电池分类等任务 | 证实内部产线部署与真实场景落地能力，强化‘从实验室到车间’的可信度 | [来源](https://caifuhao.eastmoney.com/news/20250515142551617713680) |
| 2026-06-08 | ⚡ | Tesla Optimus | Tesla Optimus（T-Bot）于2026年6月8日前后确认进入量产启动（SOP）阶段，核心及新晋供应商均已收到Q2正式采购订单。 | 标志Optimus从工程验证正式迈入规模化交付阶段，为2026年7–8月弗里蒙特工厂V3量产奠定供应链基础。 | [来源](https://finance.eastmoney.com/a/202606083763085170.html) |
| 2026-06-08 | 🔧 | Tesla Optimus | 截至2026年6月8日，Tesla Optimus当前月度交付量级已超100台且呈逐月上升趋势。 | 反映产线爬坡与供应链协同初见成效，为年内百万台产能目标提供初步数据支撑。 | [来源](https://finance.eastmoney.com/a/202606083763085170.html) |
| 2026-06-08 | ⚡ | Tesla Optimus | 特斯拉确认Optimus V3将于2026年7–8月在弗里蒙特工厂正式启动量产，首年目标产能为100万台。 | 首次明确V3量产时间窗口与产能规划，显著增强市场对商业化节奏的确定性预期。 | [来源](https://finance.eastmoney.com/a/202606083763085170.html) |
| 2026-06-15 | ⚡ | Tesla Optimus | 2026年6月15日机构研报确认特斯拉第三代Optimus预计2026年年中亮相、7–8月启动正式投产，加州工厂规划年产能100万台，德州工厂筹备第二代产线。 | 强化市场对Optimus量产节奏的共识，驱动丝杆/减速器/电机等核心零部件供应链关注度提升。 | [来源](https://guba.sina.com.cn/?s=thread&bid=21046&tid=234640) |
| 2026-06-11 | ⚡ | 1X Technologies | 1X Technologies于2026年6月11日宣布其NEO家用人形机器人在美国启动首批面向消费者的交付，系全球首款以‘家用电器’身份进入家庭的人形机器人。 | 标志着人形机器人正式从实验室和工业场景迈入消费级市场，确立1X在商业化落地上的先发地位。 | [来源](https://cloud.tencent.com/developer/news/3433946) |
| 2026-06-13 | ⚡ | Tesla Optimus | 权威信源于2026年6月13日确认特斯拉Optimus Gen3（V3）将于2026年7–8月在弗里蒙特工厂启动量产，全身37关节、灵巧手22自由度，目标2027年底上市。 | 标志Optimus正式进入规模化生产准备阶段，为2027年商业化落地奠定关键制造基础。 | [来源](https://news.qq.com/rain/a/20260423A01NQ100?adChannelId=tech) |
| 2026-06-15 | 🔧 | Tesla Optimus | 国盛证券于2026年6月15日报告指出特斯拉第三代人形机器人预计年中亮相，7–8月启动正式投产，加州工厂规划年产能100万台。 | 强化市场对Optimus量产节奏的共识预期，支撑产业链配套与产能爬坡决策。 | [来源](http://finance.sina.com.cn/jjxw/2026-06-15/doc-inicnisv8287300.shtml) |
| 2026-06-17 | ⚡ | Sanctuary AI | Sanctuary AI在Tier 1汽车供应商现场完成物理AI（Physical AI）性能验证，强调其技术已具备生产就绪（production-ready）能力，而非依赖未来 humanoid 形态。 | 凸显‘物理AI先行’策略，加速AI与真实工业场景闭环验证，绕过通用人形机器人长周期研发瓶颈。 | [来源](https://www.therobotreport.com/sanctuary-ai-validates-physical-ai-performance-tier-1-automotive-supplier/) |
| 2026-06-17 | ⚡ | Tesla Optimus | 特斯拉已完成Optimus供应链核心协议签署，弗里蒙特工厂产线改造完毕，确认于2026年7月启动规模化量产，目标年产能达百万台。 | 验证量产节奏可信度，凸显供应链整合能力与产能雄心，加速人形机器人产业临界点到来。 | [来源](https://m.163.com/dy/article/KVJJBEPP055616YL.html) |
| 2026-06-24 | ⚡ | Agility Robotics | 2026年6月24日，网易新闻报道 Agility Robotics 为‘美国第一家上市的人形机器人公司’，估值近两百亿元人民币，标志其IPO进程取得实质性突破。 | 释放明确的资本市场认可信号，推动人形机器人行业进入规模化商业化与资本化新阶段。 | [来源](https://www.163.com/dy/article/L0725AC80556BPTV.html) |
| 2026-06-24 | ⚡ | Agility Robotics | Agility Robotics 将通过与 Churchill Capital Corp XI 的 SPAC 合并上市，融资 6.2 亿美元，用于推进 Digit v5 量产及交付客户订单。 | 标志具身智能硬件公司首次大规模公开融资，加速人形机器人商业化落地进程。 | [来源](https://www.therobotreport.com/humanoid-maker-agility-robotics-go-public-through-spac-merger/) |
| 2026-06-21 | ⚡ | Boston Dynamics | Boston Dynamics CEO Robert Playter于2026年6月21日向全体员工发布内部信，确认现代汽车将以5000亿韩元收购软银所持剩余9.65%股份，交易完成后Boston Dynamics将成为现代汽车集团全资子公司。 | 软银彻底退出持股，Boston Dynamics完成从软银到现代汽车的控制权转移，标志着其商业化路径正式纳入现代汽车全球机器人战略体系。 | [来源](https://news.mydrivers.com/tag/boshidundongli.htm) |
| 2026-06-24 | ⚡ | Tesla Optimus | 2026年6月24日媒体报道称特斯拉Optimus人形机器人已进入量产准备阶段，谐波减速器、关节模块等核心部件由上游供应商开始供货。 | 标志Optimus从原型验证正式转向规模化生产准备，供应链协同进入实质交付阶段。 | [来源](https://www.163.com/dy/article/L0661LF20519QIKK.html) |
| 2026-06-24 | ⚡ | Tesla Optimus | 2026年6月24日多家媒体援引供应链报告指出，特斯拉Optimus大规模量产将于2026年下半年启动，加州与德州工厂同步推进。 | 首次明确双基地量产节奏，强化商业化落地时间表可信度。 | [来源](https://www.163.com/dy/article/L0661LF20519QIKK.html) |
| 2026-06-24 | 🔧 | Tesla Optimus | 2026年6月24日报道称特斯拉正与美诺自动化、亚洲光电、盟立集团等供应商开展Optimus核心部件的深度合作。 | 揭示关键供应链布局进展，反映本土化与全球化并行的制造策略。 | [来源](https://www.163.com/dy/article/L0661LF20519QIKK.html) |
| 2026-06-22 | ⚡ | Tesla Optimus | 2026年6月22日，特斯拉与台湾盟立自动化（供应谐波减速器和关节模组）及亚洲光学（负责光学‘眼睛’组件）达成供货合作，标志Optimus 3量产进入实质性备货阶段。 | 核心执行部件供应链落地，为7月下旬至8月量产提供确定性保障。 | [来源](https://www.163.com/dy/article/L0661LF20519QIKK.html) |
| 2026-06-22 | ⚡ | Agility Robotics | 2026年6月22日，英伟达发布Halos for Robotics系统，Agility Robotics为其全球首家合作方。 | 接入英伟达端到端物理AI安全栈，提升机器人自主决策安全性与部署效率。 | [来源](https://blog.csdn.net/txg666/article/details/162332380) |
| 2026-06-23 | ⚡ | Tesla Optimus | 2026年6月23日，特斯拉关停Model S/X整车产线，全面改造弗里蒙特工厂为Optimus 3专用产线，设计年产能100万台；得州超级工厂专属Optimus工厂同步动工，规划年产能1000万台。 | 确立规模化制造基础设施，释放量产物理能力边界。 | [来源](https://www.163.com/dy/article/L0661LF20519QIKK.html) |
| 2026-06-24 | ⚡ | Tesla Optimus | 2026年6月24日，产业链厂商确认谐波减速器、关节模组等关键零部件已开始供货，多家机构援引该进展指出Optimus 3量产窗口仅余约1个月，明确指向2026年7月下旬至8月启动。 | 量产时间表从预期转向倒计时，触发二级市场与上游产能爬坡响应。 | [来源](https://www.163.com/dy/article/KV5TI46M0519QIKK.html) |
| 2026-06-24 | ⚡ | Agility Robotics | 公司确认本次交易共募集超6.2亿美元，其中4.2亿美元来自Churchill XI信托现金，超2亿美元通过PIPE方式由富士康领投。 | 显著增强量产与商业化落地资金保障能力，并强化与富士康在制造端的战略协同。 | [来源](https://m.ebrun.com/684584.html) |
| 2026-06-25 | ⚡ | Tesla Optimus | 2026年6月25日，美光科技在第三财季电话会议中确认，Optimus人形机器人将成为其内存芯片最大增量客户，采购需求预期超过特斯拉汽车业务。 | 验证Optimus硬件采购权重跃升至公司级战略优先级，重塑产业链估值逻辑。 | [来源](https://mbd.baidu.com/newspage/data/dtlandingsuper?nid=dt_4478792863668663492) |
| 2026-06-25 | ⚡ | Agility Robotics | Agility Robotics于2026年6月25日完成与Churchill Capital Corp. XI（CCXI）的SPAC合并，正式登陆公开市场。 | 确立其全球首家专注人形机器人研发与销售的上市企业地位，估值约25亿美元。 | [来源](https://m.163.com/dy/article/L06MNSVS0519QIKK.html) |
| 2026-06-25 | 🔧 | Agility Robotics | 截至2026年6月25日，Digit机器人已在丰田（含丰田加拿大制造公司）、舍弗勒、GXO、Mercado Libre及亚马逊等9个客户站点实现商用部署。 | 验证产品真实场景可靠性与工业适配性，支撑后续规模化复制。 | [来源](https://m.163.com/dy/article/L0A9AG6605118UGF.html) |
| 2026-06-25 | ⚡ | Agility Robotics | 新一代Digit V5机型已获得超3亿美元多年期订单，并有30余家潜在客户正在评估大规模部署方案。 | 标志产品迭代成功及市场需求加速释放，奠定2026年下半年收入增长基础。 | [来源](https://m.163.com/dy/article/L0A9AG6605118UGF.html) |
| 2026-06-26 | 🔧 | Tesla Optimus | 2026年6月26日，巨轮智能公告与特斯拉签订28–50亿元框架协议，为其Optimus提供RV减速器及膝踝关节减速模组，首批订单3500台，XT减速器已进入小批量供货阶段。 | 国产关键运动部件获特斯拉认证并启动交付，加速本土供应链替代进程。 | [来源](https://caifuhao.eastmoney.com/news/20260626181836920154950) |
| 2026-06-24 | ⚡ | Agility Robotics | Agility Robotics于2026年6月24日宣布将与Churchill Capital Corp XI（CCXI）合并上市，投后估值约25亿美元，预计募集超6亿美元资金。 | 标志着公司正式进入公开资本市场，为Robofab工厂扩产及Digit V5规模化部署提供关键资本支持。 | [来源](https://m.163.com/dy/article/L06MNSVS0519QIKK.html) |
| 2026-06-24 | 🔧 | Agility Robotics | Agility Robotics于2026年6月24日确认已就Digit第五代（V5）获得客户订单，新版具备更高灵巧性（可移动更小物体）和更高安全标准。 | 验证产品迭代路径获市场认可，加速从测试验证向商业化交付过渡。 | [来源](https://m.163.com/dy/article/L06MNSVS0519QIKK.html) |
| 2026-06-26 | ⚡ | Apptronik | Apptronik于2026年6月26日正式推出Apollo 2人形机器人，采用模块化架构、可更换移动底盘、自研高能效驱动模组（能效＞90%）、LED交互嘴、碰撞检测与换电设计，并同步发布Artemis智能系统与Fleet Connect集群管理系统。 | 标志着其从单机能力向规模化部署与系统级协同的重大演进，强化在工业与物流场景的商业化落地能力。 | [来源](https://tech.ifeng.com/c/8uHGwrDGDD7) |
| 2026-06-29 | ⚡ | Figure AI | BMW集团在南卡罗来纳州工厂正式部署Figure 03人形机器人，此前Figure 02已支持超3万辆X3生产。 | 全球头部车企首次规模化商用新一代人形机器人于汽车产线，标志工业级具身智能进入实际交付阶段。 | [来源](https://www.therobotreport.com/bmw-group-deploys-figure-03-humanoid-after-tests-previous-version/) |
| 2026-07-01 | ⚡ | Apptronik | Apptronik发布新一代通用 humanoid 平台 Apollo 2，并同步启用旗舰级数据采集与训练设施。 | Apollo 2 定位为持续学习平台，强化真实场景部署驱动的机器人模型迭代能力，标志其从原型走向量产级AI机器人基础设施建设。 | [来源](https://www.therobotreport.com/apptronik-unveils-apollo-2-flagship-data-collection-training-facility/) |
| 2026-07-02 | ⚡ | Tesla Optimus | 2026年7月2日，埃隆·马斯克在社交平台发布与近30位员工在弗里蒙特工厂Optimus生产线的合影，并配文‘在弗里蒙特工厂参观Optimus机器人生产线’，特斯拉同步确认Model S/X产线已完成改造，将用于Optimus V3量产。 | 标志Optimus正式进入量产准备阶段，产线落地时间点明确，验证V3硬件工程闭环完成。 | [来源](https://www.163.com/dy/article/L0R8OVDT051191D6.html) |
| 2026-07-01 | ⚡ | Tesla Optimus | 2026年7月1日，埃隆·马斯克在社交平台发布其本人在加州弗里蒙特工厂Optimus Gen3生产线上的合影，并称量产初期将极其缓慢。 | 该影像被市场视为Gen3产线完成FAT验收、具备启动条件的强信号，标志Optimus正式进入量产准备阶段。 | [来源](https://k.sina.cn/article_7857201856_1d45362c001907qgro.html) |
| 2026-07-02 | ⚡ | Tesla Optimus | 2026年7月2日，特斯拉Optimus Gen3专属产线（由原Model S/X产线改造）全员合照公开，工程高管确认将于7月底至8月启动小批量量产，初期周产100台。 | 首次明确Gen3量产启动时间窗口与初始产能节奏，为产业链提供可验证的交付节点预期。 | [来源](https://k.sina.cn/article_7857201856_1d45362c001907qgro.html) |
| 2026-07-02 | 🔧 | Tesla Optimus | 2026年7月2日，野村证券基于产线进展同步上调特斯拉弗里蒙特工厂Optimus年化产能预测至7万台。 | 反映机构对量产爬坡速度的乐观修正，强化供应链备货与资本开支决策依据。 | [来源](https://k.sina.cn/article_7857201856_1d45362c001907qgro.html) |
| 2026-07-01 | 🔧 | Tesla Optimus | 埃隆·马斯克在X平台发布与Optimus工厂团队合影，并明确表示Optimus生产初期将极其缓慢，因所有环节均为全新构建。 | 提示市场对量产爬坡节奏需保持理性预期，影响供应链交付节奏与投资者短期预期。 | [来源](http://k.sina.com.cn/article_7857201856_1d45362c001907kx2y.html) |
| 2026-07-03 | ⚡ | Tesla Optimus | 特斯拉副总裁陶琳在2026全球数字经济大会上正式宣布Optimus人形机器人将于2026年底启动规模化量产，弗里蒙特工厂已启动产线切换。 | 标志Optimus项目从研发验证阶段进入工业量产阶段，为后续商业化落地奠定基础。 | [来源](https://view.inews.qq.com/a/20260703A09AYD00) |
| 2026-07-01 | ⚡ | Tesla Optimus | 2026年7月1日，埃隆·马斯克在社交媒体发布于加州弗里蒙特工厂Optimus生产线的合影，并配文‘正在参观该产线’，标志Optimus V3正式进入量产准备阶段。 | 确认V3已脱离原型验证阶段，启动工业化落地进程，为后续小批量交付奠定基础。 | [来源](http://k.sina.com.cn/article_7857201856_1d45362c001907qgro.html) |
| 2026-07-03 | 🔧 | Tesla Optimus | 2026年7月3日，马斯克强调Optimus初期量产将‘极其缓慢’，因其属全栈自研、从零构建的新制造体系，与汽车生产存在本质差异。 | 向供应链与投资者传递现实预期，抑制对短期规模化交付的过度乐观。 | [来源](https://view.inews.qq.com/a/20260702A076G700) |
| 2026-07-06 | ⚡ | Tesla Optimus | 2026年7月6日，权威资料确认Optimus V3将于2026年7–8月在弗里蒙特工厂启动量产，初期规划年产能5万–10万台。 | 首次明确量产起始窗口与初始产能规模，成为产业链备货与资本投入的关键锚点。 | [来源](http://mbd.baidu.com/newspage/data/dtlandingsuper?nid=dt_4010323531850318124) |
| 2026-07-06 | ⚡ | Boston Dynamics | 波士顿动力联合现代汽车，将其腿式机器人（Atlas与Spot）部署至2026年FIFA世界杯相关场景。 | 标志性商业化落地事件，验证人形/四足机器人在高动态、高曝光公共环境中的可靠性与品牌协同价值。 | [来源](https://www.therobotreport.com/boston-dynamics-brings-its-legged-robots-to-the-fifa-world-cup/) |
| 2026-07-07 | 🔧 | Boston Dynamics | 2026年7月7日，Boston Dynamics在巴黎MACHINA Summit峰会上以‘新一代人形机器人’身份演示Atlas全电动平台在负重、跳跃及模拟工地作业等场景下的持续能力演进。 | 体现Atlas从运动性能向实用化任务能力延伸，支撑工业与基建领域商业化预期。 | [来源](https://hk.prnasia.com/story/540028-2.shtml) |
| 2026-07-08 | ⚡ | Boston Dynamics | 2026年7月8日，Boston Dynamics研发的量产版Atlas人形机器人在纽约/新泽西球场举行的FIFA World Cup 2026™ 16强赛中场休息期间完成全球首次真实高动态体育场景下的公开展示，执行球星庆祝动作并递球给裁判。 | 标志Atlas从实验室走向规模化商用场景的关键里程碑，验证其运动控制、环境适应与系统可靠性。 | [来源](https://www.prnasia.com/story/540027-1.shtml) |
| 2026-07-08 | ⚡ | Boston Dynamics | 2026年7月8日，作为现代汽车集团全资子公司，Boston Dynamics依托后者世界杯官方机器人合作伙伴身份，推动Atlas在FIFA World Cup 2026™中完成技术叙事与商业化联合展示。 | 强化Atlas品牌全球认知度，并确立以车企生态为支点的B2B2C商业化路径。 | [来源](https://www.donews.com/news/detail/8/6625256.html) |
| 2026-07-08 | ⚡ | Boston Dynamics | 2026年7月8日，Boston Dynamics量产版Atlas在FIFA World Cup 2026™现场完成首次高动态、高干扰体育环境下的稳定运行与交互任务。 | 为后续面向赛事运营、公共安全、大型活动服务等场景的商业部署提供关键实证。 | [来源](https://beareyes.com.cn/2/lib/202607/08/20260708706.htm) |
| 2026-07-08 | ⚡ | Boston Dynamics | 2026年7月8日，Boston Dynamics联合现代汽车，在FIFA World Cup 2026™中完成Atlas机器人与赛事流程的端到端整合，包括实时定位、动作同步与裁判交互。 | 验证跨企业技术协同与大型活动系统集成能力，奠定未来体育科技合作范式。 | [来源](https://www.21ic.com/a/1007579.html) |
| 2026-07-09 | ⚡ | Apptronik | Apptronik获得3.31亿美元战略投资，资金将用于加速其通用机器人平台Apollo的商业化落地。 | 显著增强其在工业场景（如奔驰工厂）及太空应用（源自NASA实验室背景）的规模化部署能力。 | [来源](https://zhuanlan.zhihu.com/p/1980283492366557830) |
| 2026-07-03 | ⚡ | Tesla Optimus | 特斯拉CEO马斯克于2026年7月3日发布弗里蒙特工厂Optimus生产线合影，并确认Gen-3产线改造基本完成，为7月底试产铺路。 | 标志Optimus正式从原型验证阶段转入工业级量产准备阶段，产线专属化改造完成。 | [来源](https://k.sina.cn/article_7857201856_1d45362c001907qgro.html) |
| 2026-07-03 | 🔧 | Tesla Optimus | 多家财经媒体交叉印证，Optimus Gen-3将于2026年7月底至8月启动小批量量产（试产爬坡），初期周产约100台，9月目标周产1000台。 | 明确试产节奏与爬坡路径，为后续产能释放提供可追踪节点。 | [来源](https://k.sina.com.cn/article_7857201856_1d45362c001907r4du.html) |
| 2026-07-06 | ⚡ | Tesla Optimus | 特斯拉副总裁陶琳在2026全球数字经济大会上宣布Optimus将于2026年Q4（10–12月）启动规模化量产，弗里蒙特工厂远期年产能目标为100万台。 | 首次由高管公开明确量产时间窗口与产能规划，确立商业化节奏里程碑。 | [来源](https://k.sina.cn/article_7857201856_1d45362c001907qgro.html) |
| 2026-07-06 | ⚡ | Agility Robotics | Agility Robotics宣布将通过与Churchill Capital Corp. XI合并实现美股上市，交易前估值25亿美元，预计募资超6.2亿美元。 | 标志着公司进入公开资本市场，为规模化量产和全球交付提供关键资金支持。 | [来源](https://cj.sina.com.cn/articles/view/6522004851/184bde57300101e3bu) |
| 2026-07-06 | ⚡ | Agility Robotics | Agility Robotics确认已签署含SLA和罚则的商业合同，锁定超3亿美元签约营收，对应约1000台第五代Digit机器人分批交付，客户包括GXO Logistics、亚马逊AWS Robotics生态伙伴、丰田汽车北美、舍弗勒集团及Mercado Libre。 | 验证商业化落地能力，确立其在仓储物流场景的首批规模化付费客户群。 | [来源](https://www.163.com/dy/article/L16AR6VJ05569K8R.html) |
| 2026-07-06 | 🔧 | Agility Robotics | CEO Peggy Johnson向TechCrunch明确Agility采用按月租赁的RaaS模式，所有POC客户均已进入实际部署阶段。 | 表明商业模式完成从验证到履约的跨越，支撑可持续经常性收入（ARR）增长。 | [来源](https://www.163.com/dy/article/L16AR6VJ05569K8R.html) |
| 2026-07-06 | 🔧 | Agility Robotics | Agility Robotics公布第五代Digit机器人载重50磅（≈22.7公斤）、续航约22小时、最大触及高度2.1米，并具备反向弯曲膝关节设计。 | 性能升级直接适配主流仓储货架作业需求，强化产品在目标场景的技术竞争力。 | [来源](https://caifuhao.eastmoney.com/news/20260703205341259716360) |
| 2026-07-06 | 🔧 | Agility Robotics | Agility Robotics表示所募资金将用于扩建俄勒冈州塞勒姆RoboFab工厂（现70,000平方英尺），以加速交付积压订单。 | 指向制造能力瓶颈突破，是支撑千台级交付承诺的必要基础设施投入。 | [来源](https://baike.baidu.com/item/Robo%20Fab/68047701) |
| 2026-07-05 | ⚡ | Boston Dynamics | Boston Dynamics于2026年7月5日通过达沃斯科技峰会成果披露，正式展示新一代Atlas人形机器人在负重、跳跃及真实工地场景下的实机作业能力。 | 标志Atlas从实验室演示迈向结构化工业场景落地的关键进展，强化其在具身智能硬件领域的技术领导地位。 | [来源](https://caifuhao.eastmoney.com/news/20260705070328317051380) |
| 2026-07-07 | 🔧 | Tesla Optimus | 2026年7月7日，Tesla Optimus Gen 3在法国巴黎Machina Summit峰会完成欧洲首秀，特斯拉官方参与并提供实机行走、抓取与交互演示视频。 | 实现关键海外市场技术亮相，验证Gen 3工程成熟度，支撑后续本地化合作与场景拓展预期。 | [来源](https://k.sina.com.cn/article_7857201856_1d45362c001907txai.html) |
| 2026-07-12 | ⚡ | Tesla Optimus | 特斯拉于2026年7月12日在弗里蒙特工厂完成Model S/X产线拆除，耗时46天，正式启用Optimus人形机器人专用产线。 | 标志Optimus量产物理基础设施就绪，进入规模化制造阶段。 | [来源](https://www.sina.cn/news/detail/5317291130749597.html) |
| 2026-07-12 | ⚡ | Tesla Optimus | IT之家报道特斯拉仅用46天完成弗里蒙特工厂Model S/X整车产线拆除，全面切换为Optimus第三代（Gen3）人形机器人量产产线。 | 标志特斯拉正式从电动车制造转向具身智能硬件规模化量产，产线资源完成战略性重构。 | [来源](https://view.inews.qq.com/a/20260706A0B1WZ00) |
| 2026-07-08 | ⚡ | Boston Dynamics | Boston Dynamics研发的Atlas机器人作为现代汽车官方合作伙伴，在FIFA世界杯2026十六强赛（纽约/新泽西球场）执行中场表演并交付比赛用球。 | 标志其人形机器人首次在顶级国际体育赛事中规模化、实时化落地应用，强化与现代汽车的战略协同及公众技术形象。 | [来源](https://www.prnasia.com/lightnews/lightnews-1-102-97467.shtml) |
| 2026-07-08 | 🔧 | Boston Dynamics | Atlas在2026 FIFA世界杯现场实时演绎哈里·凯恩、哈兰德、库尼亚、孙兴慜等球星的经典进球庆祝动作。 | 验证其高精度运动控制与具身智能在动态非结构化环境下的实时响应能力。 | [来源](https://www.prnasia.com/lightnews/lightnews-1-102-97467.shtml) |
| 2026-07-10 | 🔧 | 1X Technologies | 1X Technologies于2026年7月10日正式发布NEO人形机器人搭载的新一代灵巧手，强调22自由度与闭环控制能力。 | 提升末端操作精度与鲁棒性，支撑家庭场景中复杂物操作任务落地。 | [来源](https://baike.baidu.com/item/1X/65295746) |
| 2026-07-14 | 🔧 | Tesla Optimus | 特斯拉在46天内完成弗里蒙特工厂Model S/X产线拆除，明确将该产能空间转用于Optimus规模化生产。 | 实质性释放物理产能，支撑Optimus V3按期投产，体现资源倾斜力度。 | [来源](http://finance.sina.com.cn/stock/stockzmt/2026-07-07/doc-inifxpii1650902.shtml) |
| 2026-07-09 | 🔧 | 1X Technologies | 1X Technologies于2026年7月9日发布为NEO定制的25自由度肌腱驱动灵巧手，具备IP68防水及食品级材料，当年产能规划1万只，已数百只下线。 | 显著提升家庭环境下的操作安全性与耐久性，支撑高频率家务任务部署。 | [来源](https://stock.10jqka.com.cn/20260106/c673765456.shtml) |
| 2026-07-10 | 🔧 | Agility Robotics | 2026年7月10日，Agility Robotics在花旗纽约总部举办的第四届机器人与实体人工智能峰会上展示Digit机器人在产线与工位间搬运重物的实际作业能力。 | 强化其产品在真实工业场景中的功能性验证，提升下游客户（尤其是物流与制造领域）的采购信心。 | [来源](http://finance.sina.com.cn/stock/usstock/c/2026-07-10/doc-inihinfz5172625.shtml) |
| 2026-07-11 | ⚡ | Agility Robotics | 2026年7月11日行业报告确认Digit已在亚马逊、GXO、舍弗勒及丰田加拿大制造厂等客户现场实际部署运行。 | 验证商业化路径成熟度，支撑其‘仓库规模化部署’核心优势，增强资本市场对其营收可持续性的认可。 | [来源](https://stock.10jqka.com.cn/20260711/c678114929.shtml) |
| 2026-07-12 | ⚡ | Tesla Optimus | 特斯拉于2026年7月12日官方发布视频，展示弗里蒙特工厂原Model S/X生产线拆除全过程（耗时46天），明确该动作系为Optimus Gen3人形机器人量产铺路。 | 标志特斯拉首次将整车产线全面转为人形机器人专用产线，是Optimus从原型验证迈向工业化量产的关键物理基础设施落地。 | [来源](http://finance.sina.com.cn/jjxw/2026-07-09/doc-inihewsv1418107.shtml) |
| 2026-07-15 | ⚡ | Tesla Optimus | 2026年7月15日，快科技等媒体援引同一信源确认：弗里蒙特工厂Model S/X产线已全面拆除完毕，特斯拉正全面转向Optimus人形机器人生产。 | 宣告特斯拉制造资源完成历史性战略切换，Optimus成为公司最高优先级硬件产品线，强化2026年底规模化量产可信度。 | [来源](http://finance.sina.com.cn/jjxw/2026-07-09/doc-inihewsv1418107.shtml) |
| 2026-07-15 | ⚡ | Tesla Optimus | 2026年7月15日，产业链调研确认Optimus Gen3将于7月底至8月投产，2026年量产目标约1.5万台。 | 确立全球首个人形机器人规模化商用时间表，成为行业量产拐点标志性事件。 | [来源](http://finance.sina.com.cn/jjxw/2026-07-09/doc-inihewsv1418107.shtml) |
| 2026-07-15 | 🔧 | Tesla Optimus | 2026年7月15日，官方信息确认弗里蒙特工厂Optimus专属产线改造已于7月中旬完成。 | 为Gen3按期投产提供硬件基础保障，释放Model S/X产线让渡资源的落地证据。 | [来源](https://k.sina.com.cn/article_7880068204_1d5b04c6c06801ccd2.html) |
| 2026-07-15 | ⚡ | Tesla Optimus | 2026年7月15日，官方明确德克萨斯州超级工厂内专设的Optimus独立工厂已完成规划，计划2027年开始生产，目标年产1000万台。 | 确立长期产能跃迁路径，支撑Optimus从万级向千万级出货量演进的战略意图。 | [来源](https://k.sina.com.cn/article_7880068204_1d5b04c6c06801ccd2.html) |
| 2026-07-15 | ⚡ | Tesla Optimus | 特斯拉于2026年7月15日确认Optimus 3已于2026年7月至8月在弗里蒙特工厂正式投产，2026年量产目标为约1.5万台。 | 首次由官方明确量产起始时间窗与年度交付量级，确立人形机器人首个规模化量产里程碑。 | [来源](https://k.sina.cn/article_7880068362_1d5b04d0a06801h368.html) |
| 2026-07-19 | 🔧 | Tesla Optimus | 据产业链调研及野村证券研报引用，特斯拉将弗里蒙特Optimus V3产线年化产能目标上调至约7万台，官方指引显示‘7月底至8月投产’，批量量产预计于8月底至9月启动。 | 为供应链备货、B端客户交付节奏提供明确时间锚点，推动下游集成与场景适配加速。 | [来源](http://finance.sina.com.cn/money/fund/jjgsgd/2026-07-16/doc-inihyqhh1182471.shtml) |
| 2026-07-16 | ⚡ | Boston Dynamics | 现代汽车集团于2026年7月16日宣布完成收购软银持有的波士顿动力剩余近10%股份，正式将其变为全资子公司。 | 标志着自2021年启动的控股整合全面完成，波士顿动力彻底脱离软银体系，进入现代汽车深度整合阶段。 | [来源](https://www.sina.cn/news/detail/5321298127619566.html) |
| 2026-07-16 | ⚡ | Tesla Optimus | 特斯拉官方指引Optimus Fremont首条产线将于2026年7月底至8月投产，产业链调研指向8月底至9月启动批量量产。 | 明确量产时间窗口，增强资本市场与供应链对Optimus商业化节奏的信心。 | [来源](https://k.sina.com.cn/article_5953740931_162dee08306703n5vg.html) |
| 2026-07-16 | ⚡ | Tesla Optimus | 特斯拉宣布Fremont工厂首条Optimus产线设计年产能为100万台，德州超级工厂将建设第二代产线，长期设计产能达1000万台/年。 | 释放规模化制造雄心，支撑未来在工业、物流等场景的渗透预期。 | [来源](https://k.sina.cn/article_7857201856_1d45362c00190860jc.html) |
| 2026-07-22 | ⚡ | Tesla Optimus | 2026年7月22日，特斯拉确认将发展重心转向包括Optimus在内的物理AI业务，并披露全年资本开支预计超250亿美元，Q2毛利率降至16.8%。 | 凸显公司资源向具身智能倾斜的战略转向，同时揭示短期财务承压风险。 | [来源](https://k.sina.cn/article_7857201856_1d45362c001908c7rq.html) |
| 2026-07-22 | ⚡ | Agility Robotics | Agility Robotics 于2026年7月22日联合 Churchill Capital Corp XI 向美国证监会（SEC）秘密提交 S-4 表格注册声明草案，启动拟议业务合并程序。 | 标志着公司正式进入SPAC合并上市的关键申报阶段，为成为全球首家上市人形机器人企业奠定法律与监管基础。 | [来源](https://cj.sina.com.cn/articles/view/6522004851/184bde57300101e3bu) |
| 2026-07-23 | ⚡ | Tesla Optimus | 2026年7月23日，马斯克在财报电话会议中指出Optimus是特斯拉最困难的产品，因所有部件均需自研自产，无现成供应链，初期量产节奏将非常缓慢。 | 明确传递Optimus商业化路径的长期性与高壁垒，影响资本市场对短期盈利预期的修正。 | [来源](https://k.sina.com.cn/article_7857201856_1d45362c001908d3gi.html) |
| 2026-07-23 | 🔧 | Tesla Optimus | 2026年7月23日，马斯克在财报电话会中透露Optimus自研AI芯片已升级至AI6，AI4芯片计划于2027年年中量产。 | 反映底层算力自主化进程加速，支撑后续机器人性能迭代与成本控制能力。 | [来源](https://www.yicai.com/video/103105229.html) |
| 2026-07-21 | ⚡ | Boston Dynamics | 现代汽车集团于2026年7月21日宣布完成对Boston Dynamics的100%控股收购。 | 标志着Boston Dynamics正式成为现代汽车集团全资子公司，企业控制权与战略主导权完全转移。 | [来源](https://www.chinadaily.com.cn/business/motoring) |
| 2026-07-24 | ⚡ | Tesla Optimus | 特斯拉在2026年Q2财报电话会上宣布Optimus进入生产准备阶段，明确第三代产品将于2027年底开始向公众销售。 | 标志Optimus从原型验证正式转入量产规划阶段，确立商业化时间锚点。 | [来源](https://news.qq.com/rain/a/20260724A03U4100?adChannelId=auto) |
| 2026-07-27 | 🔧 | Tesla Optimus | 特斯拉确认于2026年7–8月启动Optimus第三代小批量SOP，首批机器人不对外发售，专用于内部‘Optimus学院’真实场景数据采集。 | 开启闭环训练基础设施建设，为AI能力迭代提供规模化真实世界数据输入。 | [来源](https://k.sina.com.cn/article_7857201856_1d45362c001908gm3w.html) |
| 2026-07-27 | 🔧 | Tesla Optimus | 东吴证券报告指出特斯拉App已开始为Optimus人形机器人上线做准备。 | 表明用户端控制与交互生态正同步构建，是产品落地前关键基础设施进展。 | [来源](http://finance.sina.com.cn/stock/t/2026-07-27/doc-inikfsve9845804.shtml) |
| 2026-07-27 | ⚡ | Tesla Optimus | 特斯拉公布Optimus目标单机成本压至2万美元以下，对应零售价区间为2–3万美元，并计划2026年内量产约2万台全部投入‘Optimus学院’训练闭环。 | 确立大众化定价锚点与初期产能规模，释放规模化降本与数据飞轮启动信号。 | [来源](https://www.zhihu.com/question/1891085426317579680/answer/2062590840015533390) |
| 2026-07-23 | ⚡ | Tesla Optimus | 2026年7月23日，特斯拉确认Optimus首条专用产线落地，标志着其正式进入制造、数据、芯片与供应链协同构建阶段。 | 确立人形机器人全栈自研路径，为后续量产及AI模型训练提供硬件基础和真实世界反馈回路。 | [来源](https://stock.10jqka.com.cn/20260723/c678376091.shtml) |
| 2026-07-26 | ⚡ | Boston Dynamics | 现代汽车集团宣布将部署2.5万台Boston Dynamics Atlas人形机器人，并在美国工厂生产核心机器人部件。 | 标志着Atlas首次大规模商业化落地，确立其在工业场景的规模化应用起点。 | [来源](https://m.chinaagv.com/shop/2110/news/) |
| 2026-07-31 | 🔧 | 1X Technologies | 1X Technologies于2026年7月31日正式发布专为NEO人形机器人打造的新一代肌腱驱动灵巧手，具备25自由度、IP68防水等级、食品级接触材料、可水洗清洁，已实现规模化量产，规划年产能1万只，首批产品已下线。 | 显著提升NEO机器人在工业清洁、食品服务等湿环境场景的实用性和合规性，支撑商业化落地加速。 | [来源](https://zhuanlan.zhihu.com/p/2066540887543396025) |
| 2026-07-31 | ⚡ | Tesla Optimus | 特斯拉确认Optimus V3于2026年7月下旬至8月初在弗里蒙特工厂专属产线正式投产，规模化量产将于2026年底启动。 | 标志Optimus从原型验证进入工程化量产阶段，为年底万台级月产能爬坡奠定基础。 | [来源](https://guba.sina.com.cn/?s=thread&bid=21046&tid=251049) |
| 2026-08-03 | ⚡ | Tesla Optimus | 特斯拉Optimus项目负责人于2026年8月3日公开重申远期年产能目标为1000万台，该目标与得州超级工厂第二产线规划直接挂钩。 | 强化长期产业化信心，锚定供应链扩产节奏与资本投入预期。 | [来源](https://blog.csdn.net/haohaizi_liu/article/details/163444773) |
| 2026-08-05 | 🔧 | Tesla Optimus | Optimus Gen-3（V3）于2026年7–8月在弗里蒙特工厂启动量产，首批50台样机已部署至特斯拉总装车间执行零部件转运、轻型装配和质量检测任务。 | 实现从原型验证到真实产线闭环应用的关键跨越，验证Gen-3硬件可靠性与任务适配性。 | [来源](http://finance.sina.com.cn/wm/2026-06-01/doc-inhzxmec8272774.shtml) |
| 2026-08-09 | 🔧 | Tesla Optimus | 2026年8月9日，特斯拉确认弗里蒙特工厂Model S/X产线已于5月10日终止生产，仅用46天完成改造为Optimus V3专用产线，目标年产100万台。 | 验证产线柔性转换能力，体现Optimus已纳入特斯拉核心制造体系，非实验性项目。 | [来源](https://zhuanlan.zhihu.com/p/2056847145999808292) |
| 2026-08-11 | 🔧 | Tesla Optimus | 行业报告确认Optimus V3已于2026年6–7月正式发布/亮相，7–8月弗里蒙特工厂改造完成并启动量产爬坡，2026年全年产量目标为5–10万台。 | 标志Optimus正式跨越‘演示机器人’阶段，进入可统计、可交付的工厂级产品周期。 | [来源](https://www.myzaker.com/article/6a77f2148e9f09752542c804) |
| 2026-08-11 | 🔧 | DYNA Robotics | Dyna Robotics披露DYNA-2在高精度制造任务中成功率超80%，WAM指标为VLA架构的1.55倍，显著优于前代DYNA-1。 | 为工业场景落地提供量化性能基准，增强下游制造客户技术采纳信心。 | [来源](https://m.sohu.com/a/938297018_121956424) |
| 2026-08-13 | ⚡ | Tesla Optimus | 多方信源交叉确认Optimus第三代（Gen 3）于2026年8月在弗里蒙特工厂正式启动量产，标志项目从演示阶段迈入工业化落地阶段。 | 首次实现人形机器人规模化实体生产，为全球首条人形机器人量产产线落地提供关键验证。 | [来源](https://www.tmtpost.com/agent/ai-article/19741) |
| 2026-08-13 | 🔧 | Apptronik | RoboBusiness 2026论坛将组织人形机器人专题研讨，汇聚Agility、Apptronik、Persona AI和PSYONIC等头部公司专家。 | 反映人形机器人产业已形成多玩家竞合生态，行业共识加速形成，但属会议预告而非实质动态，故重要性中等。 | [来源](https://www.therobotreport.com/experts-discuss-state-humanoid-robots-robobusiness-2026/) |
| 2026-08-14 | ⚡ | Agility Robotics | Agility Robotics通过SPAC方式完成上市，成为机器人领域非传统IPO路径的代表性案例。 | 为具身智能/移动操作机器人公司提供资本化新范式，降低IPO门槛并加速商业化进程。 | [来源](https://www.therobotreport.com/robots-on-wall-street-non-traditional-paths-public-markets-robotics-companies/) |
| 2026-08-19 | 🔧 | Tesla Optimus | Model S/X产线于2026年8月19日完成为期46天的物理拆解与产线改造，正式为Optimus V3/V4产线腾出空间。 | 证实产线切换已进入实质执行阶段，具备可验证的工程节点和时间刻度。 | [来源](https://post.smzdm.com/p/awwr49pp/) |
| 2026-08-19 | ⚡ | Agility Robotics | Agility Robotics于2026年8月19日在加州弗里蒙特开设占地6万平方英尺的AI训练中心，毗邻特斯拉Optimus工厂，用于Digit人形机器人的真实场景AI训练与部署。 | 标志Digit进入规模化真机训练与商业化落地新阶段，强化其与特斯拉生态的地理协同及物理AI基础设施能力。 | [来源](https://www.163.com/dy/article/KSDTQTVH05569K8R.html) |
| 2026-08-27 | ⚡ | 1X Technologies | 软银正与1X Technologies洽谈以约60亿美元估值收购其多数股权，旨在控股并推进家庭场景软体机器人研发与商业化。 | 若达成，将显著加速1X Technologies产品规模化落地与物理AI技术产业化进程，并可能重塑人形机器人领域资本与产业格局。 | [来源](https://www.163.com/dy/article/L5BAB4UL0556D2C6.html) |
| 2026-09-07 | 🔧 | Agility Robotics | Agility Robotics 在 SPAC 上市前披露 S-4 文件，显示 2025 年营收 180 万美元，运营亏损 1.4 亿美元。 | 揭示人形机器人初创公司目前的财务健康状况及商业化早期阶段的挑战。 | [来源](https://www.therobotreport.com/agility-robotics-reports-18m-revenue-ahead-of-humanoid-spac/) |
| 2026-09-15 | ⚡ | Agility Robotics | Agility Robotics 发布 Digit 5 人形机器人，升级腿部、电池及安全架构。 | 提升仓储物流机器人的性能与安全性，巩固其在人形机器人商业化领域的领先地位。 | [来源](https://www.therobotreport.com/agilitys-digit-5-humanoid-has-new-legs-batteries-safety-upgrades/) |
| 2026-09-15 | ⚡ | Agility Robotics | Agility Robotics 宣布 Digit 5 可在无安全围栏情况下与人协作。 | 突破人形机器人安全限制，显著降低部署成本，加速进入通用工作场所。 | [来源](https://the-decoder.com/agility-robotics-says-its-new-digit-5-robot-can-work-next-to-people-without-safety-fences/) |
| 2026-09-15 | 🔧 | Agility Robotics | IEEE Spectrum 报道 Agility Robotics 的人形机器人 Digit 5 在安全性方面取得进展，被视为首个真正安全的人形机器人工人。 | 强调人形机器人从炫技转向实际经济可行性和安全部署，提升行业对商用落地标准的关注。 | [来源](https://spectrum.ieee.org/humanoid-robot-safety) |
| 2026-09-16 | 🔧 | Agility Robotics | The Robot Report 回顾 Agility Robotics 从 Cassie 到 Digit 5 的演变历程，展示其如何调整技术以适应工业任务。 | 提供了人形机器人迭代开发的详细案例，有助于理解从实验室原型到工业产品的转化路径。 | [来源](https://www.therobotreport.com/the-evolution-of-digit-agility-robotics-journey-from-cassie-to-digit-5/) |
| 2026-09-21 | ⚡ | Boston Dynamics | 波士顿动力在佐治亚州现代汽车 Metaplant 开设应用中心，用于训练 Atlas 人形机器人。 | 标志着波士顿动力 Atlas 从实验室走向真实工业环境部署的重要里程碑。 | [来源](https://www.therobotreport.com/boston-dynamics-opens-metaplant-application-center-train-atlas-humanoid-robots/) |
| 2026-09-25 | ⚡ | Agility Robotics | Agility Robotics 正在探索包括轮式机器人在内的多种机器人设计，以应对不同的操作环境。 | 表明头部人形机器人厂商正在调整产品形态策略，从单一双足向多形态（轮足/轮式）演进以加速商业落地。 | [来源](https://www.therobotreport.com/agility-robotics-maker-of-digit-humanoid-exploring-wheeled-robots/) |
| 2026-10-01 | ⚡ | Boston Dynamics | Boston Dynamics 宣布为 Atlas 机器人推出重新设计的手。 | 可能提升 Atlas 的灵巧操作能力与人形机器人硬件设计竞争力。 | [来源](https://spectrum.ieee.org/robust-robot-hand) |
| 2026-10-01 | ⚡ | Boston Dynamics | Boston Dynamics 在新人形机器人手设计中移除小指。 | 显示其通过限制实验优化灵巧手结构，可能提升实用操作能力。 | [来源](https://www.therobotreport.com/boston-dynamics-drops-pinkie-on-new-humanoid-hand/) |
| 2026-08-25 | ⚡ | Figure AI | 公布Figure专用Index人类行为数据采集管线，披露过滤、反作弊审查、去重、重平衡与标注五阶段（补录：2026-10-18）。 | 为VLA数据治理提供工程参考；公司专用数据管线不等于可下载公开数据集，未独立验证其规模或泛化收益。 | [官方来源](https://www.figure.ai/news/introducing-index) |
| 2026-10-13 | ⚡ | Agility Robotics / Churchill Capital Corp XI | 公司宣布擬議合併的S-4生效，股東會定11月2日，交割仍須股東批准與其他條件。（补录：2026-10-18） | 更正旧自动区2026-08-14的“完成上市”说法：公司此时仍称拟议交易；S-4生效不等于交割或挂牌。 | [官方来源](https://www.agilityrobotics.com/content/agility-robotics-and-churchill-capital-corp-xi-s-4-registration-statement-declared-effective-by-sec-in-connection-with-proposed-business-combination) |
| 2026-10-15 | 🔧 | Agility Robotics / Nyobolt | Agility宣布Nyobolt為Digit5快速充電電池技術供應方。（补录：2026-10-18） | 搭载该电池的Digit 5早期可用预计2027年上半年；不是本月已交付，性能为公司自报。 | [官方来源](https://www.agilityrobotics.com/content/agility-robotics-selects-nyobolt-as-its-ultra-fast-charging-battery-technology-partner-for-digit-5) |
| 2026-10-06 | ⚡ | Boston Dynamics | Boston Dynamics于2026年10月6日宣布任命前亚马逊Alexa与AGI负责人Rohit Prasad为首席执行官，自2026年10月7日起生效。 | 公司称该任命将加速其Physical AI战略，把世界级机器人与先进AI能力结合，以规模化商业化智能机器；Prasad在相关审批流程后预计加入董事会。 | [来源](https://bostondynamics.com/news/boston-dynamics-appoints-rohit-prasad-as-chief-executive-officer/) |
| 2026-10-08 | 🔧 | Boston Dynamics | 作为工厂数字化转型的一部分，麒麟啤酒在其千岁工厂部署Boston Dynamics的Spot机器人，用于自动化巡检任务。 | 来源称该部署属于麒麟啤酒工厂数字化转型工作，用于自动化巡检任务；未披露部署规模、投资额或量化效益。 | [来源](https://bostondynamics.com/case-studies/kirin-brewerys-chitose-plant-begins-full-scale-deployment-of-spot/) |
| 2026-10-06 | 🔧 | Agility Robotics | Agility Robotics于2026年10月6日在纽约举办分析师与投资者日并直播，介绍Digit 5、规模化战略及来自Schaeffler、Foxconn和AUVSI的观点。 | 公司称已获得超过3亿美元的Digit 5多年订单，并已有机器人在商业环境中运行；该活动用于向投资者展示其商业化与规模化路线。 | [来源](https://www.agilityrobotics.com/content/agility-robotics-to-livestream-analyst-investor-day-today) |
| 2026-10-20 | ⚡ | Agility Robotics | AGCO与Agility Robotics签署商业协议，计划于2027年在AGCO堪萨斯州Hesston工厂启动Digit人形机器人试点，初期承担零件分拣、码垛和周转箱智能放置等任务。 | AGCO加入Toyota、GXO、Schaeffler等客户行列，为Digit在农业机械制造场景提供新落地案例；试点预计2027年才开始，尚处早期规划阶段。 | [来源](https://www.agilityrobotics.com/content/agco-and-agility-robotics-advance-smart-manufacturing-with-humanoid-robot-pilot-in-hesston-kansas-facility) |
| 2026-10-21 | 🔧 | Agility Robotics | Agility Robotics 宣布在匹兹堡新建 5 万平方英尺设施，作为软件与 AI 卓越中心及客户部署服务枢纽，并新增汽车、消费品和农业领域四家客户。 | 公告称公司已获得超过 3 亿美元 Digit 5 多年期订单（须满足特定合同里程碑），新设施预计年底前首批员工入驻，用于支撑扩大的 Digit 商用部署。 | [来源](https://www.agilityrobotics.com/content/agility-robotics-expands-pittsburgh-presence-to-support-growing-customer-deployments) |
| 2026-10-22 | 🔧 | Tesla Optimus | 特斯拉在2026年第三季度10-Q中披露，研发费用同比增长主要源于SI及Optimus等项目成本增加，并表示正为Optimus的大规模生产做筹备和投资。 | 公司自述研发支出上升将在此阶段对盈利能力造成负面影响；Optimus仍处于开发与量产筹备阶段，文件未披露量产时间表或交付数据。 | [来源](https://www.sec.gov/Archives/edgar/data/1318605/000162828026066775/tsla-20260930.htm) |
| 2026-10-22 | ⚡ | Agility Robotics | Agility 宣布 Digit 5 将统一采用 NVIDIA IGX Thor 模块作为车载计算平台，NVIDIA 成为其正式版车载计算的独家供应商，并延续与 NVIDIA Halos 安全平台的合作。 | 公司称统一计算架构并整合 Halos 安全模型，旨在扩展 Digit 的感知能力并支持认证与部署；Digit 5 早期访问预计 2027 年上半年开始，随后六至九个月逐步扩大可用性。 | [来源](https://www.agilityrobotics.com/content/agility-robotics-expands-nvidia-collaboration-as-it-prepares-digit-5-for-commercial-scale) |
| 2026-10-26 | ⚡ | Agility Robotics | Agility Robotics 于 2026 年 10 月 26 日披露 Digit 商业化进展：与 GXO 扩大合作至两处新设施，新增三家付费制造客户（一家全球车企、一家汽车技术零部件商、一家全球消费品制造商），并有 30 多家潜在客户在谈。 | 公司自述显示其商业化从单点部署走向多客户、多行业扩展；潜在客户中包括两项支持美国武装部队某分支的分包合作讨论，但公司明确称处于早期阶段、尚未签约。 | [来源](https://www.agilityrobotics.com/content/agility-robotics-highlights-commercial-momentum-and-growing-enterprise-demand-for-digit-humanoid-robot) |
| 2026-10-26 | ⚡ | Agility Robotics | GXO 与 Agility Robotics 宣布扩大合作，将在北卡罗来纳州 Statesville 和田纳西州 Lebanon 的 GXO 站点部署 Digit，预计 2027 年初以 Digit 4 启动，后续迁移至 Digit 5。 | 该合作建立在 2024 年行业首个 RaaS 协议基础上；据公告，Digit 已在 Flowery Branch 站点搬运超过 10 万个周转箱，扩点被视为人形机器人商业价值得到验证的信号。 | [来源](https://www.agilityrobotics.com/content/gxo-and-agility-robotics-expand-partnership-to-accelerate-deployment-of-humanoids-in-u-s-operations) |
| 2026-10-30 | ⚡ | Agility Robotics | Agility与Churchill Capital Corp XI宣布合并相关融资预计总募资约4.65亿美元，交易预计2026年11月4日完成，合并后公司预计11月5日以“AGLT”在纳斯达克交易。 | 募资包括信托账户约1.64亿美元、富士康领投的约2.01亿美元PIPE及已到账1亿美元股权资金；来源称公司将以充足资本推进商业扩张，但交易仍需Churchill XI股东批准及惯例交割条件。 | [来源](https://www.agilityrobotics.com/content/agility-robotics-and-churchill-capital-corp-xi-announce-expected-gross-capital-raise-of-approximately-465-million-and-anticipated-closing-of-business-combination) |
| 2026-11-03 | ⚡ | Boston Dynamics | Boston Dynamics于2026年11月3日发布第二代自主移动拖车卸货机器人Stretch Gen 2，基于第一代部署经验进行硬件与结构升级。 | 公司称Stretch在物流卸货领域部署量领先，Gen 2通过模块化设计、减少81%内部线缆、提升可维护性来降低非计划停机；官方称其每小时可卸最多1000箱，电池续航两个班次，快充约75分钟至90%。 | [来源](https://bostondynamics.com/news/boston-dynamics-launches-next-generation-stretch-robot/) |
| 2026-11-05 | ⚡ | Agility Robotics | Agility Robotics完成与Churchill Capital Corp XI的业务合并，普通股和认股权证于2026年11月5日在纳斯达克以AGLT和AGLTW开始交易，合并及相关融资募资约4.65亿美元（交易费用前）。 | 公司自述将用募资支持客户订单履约、扩大商业部署、扩大Digit生产并推进机器人与物理AI平台；公司称其为首家拥有已证实活跃商业部署的美国纯人形机器人上市公司。 | [来源](https://www.agilityrobotics.com/content/agility-becomes-first-u-s-publicly-listed-pure-play-humanoid-robotics-company-begins-trading-today-on-nasdaq-as-aglt) |
| 2026-11-02 | 🔧 | Agility Robotics | Churchill Capital Corp XI股东在特别会议上以超过84%的赞成票批准与Agility Robotics的业务合并及相关提案，交易预计2026年11月4日完成。 | 合并后公司预计以约4.65亿美元总募资（交易费用前）进入公开市场，包括信托账户约1.64亿美元、富士康领投的约2.01亿美元PIPE及已到账的1亿美元股权融资。 | [来源](https://www.agilityrobotics.com/content/churchill-capital-corp-xi-shareholders-approve-business-combination-with-agility-robotics) |
| 2026-11-04 | 🔧 | Agility Robotics | Agility已与AGCO签署商业协议，计划自2027年起在AGCO位于堪萨斯州Hesston的制造设施试点Digit。 | 影响尚待验证。 | [来源](https://www.agilityrobotics.com/content/agility-robotics-and-churchill-capital-corp-xi-complete-business-combination) |
| 2026-11-09 | 🔧 | Boston Dynamics | Boston Dynamics 在 Atlas 机器人上测试加装轮子，以验证全身强化学习控制器与真实执行硬件的配合。 | 来源称该测试考察全身 RL 控制器在真实执行硬件上的工作表现，属于 Atlas 平台运动控制能力的早期验证，未披露量产或交付计划。 | [来源](https://bostondynamics.com/blog/atlas-on-a-roll/) |
| 2026-11-17 | ⚡ | Boston Dynamics | Boston Dynamics与GlobalFoundries宣布扩大合作，计划将Spot部署至GF位于美国、欧洲和亚洲的全球晶圆厂，GF还将成为汽车行业外首个在早期采用者计划中测试Atlas人形机器人的客户。 | Spot从单一站点扩展至GF全球制造网络，Atlas获得汽车行业外的首个半导体制造测试场景；Atlas现场测试计划于2027年初开始，属于计划阶段而非已交付。 | [来源](https://bostondynamics.com/news/boston-dynamics-globalfoundries-expand-robotics-collaboration/) |
| 2026-11-18 | 🔧 | Agility Robotics | Agility Robotics 宣布三项高管任命：Daniel Diez 由首席商务官晋升为总裁，Christopher Sullivan 被任命为首席产品官，Ana Lang 被任命为首席行政官。 | 公司称此次调整旨在支撑其上市公司运营并聚焦增长；Diez 将负责加速商业化，Sullivan 将负责 Digit、Agility Arc 等产品战略并继续领导客户成功团队，Lang 将负责治理、法务合规与风险管理。 | [来源](https://www.agilityrobotics.com/content/agility-robotics-evolves-executive-leadership-team-to-support-next-phase-of-growth-as-a-public-company) |
| 2026-12-02 | ⚡ | Boston Dynamics | Boston Dynamics宣布其Stretch机器人在商业客户站点累计自主卸货超过5000万箱，客户包括DHL、Gap Inc.、Otto Group、NFI、Arvato、Maersk、Asics等。 | 公司称Stretch车队目前每周卸货约80万箱，并称上月已推出第二代Stretch，硬件与结构升级旨在提升可靠性和简化维护；这体现移动卸货自动化在北美和欧洲物流零售客户的规模化采用。 | [来源](https://bostondynamics.com/news/boston-dynamics-stretch-robots-have-autonomously-unloaded-50-million-boxes/?trk=public_post_comment-text) |
| 2026-12-03 | ⚡ | Agility Robotics | Asylon Robotics获得美国空军数百万美元SBIR Direct-to-Phase II合同，将在18个月项目中把Agility的Digit人形机器人集成进DroneIQ指挥控制平台，用于佐治亚州Robins空军基地的飞机自主检查。 | 这是Digit从制造和物流商业场景向国防后勤检查场景的延伸；项目目标是将检查时间从数天或数周缩短至数小时，并实现一名操作员监管五台以上机器人，但合同为18个月项目，尚处早期阶段。 | [来源](https://www.agilityrobotics.com/content/asylon-robotics-wins-multi-million-dollar-u-s-air-force-contract-to-bring-agilitys-humanoid-to-aircraft-inspections) |
| 2026-12-08 | 🔧 | Boston Dynamics | Boston Dynamics发布Visual Vibration Inspection视觉振动检测功能，帮助维护团队识别需要进一步检查的细微机械运动。 | 该功能面向Spot巡检场景，可提升维护团队对设备细微振动的发现能力；来源未披露定价与全面可用时间。 | [来源](https://bostondynamics.com/blog/introducing-visual-vibration-inspection/) |
| 2026-12-15 | ⚡ | Boston Dynamics | Boston Dynamics与AI包裹配送平台Veho宣布合作，将Spot四足机器人整合进Veho配送网络，与司机伙伴协同完成从车辆到门口的自主配送。 | 双方已在波士顿地区住宅社区开展试点，司机伙伴培训预计2027年初启动，更大规模部署预计2027年晚些时候；公司称该合作探索将工业机器人能力延伸至最后一公里配送场景。 | [来源](https://bostondynamics.com/news/boston-dynamics-and-veho-partner-to-bring-advanced-robotics-to-parcel-delivery/) |
| 2026-12-16 | 🔧 | Boston Dynamics | Boston Dynamics披露数周前将Atlas人形机器人带到现代汽车集团美国Metaplant工厂（HMGMA）进行为期一周的概念验证部署，并在CoRL上分享了早期成果，文章拆解了所运行的行为栈及预期瓶颈。 | 该文为对已完成POC的回顾披露，非新签或已交付；公司称其揭示了未来预期瓶颈，具体性能与量产影响未在材料中量化。 | [来源](https://bostondynamics.com/blog/actions-and-agents-for-long-horizon-work/?utm_campaign=CY26Q4-Atlas-POC&utm_source=linkedin&utm_medium=social) |
| 2026-12-16 | ⚡ | Agility Robotics | Agility于12月16日发布业务更新，称客户访问计划（CAP）管道中的客户与潜在客户从10月的30家增至40家，2026年签署8个新客户设施部署协议（其中5个自10月初以来签署），并已获得超过3亿美元受合同里程碑约束的Digit 5多年订单。 | 公司自述其商业管道与订单储备扩大，并称基于内部估算的当前客户管道代表约90亿美元的五年可服务可获得市场机会；公司同时表示不预期捕获全部需求。 | [来源](https://www.agilityrobotics.com/content/agility-robotics-highlights-growing-commercial-momentum-and-advances-in-physical-ai) |
| 2026-12-15 | 🔧 | Agility Robotics | Agility宣布将于2027年1月6-9日在拉斯维加斯CES 2027（LVCC北馆10502展位）举行Digit 5全球首发，并现场演示其下一代人形机器人原型的新能力。 | 公司称Digit 5预计2027年上半年提供早期客户访问、2027年底目标全面可用；该活动为公开展示原型，并非量产交付。 | [来源](https://www.agilityrobotics.com/content/agility-robotics-to-showcase-next-generation-humanoid-robot-digit-5-at-ces-2027) |
| 2026-12-15 | ⚡ | Boston Dynamics | Boston Dynamics与AI包裹配送平台Veho宣布合作，将Spot四足机器人整合进Veho配送网络，与司机伙伴协同完成从车辆到门口的自主配送，目前已在波士顿地区社区开展试点。 | 来源称该合作探索末端配送这一供应链高成本环节，Spot可自主导航台阶、人行道并避让人、宠物等；司机伙伴培训预计2027年初开始，更大规模部署预计2027年晚些时候，属早期试点阶段。 | [来源](https://bostondynamics.com/news/boston-dynamics-and-veho-partner-to-bring-advanced-robotics-to-parcel-delivery?utm_source=robotnews.therundown.ai&utm_medium=newsletter&utm_campaign=the-20-6b-startup-giving-robots-a-brain) |
