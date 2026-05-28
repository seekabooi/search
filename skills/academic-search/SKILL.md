---
name: academic-search
description: |
    arXiv-only academic paper discovery skill for benchmark-style scholarly search questions. Use when the user asks to find, list, provide, show, or search research papers by natural-language topic, especially AI/ML/LLM/VLM/video/robotics/privacy/finance/quantum topics, and the expected answer should be paper titles with arXiv IDs. This skill prioritizes high recall from arXiv and does not require Semantic Scholar/S2 API keys, Chrome/CDP, Google Scholar, CNKI, paywall access, or PDF downloading.
---

Academic Search Skill（学术搜索技能）

目的（Purpose）
本技能针对 test.jsonl 风格的基准测试任务优化：
- 输入为自然语言描述的研究需求。
- 输出应为相关论文列表。
- 主要标识符为 arxiv_id。
- 大部分问题集中在 AI/ML 及邻近领域：LLMs、多模态模型、视频生成/理解、智能体、RL/RLHF/DPO、数据集、基准测试、隐私保护 ML、机器人、金融、量子 ML 和机器翻译。
- 当用户要求“所有”、“论文”、“研究”、“工作”、“提供”、“显示”或“列出”时，倾向于高召回而非简短列表。
使用 arXiv 作为默认且主要的数据源。不需要 Semantic Scholar API 密钥。

硬性默认设置（Hard Defaults）
1. 仅使用 arXiv，除非用户明确要求其他源。
2. 不需要 Semantic Scholar API 密钥。
3. 不使用 Chrome/CDP、Google Scholar、CNKI、出版商页面或 PDF 下载工具。
4. 返回论文标题和 arXiv ID。必要时包含年份。
5. 如果任务针对固定快照，且提供了 source_meta.published_time，将该日期视为语料库截止日期。本基准测试中，观察到截止日期为 2024-10-01；除非用户明确要求更新的工作，否则不添加之后首次发布的论文。
6. 不要在找到第一个好结果后就停止。运行多个互补查询并合并。

输出格式（Output Format）
默认输出为 markdown 表格，包含 #、Paper、arXiv ID、Year 四列。
对于自动化评估，推荐使用 compact answer 部分，格式为 {"answer": ["Paper title A", "Paper title B"], "answer_arxiv_id": ["2401.00000", "2301.00000"]}。
当不确定一篇边缘论文时，如果标题/摘要与用户意图强匹配，则包含它。基准测试偏好高召回列表。

查询工作流程（Query Workflow）

1. 解析用户问题
搜索前提取：核心主题、所需约束、命名锚点、排除项、预期范围。
示例约束：
- “使用自回归 transformer 生成视频” -> 要求视频生成 + 自回归/transformer。
- “在 HotPotQA 上评估” -> 要求摘要/完整元数据中出现 HotPotQA。
- “同时支持视觉和音频输入” -> 要求视觉/音频/音视频多模态基础模型；如有要求则排除综述。
- “用于金融任务的 LLM 智能体” -> 要求智能体框架，而非通用金融 LLM。

2. 构建 2-3 个互补的 arXiv 查询
使用简短、有针对性的查询字符串。混合精确短语、缩写和同义词。
查询类型：
- 精确命名锚点查询：例如数据集 "HotPotQA large language model"，方法 "rejection sampling finetuning"，架构 "mixture of experts vision language model"。
- 缩写/全称展开：如 RLHF + reinforcement learning from human feedback，DPO + direct preference optimization，VLM + vision language model，QAT + quantization aware training，LLM + large language model。
- 约束查询：如 "video generation controllability"，"audio visual language model pretraining"，"LLM agent benchmark finance"。
- 声明/证据查询：如 "self correction language models does not improve"，"reinforcement learning hurts supervised fine tuned language model"，"smaller dataset better language model pretraining"。
- 相关术语查询：对于更小预训练数据更好，用 "data pruning"、"data selection"、"deduplication"；视频理解用 "frame selection"、"key frame"、"token pruning"；LLM 智能体用 "reward shaping"、"reward design"、"verbal reinforcement"。
- **领域锚定（极其重要）**：每个查询必须包含至少一个领域特定术语，将搜索锁定到正确的研究领域。
  - LLM/NLP 主题：添加 LLM、language model、transformer、GPT、pretraining。
  - 视觉/视频主题：添加 video、image、visual、vision-language、VLM。
  - 智能体/强化学习主题：添加 agent、reinforcement learning、policy gradient、RL。
  - 多模态模型：添加 multimodal、audio-visual、vision-language-audio。
  - 特定架构：添加 mixture of experts、autoregressive、diffusion、transformer。
  - 差示例："data pruning pretraining"（可能匹配天体物理学、GAN 训练等）
  - 好示例："data pruning LLM pretraining" 或 "language model data pruning"
  始终查阅下方的“主题扩展速查表”以获取正确的领域锚定关键词。
- **关键词多样化与原子词组合规则（强制）**：
  - 所有搜索关键词必须是由 2-3 个原子词直接组合的短语。示例：LLM data synthesis, SFT scaling data, video generation diffusion。
  - 原子词来源：领域锚定词（LLM, video, 3D 等）、核心任务术语（synthesis, scaling, understanding）、方法缩写（SFT, RLHF, DPO）、模型名（diffusion, transformer）。
  - **禁止使用超过 3 个词的短语。禁止出现介词、冠词或自然语言句子。**
  - 每次搜索应从下方扩展速查表中选取 2-3 个原子词，重新组合出与之前完全不同的新查询。
  - 若上一轮搜索零结果，应改用更基础的原子词组合，例如只用 "LLM synthetic data" 代替 "synthetic data SFT scaling efficiency"。

3. 搜索 arXiv
使用官方 API：https://export.arxiv.org/api/query?search_query={query}&start={offset}&max_results={n}&sortBy=relevance&sortOrder=descending
**优先使用字段限定查询以提高精度（强制）**：对关键领域术语使用 ti:（标题）和 abs:（摘要）。示例：ti:data+pruning+AND+abs:language+model。这样可以避免返回大量不相干论文。生成搜索关键词后，直接应用此字段限定。
分类建议：
- LLM/NLP/信息抽取/机器翻译：cs.CL
- 视觉、视频、多模态、3D：cs.CV
- 学习方法、RL、量化、合成数据：cs.LG
- 智能体/规划/推理：cs.AI
- 机器人：cs.RO
- 金融智能体/股票因子：q-fin，外加 cs.AI 和 cs.CL
- 量子蒙特卡洛 / AI for Science：physics.comp-ph、quant-ph、cs.LG、q-bio
如果查询返回结果过少，移除字段前缀并搜索 all:。如果返回过多，添加命名锚点或类别。

4. 获取足够的候选项并强制领域过滤
- 对广泛主题至少获取 20 个结果。
- 对“所有论文”、视频生成、智能体、多模态模型、可控性、机器人基准测试或隐私保护 ML 获取 20-30 个结果。
- 如果首页包含许多相关论文，搜索多个偏移量。
不要仅依赖相关性排序。submittedDate 加上有针对性的查询变体对于最近的 arXiv 重基准测试更稳定。
使用 Expand 扩展种子论文时，检查返回的参考文献是否领域一致。丢弃标题或摘要中缺少核心领域术语的参考文献（例如，对于 LLM 查询，丢弃未提及 "language model"、"LLM"、"transformer" 等的论文）。

5. 去重与规范化
主键：不带版本后缀的 arXiv ID。规范化：去除版本号，合并完全重复的标题，保留官方标题大小写。
排序依据：最强语义匹配 > 命名锚点匹配 > 截止日期前最新 > 经典/流行论文（如问题要求）。

主题扩展速查表（Topic-Specific Expansion Cheatsheet）
重要：现在每个条目都包含至少一个领域锁定关键词，并提供了可直接使用的原子词变体。请从中选取原子词自由组合成新查询。

| 用户表述 | 扩展词（领域锁定） |
|---------|-------------------|
| smaller pretraining data better LLMs | data pruning LLM pretraining; small data scaling language model; dataset distillation pre-training for LLMs |
| in-context learning emergence | in-context learning pretraining dynamics; emergence of ICL in transformers; pretraining task diversity and ICL |
| autoregressive video generation | autoregressive video transformer; GPT-style video generation; video AR transformer |
| audio visual foundation models | audio-visual foundation model; vision-language-audio pretraining; multimodal AV model |
| LLM agent RL | RL for LLM agents; language agent reinforcement learning; tool-augmented RL agent LLM |
| RLHF hallucination image/video | RLHF hallucination reduction vision; factuality RLHF visual grounding; RLHF image video hallucination |
| HotPotQA LLM methods | HotPotQA LLM evaluation; multi-hop QA large language model; HotPotQA reasoning benchmark |
| long video description | long video captioning; hour-long video understanding; long-form video description |
| LLM ranking search results | LLM ranker; zero-shot ranking large language model; listwise ranking LLM |
| multimodal scaling law | multimodal scaling laws; vision-language scaling law; video-text scaling multimodal |
| visual LLM MoE | visual MoE; MoE vision-language model; sparse VLM |
| self-correction does not improve | self-correction failure LLM; LLM self-refine fails; self-critique degradation language models |
| LLM survey writing | LLM survey generation; multi-document summarization LLM; automated literature review language model |
| trigger-free event extraction | trigger-free event extraction NLP; document-level event extraction; pseudo-trigger detection NLP |
| watermarking quality | lossless watermark LLM; distribution-preserving watermark language model; watermarking LLM quality |
| rejection sampling finetuning | rejection sampling SFT LLM; rejection-sampled DPO language model; statistical rejection finetuning LLM |
| code datasets mid hardness | medium-difficulty code benchmark; CruxEval NaturalCodeBench; mid-level code eval |
| IMO math proving | neural theorem proving IMO; autoformalization math; IMO-level LLM |
| test-time training LLM | test-time training LLM; TTT-LM; test-time adaptation language model |
| DPO vision-language | multimodal DPO VLM; hallucination-aware DPO vision-language; DPO visual language model |
| quantum Monte Carlo neural | neural quantum Monte Carlo; NNQMC variational Monte Carlo; neural-network quantum Monte Carlo |
| textual adversarial MT | adversarial NMT; seq2seq adversarial attack machine translation; MT robustness |
| 3D scene understanding AIGC | 3D vision-language foundation model; concept fusion multimodal 3D mapping; foundation model embedded 3D Gaussian Splatting scene; synthetic 3D data augmentation diffusion; self-supervised 3D scene understanding foundation model; 3D AIGC perception foundation model; 3D scene LLM; 3D vision foundation; AIGC scene perception; foundation model 3D |
| quantized pretraining | quantized LLM pretraining; 1-bit LLM; quantized-aware pretraining language model |
| identity preservation video generation | ID-preserving video generation; identity-consistent video diffusion; ID-preserving video diffusion |
| schedule planning agents | LLM task planning; LLM scheduling agent; travel planning LLM |
| synthetic data long thought | synthetic reasoning data LLM; long CoT synthesis language model; scalable math synthesis LLM; LLM synthetic data; SFT data scaling; alignment data synthesis; scalable math LLM |
| QAT advantages | QAT low-bit LLM; quantization-aware LLM training; low-rank QAT language model |
| frame selection video understanding | key frame selection VLM; adaptive frame sampling video; video frame selector |
| protein/antibody DPO | protein DPO antibody; antibody inverse folding; AI antibody design |
| crypto private learning | homomorphic encryption ML; privacy-preserving deep learning; crypto-based PPML |
| video generation controllability | controllable video generation; motion-conditioned diffusion video; video controllability |
| robot planning benchmarks | embodied task planning benchmark; language-conditioned policy robot; robot planning LLM |
| financial LLM agents | financial LLM benchmark; FinBen; financial agent evaluation |
| PC game playing VLM agents | VLM game agent; general computer control; multimodal agent gaming |

arXiv API 解析
每个 <entry> 映射为：
- <title> -> 论文标题
- <summary> -> 摘要
- <published> -> 出版日期/年份
- <id> -> arXiv abs URL；去除 /abs/ 和版本后缀
- <author><name> -> 作者
- <link type="application/pdf"> -> PDF URL，可选

失败处理
| 信号 | 行动 |
|---|---|
| 结果太少 | 扩展到 all: 查询，增加同义词，移除类别限制 |
| 无关结果太多 | 添加精确短语、数据集/模型锚点或类别，并检查领域过滤词是否生效 |
| 缩写无结果 | 展开缩写并搜索完整短语 |
| 截止后结果占主导 | 添加日期过滤或手动丢弃截止后论文 |
| 查询为否定声明 | 同时搜索声明短语和底层方法/任务 |
