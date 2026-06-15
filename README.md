# 🚀 大模型算法工程师 · 12 周自学计划

> 目标：用 3 个月时间，从零构建大模型算法工程师的核心能力，达到能面试、能干活、有一个完整项目展示的水平。
>
> 适用人群：有一定 Python 基础，了解机器学习基本概念，想在研究生入学前打下大模型基础的理工科学生。
>
> 每周投入：6 天 × 7 小时 ≈ 42 小时/周，总计约 500 小时。

---

## 📋 目录

- [Week 1-2：PyTorch + Transformer 基本功](#week-1-2pytorch--transformer-基本功)
- [Week 3-4：LLM 全生命周期认知](#week-3-4llm-全生命周期认知)
- [Week 5-6：微调实战](#week-5-6微调实战)
- [Week 7-8：RAG + Agent](#week-7-8rag--agent)
- [Week 9-10：部署 + 推理优化](#week-9-10部署--推理优化)
- [Week 11-12：综合项目](#week-11-12综合项目)
- [附录 A：每日模板](#附录-a每日模板)
- [附录 B：常见陷阱](#附录-b常见陷阱)
- [附录 C：资源汇总](#附录-c资源汇总)

---

## Week 1-2：PyTorch + Transformer 基本功

### 🎯 目标

不看代码，能手写 Transformer forward 过程；能口述 Attention 的完整计算流程和维度变化。

### 📅 Week 1：PyTorch 核心 + Attention 机制

| 天 | 主题 | 内容 | 产出 |
|----|------|------|------|
| 1 | PyTorch 张量体系 | Tensor、broadcasting、autograd、device 管理 | 完成 PyTorch 官方 60min blitz |
| 2 | Dataset & DataLoader | 自定义 Dataset、DataLoader、transform、collate_fn | 写一个自己的数据集加载类 |
| 3 | nn.Module & 训练循环 | Module、forward、optimizer、scheduler、train/eval 模式 | 手写一个 MNIST 分类器训练全流程 |
| 4 | Attention 原理 | 精读 "Attention Is All You Need" Section 3，理解 Q/K/V | 用纸笔推导 attention 的维度变化 |
| 5 | Multi-Head Attention 实现 | 从零手写 MHA：scaled dot-product → multi-head → output projection | `mha.py`：可运行的 MultiHeadAttention 类 |
| 6 | 复习 + 输出 | 整理本周笔记，写一篇博客记录「Attention 机制详解」 | 博客草稿 |

**关键资源：**
- 📖 [The Annotated Transformer](http://nlp.seas.harvard.edu/annotated-transformer/) — Harvard NLP 的逐行注释版
- 📖 PyTorch 官方 Tutorial：[60-min blitz](https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html)
- 📖 Jay Alammar：[The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) — 可视化理解

### 📅 Week 2：完整 Transformer 实现

| 天 | 主题 | 内容 | 产出 |
|----|------|------|------|
| 1 | Positional Encoding | Sinusoidal / learned positional encoding | 实现并可视化两种 PE |
| 2 | Feed-Forward + Layer Norm | FFN 结构、LayerNorm vs BatchNorm、Pre-LN vs Post-LN | 完整的 TransformerBlock |
| 3 | 完整 Encoder-Decoder | 组装 encoder、decoder、masking（causal + padding） | `transformer.py`：完整可训练的 Transformer |
| 4 | GPT 风格 Decoder-only | 理解 GPT 架构、causal self-attention、生成过程 | 实现一个 mini-GPT |
| 5 | 训练 + 生成 | 在小数据集（如 WikiText-2）上训练 mini-GPT，跑通生成 | 能生成文本的玩具模型 |
| 6 | 复习 + 输出 | 写博客「从零实现 Transformer」 | 发布博客 |

**验收标准：**
- [ ] 不看代码，能画图解释 multi-head attention 的计算过程
- [ ] 能说出 Q、K、V 的 shape 每一步怎么变：`(B, L, D) → (B, n_heads, L, d_k) → ...`
- [ ] 能解释为什么 GPT 用 causal mask，encoder 用 padding mask
- [ ] mini-GPT 能在单卡上训练并生成通顺文本

---

## Week 3-4：LLM 全生命周期认知

### 🎯 目标

能说清楚"从原始文本到 chatbot 回答"的完整管线每一个环节在做什么、为什么。

### 📅 Week 3：从 Token 到 Pretrain

| 天 | 主题 | 内容 | 产出 |
|----|------|------|------|
| 1 | Tokenization | BPE 原理、tokenizer 训练与使用、token 计数 | 用 tiktoken/HuggingFace tokenizer 实践 |
| 2 | Pretrain 数据 | 数据来源、配比、去重、清洗、quality filtering | 阅读 DCLM/RedPajama/FineWeb 论文的数据章节 |
| 3 | Pretrain 目标 | Causal LM、masked LM、next sentence prediction | 对比不同训练目标的 loss 和效果 |
| 4 | Scaling Law | Chinchilla 定律、算力最优配比、emergent ability | 读 Kaplan et al. + Chinchilla 论文摘要 |
| 5 | 经典 LLM 架构演进 | GPT 系列、LLaMA 系列、Qwen 系列的设计差异 | 列出各模型的关键参数对比表 |
| 6 | 复习 + 输出 | 写「从文本到 LLM——Pretrain 全流程」笔记 | 知识梳理 |

**关键资源：**
- 🎬 [Andrej Karpathy - Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g)（必看，1小时）
- 🎬 [Andrej Karpathy - Let's build GPT from scratch](https://www.youtube.com/watch?v=kCc8FmEb1nY)
- 📖 [A Survey of Large Language Models](https://arxiv.org/abs/2303.18223) — 当作百科全书查阅

### 📅 Week 4：从 SFT 到对齐

| 天 | 主题 | 内容 | 产出 |
|----|------|------|------|
| 1 | SFT（指令微调） | 数据格式（Alpaca/ShareGPT）、loss 设计、system prompt | 用 HuggingFace TRL 跑一个 SFT |
| 2 | Reward Modeling | Bradley-Terry 模型、reward hacking、reward model 训练 | 理解 reward model 的输入输出 |
| 3 | RLHF 原理 | PPO、KL 散度约束、critic model、RL 训练不稳定性 | 能画 RLHF 流程图 |
| 4 | DPO | 为什么 DPO 替代 RLHF、数学推导直觉、DPO loss | 对比 RLHF vs DPO 的优劣 |
| 5 | 对齐税 + 安全 | alignment tax、red-teaming、RLHF 之后的能力退化问题 | 阅读 Anthropic/OpenAI 的对齐论文摘要 |
| 6 | 复习 + 输出 | 整理「LLM 对齐技术全景图」 | 知识输出 |

**验收标准：**
- [ ] 能解释：BPE tokenizer 遇到中文、代码、emoji 分别怎么处理
- [ ] 能画出 LLM 训练的完整流程图：数据→tokenize→pretrain→SFT→RLHF/DPO→部署
- [ ] 能说清楚 DPO 的 loss 比 RLHF 简化了什么

---

## Week 5-6：微调实战

### 🎯 目标

能用单卡（24GB 显存，如 RTX 4090）独立完成一个模型的微调，得到明显优于基线的效果。

### 📅 Week 5：LoRA / QLoRA 微调

| 天 | 主题 | 内容 | 产出 |
|----|------|------|------|
| 1 | LoRA 原理 | 低秩分解、α/r 参数、merge/unmerge、target modules | 手写一个简化版 LoRA 层 |
| 2 | QLoRA 原理 | NF4 量化、双重量化、paged optimizer | 理解 QLoRA 论文的关键 trick |
| 3 | LLaMA-Factory 上手 | 安装、配置文件、数据集格式、启动训练 | 跑通第一个微调任务 |
| 4 | 构造训练数据 | 数据清洗、格式转换、质量筛选、去污染 | 自己构造 1000 条 SFT 数据 |
| 5 | 正式微调 | 用 LLaMA-Factory 在 Qwen2.5-7B 上微调 | 训练日志 + checkpoint |
| 6 | 评估 + 分析 | loss curve 解读、过拟合判断、bad case 分析 | 评估报告 |

**关键工具：**
- 🔧 [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) — 最易用的微调框架
- 🔧 [Unsloth](https://github.com/unslothai/unsloth) — 省显存，训练快 2x
- 📖 [LoRA 论文](https://arxiv.org/abs/2106.09685)、[QLoRA 论文](https://arxiv.org/abs/2305.14314)

### 📅 Week 6：高级微调技巧 + 效果迭代

| 天 | 主题 | 内容 | 产出 |
|----|------|------|------|
| 1 | 学习率调度 + 超参调优 | warmup、cosine decay、batch size vs lr、梯度累积 | 调参实验记录 |
| 2 | 数据配比策略 | 多任务混合、数据比例、curriculum learning | A/B 对比实验 |
| 3 | NEFTune + 正则化 | NEFTune noise、weight decay、dropout 在微调中的作用 | 实验报告 |
| 4 | 微调评估方法论 | GPT-4 评分、arena 对比、benchmark（MMLU/CEval 等） | 设计评估方案 |
| 5 | 全量微调尝试 | DeepSpeed ZeRO-2/3 入门、多卡全量微调 | 跑通 DeepSpeed 配置 |
| 6 | 复习 + 输出 | 总结微调踩坑经验，写「LLM 微调实战指南」 | 博客 |

**验收标准：**
- [ ] 能用 LLaMA-Factory 在单 4090 上完成 Qwen2.5-7B 的 LoRA 微调
- [ ] 微调后的模型在自己的测试集上明显优于原始模型
- [ ] 能说出 LoRA 的 rank 选太小会怎样、learning rate 和 batch size 的关系
- [ ] 有一套可复用的评估方案

---

## Week 7-8：RAG + Agent

### 🎯 目标

搭出一个完整的可用的文档问答系统，理解 Agent 的基本范式。

### 📅 Week 7：RAG 全流程

| 天 | 主题 | 内容 | 产出 |
|----|------|------|------|
| 1 | RAG 架构总览 | Naive RAG → Advanced RAG → Modular RAG 的演进 | 画出三个阶段的架构图 |
| 2 | 文档处理 + Chunking | PDF 解析、chunk 策略（固定/语义/递归）、overlap | 实现多种 chunking 策略 |
| 3 | Embedding 模型 | BGE/GTE/Jina/OpenAI embedding，选型对比 | embedding 选型实验 |
| 4 | 向量数据库 | FAISS/Chroma/Milvus 对比，索引构建与查询 | 构建向量索引 |
| 5 | 检索策略 | 稠密检索、稀疏检索（BM25）、混合检索、reranker | 对比多种检索管道 |
| 6 | 生成 + 引用 | prompt engineering for RAG、citation、防幻觉策略 | 完整 RAG pipeline |

**关键框架：**
- 🔧 [LangChain](https://github.com/langchain-ai/langchain) / [LlamaIndex](https://github.com/run-llama/llama_index)
- 🔧 [Dify](https://github.com/langgenius/dify) — 低代码快速体验 RAG 全流程
- 📖 [RAG Survey](https://arxiv.org/abs/2312.10997) — 检索增强生成综述

### 📅 Week 8：Agent + Function Calling

| 天 | 主题 | 内容 | 产出 |
|----|------|------|------|
| 1 | ReAct 范式 | Reasoning + Acting，thought-action-observation 循环 | 手写一个 ReAct agent |
| 2 | Function Calling | OpenAI/HuggingFace 的 tool use，JSON schema 定义 | 实现带函数调用的 agent |
| 3 | Multi-Agent 架构 | Agent 协作模式、LangGraph 基础 | 用 LangGraph 搭一个简单多 agent |
| 4 | Agent 记忆 | 短期记忆（上下文窗口）、长期记忆（向量检索）、对话管理 | 实现带记忆的对话 agent |
| 5 | MCP 协议 | Model Context Protocol 概念、server/client 模式 | 跑通一个 MCP 示例 |
| 6 | 复习 + 输出 | 完成一个「RAG + Agent 结合的文档智能助手」 | 完整项目 |

**验收标准：**
- [ ] 能搭出一个可用的 RAG 问答系统，回答质量明显高于直接问 LLM
- [ ] 能说清楚 chunk size 怎么选（太大丧失检索精度，太小丢失上下文）
- [ ] 理解 ReAct 的 thought-action-observation 循环，能自己实现
- [ ] RAG + Agent 结合的系统能跑通

---

## Week 9-10：部署 + 推理优化

### 🎯 目标

能部署一个支持并发推理的 API 服务，知道 QPS 瓶颈在哪，怎么提升。

### 📅 Week 9：推理框架

| 天 | 主题 | 内容 | 产出 |
|----|------|------|------|
| 1 | KV Cache 原理 | 为什么需要 KV cache、显存占用计算、prefill vs decode | 手算 7B 模型 KV cache 占多少显存 |
| 2 | vLLM 部署 | PagedAttention、continuous batching、安装与配置 | 用 vLLM 部署 Qwen2.5-7B |
| 3 | SGLang 对比 | RadixAttention、structured output、与 vLLM 的差异 | 同样模型用 SGLang 部署，对比性能 |
| 4 | OpenAI-compatible API | 搭建兼容 OpenAI API 格式的服务 | 能用 `openai` Python SDK 调用自部署模型 |
| 5 | 并发 + 吞吐优化 | max_num_seqs、GPU 利用率监控、延迟 vs 吞吐 tradeoff | 压测报告 |
| 6 | 复习 + 输出 | 写「LLM 推理部署实战」 | 博客 |

**关键工具：**
- 🔧 [vLLM](https://github.com/vllm-project/vllm)
- 🔧 [SGLang](https://github.com/sgl-project/sglang)
- 📖 [vLLM 论文](https://arxiv.org/abs/2309.06180) — PagedAttention

### 📅 Week 10：量化 + 边缘部署

| 天 | 主题 | 内容 | 产出 |
|----|------|------|------|
| 1 | 量化基础 | INT8/INT4、对称/非对称量化、per-tensor/per-channel | 理解量化误差来源 |
| 2 | GPTQ 原理与实践 | Optimal Brain Quantization、用 AutoGPTQ 量化模型 | 量化 Qwen2.5-7B 到 INT4 |
| 3 | AWQ 原理与实践 | Activation-aware weight quantization | 用 AWQ 量化模型并对比 GPTQ |
| 4 | llama.cpp + GGUF | GGUF 格式、llama.cpp 量化类型（Q4_K_M 等） | 用 llama.cpp 跑本地量化模型 |
| 5 | Ollama + 本地部署 | 用 Ollama 一键部署，理解 Modelfile | 创建一个自定义 Ollama 模型 |
| 6 | 复习 + 输出 | 量化方案对比报告（GPTQ vs AWQ vs GGUF） | 报告 |

**验收标准：**
- [ ] 能部署支持 10+ 并发的推理 API 服务
- [ ] 能说明白 KV cache 的显存占用如何估算
- [ ] 能对比 INT4 量化前后的精度损失和速度提升
- [ ] 能根据场景推荐部署方案（云端/边缘、吞吐优先/延迟优先）

---

## Week 11-12：综合项目

### 🎯 目标

做一个有展示价值的完整项目 —— 这是面试时的核心材料。

### 📅 Week 11：项目选题与实现

**推荐选题（选一个）：**

| 选题 | 难度 | 亮点 | 涉及技能 |
|------|------|------|----------|
| **垂直领域智能问答系统** | ⭐⭐⭐ | 完整 RAG + 微调 | SFT、RAG、Agent、部署 |
| **代码助手微调** | ⭐⭐⭐ | 可复现的技术博客级别 | 数据构造、SFT、评测 |
| **论文方法复现** | ⭐⭐⭐⭐ | 展示读论文和工程能力 | 论文解读、实现、对比 |
| **多模态文档理解** | ⭐⭐⭐⭐ | 多模态 + RAG | 视觉模型、文档解析、RAG |

**Week 11 任务：**
- 确定选题，写设计文档
- 数据收集/构造
- 核心功能实现
- 每天 commit 代码到 GitHub

### 📅 Week 12：完善 + 展示

| 天 | 任务 |
|----|------|
| 1 | 完成所有功能，跑通端到端 |
| 2 | 写单元测试，保证核心逻辑正确 |
| 3 | 写 README（项目介绍、架构图、快速开始、效果展示） |
| 4 | 录制 demo 视频或 GIF |
| 5 | 写技术博客（项目复盘、技术决策、踩坑记录） |
| 6 | 整理所有学习产出，更新简历项目经历 |

**交付物：**
- [ ] GitHub 公开仓库，README 完整
- [ ] 一篇技术博客（建议发在知乎/掘金/博客园）
- [ ] 一段 3 分钟以内的 demo 视频/GIF

---

## 附录 A：每日模板

```
上午（3h）：输入 —— 读论文 + 看视频 + 记笔记
下午（3h）：输出 —— 写代码 + 跑实验 + debug
晚上（1h）：沉淀 —— 复盘当日 + 写学习日志 + 规划明天

每周日：整理本周所有学习产出，写一篇完整博客或笔记
```

**坚持原则：**
- 每天有代码提交到 GitHub
- 每周有一篇公开输出（博客/笔记）
- 看不懂不要跳过，硬啃到理解为止
- 宁可慢一点，不要假懂

---

## 附录 B：常见陷阱

| 🕳️ 陷阱 | 表现 | 怎么避免 |
|----------|------|----------|
| **只看不写** | 看了很多论文视频，代码一行没写 | 每个主题必须产出可运行的代码 |
| **追新不练基本功** | 追 Mamba/MoE/Jamba，但说不清 attention 的 QKV | 前 2 周把 Transformer 吃透再追新 |
| **想一步登天** | 没卡没数据硬要 pretrain | 前 3 个月不要碰 pretrain，这不是一个人能做的事 |
| **调参侠** | loss 降了就收工，不知道为什么 | 每次实验必须写 hypothesis → 结果 → 分析 |
| **孤军奋战** | 自己闷头学，从不输出 | 每周至少一篇公开输出，找人 review |
| **完美主义** | 想等一切都 ready 了再开始 | 先完成再完美，第一版可以很烂 |

---

## 附录 C：资源汇总

### 🎬 必看视频

| 视频 | 时长 | 为什么必看 |
|------|------|-----------|
| [Karpathy - Intro to LLMs](https://www.youtube.com/watch?v=zjkBMFhNj_g) | 1h | 最好的 LLM 全景科普 |
| [Karpathy - Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) | 2h | 从零写 GPT，理解每个细节 |
| [Karpathy - Let's reproduce GPT-2](https://www.youtube.com/watch?v=l8pRSuU81PU) | 4h | 进阶，工业级训练代码 |
| [CS224N - Transformers](https://www.youtube.com/watch?v=X6JhrTU1HwQ) | 1.5h | 学术视角的 Transformer |

### 📖 必读论文

| 论文 | 关键词 | 优先级 |
|------|--------|--------|
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | Transformer | ⭐⭐⭐⭐⭐ |
| [LoRA](https://arxiv.org/abs/2106.09685) | 低秩微调 | ⭐⭐⭐⭐⭐ |
| [QLoRA](https://arxiv.org/abs/2305.14314) | 量化微调 | ⭐⭐⭐⭐ |
| [DPO](https://arxiv.org/abs/2305.18290) | 直接偏好优化 | ⭐⭐⭐⭐ |
| [vLLM (PagedAttention)](https://arxiv.org/abs/2309.06180) | 推理优化 | ⭐⭐⭐⭐ |
| [Training language models to follow instructions (InstructGPT)](https://arxiv.org/abs/2203.02155) | RLHF | ⭐⭐⭐⭐ |
| [LLaMA](https://arxiv.org/abs/2302.13971) | 开源基座 | ⭐⭐⭐ |
| [Scaling Laws (Chinchilla)](https://arxiv.org/abs/2203.15556) | 缩放定律 | ⭐⭐⭐ |
| [AWQ](https://arxiv.org/abs/2306.00978) | 激活感知量化 | ⭐⭐⭐ |

### 🔧 必会工具

| 工具 | 用途 | 熟练度要求 |
|------|------|-----------|
| PyTorch | 深度学习框架 | 精通 |
| HuggingFace Transformers | 模型加载/训练 | 精通 |
| LLaMA-Factory | 微调框架 | 熟练 |
| vLLM | 推理部署 | 熟练 |
| LangChain/LlamaIndex | RAG/Agent | 熟练 |
| Weights & Biases (wandb) | 实验追踪 | 会用 |
| Git/GitHub | 版本管理 | 熟练 |

### 📊 追踪网站

- [Chatbot Arena Leaderboard](https://chat.lmsys.org/) — LMSYS 模型竞技场
- [Open LLM Leaderboard](https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard) — HuggingFace 开源榜单
- [Papers With Code](https://paperswithcode.com/) — 论文 + 代码 + SOTA 排行
- [HuggingFace Daily Papers](https://huggingface.co/papers) — 每日 ArXiv 精选

---

## ⚡ 快速开始

```bash
# 1. 安装核心工具
pip install torch transformers datasets accelerate peft
pip install trl bitsandbytes vllm
pip install langchain llama-index chromadb

# 2. 克隆必看仓库
git clone https://github.com/hiyouga/LLaMA-Factory.git
git clone https://github.com/vllm-project/vllm.git
git clone https://github.com/karpathy/nanoGPT.git
git clone https://github.com/karpathy/build-nanogpt
```

---

> 📌 **重要提醒**：这个计划是路线图，不是铁律。如果某个主题已经掌握，可以加速；如果某个点卡住了，多花几天也可以——关键是**每一步都真正理解，而不是赶进度**。
>
> 开始的最好时间是现在。Week 1 Day 1，从 `pip install torch` 开始。
>
> **祝你成为自己想成为的那个大模型算法工程师。** 💪
