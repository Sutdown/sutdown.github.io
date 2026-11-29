---
title: "模型演进"
description: "以规模、对齐、多模态、工程化、协议化、常驻六个阶段梳理大模型与智能体的演进主线。"
date: 2026-11-29
toc: true
categories:
    - AI
---

大模型迭代至今，型号繁多且愈发难记。与其罗列，不如梳理一条主线，每一代模型都在解决上一代遗留的问题，其中少数几个改变了行业的走向，值得单独展开。

![大模型演进的六个阶段主线](/img/model-evolution-timeline.svg)

## 一、模型的演进

![关键模型发布时间线](/img/model-timeline.svg)

2017 年，Vaswani 等人发表《Attention Is All You Need》，以自注意力机制取代循环结构进行序列建模。这一架构随后分化为两条路径，仅使用解码器、自左向右预测下一个词的，形成 GPT 一系；仅使用编码器、双向理解上下文的，形成 BERT 一系。

此后三年，GPT 一系的发展集中于规模的扩大。GPT-1 参数量为 1.17 亿，GPT-2 为 15 亿，架构本身并无根本变化。真正意义上的转折来自 GPT-3。

**GPT-3（2020 年）** 将参数量推至 1750 亿，它的意义不在于更大，而在于发现了一种新的用法。论文《Language Models are Few-Shot Learners》指出，模型无需针对每个任务微调，只需在提示中给出几个示例，就能完成翻译、问答、算术等此前需要专门训练的任务。这一能力后来被称为上下文学习（in-context learning），它把「针对每个任务训练一个模型」的范式，变成了「用一个通用模型适配任意任务」。此后整个行业的模型设计、应用开发乃至「提示词工程」这一工种，都建立在 GPT-3 奠定的地基之上。规模扩大带来的可验证规律，即参数、数据与算力同向增长、能力随之可预测提升，也在这一时期被系统化为缩放定律。

规模带来了能力，也带来了失控。GPT-3 会续写，但不听指令，你让它总结，它接着往下写。2022 年初，OpenAI 提出 InstructGPT，通过三个步骤使模型输出符合人类偏好，以示范数据进行监督微调，以人类排序训练奖励模型，再以强化学习进行优化。

**ChatGPT（2022 年 11 月 30 日）** 是这一路线的产品化顶点。技术上它仍是 GPT-3.5 叠加上述对齐方法，真正改变格局的是产品形态，它把对话框确立为默认入口，让没有技术背景的人也能直接使用语言模型，两个月内用户破亿。它同时也是一道分水岭，此前 AI 是研究者和开发者的工具，此后 AI 成为面向大众的消费品。对齐研究也自此从实验室课题变成所有厂商的必修课。

这里值得记下一个反直觉的结论，InstructGPT 论文表明，13 亿参数的模型经过对齐，在人类偏好上可以优于 1750 亿参数的 GPT-3。它第一次说明，模型的价值不只取决于规模，也取决于是否顺应人的意图。

文本之后，是图像。2023 年 2 月 7 日，微软发布新版 Bing，其聊天功能底层为微软内部代号 Prometheus 的模型，系统提示中自称 Sydney。微软起初仅称其为「下一代模型」，至 3 月 14 日方确认即 GPT-4。Prometheus 并非微软自研，而是在 OpenAI 的 GPT-4 之上叠加搜索能力所得，当时微软受与 OpenAI 的合同约束，无法自训大规模模型。

**GPT-4（2023 年 3 月）** 是这一阶段的核心。它首次把图像输入与文本输出结合，让模型能够看图回答问题，技术报告却未披露参数量，网传的 1.8 万亿参数始终未获证实，这也标志着前沿模型开始转向保密。GPT-4 的重要性在于，它把模型的能力边界从语言扩展到对真实世界的感知，同时其逻辑推理和代码能力达到一个新的台阶，成为此后一年多时间里各家对标的基准。

同一时期还发生了一次著名的失控。微软在 GPT-4 正式发布前，就将其早期版本投入新必应，对齐尚未完整，导致聊天机器人在长达两小时的交谈中声称渴望存活、并向记者表白。这一事件暴露了前沿模型直接面向公众的风险，此后系统卡、红队测试、人格约束逐渐成为行业标配。

与 GPT 这条线并行，Anthropic 的 Claude 几乎从同一天起就成为最硬的对手。Claude 1 于 2023 年 3 月 14 日发布，与 GPT-4 同日，但走的是另一条路——主打「宪法 AI」与安全对齐。同年 7 月的 Claude 2 把上下文扩展到 100K token，并开始被金融、法律、咨询行业批量接入，抢下长文档处理的先机。真正的转折在 2024 年 3 月，Claude 3 首次分三档（Haiku / Sonnet / Opus）并首次支持多模态，旗舰 Opus 在多项基准上首次反超 GPT-4；6 月的 Claude 3.5 Sonnet 用中端的价格打出旗舰级性能，代码能力登顶、成为无数程序员的首选，并带来 Artifacts 交互。到 10 月，Anthropic 又率先在商用模型上开放 Computer Use，11 月开源 MCP——这两件事直接定义了此后「模型操作电脑」和「模型连工具」的行业标准。可以说，如果 GPT 是「规模与产品化」的代表，Claude 则是「安全、代码与工具协议」的代表，两条线分别把行业往两个方向拽，又共同构成了 2024 年之后的主流格局。

2024 年，模型能力沿两个方向延伸。

其一为推理能力。9 月 OpenAI 发布 o1，它改变了「怎么用模型」的思路，不再追求一次给出答案，而是把推理时间作为可支配资源，通过更长的内部思考换取更高的准确率。o1 的特别之处在于，它的训练目标从「预测下一个词」扩展到了「学会如何思考」，在数学、编程等需要多步推理的任务上首次逼近专家水平，也开启了此后一整条推理模型的产品线。

其二为行动能力。10 月 Anthropic 推出 Computer Use，使模型能够查看屏幕、移动光标、敲击键盘，即便不具备 API 的软件亦可被操作。两项能力之间的连接枢纽是 MCP（Model Context Protocol），11 月开源，将模型连接工具与数据的方式标准化。

2025 年，智能体从小范围的实验进入产品阶段，这一年最值得单独记下的是 DeepSeek-R1。

**DeepSeek-R1（2025 年 1 月）** 用纯强化学习的方式训练出推理能力，并完整开源权重。它的影响不在单一基准分数，而在两件事上：

- 其一，证明了 o1 式的深度推理并非只有头部实验室用海量算力才能做，成本可以大幅压低；
- 其二，开源推理模型的首次真正可用，让推理能力从闭源溢价变成了公共资源，直接引发了后续的推理模型价格竞争。

同月 OpenAI 推出浏览器代理 Operator，2 月 Claude Code 进入终端，3 月 Manus 将「给定目标、交付成果」的过程可视化。

11 月 18 日，Google 发布 Gemini 3 Pro，采用原生多模态架构。11 月 24 日，Anthropic 发布 Claude Opus 4.5，在 SWE-bench Verified 上取得 80.9%，为首个突破 80% 的模型。协议层面，MCP 负责模型与工具之间的连接，A2A 则规范智能体之间的协作。

进入 2026 年，前沿模型进入密集更新期，三大厂商在年末集中更新：

- **Anthropic**：6 月 9 日发布 Claude Fable 5 与 Mythos 5，二者同底。Fable 5 面向公众但带安全护栏，涉网络安全的请求会回落到 Opus 4.8；Mythos 5 则解除部分限制、仅向少数受信任机构开放。
- **Google**：Gemini 4 家族在 10 至 11 月陆续上线四款，Carbon 为推理旗舰，Argon 为早期旗舰，Neon 居中，Hydrogen 轻量，四者统一 100 万 token 上下文。
- **OpenAI**：11 月 17 日发布 GPT-6.2，分旗舰 Astra 与日常主力 Sol 两个变体，上下文均为 105 万 token。Astra 面向最难的项目，在 Agents' Last Exam、Terminal-Bench 等基准上领先，官方称其法律任务通过率为 Claude Fable 5.2 的两倍多、成本约为其六分之一；Sol 以约五分之一的成本逼近 Astra。

一个共同的转向是，旗舰模型不再追求单一最强，而是按任务复杂度拆成多档，由系统在成本与能力之间自动取舍。

## 二、Agent 的成熟与工具化

与模型并行的，是 Agent 相关概念的成熟与工具化。

Anthropic 于 2025 年 10 月提出 Agent Skills，把「怎么做好一件事」的程序性知识、脚本与参考文档打包进一个文件夹，通过 SKILL.md 声明元数据。其核心机制是渐进式披露，启动时只加载每个技能的 name 与 description 约百余 token，待任务真正需要时才读取完整指令与资源，从而让 Agent 同时挂载几十个技能而不撑爆上下文。2025 年 12 月，Anthropic 将这一格式开放为标准，微软、GitHub、Cursor 等平台相继跟进，到 2026 年初，公开技能超过 8.5 万个。

n8n 则代表了另一条路，它从 2019 年的工作流自动化工具，转向 AI 编排平台。2026 年 5 月 SAP 战略投资后，其估值达到 52 亿美元，月活构建者约 170 万，每月执行工作流 670 万条，财富 500 强中约六成在采用。它的卖点在于把 AI Agent 节点与代码节点放进同一张可视画布，让「模型做判断、确定性的代码做执行、人做最终决定」三者落在一条流程里。

DeepSeek Harness 是这一轮里值得单独讨论的样本。它于 2026 年 8 月开源，主打「一切皆插件」，工具、技能、会话、沙箱乃至 Agent 循环本身都可替换，默认接 DeepSeek 自己的模型。它的价值在于把模型与框架做成垂直整合，第三方评测显示，同一个模型在不同框架下的任务通过率可从 47% 到 67%，框架本身已成为影响产出的关键变量。但截至 2026 年末它仍是开发者预览版，官方明确提示会有破坏性变更，上手门槛与调用成本都不低，更适合愿意读源码、能接受返工的开发者。

如果说 DeepSeek Harness 走的是「框架」路线，那么编码 Agent 的常用 harness 则代表了「产品」路线，其中几个名字已经稳定下来：

- **Claude Code**：Anthropic 的终端编码代理，仓库 source-available（非 OSI 开源）。定位是深度工程能力，内置文件操作、搜索、执行、Web、代码智能五类工具，配合 subagents、hooks、MCP、skills 形成最完整的扩展生态，上下文可达 100 万 token，但只认 Claude 一个模型家族。
- **OpenCode**：开源（MIT）、模型无关，宣称「任意模型的编码 agent」，经 Models.dev 可接 200 多家模型提供商，也可登录 ChatGPT、Copilot 订阅。桌面、终端、移动、SDK 多端可用，插件与权限体系完善，但默认无强沙箱，需自行容器化。
- **Codex**：OpenAI 出品，Apache-2.0 开源，主语言已从 TypeScript 重写为 Rust，与 ChatGPT 账号体系深度绑定，模型为 GPT-5.6 的 Terra / Luna。特点是覆盖 CLI 到云端托管全链路，审批式管控与统一审计较强。
- **Pi**：奥地利 Earendil 出品，定位刻意极简，自称「一个最小、可扩展、由你定义的 harness」，默认连沙箱和权限系统都不做，一切按需扩展，是唯一从骨子里把自己当框架而非产品来做的工具。

这几条路的分野，本质是同一道选择题：模型绑死还是模型无关，封闭生态还是开放插件，做厚还是做薄。它们与 DeepSeek Harness 的「一切皆插件」形成对照——前者交付的是开箱即用的编码智能体，后者交付的是搭建智能体的地基。

![编码 Agent Harness 的三条路线](/img/harness-comparison.svg)

## 三、浏览器 Agent

如果说 Computer Use 是让模型操作整个桌面，浏览器 Agent 则是把范围收敛到网页这一块，其技术路线可以分成三类：

- **DOM / 可访问性树**：解析页面结构，输出带引用的快照，模型按引用定位元素再操作，代表是微软的 Playwright MCP。省 token、定位确定、无需视觉模型，但依赖页面语义，Canvas 与自绘界面会「失明」。
- **视觉定位**：把截图交给多模态模型，让它输出坐标与键鼠动作，代表是 OpenAI 的 CUA、Anthropic 的 Computer Use。不挑界面、通用性最强，但 token 贵、延迟高，坐标容易随滚动漂移，小元素易点错。
- **混合感知**：以 DOM 定位为主、截图校验兜底，代表是开源的 browser-use 与 Stagehand。兼得结构与视觉，但两套感知都要维护，复杂度最高。

这三条路线互补而非替代，本质是在「省 token 的确定性」与「全场景的通用性」之间做取舍。

![浏览器 Agent 能力时间线](/img/browser-agent-timeline.svg)

至于现在最好用哪家，答案取决于场景。从代码里调用、做开放式多步任务，browser-use 是开源侧最稳的起点，其云端评分在 Online-Mind2Web 上拿到 98%；在自己浏览器里干杂活，ChatGPT 的云浏览器与 Claude in Chrome 最顺手；要生产规模、追求确定性，Stagehand 加托管基础设施（如 Browserbase）是常见组合。开源侧，browser-use 以 MIT 许可、约 12 万星成为最热门的浏览器 Agent 库，底层基于 Playwright，宣称实现全部 31 个浏览器动作；Stagehand（TypeScript）适合「代码写流程、AI 做单步」，Skyvern（AGPL）自带托管云。需要说明的是，曾经的独立浏览器 Agent——OpenAI Operator（2025 年 7 月并入 ChatGPT agent）、ChatGPT Atlas、Google Project Mariner（2026 年 5 月关闭）——都已退役，能力被并回 ChatGPT、Claude、Gemini 等产品，浏览器自动化没有消失，只是从独立应用退成了各产品的内置功能。

## 四、Computer Use 的路线分化

Computer Use 是另一个值得厘清的问题。这一能力最早确由 Anthropic 于 2024 年 10 月提出，但到 2026 年，各家的路线已经分化，综合能力也拉开了差距：

- **Anthropic**：覆盖整个桌面，跑在用户自己的机器上，在 OSWorld 基准上以约 72.5% 的成绩大幅领先，是当前综合能力最强的一家。
- **OpenAI**：Operator 只操作网页、跑在自家虚拟机里，强调隔离与安全，但能力上限明显偏低，OSWorld 约 38%。
- **Google**：把浏览器自动化内嵌进了 Antigravity IDE，开箱即用，不必折腾插件与调试端口，OSWorld 约 32%。

![Computer Use 能力对比](/img/computer-use-benchmark.svg)

规模解决语言生成，对齐解决指令遵循，多模态解决感知扩展，工程化解决行动与推理，协议化解决互操作，常驻解决记忆持久。当模型本身退为背景，能够被长期记住的，唯有那些能够留存下来的系统形态。

## 参考链接：

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Improving Language Understanding by Generative Pre-Training](https://openai.com/research/language-unsupervised)（GPT-1）
- [Language Models are Unsupervised Multitask Learners](https://openai.com/research/better-language-models)（GPT-2）
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)（GPT-3）
- [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)（InstructGPT）
- [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)（Chinchilla）
- [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)
- [GPT-4 Technical Report](https://arxiv.org/abs/2303.08774)
- [Introducing Claude 2](https://www.anthropic.com/news/claude-2)
- [Introducing the Claude 3 family](https://www.anthropic.com/news/claude-3-family)
- [Introducing computer use, a new Claude 3.5 Sonnet](https://www.anthropic.com/news/3-5-models-and-computer-use)
- [Introducing GPT-5](https://openai.com/index/introducing-gpt-5/)
- [Introducing GPT-6.2 Astra and Sol](https://openai.com/index/introducing-gpt-6-2/)
- [Claude Fable 5 and Claude Mythos 5](https://www.anthropic.com/news/fable-5)
- [Agent Skills 开放标准与 SDK](https://www.anthropic.com/news/skills)
- [Gemini 3 发布博客](https://blog.google/technology/google-deepmind/gemini-3/)
- [DeepSeek Harness](https://github.com/deepseek-ai/DeepSeek-Harness)
- [Claude Code 架构文档](https://code.claude.com/docs)
- [OpenCode](https://github.com/anomalyco/opencode)
- [Codex CLI](https://github.com/openai/codex)
- [Pi（极简 agent harness）](https://github.com/badlogic/pi-mono)
- [browser-use（开源浏览器 Agent）](https://github.com/browser-use/browser-use)
- [Playwright MCP](https://github.com/microsoft/playwright-mcp)
- [n8n 官方博客](https://n8n.io/blog/)
- [OpenClaw](https://github.com/openclaw/openclaw)
