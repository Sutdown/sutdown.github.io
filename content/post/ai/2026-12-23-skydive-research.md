---
title:        "Skydive 技术调研与开源对比"
description:  "拆解 OpenAI Skydive 的实时屏幕流架构，并对比发布一周内涌现的开源方案、第三方评测与商业竞品。"
date:         2026-12-23
toc: true
categories:
    - AI
    - Agent
---

## 1 Skydive是什么，和过去CUA技术的差异

### 1.1 Skydive 是什么

Skydive 是 OpenAI 2026 年 12 月 14 日在 ChatGPT macOS 桌面端上线的电脑操作功能，12 月 18 日扩展到 Windows。[Meet Skydive](https://openai.com/index/meet-skydive/) 把它叫作“把话变成操作的电脑新界面”：你说话或打字，它看着屏幕，用自己的光标点击、输入、切换应用；也可以不动手，只在屏幕上画圈、贴文字，告诉你该点哪里。

| **项目** | **情况** |
| :--- | :--- |
| 模型 | GPT‑6.1 Terra，不能换 |
| 可调项 | Model speed：Default / Fastest（仅 Pro 500）；Action speed：Deliberate / Balanced / Fast，只管点击和打字快慢 |
| 系统与权限 | macOS 26+；Windows 10 2004（build 19041）+。需要屏幕录制、辅助功能，用语音还要麦克风 |
| 开放范围 | Pro（暂不含欧洲经济区、英国、瑞士）和 Business Premium |
| 计费 | 与 ChatGPT Work、Codex 共用额度，后台监听也计时。额度全给 Skydive 时，Pro 500 Default 约 25 小时/周，Fastest 约 2.7 小时/周 |

OpenAI 在 2025 年 10 月 23 日[收购了 Sky 的开发商 Software Applications Incorporated](https://openai.com/index/openai-acquires-software-applications-incorporated/)，CEO Ari Weinstein 当时说 Sky 是“浮在桌面上”的 AI 界面。Skydive 发布前的媒体演示正是他主持的，他现在是 OpenAI 电脑操作团队的经理。悬浮窗形态也和 Sky 相似，但 OpenAI 没说过 Skydive 就是 Sky 的延续。

[ChatGPT Learn 功能页](https://learn.chatgpt.com/docs/features/skydive)的最后一句话概括了定位：“ChatGPT can already do things for you. With Skydive, it can now do things with you.” 以前是把任务交给 AI，现在是人和 AI 一起操作电脑。

注：skydive.com 上另有一家同名的云端 Agent 平台，百度内部的“墨宝Skydive”也是另一款产品。本文只讨论 OpenAI 的 Skydive。

### 1.2 从截图轮询到实时流

CUA（Computer-Using Agent）指靠看屏幕、操作键鼠来用电脑的模型或 Agent，主要节点见下图。

![CUA 主要发展节点](/img/img_skydive/cua-evolution.png)

![截图轮询式 CUA 的执行轨迹](/img/img_skydive/cua-vs-skydive-loop.png)

| **维度** | **过去的 CUA** | **Skydive** |
| :--- | :--- | :--- |
| 看屏幕 | 动作后再截一张图 | 整桌面实时视频流，动作执行时也在看 |
| 听用户 | 以文字为主，一轮一轮发 | 音频 token 流直接进模型，话没说完就能开工 |
| 运行位置 | Operator、ChatGPT agent 在远程虚拟机 | 用户本机桌面 |
| 用户角色 | 交任务、等结果 | 边看边改；动鼠标即暂停，两次 Esc 停止 |
| 输出 | 动作和文字 | 动作、屏幕标注和文字，能“教”也能“做” |
| 安全 | 原有监控链路 | 两级同步监控，执行前可拦截；发消息、永久删文件前暂停几秒请用户确认 |

官方的速度数据里，两边都用 GPT‑6.1 Terra。单步响应（从看到新信息到据此点击）Default 档快 17 倍，Fastest 档快 26 倍。OSWorld 2.1 整题平均从约 11 分钟降到约 2 分钟，准确率相近；人类做同类任务的中位时间是 1.6 小时。

### 1.3 我怎么看这些差异

模型没换，提速来自感知方式和执行链路。单步快 17～26 倍，整题只快 5 倍多，我推测整题有不少时间花在等页面加载、应用渲染上。官方在 Limitations 里也承认 Skydive 要等软件响应，有些应用还会限速，但没公布耗时拆分。

准确率官方只说“相近”，没给具体成功率。Skydive 解决了“慢”和“不能一起做”，没解决“做不对”。代价是要较新的系统和本机权限，额度也耗得快：Pro 500 开 Fastest 每周只够约 2.7 小时，约为 Default 的九分之一。

## 2 技术架构

### 2.1 整体结构

第 1 章提到的视频流、音频 token、重写推理栈和客户端，就是 [Meet Skydive](https://openai.com/index/meet-skydive/) 对实现的全部说明。帧率、编码、传输协议、服务端结构，官方都没提。

更细的信息我是从三类第三方材料里拼出来的。一是 Valen-Team 对官方 macOS 安装包的[静态拆解](https://github.com/Valen-Team/open-skydive/blob/main/docs/observations.md)，记下了依赖的系统框架和部分符号名。二是几个独立客户端项目的协议笔记，包括 [ripcord](https://github.com/INotSleep/ripcord/blob/043cb701d5f51f2783c6d9d141ed0ddc6dbfe532/docs/PROTOCOL.md)、[freefall（colonelpanic8）](https://github.com/colonelpanic8/freefall/blob/HEAD/docs/protocol.md)、[kevinjosethomas/skydive](https://github.com/kevinjosethomas/skydive) 和 [nakasyou](https://github.com/nakasyou/skydive-niri-and-not-niri)，记录了开发者 2026 年 12 月在自己账号会话里看到的请求和事件。三是 Alexander Yue（[@Alezander9](https://x.com/Alezander9/status/2133656429634707813)）的黑盒测量，他还用公开 API 复现了类似的循环。这些材料描述的是未公开、会随版本变化的接口，第三方客户端调用它也不是 OpenAI 支持的用法，下文只引用观察结果。

![Skydive 整体架构与数据流向](/img/img_skydive/skydive-architecture.png)

| **部分** | **主要组成** | **依据** |
| :--- | :--- | :--- |
| 本机客户端 | Skydive.app，嵌在 ChatGPT 桌面端里的原生程序：采集屏幕和麦克风，执行键鼠命令，画叠加层，监听用户自己的键鼠 | 官方、安装包拆解 |
| 传输 | 一条 WebRTC 连接：视频轨、音频轨上行，数据通道双向传 JSON 事件（命令、安全检查、回执、任务记忆） | 协议笔记 |
| 服务端 | 把最新的音视频送进常驻的 GPT‑6.1 Terra 会话；命令先过两级同步安全监控再下发 | 官方、协议笔记 |

和截图轮询相比，服务端不再“收一张图、发一次请求、等一个完整回复”，而是维持一个一直在线的会话；每条命令对应模型看到的某一帧，执行结果又出现在后面的视频帧里，形成闭环。

### 2.2 语音：边听、边看、边做

Meet Skydive 写的是“your voice goes straight into the model as a stream of audio tokens”。[发布直播](https://www.youtube.com/live/suIHOhNhgao)里 Ryan Hileman 说得更直白：模型拿到的是“native audio directly into the frontier model, interleaved with the thinking”，桌面视频流也交错在其中。所以 Skydive“often start working on the first step of a task while you’re still describing the full request”，用户也能在任何动作中途改口。演示者和同事闲聊时它没有动作，Ryan 的解释是“It can tell the difference”。

按[帮助中心](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows)的说明，语音和文字可在同一会话混用，Mac 上按 Cmd+D 切换，展开输入框点麦克风图标可静音；从打字或开始监听起计费，后台监听不说话也计时。Skydive 不用语音回复，回答以文字、画圈和标注显示在叠加层上，官方的理由是屏幕文字“faster iteration than turn-by-turn voice”。

协议笔记里的传输细节和这些说法对得上：

| **项目** | **第三方观察** |
| :--- | :--- |
| 建立会话 | `POST chatgpt.com/realtime/sd` 交换 SDP；会话类型 `skydive`，`session.computer` 带平台（macOS/Windows）、`reasoning_effort` 等配置 |
| 视频 | H.264 Constrained Baseline，只上行；每帧前插入 STIME SEI 时间戳（NTP 采集时间 + 单调时钟）；没有视频模型就不启动 |
| 音频 | Opus 48 kHz，每 20 ms 一帧，不说话也发静音帧；打字模式有音频收发器但没有麦克风轨 |
| 下行 | 实测没有语音，只有文字和标注 |
| 数据通道 | 有序 JSON。下行有 `computer.commands` 命令流、安全检查事件、任务记忆更新；上行有 `input.text.append` 和命令回执 |

[GPT‑Live 文档](https://developers.openai.com/api/docs/guides/live)描述的做法与此很像，也是一条 WebRTC 连接传视频和麦克风音频、数据通道传 JSON，但 OpenAI 没说过两者共用后端。

我一开始以为 Skydive 的语音就是语音对话研究里说的全双工，看了协议笔记才发现不完全是。那里的全双工指模型能同时听和说，[Full-Duplex-Bench](https://arxiv.org/abs/2503.04721)（2025）就从停顿处理、附和、轮次切换、打断四方面评测。Skydive 的输入是连续的，音频、桌面视频和中途补充的文字一直在进模型；输出却是动作流和屏幕文字，没有语音。我更愿意叫它“边听、边看、边做”。这个判断只基于 2026 年 12 月的少量实测，以后可能变。我觉得更关键的区别在于由谁决定轮次。

![实时语音交互模式对比](/img/img_skydive/voice-interaction-modes.png)

|   | **Realtime API（gpt-realtime）** | **GPT‑Live‑1.2** | **Skydive** |
| :--- | :--- | :--- | :--- |
| 轮次 | `server_vad` 按静音切分（示例 `silence_duration_ms` 500）；`semantic_vad` 按语义判断，`eagerness` 可调 | 持续推流，模型决定何时开口 | 无显式轮次，模型自己决定何时动手 |
| 打断 | 用户开口即取消回复，服务端截掉未播放的音频 | 边听边说 | 新指令让之前的上下文和命令作废 |
| 输入 → 输出 | 音频（可附单张图片）→ 语音、工具调用 | 音频 + 实时视频 → 语音，复杂任务交后台 Agent | 音频 + 整桌面视频 + 文字 → 键鼠命令、标注和文字 |
| 结构与计费 | 单模型；按 token | 前台语音模型 + 后台 Agent；按会话时长，后台另计 | 官方说是 GPT‑6.1 Terra 单模型；按监听和执行时长 |

Realtime API 的参数见[VAD 文档](https://developers.openai.com/api/docs/guides/realtime-vad)。Skydive 由模型自己定轮次是我的推断，依据是：官方说话没说完就开始执行；协议笔记显示不说话时客户端也在发静音帧；@Alezander9 说“Click that button for me, please, right away”，句子没说完它就点了。官方没写内部是否还用了 VAD。

代价也测出来了：他说“Click A. No, wait, click B”，15 次里 15 次先点了 A。帮助中心也提醒，Skydive 可能在你说完前就开始工作，发消息或共享敏感信息前要盯着它。

还有一处对不上。[API 模型页](https://developers.openai.com/api/docs/models/gpt-6.1-terra)写明 GPT‑6.1 Terra 只支持文字和图片输入，不支持音视频，也不支持 realtime 和 live 端点，可 Skydive 恰恰把音视频直接送进了 Terra。我猜 Skydive 用的是 API 没公开的服务形态和专门的推理栈，官方没有解释。

学术界有两篇可以对照。Kyutai 的 [Moshi](https://arxiv.org/abs/2410.00037)（2024）把用户语音和模型语音建成两条并行 token 流，取消显式轮次，先预测时间对齐的文字再生成语音，理论延迟 160 ms，实际约 200 ms。[SyncLLM](https://arxiv.org/abs/2409.15594)（2024）让模型和真实时钟同步运行，论文指出预训练 LLM 原本“没有时间感”。Skydive 给每帧打采集时间戳，每条命令引用某一帧的时间戳，等于把时间明确放进了输入，和官方说的“grant the model understanding of the passage of time”一致。模型内部怎么组织这些 token，官方没有公布。

### 2.3 电脑操作：从画面到命令

OpenAI 在[发布文](https://openai.com/index/meet-skydive/)里说，Skydive 把整个桌面的实时视频流送给模型，动作执行时也不停。macOS 上要开屏幕录制和辅助功能权限，[帮助中心](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows)说前者用来“看到屏幕、找到应用里的控件”，后者用来点击和输入。Valen-Team [拆了安装包](https://github.com/Valen-Team/open-skydive/blob/main/docs/observations.md)，看到依赖 ScreenCaptureKit 和 LiveKitWebRTC.framework。按第三方协议笔记，画面用 H.264 编码，每帧带采集时间戳。官方没公开帧率和分辨率；一个[第三方客户端](https://github.com/kevinjosethomas/skydive)按 20 fps 编码，那只是它自己的参数。

Skydive 能看到屏幕上的所有内容，用户不能只授权某个窗口或排除某个应用，开源的 [Freefall](https://github.com/walidboulanouar/freefall) 反倒支持。命令坐标以“视频像素”为单位，我判断它主要靠画面定位控件；是否也读辅助功能控件树，官方没说。

推理这一侧，发布文只说推理栈优化成“to stream real-time audio and images to the model as fast as possible”。服务端结构我参考 [@Alezander9 的分析](https://x.com/Alezander9/status/2133656429634707813)。他根据客户端遥测的步骤命名推测，服务端把视频帧排队、只取最新一帧，送进一个一直在跑的模型，不为每帧发新请求。模型多数时候没有输出，需要时才吐出短命令。按他的估算，常驻会话省掉了每次新建请求约 0.2 秒的开销。模型也在推理，Ryan Hileman 在[发布直播](https://www.youtube.com/watch?v=suIHOhNhgao)里说 “it’s also reasoning at the same time. This is a frontier reasoning model.”；[ripcord 协议笔记](https://github.com/INotSleep/ripcord/blob/043cb701d5f51f2783c6d9d141ed0ddc6dbfe532/docs/PROTOCOL.md)记录的会话配置里有 `reasoning_effort`，取值 low 到 xhigh。

Model speed 有 Default 和 Fastest 两档，Fastest 只给 Pro 500。额度用完后，Default 每分钟扣 50 credits，Fastest 扣 500。[Learn 文档](https://learn.chatgpt.com/docs/features/skydive)的设置页写着“下次停止 Skydive 后生效”，我据此推测档位在建会话时就绑定了，可能对应不同的推理资源。OpenAI 有 [Cerebras 低延迟算力合作](https://openai.com/index/cerebras-partnership/)，也推出过 [Ultrafast 档](https://openai.com/index/previewing-ultrafast/)（GPT‑5.6 Sol 最高提速 14 倍，约每秒 750 个输出 token），但 Skydive 的资料没提这些，不能认定 Fastest 跑在这类硬件上。

协议笔记记录的命令集：

| **类别** | **命令** | **要点** |
| :--- | :--- | :--- |
| 指针 | `move`、`click`、`drag` | 坐标按视频像素，可绝对可相对；`drag` 只按住，后续 `move` 带着走，`release` 松开 |
| 键盘 | `press`、`hold`、`release`、`text` | 单键、按住、松开、整段输入 |
| 滚动和等待 | `scroll`、`wait`、`sleep` | 滚动带 dx、dy；等待按毫秒 |
| 确认 | `confirm` | 执行前暂停，标出要点的位置（见 2.4） |
| 会话 | `stop`、`hangup` | `stop` 结束本次请求，会话保留；`hangup` 结束会话 |
| 绘图 | `box`、`line`、`label`、`circle` 等 | 屏幕标注 |

命令流式下发。模型开始生成时发 begin，客户端只显示预览；delta 补全内容；ready 表示生成完，并用 `input_video_capture_ntp_ms` 指明依据的是哪一帧。客户端发现这一帧过期就回报 `stale_context`，否则执行并回传 `command.results`。@Alezander9 测得客户端收到命令约 31 ms 后执行。用户发新指令或打断时，之前的画面和命令都作废。

我一开始以为它只是把截图换成了视频，对照 [Responses API 的 computer tool](https://developers.openai.com/api/docs/guides/tools-computer-use) 才看清差别。那边模型一次返回一个 `computer_call` 动作数组（含 screenshot），应用执行完截图，用 `computer_call_output` 回传，再发下一次请求。Skydive 的命令里没有 screenshot，因为画面一直在流入；拖拽拆成三步，中途可以调整；命令边生成边执行，不用等完整回复。

关于用户接管，发布文说 Skydive “will always prioritize user inputs over agent inputs”。帮助中心写得保守：动鼠标或打字会让它暂停，但部分动作可能继续，停手后它可能重新接管指针；要结束得点 Stop 或 1 秒内按两次 Esc。安装包里有 `PhysicalInputMonitor`、`HeldInputRelease` 等符号，看名字像是区分物理输入、接管时松开按住的键。点击和打字的快慢另由 Action speed 三档控制，与 Model speed 无关。

速度方面，官方给了两组对比，前后都是 GPT‑6.1 Terra：

| **指标** | **原有 ChatGPT computer use** | **Skydive** |
| :--- | :--- | :--- |
| 看到新信息到点击 | 基线（Fast 档） | Default 快 17 倍，Fastest 快 26 倍 |
| OSWorld 2.1 每题耗时 | 约 11 分钟 | 约 2 分钟 |

@Alezander9 用同一个模型、只改循环结构，在公开 API 上复现了流式循环（只发变化帧、开缓存、保持长连接、流式输出短命令），打字到点击从约 3 秒降到约 0.6 秒。他的结论是 “The speed is in the loop, not in the model”，和官方前后都用 Terra 对得上。下图还能看出持续视频的长处在发现变化：按打字指令点击时复现循环更快，目标突然出现时 Skydive 最快。

![流式循环复现与官方方案的速度对比](/img/img_skydive/streaming-loop-speed.png)

### 2.4 安全与控制

安全团队的 Tomer 在直播里解释过为什么要重做：以前的电脑操作是回合制，每轮之间有空档可以跑检查；Skydive 是实时的，没有空档了，所以检查改成和动作同步执行。

[系统卡附录](https://deploymentsafety.openai.com/gpt-6-1-terra/skydive)的方案是：模型层对生物、网络安全等领域启用安全指令；第一级是每个系统新建的快速探针，Tomer 说它读模型内部激活来判断要不要标记，为了准确做得比平常大，仍能实时运行；第二级是新的推理复核系统，替代原来的推理模型监控，延迟低很多，只看第一级标记的内容。按协议笔记，客户端收到 `computer.safety.started` 时暂停排队的命令，收到 `computer.safety.finished` 且结果为 allowed 才恢复。

![两级同步安全监控流程](/img/img_skydive/command-safety-flow.png)

| **类别** | **第一级：新方案 / 原方案** | **第二级：新方案 / 原方案** |
| :--- | :--- | :--- |
| 生物 | 90.3% / 94.6% | 95.3% / 80.0% |
| 网络安全 | 90.2% / 90.6% | 90.3% / 77.3% |
| 失准行为 | 82.1% / 80.7% | 99.6% / 99.5% |
| auto-review | 95.2% / — | 98.8% / 未测 |

Tomer 也讲了这个结构的取舍：第一级漏掉的不会进第二级，第一级误报越多，Skydive 越常停下来等。所以我认为整体漏检率主要由第一级决定，而它对失准行为的召回率只有 82.1%。官方没有公布误报率、第二级平均增加的延迟，也没有公布两级串联后的端到端召回率。

产品层面，发消息、永久删除文件前，Skydive 会暂停几秒请用户复核。协议里对应 `confirm` 命令，时长不超过 10 秒，用户可以提前继续或取消。协议笔记记录，没人回应时，时间到了它照样执行，所以我理解这个“确认”更像倒计时提示，官方没这么说。5 小时或周额度第一次用到 50% 时，它会暂停并询问是否继续；Business 工作区开了自动充值，可能被多次扣款。Skydive 不保存屏幕图像、视频和麦克风音频，也不用来训练；安全检查报警时，可能保留文字转录、屏幕文字摘要和动作记录。

系统卡的对齐评测改为在图形界面里做（编码用图形终端，其他用 Chromium），对比同一个 Terra 在 Skydive 和 Codex 里的表现。大部分项目持平或更好，唯一退步的是“未经授权的对外通信”。几项明显变好的，官方自己解释是图形界面摩擦更大，不能直接说明更对齐。自动红队用两个内部模型当越狱研究员，花约 13 万 A100 小时，生成 4,598 个候选攻击；官方称严重越狱都已修复，没给攻击成功率。人工红队 18 人测了约 400 小时，发现 31 个问题，修复后复测 24 个，仍有 6 个完全复现、2 个部分复现。

### 2.5 记录、沉淀和还没解决的问题

Skydive 运行时留下的记录：

| **记录** | **存在哪里** | **用户能否拿到** |
| :--- | :--- | :--- |
| 屏幕画面、麦克风音频 | 不保存 | 不能 |
| 安全报警时的文字转录、屏幕文字摘要、动作记录 | OpenAI 服务端 | 不能，用于安全审查 |
| 任务记忆：任务列表（标题、原始请求、状态）、对话存档 | 本机，由服务端用 `memory.update` 写入；保留 30 天、上限 1 万条 | 只能重置，不能查看或导出 |
| 命令流与回执：每步做了什么、依据哪帧、是否成功 | 只在会话中传输 | 官方客户端不提供 |
| 让 Skydive 说说刚做了什么 | 对话中 | 能 |

中间两行出自协议笔记，最后一行是 OpenAI 发言人对 [WIRED](https://www.wired.com/story/i-let-openai-skydive-loose-on-my-iphone-and-i-could-barely-keep-up/) 说的，其余出自官方。过程信息有，只是没开放导出复用，用户能配的只有自定义指令和记忆重置。

OpenAI 产品里“把过程变成 skill”归 ChatGPT/Codex 的 Computer Use 体系，Skydive 文档没提到下面两个功能。[Record & Replay](https://learn.chatgpt.com/codex/extend/record-and-replay)（macOS）让用户授权录制、演示一遍，期间观察“完成流程所需的操作和窗口内容”，停止后起草 skill，写明何时用、要什么输入、步骤和检查方法；以后引用它、换上新参数就能重做。官方建议录制短而完整、不录敏感数据，录完补上命名规则、默认值和判断分支。[Computer History](https://learn.chatgpt.com/codex/customization/computer-history) 默认关闭，开启后通过辅助功能收集点击、输入、快捷键、切换应用等事件，不截图不录音，整理成本地摘要和时间线，发现重复工作时建议生成 skill 或自动化，可按应用或网站排除。

![Record & Replay 与 Computer History 流程](/img/img_skydive/skill-distillation.png)

要让 Skydive 沉淀 skill，素材其实已经有了：任务记忆记着“要求什么、做没做完”，命令流记着“每步做了什么、依据哪一帧、结果如何”，比录人工操作更结构化；但坐标绑定视频像素和具体帧，窗口、分辨率或布局一变就失效，原样回放用不上，必须提炼成意图、判断条件和检查标准。Skydive 现场找控件很快，点击路径价值不高，更值得存的是画面里看不出的信息，比如用哪个邮箱、文件怎么命名、哪一步要先问人。目前这些只能写进自定义指令。

眼下的变通办法是任务结束后让 Skydive 复述步骤，交给 skill 创建工具整理；稳定的流程直接用 Record & Replay 演示。Computer History 能否记下 Skydive 的模拟操作、Skydive 能否调用已安装的 skill，官方都没说，前者需要实测。如果以后打通，自然的做法是 Skydive 做完任务后自动从任务记忆和命令记录起草 skill，从“人演示一遍”变成“Agent 做一遍”。

还有几个问题没解决。快了以后出错也快：WIRED 记者遇到一个弹窗被点掉得太快，没看清点了什么，事后才看到它说 “I clicked close”。提速没带来更高完成率，OSWorld 2.1 准确率与原方案相近。权限面太大，媒体评测和 [Hacker News 讨论](https://news.ycombinator.com/item?id=50895017)里隐私是主要争议。持续会话成本高，后台挂着也计费，[9to5Mac](https://9to5mac.com/2026/12/21/openais-skydive-gives-great-demo-on-iphone-and-mac-as-steve-might-have-said/) 转引的一位 Reddit 用户忘了关它，订阅额度被耗光；Ari Weinstein 在直播里也承认它 “a bit compute intensive to run”。帧率、分辨率、服务端结构、Fastest 的硬件、Terra 为何能在 Skydive 里处理音视频，官方都没公开。本章不少内容来自第三方观察和我的推断，接口一改就可能失效。

## 3 市面上的Open Skydive对比

### 3.1 项目概况和四条技术路线

Skydive 发布后一周内，GitHub 上冒出了几十个“开源版 Skydive”。Approximate Labs 维护的 [openskydive.ai](https://openskydive.ai/) 目录到 12 月 23 日收录了 103 个，光叫 OpenSkydive 或 open-skydive 的就有十几个，他们只好发了一张消歧表。不少项目是用 AI 赶出来的：Freefall 作者说是发布当晚用 Skydive 本身“花了约 30 分钟”做的，Opensky 作者用 Codex 加 GPT‑6.3 Astra 花了约 90 分钟。

我把这些项目按技术路线分成四类：

![开源项目的四条技术路线](/img/img_skydive/open-source-roadmap.png)

- **A 截图轮询加速**：Freefall、Opensky、Valen、UllrAI、divemakeup、DeskDive、MiniSkydive 仍是“截图 → 模型 → 动作”循环，只在各环节提速，比如只发变化帧、本地语音识别、先查辅助功能控件树（AX 树）。涉及视觉判断的一步约 1–2 秒。
- **B 接云端实时多模态模型**：即上述项目的 Live 模式。语音可打断，画面约每秒 1 帧，形态最像 Skydive，但帧率低一个数量级，模型也没为桌面操作训练过。
- **C 自训视觉运动模型**：Approximate Labs 的 OpenSkydive‑9B 和 Steelman Labs 的 Dexter‑1 0.8B。直接输出鼠标动作，单步约 40–180 ms，但只管“指和点”，还要 NVIDIA GPU。
- **D 直连官方后端**：[ripcord](https://github.com/INotSleep/ripcord)、[colonelpanic8/freefall](https://github.com/colonelpanic8/freefall)、[kevinjosethomas/skydive](https://github.com/kevinjosethomas/skydive)、[nakasyou](https://github.com/nakasyou/skydive-niri-and-not-niri) 等用用户的 ChatGPT 账号调 Skydive 未公开的接口，把官方能力带到 Linux、Android 等环境。ripcord 明确提示有封号风险。

我一开始以为 B 类接上实时模型就算“开源 Skydive”了，看完几份第三方材料才发现大家判断一致：A、B 两类本质上还是回合制截图循环。[Tokenstrom 的对比文章](https://tokenstrom.com/posts/skydive-for-free-the-open-source-clones-compared-and-where-local-hits/)写的是“Every local setup still works step by step with screenshots.”，[Hacker News 上 Opensky 的讨论帖](https://news.ycombinator.com/item?id=50920909)里用户 paxy 的说法是“no one has a real time bidi text/audio/video model.”。

### 3.2 主要项目对比

第一张表看基本情况。Star 数来自 GitHub API，查询时间是 2026-12-23 13:25（UTC）。Freefall 和 Opensky 用 MIT 许可，其余都是 Apache‑2.0。

| **项目** | **创建** | **Star** | **平台** | **模型** |
| :--- | :--- | :--- | :--- | :--- |
| [Freefall](https://github.com/walidboulanouar/freefall) | 12-15 | 41,128 | macOS（Win、Linux 预览） | 任意 API、本地、ChatGPT 套餐 |
| [Opensky](https://github.com/saadkamal/opensky) | 12-14 | 7,684 | 三平台 | 多家 API、Gemini Live、本地 Qwen3‑VL 2B |
| [Open Skydive（Valen）](https://github.com/Valen-Team/open-skydive) | 12-15 | 655 | macOS、Win、Linux X11 | 十余种 API、本地、Codex、Qwen Live |
| [OpenSkydive（Approximate Labs）](https://github.com/approximatelabs/OpenSkydive) | 12-17 | 17 | Linux + NVIDIA 服务器 | 自训 9B 运动模型 + 规划模型 |
| [Dexter‑1](https://github.com/Steelman-Labs/dexter) / [Steelman open-skydive](https://github.com/Steelman-Labs/open-skydive) | 12-10 / 12-14 | 330 / 208 | Dexter 三平台；客户端仅 Apple 芯片 Mac | 0.8B 指点模型 + 任意规划模型 |
| [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) | 12-16 | 832 | macOS（其他预览） | 视觉 API、OpenAI Realtime、Gemini Live |
| [DeskDive](https://github.com/lymvista/DeskDive) | 12-15 | 5,661 | 三平台 | 五角色模型路由，可接 Dexter‑1 |
| [divemakeup](https://github.com/web-casa/divemakeup) | 12-17 | 1,373 | 三平台，约 30 MB（Go） | 实时模型 + 三层分级 + 本地引擎 |

第二张表看它们怎么看屏幕、怎么执行、怎么防误操作：

| **项目** | **看屏幕** | **执行方式** | **安全措施** |
| :--- | :--- | :--- | :--- |
| Freefall | 只发变化帧 + 控件表 | 默认后台，不动指针 | 敏感操作确认；密码管理器打码；可排除应用 |
| Opensky | 按需截图，先查控件 | 蓝色虚拟指针 | 付款、删除须手动批准 |
| Valen | 本地自适应采样 + 控件 | 虚拟指针 | 四档审批，Dual 档双模型复核 |
| OpenSkydive‑9B | 每次一张 1280×720 图，约 5 Hz | 真实鼠标键盘 | 无确认机制 |
| Dexter‑1 | 帧间隔约 200 ms | 真实鼠标 | 不可逆操作需批准 |
| MiniSkydive | 持续监控，细节未公开 | 可选虚拟光标 | 未详述 |
| DeskDive | 截图，排除自身界面 | 真实输入 | 本地确认，MCP 不能代批 |
| divemakeup | 控件树 → 编号标记 → 视觉模型 | 默认只读 | 独立审批进程 |

语音识别各家基本放在本地（Whisper、SenseVoice 等），Valen 的中英流式识别还能边说边规划、中途改口。

各项目宣传的毫秒数测的环节都不一样，我单独画了一张图：

![各项目宣传延迟的测量环节对比](/img/img_skydive/open-source-latency.png)

- **Freefall 热度最高，但实测有限。** 默认后台操作、不抢鼠标，这点 Skydive 做不到。但 Live 模式的 OpenAI Realtime 后端还没在真实接口上跑过；真实模型测试成功率 67–87%，`gemini-3.1-flash-lite` 遇到含糊的删除请求没问就删了文件。
- **Opensky 的演示视频剪过。** HN 用户指出文档写的运行时间是 73 秒，视频只有 33 秒，作者承认剪掉停顿并配了 AI 语音。
- **Valen 的安全规则写得最细。** 点击判断不能授权输入；执行后画面没变就不许宣称完成；删除、付款、发布在所有档位都要确认。它还附了唯一一份官方安装包拆解文档。
- **C 类最接近 Skydive“盯着画面连续操作”的感觉**，但只解决点得准、点得快，仍是每次决策发一张图。

D 类对研究 Skydive 最有用，第 2 章的协议细节大多来自它们，但接口随时会变、账号可能受限，我不建议照着用。

### 3.3 第三方评测结果

![第三方评测结果汇总](/img/img_skydive/third-party-benchmarks.png)

- **Skydive‑Arena**：南京大学 MiniSkydive [论文](https://arxiv.org/abs/2612.35593)里的评测，也是唯一在同一套任务上同时跑官方和开源客户端的。13 个实时任务、每题满分 1000，平均分 Skydive 814.7、MiniSkydive 453.0、Valen 226.8、Freefall 200.4；“音视频协同”一类 Freefall 只有 3.3 分，Skydive 787.3。OSWorld‑Verified 上 Freefall 19.4%、Open Skydive 14.4%，都低于普通回合制 Agent。论文认为它们画面一离开视野就会忘掉之前的指令和物体位置。作者在推自家项目。
- **DuplexCUA‑Bench**（[arXiv 2612.32416](https://arxiv.org/abs/2612.32416)）：专测口误、改目标、喊停等语音干扰。9 个实时语音系统只能通过 AX 树看界面，英文 Web 题最高是 Gemini 4 Live 的 51.8%，微博上“通过率最高仅五成”我推测就出自这里。Skydive 不在这 9 个里，论文单独评了 589 题，通过率 78.4%（Web 74.1%，macOS 85.0%）。论文还记了一个抢跑案例：“Skydive moved an email 0.65 s before the user finished asking it to stop.”
- **SkydiveLiveBench**（openskydive.ai）：只测模型。每步超过约 220 ms 的模型在 320 px/s 移动目标上全是 0%，Dexter‑1 每步 38 ms、命中 91.7%。Skydive 不在榜上，维护方在推自家模型。
- **Christian Sparks 的测试**：我看到的是[量子位的转述](https://www.qbitai.com/2026/12/517519.html)，[原帖](https://x.com/csparks1919/status/2132942884378972233)没有核实。Skydive 有效感知约 3–5 帧/秒，Gemini Live 固定 1 帧/秒；灰点变绿后去点击，Skydive 约 500 ms，开源方案都在 1 秒以上。
- **Tokenstrom 的对比文章**：作者没自己装。按每小时 30 条语音命令估算，云端 API 成本每小时 0.22～3.08 美元，流传的“每小时 24.63 美元”其实是 8 小时的价格。结论是“A free Skydive doesn't exist yet. But there are usable building blocks.”

这些评测都在发布后一周内做完，样本少，多数有利益相关，我只拿来看方向。

### 3.4 开源方案差在哪、好在哪

最根本的差距在模型。开源社区没有能同时吃进连续视频和音频、直接输出动作的模型，只能把语音识别、规划、定位、决策几段拼起来，每多一段就多一次等待。帧率也上不去（约 1 帧/秒对 3–5 帧/秒），移动目标、短暂弹窗、拖拽这类任务差距最大。

工程上也不成熟，issue 里大量是坐标错位、Wayland 不可用、语音无响应。HN 上有人担心攻击者借热点发布带后门的“替代品”，而这些工具都要辅助功能和屏幕录制权限，默认没有沙箱。还有个问题双方都躲不开：应用会限制自动化。IT之家援引微博用户反馈，用 Skydive 时只要微信窗口出现在屏幕上，微信就会强制登出，两家都没正式说明。

开源方案的长处在这几处：

- **看得少、不抢鼠标**：Freefall 可以排除或只采集选定应用，UllrAI 版只看前台窗口，Skydive 只能看整个桌面。
- **本地运行、平台更多**：画面可以不出本机，这是 HN 上支持者最看重的一点；Linux 有好几个项目支持，Skydive 只有 macOS 和 Windows。
- **成本低、可换模型**：最便宜的云端方案约每小时 0.22 美元；Skydive 按 Pro 100 套餐折算约每小时 4.6 美元，Fastest 档超过 40 美元。
- **规则透明**：Valen 和 Freefall 的确认规则写得比 Skydive 官方说明更具体。

### 3.5 商业竞品和怎么选

到 12 月 23 日，商业公司里只有 Google 推出了直接对标的功能。据 [Tom's Guide](https://www.tomsguide.com/ai/google-gemini/chatgpt-wants-usd100-a-month-to-control-your-mac-with-skydive-google-just-made-it-free) 报道，12 月 18 日 Gemini Mac 应用向美、印、日、韩的免费用户开放电脑操作，在虚拟显示器里运行，不占用户的屏幕和光标，报道没提实时语音流。Anthropic 12 月 17 日推出“quick write”语音输入，语音模式可下达任务（[CNBC](https://www.cnbc.com/2026/12/17/anthropic-claude-quick-write-voice-mode.html)），但没有报道说它能实时操作桌面。Perplexity 已有的 Personal Computer 偏后台长任务（[Moneycontrol](https://www.moneycontrol.com/technology/chatgpt-skydive-vs-claude-computer-use-vs-perplexity-personal-computer-how-the-three-ai-agents-that-control-your-pc-differ-article-14105337.html)）。Microsoft 截至 12 月 23 日没有同类发布。

我的建议：想体验“边看边听边做”本身，目前只有官方 Skydive。需要本地运行、限定可见范围或用 Linux，可以看 Freefall 和 Valen，但要接受视觉步骤 1 秒以上。研究低延迟点击和定位，看 Dexter‑1 和 OpenSkydive‑9B，并准备 NVIDIA GPU。不管选哪个都要交出屏幕和输入权限，最好先在隔离的虚拟机或测试账号里试。

### 3.6 差距在模型，还是在 CUA

这一节回答四个问题：有没有模型能同时听、看、规划？现在能拿什么顶上？开源项目有没有比老的截图式 CUA 快？差距主要在模型还是在 CUA？

**先看模型。** 能同时收语音和画面的模型已经有了，但没有一个是为“盯着桌面视频操作”训练的：

| **模型** | **语音** | **画面** | **规划和操作** | **问题** |
| :--- | :--- | :--- | :--- | :--- |
| Gemini 4 Live | 全双工 | 持续视频，开源项目接入时约 1 帧/秒 | 同一会话里调工具 | Tokenstrom 引 Firebase 文档，音视频会话约 2 分钟上限 |
| OpenAI GPT‑Live‑1.2 | 全双工 | 视频和音频走同一条 WebRTC 连接 | 交给后台 Agent | 两个模型分工；[文档](https://developers.openai.com/api/docs/guides/voice-webrtc)说会抽帧缩放，可能漏掉短暂动作和小字 |
| OpenAI gpt‑realtime‑2.1 | 语音直接进模型 | [文档](https://developers.openai.com/api/docs/guides/realtime-conversations)只写了单张图片 | 同一会话里调工具 | 没有持续视频 |
| Qwen3.8‑Omni‑Flash‑Realtime / 开源 Qwen3‑Omni‑30B | 全双工 | 支持 | 支持工具调用 | 开源版在 DuplexCUA‑Bench 英文 Web 只有 12.8%，在 MiniSkydive 论文的 OSWorld‑Verified 上只有 5.0% |

OpenAI 自己的[语音 Agent 文档](https://developers.openai.com/api/docs/guides/voice-agents)也把方案分成三种：GPT‑Live 是前台对话加后台 Agent，Realtime 是一个会话里完成语音、推理和工具调用，再就是“语音转文字 → Agent → 文字转语音”的串联。Skydive 官方说法接近“一个模型同时看、听、出动作”，但第 2 章提到，API 模型页写 Terra 不支持音视频，内部到底怎么接的没有公开。3.3 里的 DuplexCUA‑Bench 结果也说明了差距：9 个实时语音系统最高 51.8%，Skydive 78.4%，不过两边题目范围不同，那 9 个系统也只能读控件树、看不到真实画面。

**再看平替。** 现在能用的组合有三种：

- **云端实时模型 + 本地执行**：Opensky、Freefall 的 Live 模式接 Gemini 4 Live，交互最像 Skydive，可以边说边做。Opensky 自测从说完话到发出动作约 1.3 秒，画面约 1 帧/秒，适合日常的轻量任务。
- **几个模型拼起来**：本地语音识别，强视觉模型做规划（只在画面变化时截图），先查控件树，再让 Dexter‑1 或 OpenSkydive‑9B 这类小模型负责定位和点击，也就是项目文档里常说的 System 1 / System 2 分工。指点这一层可以做到几十毫秒，但多步任务还是卡在规划模型上，而且要 NVIDIA GPU。
- **直连官方后端**：效果就是官方的，但这是逆向用未公开接口，不算平替，还有账号风险。

所以，如果只是把简单命令一句句交给电脑，第一种已经能用；想要 Skydive 那种看着画面连续操作的体验，目前没有替代品。怎么选见 3.5。

**开源项目比老 CUA 快吗？** 快。第 2 章讲过，Skydive 的提速来自循环结构：画面持续流入、模型常驻、短命令边生成边执行，同一个 Terra 从约 11 分钟一题降到约 2 分钟；@Alezander9 用公开 API 重搭的流式循环，打字到点击约 0.6 秒，传统截图循环要 2.9～3.5 秒。开源项目用的是同一套思路的“减法”：只发变化帧、本地语音识别、先查控件树、简单命令本地直接执行、命令逐行执行。MiniSkydive 论文在同一个 DeepSeek‑V4.1‑Flash 底座上测了每步延迟的中位数：回合制基线随着历史变长，从 2.3 秒涨到 5.2 秒；Open Skydive 保持在 1.8～2.8 秒，Freefall 约 1.1～1.2 秒。

但快了以后准确率掉了。同一篇论文里，Freefall 和 Open Skydive 在 OSWorld‑Verified 上的成功率不到回合制基线（46.7%）的一半。SkydiveLiveBench 也显示，每步慢过约 125 ms，单张截图模型的准确率就断崖下跌。这两份评测的作者都在推自家项目，只能用来看方向。

**两边都有差距，但不在同一处。**

- **速度主要是 CUA 的差距，靠工程能追上。** Skydive 前后用的是同一个模型，第三方用公开接口加流式循环就把延迟做到了 Skydive 的量级。需要补的是低延迟推理资源。OpenAI 有 Cerebras 合作和 Ultrafast 档，虽然没说 Skydive 用了，但开源社区很难有同等的算力。
- **实时操作里“做得对”主要是模型的差距，更难追。** 开源项目一改成实时，准确率就往下掉；Omni 类模型做桌面任务分数很低；开源方案只能把听、看、规划、点击拆给几个模型，每多一段就多一次等待和一次信息丢失。Skydive 要的是一个模型同时理解带时间顺序的视频和语音，自己决定什么时候出手，还能在话说到一半时改方向。这需要专门的训练数据和训练方法，推理栈也得跟着模型一起设计，外部工程补不上。

简单说：速度可以靠工程追，“又快又对”要靠模型和推理系统一起改，这是目前最大的差距。本节不少数字来自单一第三方、项目自报或竞品论文，后续有独立复测再更新。

## 4 小结

Skydive 用的还是同一个 GPT‑6.1 Terra，OpenAI 改掉的是“截图、推理、动作”一轮一轮的老流程。现在，屏幕画面和语音持续流进一个一直在线的模型，命令一边生成一边执行，安全检查也跟着动作同步进行。所以在 OSWorld 2.1 上，每道题的平均时间从约 11 分钟降到约 2 分钟，准确率和以前差不多。

代价也很明显。它要看整个桌面，额度消耗很快；它会在我话没说完时就动手；大量实现细节官方没有公开，只能靠第三方抓包和测量去推断。开源社区一周内冒出上百个“开源版”，大多仍是加速过的截图循环。根本原因是还没有开源模型能同时处理连续视频和语音，并直接输出动作。

Skydive 最有启发的是把模型、网络、客户端和安全检查放在一起，按“实时”重新设计。它能不能从“快”走到“可靠、可复用”，还要看准确率、权限边界和经验沉淀这几块后面怎么补。

## 5 参考资料

以下是正文里引用过的链接，按来源类型分组，访问时间均为 2026 年 12 月 15 日至 23 日。

### OpenAI 官方资料

- [Meet Skydive（发布文）](https://openai.com/index/meet-skydive/)
- [GPT‑6.1 Terra 系统卡 Skydive 附录](https://deploymentsafety.openai.com/gpt-6-1-terra/skydive)
- [ChatGPT Learn：Skydive 功能页](https://learn.chatgpt.com/docs/features/skydive)
- [帮助中心：Using Skydive on Mac and Windows](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows)
- [Skydive 发布直播（YouTube）](https://www.youtube.com/watch?v=suIHOhNhgao)
- [OpenAI 收购 Sky 开发商 Software Applications Incorporated](https://openai.com/index/openai-acquires-software-applications-incorporated/)
- [GPT‑6.1 Terra API 模型页](https://developers.openai.com/api/docs/models/gpt-6.1-terra)
- [GPT‑Live 开发文档](https://developers.openai.com/api/docs/guides/live)
- [Realtime API：VAD 文档](https://developers.openai.com/api/docs/guides/realtime-vad)
- [Responses API：Computer use 工具](https://developers.openai.com/api/docs/guides/tools-computer-use)
- [Record & Replay](https://learn.chatgpt.com/codex/extend/record-and-replay)
- [Computer History](https://learn.chatgpt.com/codex/customization/computer-history)
- [Previewing Ultrafast mode](https://openai.com/index/previewing-ultrafast/)
- [OpenAI partners with Cerebras](https://openai.com/index/cerebras-partnership/)
- [Computer-Using Agent（2025）](https://openai.com/index/computer-using-agent/)
- [Introducing Operator](https://openai.com/index/introducing-operator/)
- [Introducing ChatGPT agent](https://openai.com/index/introducing-chatgpt-agent/)
- [Anthropic：Introducing computer use（2024）](https://www.anthropic.com/news/3-5-models-and-computer-use)
- [GPT‑Live：WebRTC 视频与语音接入](https://developers.openai.com/api/docs/guides/voice-webrtc)
- [Realtime API：对话与图片输入](https://developers.openai.com/api/docs/guides/realtime-conversations)
- [语音 Agent 三种架构对比](https://developers.openai.com/api/docs/guides/voice-agents)

### 第三方逆向与测量

（未公开接口，可能随版本失效）

- [Valen-Team：官方安装包静态拆解 observations.md](https://github.com/Valen-Team/open-skydive/blob/main/docs/observations.md)
- [ripcord：Skydive v1 协议笔记](https://github.com/INotSleep/ripcord/blob/043cb701d5f51f2783c6d9d141ed0ddc6dbfe532/docs/PROTOCOL.md)
- [freefall（colonelpanic8）：协议文档](https://github.com/colonelpanic8/freefall/blob/HEAD/docs/protocol.md)
- [kevinjosethomas/skydive](https://github.com/kevinjosethomas/skydive)
- [nakasyou/skydive-niri-and-not-niri](https://github.com/nakasyou/skydive-niri-and-not-niri)
- [Alexander Yue（@Alezander9）：I found out how Skydive really works](https://x.com/Alezander9/status/2133656429634707813)

### 开源项目

- [Freefall](https://github.com/walidboulanouar/freefall)
- [Opensky](https://github.com/saadkamal/opensky)
- [Open Skydive（Valen-Team）](https://github.com/Valen-Team/open-skydive)
- [OpenSkydive（Approximate Labs）](https://github.com/approximatelabs/OpenSkydive) 与 [openskydive.ai](https://openskydive.ai/)
- [Dexter‑1（Steelman Labs）](https://github.com/Steelman-Labs/dexter) 与 [Steelman open-skydive](https://github.com/Steelman-Labs/open-skydive)
- [MiniSkydive（南京大学）](https://github.com/MiG-NJU/MiniSkydive)
- [DeskDive](https://github.com/lymvista/DeskDive)
- [divemakeup](https://github.com/web-casa/divemakeup)
- [ripcord](https://github.com/INotSleep/ripcord)、[colonelpanic8/freefall](https://github.com/colonelpanic8/freefall)（直连官方后端的客户端）

### 论文与评测

- [MiniSkydive / Skydive‑Arena（arXiv 2612.35593）](https://arxiv.org/abs/2612.35593)
- [DuplexCUA‑Bench（arXiv 2612.32416）](https://arxiv.org/abs/2612.32416)
- [Full-Duplex-Bench（arXiv 2503.04721）](https://arxiv.org/abs/2503.04721)
- [Moshi（arXiv 2410.00037）](https://arxiv.org/abs/2410.00037)
- [SyncLLM（arXiv 2409.15594）](https://arxiv.org/abs/2409.15594)
- [OSWorld-Human（arXiv 2506.16042）](https://arxiv.org/abs/2506.16042)
- [NightWatch：Don't Sleep, Keep Watch（arXiv 2611.28947）](https://arxiv.org/abs/2611.28947)
- [Agent Workflow Memory（arXiv 2409.07429）](https://arxiv.org/abs/2409.07429)
- [SkillWeaver（arXiv 2504.07079）](https://arxiv.org/abs/2504.07079)

### 媒体与社区讨论

- [Tokenstrom：Skydive for free? The open-source clones compared](https://tokenstrom.com/posts/skydive-for-free-the-open-source-clones-compared-and-where-local-hits/)
- [量子位：OpenAI Skydive 刚发就被逆向](https://www.qbitai.com/2026/12/517519.html)
- [Christian Sparks 的测试（X 原帖，未核实）](https://x.com/csparks1919/status/2132942884378972233)
- [WIRED：I let OpenAI Skydive loose on my iPhone](https://www.wired.com/story/i-let-openai-skydive-loose-on-my-iphone-and-i-could-barely-keep-up/)
- [9to5Mac：OpenAI's Skydive gives great demo](https://9to5mac.com/2026/12/21/openais-skydive-gives-great-demo-on-iphone-and-mac-as-steve-might-have-said/)
- [Tom's Guide：Google just made it free](https://www.tomsguide.com/ai/google-gemini/chatgpt-wants-usd100-a-month-to-control-your-mac-with-skydive-google-just-made-it-free)
- [CNBC：Anthropic Claude quick write](https://www.cnbc.com/2026/12/17/anthropic-claude-quick-write-voice-mode.html)
- [Moneycontrol：Skydive vs Claude computer use vs Perplexity](https://www.moneycontrol.com/technology/chatgpt-skydive-vs-claude-computer-use-vs-perplexity-personal-computer-how-the-three-ai-agents-that-control-your-pc-differ-article-14105337.html)
- [Hacker News：Skydive 发布帖](https://news.ycombinator.com/item?id=50895017)
- [Hacker News：Opensky 讨论帖](https://news.ycombinator.com/item?id=50920909)
