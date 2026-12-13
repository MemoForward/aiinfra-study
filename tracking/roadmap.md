# AI Infra 24 周学习路线图（v1.2 SGLang 主攻版）

> 版本：v1.2（2026-12-13 升级：结合阿里生态与个人诉求，将阶段③④⑤推理引擎主线由 vLLM 升级为 **SGLang 深度主攻 + vLLM V1 横向对比**）
> 定位：**云原生后端（Java/Go + K8s Operator）→ AI 推理平台 & 推理引擎系统研发（SGLang 方向）**
> 硬件条件：Google Ultra Colab（T4/L4/A100）+ 个人 Mac（本地 K8s 可用 Kind） ｜ 时间预算：~11h/周 × 24 周 ≈ 264h

## 路线图关键演进（v1.2 核心特征）

1. **阶段①（第 1–3 周）**：PyTorch 工程循环 + 显存精确计算 + nanoGPT + Colab GPU 跑 Qwen2.5 实测（含 1 周工作带薪强化 K8s Operator 支线，总节奏微调顺延 1 周无压力）。
2. **阶段②（第 4–7 周）**：**GPU 原理 + Profiling（PyTorch Profiler / `nsys`）+ 轻度 Triton**——SGLang 深度依赖 Triton 算子与 CUDA Graph，这一阶段直接为看懂 SGLang Zero-Overhead Scheduler 和 GPU 调优打底。
3. **阶段③（第 8–11 周）**：**现代推理优化 + 并行通信速通**——在 FlashAttention / PagedAttention / Continuous Batching / Chunked Prefill 基础上，将 **RadixAttention（基数树 KV 复用）**、**PD 分离（Prefill-Decode Disaggregation）**、**DP Attention / MoE EP 并行 + NCCL 通信** 升级为核心必学模块。
4. **阶段④（第 12–17 周）**：**SGLang 深度实战、源码精读与横向对比（重磅升级！）**
   - Colab GPU 上系统压测 SGLang（`RadixAttention` 多轮/Agent 缓存命中率、`lpm` vs `fcfs` 调度、`chunked-prefill`、CUDA Graph、FP8/量化）；
   - 精读 SGLang 清爽的多进程 ZMQ 主链路源码：`TokenizerManager → Scheduler (event_loop_overlap + RadixCache + TokenToKVPool) → TpModelWorker / ModelRunner → DetokenizerManager`，并结合 `mini-sglang` 亲手实现简化版 **RadixCache**；
   - 末尾 1 周做 **SGLang vs vLLM V1** 架构横向对比，并阅读 SGLang 后端抽象与异构芯片（Ascend/国产卡）适配机制。
5. **阶段⑤（第 18–24 周）**：**王炸作品集（SGLang + K8s Operator 组合拳）**，二选一或组合推进：
   - **方向 A（推理平台路线，贴合工作 Operator 背景）**：基于 **K8s Operator（Go）+ SGLang**，结合 SGLang Prometheus 指标（`num_queue_reqs` / `token_usage` / `cache_hit_rate`）实现**推理水位感知扩缩容 + Cache-Aware 前缀路由（对标 `sgl-router`）**，附多轮对话/Agent 压测报告；
   - **方向 B（引擎开源路线，内转/社招王牌）**：向开源 **`sgl-project/sglang`** 提交 1–2 个 Python/Router 层高质量 PR（成为 SGLang Contributor）+ 深度性能调优报告。

---

## 总路线图（24 周）

| 阶段 | 周期 | 核心目标 | 必须交付的验收产出 | 状态 |
| :--- | :--- | :--- | :--- | :--- |
| **① PyTorch 工程与显存直觉** | 第 1–4 周 (~33h + 1周 Operator 支线) | 脱离 HF 封装；精通显存公式；跑通训练与大模型推理 | 1. Lab 01：裸 PyTorch 循环（已过）+ Qwen2.5 显存拆解<br>2. Lab 02：复现 nanoGPT + 手写 KV Cache 对比 | **进行中（Operator 强化周，Lab 01 Part 2 顺延一周）** |
| **② GPU 原理、Profiling 与轻度 Triton** | 第 5–8 周 (~44h) | 吃透 Roofline/Memory-bound；熟练用 `nsys` 抓瓶颈；2 个 Triton 算子建立体感 | 1. `vector_add` + `fused_softmax` Triton 实验<br>2. 用 PyTorch Profiler & `nsys` 分析推理与 CUDA Graph 瓶颈的诊断报告 | 未开始 |
| **③ 现代推理优化 + 并行通信速通** | 第 9–12 周 (~44h) | 吃透 RadixAttention / PagedAttention / FlashAttention / Continuous Batching / Chunked Prefill / PD 分离 + TP/PP/DP/EP | 1. 推理优化全景深度笔记（重点对比 RadixTree vs Paged Block Prefix Cache）<br>2. PyTorch DDP/TP 通信实验脚本 | 未开始 |
| **④ SGLang 深度实战、源码与 vLLM 对比** | 第 13–18 周 (~66h) | Colab GPU 系统压测 SGLang；读懂 SGLang 主链路源码 & 手搓 RadixCache；对比 vLLM V1 与异构后端适配 | 1. SGLang 系统性 Benchmark & 调优报告（含 RadixCache 命中率 / TTFT / TPOT / 吞吐）<br>2. SGLang 主链路源码剖析 + `mini-RadixCache` 实现 + SGLang vs vLLM V1 & 异构后端适配笔记 | 未开始 |
| **⑤ 作品集收尾 + 面试冲刺** | 第 19–24 周 (~66h) | 融合 K8s Operator 背景与 SGLang 深度，产出高辨识度作品集 + 冲刺内转/社招面试 | 1. **二选一**：(A) K8s Operator + SGLang 推理平台（指标感知扩缩容 + Cache-Aware 路由 + 压测报告）；或 (B) `sgl-project/sglang` 开源 PR + 深度调优项目<br>2. 简历重构 + 模拟面试 | 未开始 |

---

## 阶段① 细化拆解（第 1–3 周）

- **Week 1（本周）**：
  - [x] 补齐显存估算 & PyTorch 单 step 生命周期核心心智模型
  - [ ] 动手（**Lab 01**）：`labs/lab01_pytorch_and_memory/` 脱离 HF `Trainer` 写裸 PyTorch 训练循环 + 梯度累加验证；并在 Colab GPU 上解剖 `Qwen2.5-3B / 7B` 权重、Activations、KV Cache 与全参微调 OOM
- **Week 2**：
  - [ ] 看 Karpathy *Zero to Hero* 第 1 集（micrograd）+ 第 7 集（Let's build GPT from scratch），跳过冗长推导，直接跟着敲代码理解 Autograd 和 Self-Attention 张量变换
  - [ ] 动手（**Lab 02**）：在 Colab GPU 上跑通 `nanoGPT`（Shakespeare 数据集），体验从零训练、loss 收敛、sampling 生成
- **Week 3**：
  - [ ] 动手：手写一个极简带 KV Cache vs 不带 KV Cache 的自回归生成对比脚本（实测 Prefill vs Decode 耗时差异，直接看到显存与速度变化）
  - [ ] 阶段①验收考核：30 分钟盲写 PyTorch 训练循环 + 现场口算任意规模模型推理/训练/KV Cache 显存
