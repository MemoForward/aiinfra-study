# AI Infra 24 周学习路线图（v1.1 校准版）

> 版本：v1.1（已根据 2026-12-05 背景澄清校准：K8s 涉及 Operator 而非调度器；Java 最熟、Go 次之、Python 基础）
> 定位：**云原生后端（Java/Go + K8s）→ AI 推理平台 & 推理引擎系统研发**
> 硬件条件：Google Ultra Colab（T4/L4/A100）+ 个人 Mac（后期 K8s 本地可用 Kind，实操可结合 ACK/云端 GPU） ｜ 时间预算：~11h/周 × 24 周 ≈ 264h

## 相比初始草案（v0.1）的关键升级

1. **阶段①压缩至 3 周（第 1–3 周）**：已学完 HF 前 4 章且学习速度快，直接跳过 HF 后续章节，聚焦**裸 PyTorch 工程循环 + 显存精确计算 + nanoGPT + Colab GPU 跑 Qwen2.5 实测**，同步快速拉升 Python 工程手感。
2. **阶段②重塑为“GPU 原理 + Profiling 调优 + 轻度 Triton”（第 4–7 周）**：目标不是写算子，**精简 Triton 占比**（写 2 个经典小算子建立 SRAM/HBM 体感即可），把省下的时间投入到 **PyTorch Profiler + NVIDIA Nsight Systems (`nsys`) 性能剖析**——这是系统研发做 GPU 调优的真本事。
3. **阶段③补充现代推理架构 + 分布式并行速通（第 8–11 周）**：在三板斧（FlashAttention / PagedAttention / Continuous Batching）之外，补上 **Chunked Prefill、Prefix Caching、PD 分离（Prefill-Decode Disaggregation）**，以及推理/训练必备的 **TP / PP / DP / EP + NCCL 通信基础**。
4. **阶段④深入 vLLM V1 源码 + 异构/国产芯片插件层（第 12–17 周）**：充分利用 Colab GPU（L4/A100）做系统性 Benchmark 和源码剖析，并在末尾增加 1 周研究 **`vllm-ascend` / `torch_npu` 后端插件化架构**，低成本打通国产芯片适配认知。
5. **阶段⑤作品集务实校准（第 18–24 周）**：不做脱离实际经验的“手写 K8s 调度器”，改为二选一的真实高含金量作品集：
   - **方向 A（推理平台路线，贴合 Operator 背景）**：基于 K8s Operator / Go 轻量网关 + vLLM Prometheus 指标（排队请求数 / KV-Cache 利用率）实现**推理感知弹性扩缩容 + 轻量级路由代理**，附完整 TTFT/P99 压测对比；
   - **方向 B（引擎开源路线）**：深入 vLLM / SGLang / AIBrix 社区提交 1–2 个 Python/Go 层高质量 PR + 深度调优报告。

---

## 总路线图（24 周）

| 阶段 | 周期 | 核心目标 | 必须交付的验收产出 | 状态 |
| :--- | :--- | :--- | :--- | :--- |
| **① PyTorch 工程与显存直觉** | 第 1–3 周 (~33h) | 脱离 HF 封装；精通显存公式；跑通训练与大模型推理 | 1. Lab 01：裸 PyTorch 循环 + Qwen2.5 显存拆解<br>2. Lab 02：复现 nanoGPT + 手写 KV Cache 对比 | **进行中（Week 1）** |
| **② GPU 原理、Profiling 与轻度 Triton** | 第 4–7 周 (~44h) | 吃透 Roofline/Memory-bound；熟练用 `nsys` 抓瓶颈；2 个 Triton 算子建立体感 | 1. `vector_add` + `fused_softmax` Triton 实验<br>2. 用 PyTorch Profiler & `nsys` 分析推理瓶颈的 Trace 诊断报告 | 未开始 |
| **③ 现代推理优化 + 并行通信速通** | 第 8–11 周 (~44h) | 吃透 PagedAttention / FlashAttention / Continuous Batching / Chunked Prefill / PD 分离 + TP/PP/DP/EP | 1. 推理优化全景深度笔记（含手算 KV Cache / 算术强度）<br>2. PyTorch DDP/TP 通信实验脚本 | 未开始 |
| **④ vLLM 实战、源码与国产芯片适配** | 第 12–17 周 (~66h) | Colab GPU（L4/A100）系统压测与调优；读懂 vLLM V1 主链路源码；理解异构芯片插件机制 | 1. vLLM 系统性 Benchmark & 调优报告（TTFT/TPOT/吞吐/显存）<br>2. vLLM V1 架构与 `vllm-ascend` 适配层源码分析笔记 | 未开始 |
| **⑤ 作品集收尾 + 面试冲刺** | 第 18–24 周 (~77h) | 结合 Operator/K8s 背景与 vLLM 功底做出真实可深挖的项目 + 针对性刷面经 | 1. **二选一**：(A) vLLM + K8s Operator/推理指标扩缩容与智能路由网关（Go/Python）并附压测对比；或 (B) vLLM/AIBrix PR + 深度调优项目<br>2. 简历重构 + 模拟面试 | 未开始 |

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
