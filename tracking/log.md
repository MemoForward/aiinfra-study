# 学习路径与成果日志（Progress Log）

## 2026-12-05（Day 0：摸底完成 & 路线图定稿 v1.0）

### 摸底结果摘要（含 11:02 澄清校准）
- **背景亮点**：Java（最熟）+ Go（会写）云原生后端开发，K8s 命令与原理熟，工作涉及过 **Operator**（未实际写过自定义调度器）；手头有 **80GB A100**；明确主攻 **AI 推理平台 & 推理引擎系统研发**（非纯算子）。
- **已学基线**：1 周完成 HuggingFace 课程前 4 章。
- **核心发现**：
  - 理解 `zero_grad()` 与梯度累加、KV Cache 搬运开销直觉好；
  - **最紧迫短板**：显存容量估算错误（混淆 bit/Byte、7B/70B 与 GB 换算），以及静态 batching 队头阻塞与 Roofline 算术强度的定量认知尚未建立。

### 决策与变更
- 路线图校准为 `v1.1`（见 `tracking/roadmap.md`）：
  - 阶段①压缩为 3 周（跳过 HF 后续章节，同步拉升 Python 工程手感）；
  - 阶段②减重 Triton、加入 **PyTorch Profiler + Nsight Systems (`nsys`)**；
  - 阶段③补齐 Chunked Prefill / PD 分离 / TP-PP-DP-EP 通信基础；
  - 阶段④末尾增加 `vllm-ascend` / `torch_npu` 异构适配层源码阅读；
  - 阶段⑤作品集校准为务实二选一：**vLLM + K8s Operator/推理指标扩缩容与轻量路由网关**（贴合真实 Operator 背景，不硬凑调度器）或 **vLLM/AIBrix PR + 深度调优报告**。

- **算力与提交方式确认（11:16）**：切换为纯个人环境——使用 **Google Ultra Colab**（自带 L4/A100 算力），作业采用 **GitHub + Google Drive 双通道**；本地仓库已初始化 Git 与 `.gitignore`；后期 K8s Operator 开发以本地 Kind + 个人 GitHub 为主，不将公司数据/代码带出。

### 下一步待办（Week 1）
- [x] 随堂显存公式复核通过（14B BF16 ≈ 26.1 GiB；INT4 ≈ 6.5 GiB，已掌握精确换算）。
- [ ] 发布并完成 **Lab 01**（`labs/lab01_pytorch_and_memory/ASSIGNMENT.md`）：
  - Part 1：DistilBERT + MRPC 裸 PyTorch 训练循环 + 梯度累加 + `--no-zero-grad` 反例实验。
  - Part 2：80GB A100 上解剖 `Qwen2.5-7B-Instruct` 权重、Activations、KV Cache（含 GQA 手算对齐）及全参 AdamW OOM 复现。
  - 提交代码 + 填写 `labs/lab01_pytorch_and_memory/REPORT.md` 供 Review。
