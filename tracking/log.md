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
- [ ] 完成 **Lab 01**（`labs/lab01_pytorch_and_memory/ASSIGNMENT.md`）：
  - [x] **Part 1 验收通过（2026-12-05 22:54）**：
    - 产出：`labs/lab01_pytorch_and_memory/part1_train_loop.ipynb` + `REPORT.md`（Colab → GitHub 闭环已跑通）。
    - 复审修复结果：学员主动修复 `num_training_steps = 345`、`shuffle=False`、`with torch.inference_mode():` 及 `REPORT.md` 维度笔误后重跑，效果立竿见影——Epoch 1 val_acc 从 70.34% 跃升至 **81.86%**，Epoch 3 单调收敛至 **85.54%**（原 83.09%）。
    - 复审补充两个高阶工程知识点：(1) Cell 11 重建 `model` 但函数默认参数 `optimizer` 仍绑定旧模型参数（导致新模型权重未更新）；(2) `.item()` 导致性能杀手的本质是**打断 CPU-GPU 异步流水线产生同步气泡**，而非 4 字节标量占 PCIe 带宽（工业标准做法：GPU 侧 `loss.detach()` 累加，周期性 `.item()`）。
    - 验收追问（2/2）已回答并完成纠偏，**Part 1 正式 PASS**！
  - [ ] **Part 2（顺延一周，待完成）**：Colab GPU 上解剖 `Qwen2.5-3B / 7B` 权重、Activations、KV Cache（含 GQA 手算对齐）及全参 AdamW OOM 复现。

---

## 2026-12-13（Week 2 节奏调整：QKV 概念打通 + 带薪支线 K8s Operator 强化周）

### 近期进展
- 完成 3Blue1Brown Transformer / Attention 核心视频，通过问答厘清了 **静态权重矩阵（`W_Q / W_K / W_V`）vs 请求级动态张量（`Q / K / V`）** 以及 **为什么只取最后向量预测却仍需全序列多层 KV Cache**。
- 近期工作较忙，Lab 01 Part 2 尚未实操；因工作需要，下周（2026-12-14 ~ 12-20）计划集中学习 **K8s Operator**。

### 导师策略校准
- **不是偏离路线，而是“带薪提前预习阶段⑤”**：目标岗位是 **AI 推理平台 & 推理引擎系统研发**，K8s Operator（`controller-runtime` / `kubebuilder` / Reconcile Loop）正是推理平台控制面（如 KServe / AIBrix / LWS）的核心底盘，顺手还能拉升 Go 工程手感。
- **战略主线升级（v1.2 — 23:11 更新）**：结合学员在阿里上班、内部全面 All in **SGLang** 的现实情况，正式将阶段③④⑤的推理引擎主线由 vLLM 升级为 **SGLang 深度主攻（RadixAttention / 零开销异步调度 / SGLang 源码精读 & 手搓 RadixCache / `sgl-router` Cache-Aware 路由 / SGLang 开源 PR）+ vLLM V1 横向对比**。
- **合规原则重申**：个人 GitHub 仓库与学习笔记严格只基于公开开源 `sgl-project/sglang` 和公开模型，绝不混入任何公司内部代码、架构或压测数据。
- **本周安排（12-14 ~ 12-20）**：安心主攻工作 + K8s Operator，重点吃透 `Informer/WorkQueue/Reconcile`、Spec/Status 分离、Finalizer/OwnerReference、幂等与 `RequeueAfter`；完成后回来做一次简短复盘归档，下周无缝切回 **Lab 01 Part 2**。
