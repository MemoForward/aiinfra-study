# 学员画像与能力摸底（Profile）

> 最后更新：2026-12-05（已根据学员澄清校准画像）

## 1. 核心画像与差异化优势

- **当前角色**：云原生后端工程师（主力技术栈：**Java 最熟，Go 会写但不如 Java 熟**；日常业务开发 + K8s YAML，K8s 命令与核心原理熟悉，工作**涉及过 Operator**，但**未实际写过 K8s 自定义调度器**）
- **转型周期**：5–6 个月（等待年终奖后求职）
- **明确求职目标**：**AI 推理平台研发 / 推理引擎系统研发**（非纯算子 / CUDA 底层开发）
- **兼顾兴趣**：GPU 性能调优、异构/国产芯片适配架构（昇腾 / 阿里系）
- **算力与时间条件**：
  - 时间：工作日 1.5h + 周末 4h（已验证可稳定坚持，学习节奏快，1 周完成 HF 前 4 章）
  - 硬件：**纯个人环境为主——Google Ultra Colab（自带高配算力，可使用 L4 / A100）** + 个人 Mac；阶段⑤如需练阿里云 ACK + Operator 部署体验再结合实际环境（严格遵守合规红线，个人代码与作品集全部沉淀在个人 Mac + GitHub）
  - 作业提交渠道：**个人 GitHub 仓库 + Google Drive（Colab）双通道**
- **语言基础**：Java（主力，工程底子强）、Go（可用，需在后期项目实战中拉升熟练度）、Python（基础，需在阶段①–④通过 PyTorch/vLLM 实战拉到生产级）

### 核心竞争力定位（校准后）
> **云原生后端工程能力（高并发/微服务/分布式/K8s & Operator 认知）+ 补齐 Python/Go 工程实战 + 深入 vLLM 引擎内核与 GPU Profiling 调优**。
> 关键原则：不强行硬上“从零写 K8s 调度器”，避免面试被深挖露馅；转而用 **K8s Operator / 推理指标驱动扩缩容 / 轻量级推理路由网关 + 扎实的 vLLM 性能调优能力** 建立真实可验证的竞争力。

---

## 2. 初次摸底评估结果（2026-12-05）

| 维度 | 评估 | 掌握亮点 | 关键薄弱点（优先补齐） |
| :--- | :--- | :--- | :--- |
| **PyTorch 训练链路** | 7.5 / 10 | 清晰理解 `zero_grad()` 原因与梯度累加（Gradient Accumulation）动机 | 把数据预处理和单 step 内部计算（Forward/Loss/Backward/Step）混在一起；需补 `model.train/eval`、`inference_mode`、`zero_grad(set_to_none=True)` |
| **显存估算（核心）** | 3.0 / 10 | 知道全参微调有额外梯度显存 | **混淆 bit/Byte、7B/70B 与 GB 换算**（误算成 104GB）；未掌握混合精度 AdamW 16 Bytes/param 估算模型及 KV Cache 显存公式 |
| **Batching 与注意力机制** | 6.0 / 10 | 理解 padding 用于张量对齐，知道静态 batching 浪费资源 | 未说清 `attention_mask` 屏蔽 pad token 参与 softmax 的语义，及静态 batching 中**队头阻塞/气泡（Head-of-line blocking）**的本质 |
| **GPU 硬件与并行直觉** | 6.5 / 10 | 直觉极好！知道 KV Cache 避免重算但搬运免不了，且主动关联到多卡并行（PP/DP）通信开销 | 需建立定量 **Roofline 模型（算术强度 FLOPs/Byte）**：理解为什么 A100 在 Decode 阶段（GEMV）算力利用率极低 |
