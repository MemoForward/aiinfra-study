# Lab 01：脱离封装——裸 PyTorch 训练内核与 Qwen2.5 大模型显存解剖

> **所属阶段**：阶段①（Week 1）
> **预计耗时**：5–8 小时（工作日写 Part 1，周末上 Colab GPU 跑 Part 2）
> **推荐运行环境**：Google Ultra Colab（纯个人环境，不依赖公司显卡）
> - Part 1：Colab **T4 / L4**（或本地 Mac CPU/MPS）即可，极省算力点
> - Part 2：Colab **T4 / L4** 跑 `Qwen/Qwen2.5-3B-Instruct`（省算力点推荐），或切 **Colab A100** 跑 `Qwen/Qwen2.5-7B-Instruct`
> **提交方式**：在 Colab 中完成后，直接 `File → Save a copy in GitHub` 推到本仓库 `labs/lab01_pytorch_and_memory/`（`.ipynb` 或 `.py` 均可），或保存在 Google Drive 的 `Colab Notebooks/` 通知我拉取 Review。
> **核心目标**：彻底脱离 HuggingFace `Trainer` 黑盒；用代码和真实 GPU 实测数据，把**权重、激活值（Activations）、KV Cache、梯度与优化器状态**的显存开销刻进肌肉记忆。

---

## 背景说明（为什么要做这个大作业）

在做 AI 推理平台和推理引擎研发时，线上最常见的两类事故就是 **OOM（显存溢出）** 和 **吞吐/延迟异常**。你不可能只停留在调 `Trainer.train()` 或 `pipeline()` 的层面——你必须清楚每一次 `forward`、`backward`、`generate` 在显存里到底申请了什么对象、什么时候释放、为什么突然暴涨。

本大作业分为两部分：
- **Part 1**：手写裸 PyTorch 训练循环 + 梯度累加（Colab T4/L4 或本地 Mac 均可完成）
- **Part 2**：在 Colab GPU（T4/L4 或 A100）上，用代码解剖 `Qwen2.5-3B / 7B-Instruct` 的真实显存与推理速度

---

## Part 1：脱离 HF `Trainer`，手写裸 PyTorch 微调循环

### 1.1 指定模型与数据集
- **模型**：`distilbert-base-uncased`（约 66M 参数，结构标准、CPU/MPS/GPU 都能快速跑通）
- **数据集**：GLUE `mrpc`（句子语义等价二分类，训练集 3,668 条，验证集 408 条）
  - *提示*：如果直连 HuggingFace 较慢，可在终端设置环境变量 `export HF_ENDPOINT=https://hf-mirror.com`（或改用 ModelScope）。

### 1.2 编码要求（保存为 `part1_train_loop.py`）
1. **数据流（动态 Padding）**：
   - 使用 `datasets.load_dataset("glue", "mrpc")` 和 `AutoTokenizer.from_pretrained("distilbert-base-uncased")` 完成 tokenize。
   - 使用 `DataCollatorWithPadding(tokenizer)` 配合 PyTorch `DataLoader` 实现每个 batch 内部按本 batch 最长序列动态 padding（不要全量 pad 到 512）。
2. **裸 PyTorch 训练循环（严禁使用 `Trainer`）**：
   - 优化器使用 `torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)`。
   - 学习率调度器使用 `transformers.get_linear_schedule_with_warmup`（warmup 比例 10%）。
   - 实现 **梯度累加（Gradient Accumulation）**：
     - `micro_batch_size = 8`，`accum_steps = 4`（等价全局 `batch_size = 32`）。
     - **关键细节**：每次反传前必须 `loss = loss / accum_steps`；每满 `accum_steps` 步（以及 epoch 最后一个不完整周期）才执行 `optimizer.step()`、`scheduler.step()` 和 `optimizer.zero_grad(set_to_none=True)`。
3. **验证逻辑**：
   - 每个 epoch 结束后切换 `model.eval()` + `with torch.inference_mode():`，在 validation split 上计算并打印 Accuracy。
4. **调试日志与反例实验**：
   - 打印第一个 batch 的 `input_ids.shape`、`attention_mask.shape`、`logits.shape`。
   - 提供一个命令行开关 `--no-zero-grad`：开启后故意不调用 `zero_grad()`，跑 20 个 micro-step，每步打印 `loss` 和全模型梯度 L2 范数（`total_grad_norm`），观察异常现象。

### 1.3 Part 1 验收标准
- [ ] 正常模式跑完 3 个 epoch：训练 loss 稳定下降（如从 ~0.69 降至 `< 0.30`），验证集 Accuracy 达到 **75%–83%**。
- [ ] `--no-zero-grad` 对照实验中，清晰记录了梯度范数持续飙升 / loss 发散的日志。
- [ ] 在 `REPORT.md` 中用自己的话回答：**为什么梯度累加时必须把 `loss` 除以 `accum_steps`？如果不除，等价于改了哪个超参数？**

---

## Part 2：Google Colab GPU 上解剖 `Qwen2.5` 显存

### 2.1 指定模型与 GPU 档位选择（任选其一，实验结论完全一致）
- **方案 1（省算力点推荐 — Colab T4 16GB 或 L4 24GB）**：`Qwen/Qwen2.5-3B-Instruct`（实际参数量约 **3.09B**，T4 用 `torch.float16`，L4 用 `torch.bfloat16`，权重约 ~5.8 GiB，留出充足显存做 Batch=16 压测；且全参 AdamW 需 ~48GB，可稳定复现探针 D 的 OOM）。
- **方案 2（高配体验 — Colab A100 40GB/80GB）**：`Qwen/Qwen2.5-7B-Instruct`（实际参数量约 **7.62B**，`torch.bfloat16`，权重约 ~14.2 GiB，全参 AdamW 需 ~114GB，同样稳定复现探针 D 的 OOM）。
- **Colab 依赖安装与省点提示**：在 Notebook 首个 Cell 运行 `!pip install -q transformers datasets accelerate`，**调试语法时先用 CPU/T4**，跑通后再切目标 GPU 一次性跑完 4 个探针。
- **工具函数要求**：在脚本 `part2_memory_anatomy.py` 中先写一个辅助函数：
  ```python
  def report_mem(tag: str):
      torch.cuda.synchronize()
      alloc = torch.cuda.memory_allocated() / (1024 ** 3)
      peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
      reserved = torch.cuda.memory_reserved() / (1024 ** 3)
      print(f"[{tag}] allocated={alloc:.2f} GiB | peak={peak:.2f} GiB | reserved={reserved:.2f} GiB")
  ```
  每次做独立探针前记得 `torch.cuda.empty_cache()` 和 `torch.cuda.reset_peak_memory_stats()`。

### 2.2 四个必做实验探针

#### 探针 A：静态权重基线 vs 手算公式
- 用 `torch_dtype=torch.bfloat16`（若用 T4 则用 `torch.float16`）加载所选模型（`Qwen2.5-3B-Instruct` 或 `Qwen2.5-7B-Instruct`）到 `cuda`。
- 打印模型精确参数量 `sum(p.numel() for p in model.parameters())`，调用 `report_mem("weights_only")`。
- 将实测 `allocated` 与理论值 `numel * 2 / 1024^3` 对比。

#### 探针 B：`torch.inference_mode()` 与激活值（Activations）
- 构造一条长度约 **1024 tokens** 的输入（`batch_size = 4`）。
- **组 1**：直接调用 `out = model(**inputs)`（不加 `no_grad` / `inference_mode`），记录 `peak` 显存，然后 `del out` 清理。
- **组 2**：在 `with torch.inference_mode():` 下调用 `out = model(**inputs)`，记录 `peak` 显存。
- 对比两组峰值差——**多出来的显存就是 PyTorch 为反向传播偷偷存下的 Activations！**

#### 探针 C：KV Cache 速度与显存实测（核心！）
在 `with torch.inference_mode():` 下，输入约 512 tokens 的 prompt，强制生成固定长度 256 tokens（`max_new_tokens=256, min_new_tokens=256, do_sample=False`）：
1. **开 vs 关 KV Cache（`batch_size = 1`）**：
   - 分别测 `use_cache=True` 和 `use_cache=False` 的总耗时（秒）、吞吐（tokens/s）和 `peak` 显存。
2. **Batch Size 扩展压测（`use_cache=True`，输入 1024 tokens + 生成 256 tokens）**：
   - 分别测 `batch_size = 1, 4, 16` 时的 `peak` 显存和总吞吐（`batch_size * 256 / elapsed_sec`）。
3. **理论公式对齐（高频面试题）**：
   - 打印 `model.config` 里的 `num_hidden_layers`、`num_key_value_heads`、`num_attention_heads`、`hidden_size`。
   - 自己推算单个 token 在所有层的 KV Cache 占用（字节），再算出 `batch_size=16, seq_len=1280` 时的理论 KV Cache 大小（GiB），并与实测显存增量对比！（提示：注意 Qwen2.5 使用了 **GQA**，KV 头数是 `num_key_value_heads` 而不是 `num_attention_heads`！）

#### 探针 D（挑战加分项）：亲手触发一次全参微调 OOM
- 在当前 Colab GPU（T4/L4 跑 3B，或 A100 跑 7B）上，对模型跑一个极短输入的假训练 step（`fp16/bf16` 模型 + `torch.optim.AdamW` + `loss.backward()` + `optimizer.step()`）。
- 观察它在 `backward()` 还是 `optimizer.step()` 时触发 `CUDA OutOfMemoryError`（为什么会在这个时机炸？），把报错原文贴进 `REPORT.md`。

---

## 交付与验收方式

1. 代码放在本目录（`.ipynb` 或 `.py` 均可）：
   - `part1_train_loop.ipynb`（或 `.py`）
   - `part2_memory_anatomy.ipynb`（或 `.py`）
2. 实验数据与思考题回答填入同目录的 `REPORT.md`。
3. 完成后直接告诉我 **"Lab 01 做完了，帮我 Review"**（也可以先交 Part 1，再交 Part 2），我会逐行 Code Review 并抽查 2 个深度追问，通过后正式解锁 **Lab 02（nanoGPT 从零复现 + 手写 KV Cache 推理对比）**！
