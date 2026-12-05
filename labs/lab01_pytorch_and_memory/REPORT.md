# Lab 01 实验报告

> 完成日期：YYYY-MM-DD
> 运行环境：Part 1（如 Colab T4 / Mac）｜ Part 2（如 Colab L4 + Qwen2.5-3B 或 Colab A100 + Qwen2.5-7B）

---

## Part 1：裸 PyTorch 训练循环（DistilBERT + MRPC）

### 1.1 运行结果记录
- 首个 batch tensor 形状：
  - `input_ids.shape`:
  - `attention_mask.shape`:
  - `logits.shape`:
- 正常训练（3 epochs，`micro_batch_size=8`, `accum_steps=4`）：
  - Epoch 1: train_loss = ?, val_acc = ?
  - Epoch 2: train_loss = ?, val_acc = ?
  - Epoch 3: train_loss = ?, val_acc = ?
- `--no-zero-grad` 对照实验现象（贴 5–10 行关键日志）：
  ```text
  ```

### 1.2 思考题
**Q1：为什么梯度累加时必须把 `loss` 除以 `accum_steps`？如果不除，等价于改变了什么？**
> 你的回答：

---

## Part 2：Qwen2.5 显存解剖（Colab GPU）

- 所选 GPU 与显存规格：
- 所选模型与精度（`fp16` / `bf16`）：

### 2.1 探针 A：权重基线
- 精确参数量 `numel`：
- 理论 FP16/BF16 显存（GiB）：
- 实测 `allocated` / `reserved`（GiB）：
- 差异原因分析：

### 2.2 探针 B：`inference_mode` 对比（`batch=4, seq=1024`）
| 模式 | allocated (GiB) | peak (GiB) | 差值分析 |
| :--- | :--- | :--- | :--- |
| 无 `inference_mode` | | | |
| 有 `inference_mode` | | | |

### 2.3 探针 C：KV Cache 速度与显存实测
**1) 开 vs 关 KV Cache（`batch=1`, prompt=512, gen=256）**：
| 模式 | 总耗时 (s) | 速度 (tok/s) | peak 显存 (GiB) |
| :--- | :--- | :--- | :--- |
| `use_cache=False` | | | |
| `use_cache=True` | | | |

**2) Batch Size 扩展（`use_cache=True`, prompt=1024, gen=256）**：
| Batch Size | 总耗时 (s) | 总吞吐 (tok/s) | peak 显存 (GiB) |
| :--- | :--- | :--- | :--- |
| 1 | | | |
| 4 | | | |
| 16 | | | |

**3) KV Cache 理论手算 vs 实测**：
- `num_hidden_layers` = ?, `num_key_value_heads` = ?, `head_dim` = ?
- 手算公式与 `batch=16, seq=1280` 理论 KV Cache 大小（GiB）：
> 你的推导：

### 2.4 探针 D（选做）：全参 AdamW OOM 复现
- 在哪一行触发的 OOM（`forward` / `backward` / `optimizer.step`）？为什么是这一步？
- 报错日志摘录：
  ```text
  ```
