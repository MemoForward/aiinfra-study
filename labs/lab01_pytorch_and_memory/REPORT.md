# Lab 01 实验报告

> 完成日期：Part 1 2026/12/05
> 运行环境：Part 1（如 Colab A100）｜ Part 2（如 Colab L4 + Qwen2.5-3B 或 Colab A100 + Qwen2.5-7B）

---

## Part 1：裸 PyTorch 训练循环（DistilBERT + MRPC）

### 1.1 运行结果记录
- 首个 batch tensor 形状：
  - `input_ids.shape`: [8, 76] // input_ids 是 sentence 里面每一个 token 的 id，所以 == len(sentence) + bert 的特殊字符。
  - `attention_mask.shape`: [8, 76]  
  - `logits.shape`: [8, 2]
- 正常训练（3 epochs，`micro_batch_size=8`, `accum_steps=4`）：
  - Epoch 1: train_loss = 0.6301, val_acc = 0.7034
  - Epoch 2: train_loss = 0.4295, val_acc = 0.8456
  - Epoch 3: train_loss = 0.2349, val_acc = 0.8309
- `--no-zero-grad` 对照实验现象（贴 5–10 行关键日志）：
  ```text
  # --no-zero-grad false
  epoch 0 batch 15
  step 16 | loss 0.4312 | total_grad_norm 0.8122
  step 17 | loss 0.2895 | total_grad_norm 1.3365
  step 18 | loss 0.2700 | total_grad_norm 1.8432
  step 19 | loss 0.2980 | total_grad_norm 3.3344
  # --no-zero-grad true
  epoch 0 batch 15
  step 16 | loss 0.0058 | total_grad_norm 9.9031
  step 17 | loss 0.0275 | total_grad_norm 9.8635
  step 18 | loss 0.0106 | total_grad_norm 9.7726
  step 19 | loss 0.0173 | total_grad_norm 9.7909

  Grad 随着训练线性增加了
  ```

### 1.2 思考题
**Q1：为什么梯度累加时必须把 `loss` 除以 `accum_steps`？如果不除，等价于改变了什么？**
> 你的回答：
因为 loss 要每 4 个 batch 才会更新一次，每个 batch 的 loss pytorch 只会除以这个 batch 的值，所以要再除以 4。如果不除，等价于改了 learning_rate。不同优化器的算法，影响的比重不同，但是一定会影响到梯度的优化策略。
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
