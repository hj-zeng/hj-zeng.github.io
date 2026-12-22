---
title: "Qwen3 模型结构"
aliases: ["/notes/qwen3_4b/"]
date: 2026-12-21
draft: false
weight: 7450
tags: ["TechReport"]
math: true
toc: true
summary: "以 Qwen3-4B 为例说明前向传播过程，对比 Dense、MoE、Next 和 VL 的结构，并介绍推理部署中的 PD 分离与 AF 分离。子标签：Qwen3-4B、GQA、SwiGLU、MoE、Qwen3-Next、Qwen3-VL、PD 分离、AF 分离。"
---

## Qwen3-4B 前向传播

Qwen3-4B 将输入 token ID 映射为 2560 维向量，依次通过 36 个解码层，再经过 RMSNorm 和输出投影，得到每个位置的词表得分（logits）。

![Qwen3-4B 前向传播图，蓝色表示分组查询注意力，绿色表示前馈网络，橙色表示残差连接](/images/qwen3_4b/Qwen3-4B.png)

[查看 SVG 矢量图](/images/qwen3_4b/Qwen3-4B.svg)
> 01: self_attn 02: SwiGLU

图中 **×36** 表示 `model.layers.0` 至 `model.layers.35` 依次执行。各层结构相同，参数独立。`B` 表示批大小，`T` 表示序列长度。图中展示完整序列的前向传播，省略了推理时的 KV Cache 管理和输出 logits 之后的采样过程。

### 核心结构参数

| 参数 | 配置项 | 数值 |
| --- | --- | ---: |
| 解码层数 | `num_hidden_layers` | 36 |
| 隐藏维度 | `hidden_size` | 2560 |
| 查询头数 | `num_attention_heads` | 32 |
| 键值头数 | `num_key_value_heads` | 8 |
| 每个头的维度 | `head_dim` | 128 |
| 前馈网络中间维度 | `intermediate_size` | 9728 |
| 词表大小 | `vocab_size` | 151936 |

## 解码层内的维度变化

每层的输入和输出形状均为 `[B, T, 2560]`。图中的两条橙色连线分别表示注意力和前馈网络的残差连接。

### 1. 分组查询注意力（GQA）

1. 保留输入 `x` 作为残差，对 `x` 执行 `input_layernorm`（RMSNorm）。
2. 将归一化结果分别送入 `q_proj`、`k_proj` 和 `v_proj`。Q 的输出维度为 4096（32 × 128），K 和 V 的输出维度均为 1024（8 × 128）。
3. 拆分注意力头后，分别用 `q_norm` 和 `k_norm` 对 Q 和 K 的每个头执行 RMSNorm，再应用旋转位置编码（RoPE）。V 跳过这两步。
4. 计算因果注意力。每 4 个查询头共享一组键和值，每个位置只能关注当前位置及之前的 token。
5. 拼接 32 个头的输出，经 `o_proj` 从 4096 维投影回 2560 维，再与 `x` 相加，得到 `h`。

#### 残差宽度与注意力宽度

**`hidden_size` 决定每层接收和返回多少个特征，`num_attention_heads × head_dim` 决定注意力内部拼接多少个特征。** 两者由可学习的投影矩阵连接，可以独立设置。常见的等宽设计把每个头的维度设为 `hidden_size / num_heads`，Qwen3-4B 则显式指定每头 128 维。直接用 2560 除以 32 得到的 80 不适用于这个模型。

以单个 token 为例，先把 2560 维输入投影到 4096 维，再拆成 32 个 128 维的查询头。直接把原来的 2560 个数重排成 4096 个数是不可行的。**投影改变元素数量，reshape 只改变排列方式。** 这种设计允许在保持层间宽度不变的情况下调整注意力容量，代价是更宽的 Q 和输出投影需要更多参数和计算。

PyTorch 的 `Linear` 按 `[输出维度, 输入维度]` 存储权重。以下四个投影都没有偏置，计算为 `Y = X @ W.T`。表中省略了共同前缀 `model.layers.i.self_attn.`。

| 权重名称 | 权重形状 | 输入末维 → 输出末维 | 每个 token 的输出 |
| --- | --- | --- | --- |
| `q_proj.weight` | [4096, 2560] | 2560 → 4096 | 32 个查询头，每头 128 维 |
| `k_proj.weight` | [1024, 2560] | 2560 → 1024 | 8 个键头，每头 128 维 |
| `v_proj.weight` | [1024, 2560] | 2560 → 1024 | 8 个值头，每头 128 维 |
| `o_proj.weight` | [2560, 4096] | 4096 → 2560 | 恢复残差宽度 |

Q 和 K 做点积时，参与运算的两个头都使用 128 维。查询头 0–3 共用第 0 组 K/V，查询头 4–7 共用第 1 组，依此类推。每个查询头分别计算 `softmax(Q @ K.T / √128 + 因果掩码) @ V`，得到自己的 128 维结果。32 个结果拼接成 4096 维，再由 `o_proj` 还原为 2560 维，满足残差相加的形状要求。

在层数、序列长度、头维度和缓存精度相同的条件下，8 个 KV 头的缓存容量是 32 个 KV 头的 **1/4**。这一节省来自 K/V 共享，与残差和注意力是否等宽是两个独立的设计选择。

### 2. 前馈网络（SwiGLU）

先对 `h` 执行 `post_attention_layernorm`（RMSNorm），得到 `z`。两个并行分支都将 2560 维映射到 9728 维。门控分支经过 SiLU 激活后，与另一分支逐元素相乘。最后由 `down_proj` 恢复到 2560 维，再与 `h` 相加。

```python
z = post_attention_layernorm(h)
gated = SiLU(gate_proj(z)) * up_proj(z)
output = h + down_proj(gated)
```

SwiGLU 也用于其他 Transformer 架构。传统前馈网络通常使用两个线性层，中间加入 ReLU 或 GELU。如果省略激活，两个连续的仿射变换可以合并成一个。SwiGLU 增加了一个由输入决定的门控分支。

| 结构 | 每个 token 的计算 | 参数量（忽略偏置） |
| --- | --- | ---: |
| 传统 FFN | `fc2(ReLU(fc1(z)))` | 2 × H × I |
| SwiGLU FFN | `down(SiLU(gate(z)) * up(z))` | 3 × H × I |

这里 H 为隐藏维度，I 为中间维度。`up_proj` 产生候选特征，`gate_proj` 产生门控信号，`down_proj` 将结果映射回 H 维。`SiLU(x) = x × sigmoid(x)`，因此门控值可以为负，也可以大于 1。比较两种结构的参数量时还要考虑各自的 I。

### 输出与权重共享

第 36 层的输出经过 `model.norm`（RMSNorm）和 `lm_head`，得到形状为 `[B, T, 151936]` 的 logits。每个位置的得分用于预测下一个 token。

模型启用了 `tie_word_embeddings`，因此 `lm_head` 与 `model.embed_tokens` 共享权重。查看权重文件时，可能看不到独立的 `lm_head.weight`。


## Qwen3-4B 与 8B 的参数量对比

**两者都是 36 层，8B 的参数量约为 4B 的 2.04 倍。** 隐藏维度从 2560 增至 4096，前馈中间维度从 9728 增至 12288。8B 的输出头还使用了一份独立权重。下图省略层内归一化与残差，突出矩阵形状的变化。

![4B 和 8B 的投影维度及权重共享对比](/images/qwen3_4b/Qwen3-Dense.png)

[查看 Dense 对照图 SVG](/images/qwen3_4b/Qwen3-Dense.svg)

以 `gate_proj` 为例，4B 的权重形状为 `[9728, 2560]`，约 2490 万个参数。8B 的权重形状为 `[12288, 4096]`，约 5033 万个参数。**矩阵的两条边都变长，参数量按两者的乘积增长。** 另外两个前馈投影的参数量也按相同比例增长。

下表统计独立参数，全部 36 层合计，共享权重只计一次。两个模型的查询宽度 Q 均为 4096，键和值的宽度 K 各为 1024，词表大小 V 均为 151936。

| 模块 | 计算式 | 4B 参数量 | 8B 参数量 | 占新增参数比例 |
| --- | --- | ---: | ---: | ---: |
| 注意力的四个投影 | 36 × 2H × (Q + K) | 943,718,400 | 1,509,949,440 | 13.6% |
| SwiGLU 的三个投影 | 36 × 3HI | 2,689,597,440 | 5,435,817,984 | 65.9% |
| 词嵌入与输出头 | 4B 为 VH，8B 为 2VH | 388,956,160 | 1,244,659,712 | 20.5% |
| 全部 RMSNorm | 36 × (2H + 2 × 128) + H | 196,096 | 308,224 | <0.01% |
| **合计** | | **4,022,468,096** | **8,190,735,360** | **100%** |

前馈网络贡献了约 27.46 亿个新增参数。注意力投影只增长到原来的 1.6 倍，因为 Q、K、V 的投影输出宽度保持不变，只有 H 增大。按 BF16 每个参数 2 字节换算，合计值与 [4B 权重索引](https://huggingface.co/Qwen/Qwen3-4B/blob/main/model.safetensors.index.json) 和 [8B 权重索引](https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json) 中的 `metadata.total_size` 一致。

## Qwen3 系列的代表性结构

### Dense 系列

下列稠密模型均沿用 01 GQA 和 02 SwiGLU，每头 128 维。模型名链接到相应的官方配置。“共享”列表示词嵌入和输出头是否共用权重。

| 模型 | 解码层数 | H | Q 头 / KV 头 | Q 投影宽度 | I | 共享 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json) | 28 | 1024 | 16 / 8 | 2048 | 3072 | 是 |
| [1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/config.json) | 28 | 2048 | 16 / 8 | 2048 | 6144 | 是 |
| [4B](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json) | 36 | 2560 | 32 / 8 | 4096 | 9728 | 是 |
| [8B](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json) | 36 | 4096 | 32 / 8 | 4096 | 12288 | 否 |
| [14B](https://huggingface.co/Qwen/Qwen3-14B/blob/main/config.json) | 40 | 5120 | 40 / 8 | 5120 | 17408 | 否 |
| [32B](https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json) | 64 | 5120 | 64 / 8 | 8192 | 25600 | 否 |

### MoE 系列

Qwen3-30B-A3B 和 Qwen3-235B-A22B 保留 01 GQA，将 02 中的单个稠密前馈网络换成混合专家网络（MoE）。每个 token 在每层选择 8 个专家，模型仍需存储所有专家的权重。名称中的 A3B 和 A22B 分别表示每个 token 约激活 30 亿和 220 亿个参数。

![MoE 解码层内的专家选择和加权求和](/images/qwen3_4b/Qwen3-MoE.png)

[查看 MoE 结构图 SVG](/images/qwen3_4b/Qwen3-MoE.svg)

| 配置 | [30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json) | [235B-A22B](https://huggingface.co/Qwen/Qwen3-235B-A22B/blob/main/config.json) |
| --- | ---: | ---: |
| 解码层数 | 48 | 94 |
| 隐藏维度 | 2048 | 4096 |
| Q 头 / KV 头 | 32 / 4 | 64 / 4 |
| 每层专家数 | 128 | 128 |
| 每个 token 选中的专家数 | 8 | 8 |
| 每个专家的中间维度 | 768 | 1536 |

**路由器和专家内部的门控作用不同。** 路由器选择处理该 token 的专家，并计算各专家输出的权重。每个选中的专家内部仍有 SwiGLU，`gate_proj` 调节该专家内部各个特征的强度。图中的编号表示本次选中的专家顺序，实际专家 ID 随 token 和层变化。

### Qwen3-Next-80B-A3B

[Qwen3-Next](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) 同时改变了 01 和 02。词嵌入经过下图左侧的 12 组解码层，再经 RMSNorm 和输出头得到 logits。每组前三层使用 Gated DeltaNet，第四层使用门控全注意力。图中 ×3 表示连续执行三个完整的解码层，每层各有自己的 MoE。

![Next 的混合解码层及路由专家、共享专家两条分支](/images/qwen3_4b/Qwen3-Next.png)

[查看 Next 结构图 SVG](/images/qwen3_4b/Qwen3-Next.svg)

48 层中有 36 层通过递归状态累积历史信息，另外 12 层使用全注意力。增量推理时，前者需要维护递归和卷积状态，后者需要维护 KV Cache。每层从 512 个路由专家中选择 10 个，另有 1 个共享专家参与计算。共享专家的输出经过独立的 sigmoid 门控，再与路由分支的加权结果相加。详见 [Next 配置](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/main/config.json)和[前向实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_next/modeling_qwen3_next.py)。

### Qwen3-VL-8B-Instruct

[Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/main/config.json) 有两个不同的层号范围。`model.visual.blocks` 的 27 层处理视觉输入，语言模型的 36 层处理融合后的序列。视觉编码器的输出宽度经 Merger 映射到语言模型使用的 4096 维。

![VL 的图像与文本输入、视觉主分支和 DeepStack 注入路径](/images/qwen3_4b/Qwen3-VL.png)

[查看 VL 结构图 SVG](/images/qwen3_4b/Qwen3-VL.svg)

- **视觉主分支**将图像或视频编码为视觉向量，填入输入序列的视觉占位位置。语言模型通过多模态旋转位置编码表示时间和空间信息。
- **DeepStack 分支**取视觉层索引 8、16、24 的输出，分别合并和投影，再依次加到语言层 0、1、2 输出中的视觉 token 位置。索引从 0 开始。参见 [VL 前向实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py)。
- **视觉 MLP 与语言 MLP** 使用不同结构。视觉侧的 `linear_fc1 → GELU → linear_fc2` 对应包含两个线性层的传统前馈网络，语言侧的 SwiGLU 具有 gate、up、down 三个投影。视觉注意力的 `qkv` 将三种投影合并存放，语言侧则可在权重文件中分别看到 `q_proj`、`k_proj` 和 `v_proj`。

## 推理阶段与模块部署

**PD 分离按推理阶段划分，AF 分离按解码层内的计算模块划分。** 以单个请求、1024 个输入 token、无前缀缓存命中、逐 token 解码为例，图中仅标出主要的数据传输。

![PD 分离在阶段之间传递缓存，AF 分离在层内传递中间结果](/images/qwen3_4b/Qwen3-PD-AF.png)

[查看 PD 与 AF 分离图 SVG](/images/qwen3_4b/Qwen3-PD-AF.svg)

### Prefill 与 Decode

[PD 分离](https://docs.vllm.ai/en/latest/features/disagg_prefill/) 将预填充和增量解码部署到不同实例。两个阶段都要执行全部 36 层的 01 注意力和 02 前馈网络。预填充计算提示词的 KV Cache，最后一个位置的 logits 可用于采样首个输出 token。随后每个解码步骤输入上一步生成的 token，读取历史 K/V 并追加新的 K/V。

| 对比项 | Prefill 预填充 | Decode 增量解码 |
| --- | --- | --- |
| 本次送入解码层的隐藏状态 | [1, 1024, 2560] | [1, 1, 2560] |
| 首次注意力计算的可用历史 | 提示词内部按因果掩码访问 | 首步可访问 1024 个缓存位置及当前 token |
| 典型瓶颈 | 长提示词下常受算力限制 | 小批量时常受显存带宽限制 |
| 主要指标 | 首 token 延迟（TTFT） | 每个输出 token 耗时（TPOT） |

以 4B 的 BF16 缓存为例，每个 token 在所有层的 K/V 共占 `36 × 2 × 8 × 128 × 2 = 147456` 字节，即 144 KiB。1024 个 token 的缓存为 **144 MiB**。这个数量是未压缩的逻辑数据量，未计入分页、对齐、元数据和其他通信开销。

### Attention 与 FFN

[AF 分离](https://arxiv.org/abs/2504.02263) 将 01 注意力与 02 前馈网络部署到不同的计算资源上。一次前向传播需要在多层之间反复传递中间结果。MoE 场景还需根据路由结果分发 token 并汇总专家输出，通信成本取决于批量、专家布局与互连带宽。

| 并行方式 | 划分对象 | 以 Qwen3 为例 |
| --- | --- | --- |
| 张量并行（TP） | 单个算子的张量 | 多张卡分担 QKV 或 FFN 的矩阵计算 |
| 流水线并行（PP） | 连续的模型层 | 不同设备分别执行前半段和后半段解码层 |
| 专家并行（EP） | MoE 专家 | 将专家分布到不同设备，按路由分发 token |
| 数据并行（DP） | 请求或批次 | 多个模型副本处理不同请求 |

### 前向计算与常见优化

| 模块 | 常见优化 | 主要作用 |
| --- | --- | --- |
| 词嵌入、输出头 | 词表并行 | 分摊大型词表矩阵 |
| 残差与 RMSNorm | 融合残差加法和归一化 | 减少中间结果读写 |
| Q、K、V 投影 | 合并 QKV 投影、张量并行、量化 | 减少算子启动或权重读取开销 |
| QK-Norm 与 RoPE | 算子融合 | 减少中间张量写回 |
| 注意力与 KV Cache | FlashAttention、分页管理、前缀缓存、缓存量化 | 降低访存开销，复用历史计算 |
| SwiGLU | 合并 gate 和 up 投影，融合 SiLU 与乘法 | 减少算子启动和中间张量读写 |
| MoE | 分组矩阵乘法、专家并行、All-to-All 通信 | 批量执行专家计算并交换 token |

## 基础模型与算法参考


- [Qwen3-4B 权重文件与分片](https://huggingface.co/Qwen/Qwen3-4B/tree/main?show_file_info=model-00001-of-00003.safetensors)
- [Qwen3-4B 模型配置](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json)
- [Transformers v4.51.0 中的 Qwen3 前向传播实现](https://github.com/huggingface/transformers/blob/v4.51.0/src/transformers/models/qwen3/modeling_qwen3.py)
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)
