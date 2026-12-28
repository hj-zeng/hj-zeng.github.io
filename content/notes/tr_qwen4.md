---
title: "Qwen4 模型结构"
date: 2026-12-28
draft: false
weight: 7450
tags: ["TechReport"]
math: true
toc: true
summary: "以 Qwen4-35B-A3B 为例，对比 Qwen3.5 与 Qwen4 的模型结构，解析多模态前向传播、稀疏注意力、四路门控残差与 n-gram 嵌入，并估算推理缓存占用和 PD 分离时的数据传输量。子标签：Qwen4、QSA、GDN、MoE、GR、PLE、KV Cache、PD 分离。"
---

**Qwen4-35B-A3B 沿用 40 层语言主干，把 Qwen3.5-35B-A3B 的 10 层门控全注意力换成 Qwen Sparse Attention（QSA）**。其余 30 层仍使用 Gated DeltaNet（GDN）。另外两项变化发生在层与层之间。模型通过四路门控残差传递信息，并在第 2 层注入由相邻 token 组合查得的 n-gram 嵌入。

本文只分析 [Qwen4-35B-A3B 公开权重](https://huggingface.co/Qwen/Qwen4-35B-A3B)。结构尺寸来自[官方配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)，计算顺序按 [Transformers 的 Qwen4 MoE 实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)核对。文中的缓存数值为按张量尺寸估算的逻辑容量，不代表实测显存或延迟。

## 模型结构对比 {#1-模型结构对比}

上一代模型的前向传播详见[《Qwen3.5 模型结构》](/notes/tr_qwen3_5/)。

| 模块 | [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json) | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) |
| --- | --- | --- |
| 视觉编码器 | 27 层，宽度 1152，16 头 | 同左 |
| 语言主干 | 40 层，每组 3 层 GDN + 1 层全注意力 | 40 层，每组 3 层 GDN + 1 层 QSA |
| 子层计算宽度 | 2048 | 2048 |
| 残差路径 | 单路，2048 维 | 4 路，每路 2048 维，门控瓶颈 256 维 |
| 额外 n-gram 嵌入 | 无 | 仅在第 2 层注入二元组和三元组嵌入 |
| GDN | Q/K 各 16 头，V 有 32 头，每头 128 维 | 同左 |
| 主注意力 | Q 有 16 头，KV 有 2 头，每头 256 维 | 头布局相同，增加独立的块索引器 |
| MoE | 256 个路由专家选 8 个，另加 1 个共享专家 | 同左，专家中间维度仍为 512 |
| 词表大小 | 248320 | 248320 |
| 原生最大上下文 | 262144 个位置 | 1048576 个位置，扩大到 4 倍 |

## 模型前向传播 {#2-模型前向传播}

<div style="text-align:center; margin:1em 0;">
<img src="/images/qwen4/Qwen4-35B-A3B.png" alt="Qwen4 的视觉输入、语言主干与四路残差" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">Qwen4 的视觉输入、语言主干与四路残差</p>
</div>

[查看前向传播图 SVG](/images/qwen4/Qwen4-35B-A3B.svg)

图中 $B$ 为批大小，$T$ 为图文融合后的序列长度。$\times N$ 表示同构层连续执行 $N$ 次，各层参数独立。

### 从视觉分块到词表得分 {#21-从视觉分块到词表得分}

<div style="text-align:center; margin:1em 0;">
<img src="/images/qwen4/Qwen4-35B-A3B-detailed.png" alt="Qwen4-35B-A3B 详细前向传播，展开视觉层、PLE、GDN、QSA 和 MoE" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">Qwen4-35B-A3B 详细前向传播，展开视觉层、PLE、GDN、QSA 和 MoE</p>
</div>

[放大查看详细图 SVG](/images/qwen4/Qwen4-35B-A3B-detailed.svg) · [高清 PNG](/images/qwen4/Qwen4-35B-A3B-detailed.png)

先沿视觉分支和文本分支读到四路残差，再按 A、A、A、B 的顺序执行一组。PLE 框单独展示附加路径，实际执行顺序是第 1 层 A → PLE → 第 2 层 A → 第 3 层 A → 第 4 层 B。余下九组不再执行 PLE。

### 视觉编码与输入序列 {#22-视觉编码与输入序列}

图像或视频经三维卷积分块，时间、高度、宽度方向的核大小分别为 2、16、16。视觉编码器的每层使用 16 个注意力头，每头 72 维。视觉 MLP 的宽度依次为 1152 → 4304 → 1152，激活函数为 GELU。空间上相邻的 $2 \times 2$ 个特征拼成 4608 维，经 Merger 投影为一个 2048 维视觉向量。

以预处理后 $448 \times 448$ 的单张图像为例，空间网格为 $28 \times 28$，合并后得到 $14 \times 14 = 196$ 个视觉向量。模型将这些向量填入视觉占位位置，与文本嵌入共同组成 `[B, T, 2048]` 输入。纯文本请求跳过视觉编码器。

### 语言主干的执行顺序 {#23-语言主干的执行顺序}

| 人类计数 | 源码层索引 | 执行路径 |
| --- | --- | --- |
| 第 1 层 | 0 | GDN → MoE |
| 第 2 层 | 1 | **注入 PLE** → GDN → MoE |
| 第 3 层 | 2 | GDN → MoE |
| 第 4 层 | 3 | QSA → MoE |
| 第 5–40 层 | 4–39 | 再执行 9 组，每组 3 层 GDN 和 1 层 QSA，每层均有 MoE |

这里有两处容易读错的配置。第一，`ple_layer_ids = [2]` 按 1 起算，源码判断的是 `layer_idx + 1`，因此只在第一组的第 2 层注入一次。第二，权重仓库的 `layer_types` 里仍写着 `full_attention`。[Transformers 配置转换代码](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/configuration_qwen4_moe.py)会将其转换为 `indexed_attention`，这 10 层实际执行 QSA。

主干结束后，最终的 `hyper_connection_mixer` 将四路残差合成 `[B, T, 2048]`，再由 `lm_head` 产生词表得分。若保留全部位置，logits 为 `[B, T, 248320]`。1 层多 token 预测模块（MTP）单独计数。

## 其他要点 {#3-其他要点}

### Full Attention、GQA 与 QSA 的计算区别 {#31-full-attentiongqa-与-qsa-的计算区别}

先看两个独立的问题。**每个查询头用哪组 K/V**，由 MHA 或 GQA 决定。**这个头要访问哪些位置**，由全注意力或稀疏选择规则决定。Qwen4 在同一层里同时使用 GQA 和 QSA。

<div style="text-align:center; margin:1em 0;">
<img src="/images/qwen4/Qwen4-Attention.png" alt="同一查询位置下，全注意力配合 MHA、全注意力配合 GQA、QSA 配合 GQA 的逐头计算对比" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">同一查询位置下，全注意力配合 MHA、全注意力配合 GQA、QSA 配合 GQA 的逐头计算对比</p>
</div>

[放大查看计算对比图 SVG](/images/qwen4/Qwen4-Attention.svg) · [高清 PNG](/images/qwen4/Qwen4-Attention.png)

#### QSA 的计算过程

1. **分块**：T1–T4、T5–T8、T9–T12 分别构成 A、B、C 三个完整块。每块用 4 个索引键生成一个摘要键。当前 T13 单独构成未满的尾块。
2. **选块**：假设 T13 的索引查询对 A、B、C 打分为 0.2、0.9、0.4。按示例的 Top-1 预算选中 B，再加上直接保留的 T13。索引器交给主注意力的结果是位置列表 `[5, 6, 7, 8, 13]`，其中不含块得分。
3. **重新打分**：主查询头 Q1 取出这五个位置的原始 K，分别算缩放点积 $s_j=q^\top k_j/\sqrt{d}$。假设五个分数取指数后为 1、2、5、1、1。总和为 10，Softmax 权重就分别为 10%、20%、50%、10%、10%。
4. **汇总内容**：将五个位置的 V 乘以各自权重后相加，得到这个头的输出。T7 的权重为 50%，块 B 的 0.9 只决定它能否入选。其余查询头在同一位置列表上各算一套权重。

#### 新 token 进入时的增量计算

接上例，模型处理完 T13 后采样出 T14。此时缓存只覆盖 T1–T13。**处理 T14 时，每个 QSA 层只为新位置做投影，复用历史 K/V 和块索引，但要用新的查询重新选块、计算权重**。

1. **追加缓存**：用 T14 在当前层的隐藏向量生成主 Q、K、V 和索引 Q、K。将主 K14、V14 追加到 KV Cache，索引 K14 加入尾块。A、B、C 的摘要键保持不变，尾块变为 `[T13, T14]`。
2. **重新选块**：假设 T14 的索引查询给 A、B、C 打分为 0.3、0.2、0.8。沿用图中的 Top-1 示例，这次选中 C，加上尾块后，主注意力访问 `[9, 10, 11, 12, 13, 14]`。
3. **计算注意力**：每个主查询头用自己的 $q_{14}$ 和这 6 个位置对应的 K 做缩放点积，经过 Softmax 得到 6 个新权重，再加权汇总对应的 V。各头输出拼接后经过门控和输出投影，传给后续计算。全部解码层执行完毕后，模型用 T14 的输出预测 T15。

到 T16 时，T13–T16 刚好凑成一个完整块，生成新的摘要键并参与选块。实际 Qwen4 的预算为 512 个完整块，只有 14 个位置时，主注意力会访问全部 14 个位置。

### QSA 获取上下文位置 {#32-qsa-获取上下文位置}

QSA 将选择历史位置与计算注意力分成两个步骤。索引器用每块一个摘要键估计相关性。主注意力再读取入选块中各位置的原始 K/V。**分块平均只用于索引键，主注意力仍能区分同一块里的四个 token**。

<div style="text-align:center; margin:1em 0;">
<img src="/images/qwen4/Qwen4-QSA.png" alt="QSA 块索引、主注意力和不完整尾块的处理" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">QSA 块索引、主注意力和不完整尾块的处理</p>
</div>

[查看 QSA 详细图 SVG](/images/qwen4/Qwen4-QSA.svg)

### 索引器与主注意力 {#33-索引器与主注意力}

| 投影 | 输入宽度 → 输出宽度 | 后续处理 |
| --- | --- | --- |
| `index_qk_proj` | 2048 → 640 | 4 个 128 维查询头和 1 个 128 维共享键头 |
| `q_proj` | 2048 → 8192 | 每头拆出查询与输出门控，两者各 4096 维 |
| `k_proj`、`v_proj` | 各 2048 → 512 | 各 2 个 256 维头，每组 K/V 对应 8 个 Q 头 |
| `o_proj` | 4096 → 2048 | 将门控后的主注意力输出映射回子层宽度 |

1. **构建索引**：每 4 个连续有效位置构成一个完整块。对块内 4 个索引键取均值，再归一化并使用块起点的旋转位置编码。索引查询则使用当前位置编码。
2. **选择历史块**：每个查询头对候选块的摘要键做点积，负分数经 ReLU 截为零。四个头的得分相加后除以 $\sqrt{128}$。按因果约束筛掉不可见的块，再选得分最高的至多 512 个完整块。
3. **还原位置**：将块编号展开为至多 2048 个原始位置。当前未满 4 个位置的尾块另行保留，最多增加 3 个位置。对没有填充的单条序列，若当前可见长度为 $N$，候选数为 $4 \times \min(\lfloor N/4 \rfloor, 512) + N \bmod 4$。
4. **计算输出**：主注意力对 Q、K 做归一化，每个头的 256 维中有 64 维应用旋转位置编码。在选中位置上计算因果 GQA，合并后乘以 sigmoid 输出门控，再通过 `o_proj`。

例如，当 $N = 8195$ 时，索引器看到 2048 个完整块和一个 3 位置尾块。它选出 512 个完整块，主注意力最多访问 2051 个位置。下一步新增一个 token 后，尾块凑齐 4 个位置，会作为完整块参加选择。可参考 [Hugging Face 架构解读](https://huggingface.co/blog/qwen4)和源码中的 `select_compression_indices`。

### 索引键与主 K/V {#34-索引键与主-kv}

QSA 将每 4 个连续 token 的索引 Key 压缩为一个块级摘要，用于筛选相关的历史数据块。主 KV Cache 仍完整保存每个 token 的 K 和 V。选中某个数据块后，主注意力会读取其中全部 4 个 token 的原始 K/V，分别计算注意力权重。

### 1M 上下文 {#35-1m-上下文}

[模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B#model-overview)声明原生支持 1048576 个位置，对应配置中的 `max_position_embeddings = 2^20`。这是模型声明的原生窗口，无法从 512 个块、每块 4 个位置或 RoPE 维度推导出来。一次请求通常按系统提示、历史消息、文本与视觉输入、工具返回和生成内容的合计位置数计算。例如，已有 1000000 个位置时，按该窗口还剩 48576 个位置，实际可生成量还受服务输出上限和可用显存限制。

QSA 降低使用长窗口的成本。对长度为 $N$ 的历史，单步生成需对约 $N/4$ 个块打分，但主注意力只需对最多 2048 个完整块内位置和至多 3 个尾部位置计算精细分数。30 层 GDN 的递归状态大小则不随 $N$ 增长。索引打分仍随 $N$ 增长，若对预填充的所有查询逐一遍历此前的块，索引部分仍有二次增长项。1M 窗口也不保证每项长距离检索都准确。

### KV Cache 空间计算 {#36-kv-cache-空间计算}

按单请求、BF16（每个元素 2 字节）计算，10 层 QSA 每个 token 保存 **20 KiB 主 K/V**，每 4 个 token 另存 **2560 字节的块索引键**。

- **主 K/V**：10 层 × 2（K 和 V）× 2 个 KV 头 × 256 维 × 2 字节 = 20 KiB/token。
- **索引键**：10 层 × 1 个共享键头 × 128 维 × 2 字节 = 2560 字节/块，平均每个 token 占 640 字节。

| 上下文长度 | 主 K/V | 块索引键 | 合计 |
| --- | ---: | ---: | ---: |
| 32K | 640 MiB | 20 MiB | 660 MiB |
| 256K | 5 GiB | 160 MiB | 5.15625 GiB |
| 1M | 20 GiB | 640 MiB | 20.625 GiB |

**缓存总量与单步选中量不同**。以 1M 个位置为例，单步选中 512 个完整块，对应 2048 个位置，主 K/V 合计 40 MiB。下一步可能选中其他块，因此仍需保留全部历史 K/V。表中未计 GDN、PLE 状态和显存分配开销，详见[PD 分离时的状态交接](#310-pd-分离时的状态交接)。

### RoPE 与相对位置编码 {#37-rope-与相对位置编码}

注意力先用 Q 和 K 算出各位置的权重，再按权重对 V 求和。令位置 $i$ 的查询为 $q_i$、位置 $j$ 的键为 $k_j$，位置旋转矩阵为 $R_i$ 和 $R_j$。[RoFormer 论文](https://arxiv.org/abs/2104.09864)利用旋转矩阵的性质，将两个绝对位置的影响化为相对位移。

<div style="text-align:center">

$$
(R_i q_i)^\top(R_j k_j)=q_i^\top R_{j-i} k_j \qquad (1)
$$

</div>

例如，图像中两个块分别位于第 3 行与第 5 行，同时向下移动一行后，纵向间距仍为 2。二维 RoPE 分别编码行、列差异。Q/K 的点积已经包含相对位置，V 直接承载要汇总的内容即可。若也按各位置的角度旋转 V，求和时不同来源的值会带着不同旋转，改变输出的含义。V 仍可能通过输入的位置嵌入和前层的计算携带位置信息。

| 路径 | 每头宽度 | 每头应用 RoPE 的维度 | 不旋转的维度 |
| --- | ---: | ---: | ---: |
| 视觉自注意力 Q/K | 72 | 72，按空间坐标编码 | 0 |
| QSA 主注意力 Q/K | 256 | 64 | 192 |
| QSA 索引器 Q/K | 128 | 64 | 64 |
| GDN | 128 | 不经过这套 RoPE | 128 |

语言主注意力的旋转宽度由 `head_dim × partial_rotary_factor = 256 × 0.25 = 64` 得到。索引器复用同一组 64 维旋转参数，所以占比为 50%。未旋转部分仍参与点积。将向量拆成旋转部分 $r$ 和直通部分 $u$ 后，分数中既有显式相对位置项，也有不随本次旋转角变化的匹配项。

<div style="text-align:center">

$$
s_{ij}=(q_i^r)^\top R_{j-i} k_j^r+(q_i^u)^\top k_j^u \qquad (2)
$$

</div>

这里省略了缩放与掩码。部分旋转提供了保留两类匹配的设计自由度。[Qwen 团队架构报告第 2.1 节](https://arxiv.org/pdf/2608.30320#page=4)记录了去掉 RoPE 后出现更多无法正常终止的生成，也解释了索引器与主注意力对齐旋转宽度的做法。该实验没有证明 64 维在 Qwen4-35B-A3B 上优于所有其他宽度。

### 四路门控残差（GR）与 n-gram 嵌入 {#38-四路门控残差gr与-n-gram-嵌入}

<div style="text-align:center; margin:1em 0;">
<img src="/images/qwen4/Qwen4-Residual.png" alt="四路残差的门控读取与写回，以及第 2 层中的 PLE" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">四路残差的门控读取与写回，以及第 2 层中的 PLE</p>
</div>

[查看残差与 PLE 详细图 SVG](/images/qwen4/Qwen4-Residual.svg)

#### 四路门控残差（Gated Residual）

GR（Gated Residual）用两组门控调节信息在层间的传递。读取门决定从每条残差流中取出哪些特征，写回门决定每条流接收多少更新。

模型将输入嵌入复制成 4 条残差流，每条 2048 维。注意力和 MoE 各自通过 GR 读取和写回，**每个子层只计算一次**。

| 步骤 | 计算过程 |
| --- | --- |
| 读取 | 四路分别做 RMSNorm，按特征加权后取均值，得到 2048 维输入 |
| 计算 | 执行一次 GDN、QSA 或 MoE，输出 2048 维向量 |
| 写回 | 用 4 个独立系数缩放同一份输出，分别加回原来的四条残差流 |

例如，某个特征的子层输出为 2，四路写回系数分别为 0.25、0.5、1、1.5，四路就分别在原值上增加 0.5、1、2、3。这样，有的分支能更多地保留早期信息，有的分支能更快地吸收新特征。

读取门用 8192 → 256 → 8192 的投影生成权重。256 维瓶颈仅用于计算门控系数，线性权重参数量为直接投影的 $\frac{1}{16}$。四路残差可以保留不同深度的特征，具体分工由训练形成（[GR 设计与实验](https://arxiv.org/pdf/2608.30320#page=10)）。

#### 第 2 层的 n-gram 嵌入（PLE）

模型用最近 2 个和 3 个 token 的 ID 各做 8 路哈希，得到 16 个查表索引。每路取出一个 128 维向量，拼成 2048 维，经门控和短卷积后注入四路残差。查表只依赖 token ID，可在第 1 层计算时预取（[PLE 放置实验](https://arxiv.org/pdf/2608.30320#page=14)）。

整张表约有 16 × 1000 万 × 128 = **20.48B** 个参数，但每个 token 仅读取 16 行，BF16 下共 4 KiB。[官方模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B#model-overview)将约 35B 的主干、约 20B 的嵌入表和约 2B 的 MTP 分开统计，合计约 57B。

### GDN 与 MoE {#39-gdn-与-moe}

- **GDN** 用递归矩阵和短卷积窗口保留历史。30 层的 FP32 递归矩阵共占 60 MiB，容量不随序列长度增长，卷积窗口另计。
- **MoE** 每层从 256 个路由专家中选 8 个，再加 1 个共享专家。每个专家使用 2048 → 512 → 2048 的 SwiGLU。40 层专家矩阵共约 32.34B 参数，每个 token 激活其中约 1.13B。

### PD 分离时的状态交接 {#310-pd-分离时的状态交接}

Prefill（P）处理提示词，Decode（D）逐步生成后续 token。假设 P 端处理完 $N$ 个位置并采样出首个 token `y1`，此时缓存只覆盖提示词。D 端接收缓存后，将 `y1` 作为第 $N + 1$ 个位置的输入，更新状态并采样 `y2`。

<div style="text-align:center; margin:1em 0;">
<img src="/images/qwen4/Qwen4-PD.png" alt="Qwen4 的 PD 分离流程与 32K 提示词下的分项传输容量" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">Qwen4 的 PD 分离流程与 32K 提示词下的分项传输容量</p>
</div>

[查看 PD 分离流程图 SVG](/images/qwen4/Qwen4-PD.svg) · [高清 PNG](/images/qwen4/Qwen4-PD.png)

**P 端需要生成全量 K/V，但每个查询只对入选位置计算注意力**。索引器负责选块，主注意力汇总对应的 V，生成后续层所需的表示。短前缀全部入选时，计算等价于因果全注意力。D 端每步都会重新选块，因此只传最后一次入选的 512 个块无法恢复完整历史。

下表按单请求、32768 个有效位置、两端已加载相同权重且无可复用前缀估算。除递归矩阵使用 FP32 外，其余浮点缓存均按 BF16 计算。

| 模块 | D 端需要恢复的数据 | 合计容量 |
| --- | --- | ---: |
| QSA × 10 | 全部主 K/V | 640 MiB |
| QSA 索引器 × 10 | 每层 8192 个块索引键，本例无尾块 | 20 MiB |
| GDN × 30 | 最新递归矩阵 | 60 MiB |
| GDN × 30 | 每层 4 列卷积窗口 | 1.875 MiB |
| PLE × 1 | 9 列卷积历史及最近两个 token ID | 约 144 KiB |
| 请求信息 | 首个 token、序列长度、位置偏移、缓存映射和采样状态 | 取决于协议 |

主要状态合计约 **722 MiB**。若提示词长度不能被 4 整除，还需交接未满块的索引键和位置信息。模型权重和完整 n-gram 表无需逐请求传输。[共享缓存或前缀复用](https://docs.vllm.ai/en/latest/features/disagg_prefill/)可以减少实际网络传输量。

### 推理部署要点 {#311-推理部署要点}

- **前缀复用**：命中的前缀若终止于块中间，必须恢复对应的索引尾块。GDN 还需要该位置的状态快照，或从较早快照重算。主干四路残差随当前 token 在层间传递，无需像 K/V 一样为全部历史存四份。
- **性能验证**：同一批量与精度下，分别记录 Prefill 延迟、Decode 单步延迟、索引扫描时间、主 K/V 和 PLE 的驻留位置。只有确认推理后端实际执行稀疏读取，才能把逻辑选择预算与设备访存收益联系起来。

## 实现与资料 {#312-实现与资料}

- [Qwen4-35B-A3B 模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)和[配置文件](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)给出模型尺寸、注意力预算、专家数量和 MTP 版本说明。
- [Transformers 配置适配](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/configuration_qwen4_moe.py)与[前向代码](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)可查阅 `Qwen4MoeTextQSAIndexer`、`Qwen4MoeTextPLELayer` 和 `Qwen4MoeTextGatedResidual`。
- [Hugging Face 的 Qwen4 架构解读](https://huggingface.co/blog/qwen4)说明了分块选择、四路残差与 PLE 的执行方式。
- [Gated Delta Networks 原论文](https://arxiv.org/abs/2412.06464)介绍了 GDN 的状态衰减与 Delta 更新。
