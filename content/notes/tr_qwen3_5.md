---
title: "Qwen3.5 模型结构"
date: 2026-12-22
draft: false
weight: 7450
tags: ["TechReport"]
math: true
toc: true
summary: "以 Qwen3.5-35B-A3B 为例，解析视觉编码、混合注意力与专家路由，推导 GDN 状态更新和推理缓存占用，并对照 Qwen3.6 的公开配置与权重。子标签：Qwen3.5、Gated DeltaNet、Mamba2、MoE、KV Cache、PD 分离、Qwen3.6。"
---

**Qwen3.5-35B-A3B 的语言主干有 40 层，其中 30 层用 Gated DeltaNet（GDN）更新固定大小的状态，10 层用全注意力访问历史 K/V**。 每层都有混合专家网络（MoE）。每个 token 经过全部 40 层，在每层执行 8 个路由专家和 1 个共享专家。

图中 B 表示批大小，T 表示合并视觉特征后的序列长度，I 表示前馈网络中间维度。×N 表示结构连续重复 N 次，各层权重独立。

## Qwen3.5 系列概览

[官方合集](https://huggingface.co/collections/Qwen/qwen35)中的八种代表性规模都带视觉编码器。语言主干每四层中有三层 Gated DeltaNet（GDN）和一层门控全注意力。Dense 与 MoE 的区别在前馈网络。表中按基础结构归类，省略同一规模的 Base 和量化版本。模型名链接到官方配置。

| Qwen3.5 | 视觉层数 | 语言层数 | GDN / 全注意力 | 隐藏维度 | 前馈网络 |
| --- | ---: | ---: | ---: | ---: | --- |
| [0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json) | 12 | 24 | 18 / 6 | 1024 | Dense，I = 3584 |
| [2B](https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/config.json) | 24 | 24 | 18 / 6 | 2048 | Dense，I = 6144 |
| [4B](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json) | 24 | 32 | 24 / 8 | 2560 | Dense，I = 9216 |
| [9B](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json) | 27 | 32 | 24 / 8 | 4096 | Dense，I = 12288 |
| [27B](https://huggingface.co/Qwen/Qwen3.5-27B/blob/main/config.json) | 27 | 64 | 48 / 16 | 5120 | Dense，I = 17408 |
| [35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json) | 27 | 40 | 30 / 10 | 2048 | MoE，256 选 8 + 1 共享 |
| [122B-A10B](https://huggingface.co/Qwen/Qwen3.5-122B-A10B/blob/main/config.json) | 27 | 48 | 36 / 12 | 3072 | MoE，256 选 8 + 1 共享 |
| [397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/config.json) | 27 | 60 | 45 / 15 | 4096 | MoE，512 选 10 + 1 共享 |

## Qwen3.5-35B-A3B 的前向传播

[官方模型卡](https://huggingface.co/Qwen/Qwen3.5-35B-A3B)将语言模型标为总参数约 350 亿、每个 token 激活约 30 亿。**40 层语言主干每次都执行，稀疏选择发生在每层的专家内部**。 视觉编码器根据输入是否包含图像或视频执行。

<div style="text-align:center; margin:1em 0;">
<img src="/images/qwen3_5/Qwen3.5-35B-A3B.png" alt="35B-A3B 的视觉分支、语言主干与缓存类型" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">35B-A3B 的视觉分支、语言主干与缓存类型</p>
</div>

[查看前向传播图 SVG](/images/qwen3_5/Qwen3.5-35B-A3B.svg)

视觉编码器有 27 层，隐藏维度 1152。Merger 将空间上相邻的 2 × 2 个视觉特征合并为一个 2048 维向量，填入语言序列的视觉占位位置。与 [Qwen3-VL-8B](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/main/config.json) 不同，[35B-A3B 配置](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json)中的 `deepstack_visual_indexes` 为空，没有额外的三路中间视觉特征注入。

语言主干由 10 组相同结构组成。按索引从 0 计数，层 0、1、2 使用 GDN，层 3 使用门控全注意力。此后每隔 4 层出现一次全注意力，直到层 39。输出端经 RMSNorm 和独立的 `lm_head` 将 2048 维特征投影到 248320 维词表。配置还声明了 1 层辅助多 token 预测（MTP），单独计数。

### 从视觉块到词表得分

<div style="text-align:center; margin:1em 0;">
<img src="/images/qwen3_5/Qwen3.5-35B-A3B-detailed.png" alt="Qwen3.5-35B-A3B 详细前向传播图，涵盖视觉编码、图文融合、混合注意力和专家路由" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">Qwen3.5-35B-A3B 详细前向传播图，涵盖视觉编码、图文融合、混合注意力和专家路由</p>
</div>

[放大查看 SVG 详细图](/images/qwen3_5/Qwen3.5-35B-A3B-detailed.svg) · [查看高清 PNG](/images/qwen3_5/Qwen3.5-35B-A3B-detailed.png)

图中的橙色连线表示残差。视觉侧和语言侧各有两次残差相加，但归一化、注意力和前馈网络的实现不同。

- **视觉编码**。三维卷积按时间、高度、宽度切分输入，卷积核与步长均为 2 × 16 × 16。每个视觉块映射为 1152 维，叠加插值后的位置嵌入。每层先做 LayerNorm，再通过一次投影生成 Q、K、V。每个分支分成 16 个 72 维的头，只有 Q 和 K 应用二维旋转位置编码。视觉 MLP 通过 GELU 连接两个线性层。
- **图文融合**。以预处理后的一张 448 × 448 图像为例，空间网格有 28 × 28 = 784 个视觉块。Merger 先做 LayerNorm，再将相邻 2 × 2 个块拼成一个 4608 维向量。经过两次投影和 GELU 后，得到 196 个 2048 维视觉向量，替换序列中对应位置的占位嵌入。
- **语言解码**。每组先连续执行 3 个完整的 A 层，再执行 1 个完整的 B 层。每一层都执行自己的 MoE。全注意力中的 Q 和 K 每头仅有 64 维参与旋转。最后一层输出经过 RMSNorm 和词表投影，得到各位置的 logits。

图中尺寸依据[官方配置](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json)和 [Transformers 前向实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py)整理。

## 两类注意力与共用的前馈结构

<div style="text-align:center; margin:1em 0;">
<img src="/images/qwen3_5/Qwen3.5-Layers.png" alt="35B-A3B 两类注意力的内部计算及 MoE 的两个分支" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">35B-A3B 两类注意力的内部计算及 MoE 的两个分支</p>
</div>

[查看解码层细节图 SVG](/images/qwen3_5/Qwen3.5-Layers.svg)

根据 [Transformers 前向实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py)，以下投影尺寸均表示单个 token 的输入和输出宽度。

| 模块 | 关键投影 | 计算过程 |
| --- | --- | --- |
| GDN 的 QKV | `in_proj_qkv` 2048 → 8192 | Q 和 K 各 16 × 128，V 为 32 × 128。先经过核宽为 4 的逐通道因果卷积和 SiLU，再拆分 Q、K、V。每组 Q/K 对应两个 V 头 |
| GDN 的控制分支 | `in_proj_a`、`in_proj_b` 各 2048 → 32，`in_proj_z` 2048 → 4096 | a 控制历史状态衰减，b 控制新信息写入，z 参与输出门控。最后通过 `out_proj` 从 4096 维回到 2048 维 |
| 全注意力的 Q 与门控 | `q_proj` 2048 → 8192 | 按头拆出 4096 维查询和 4096 维门控信号。真正参与注意力的查询头为 16 个，每头 256 维 |
| 全注意力的 K、V | `k_proj`、`v_proj` 各 2048 → 512 | 每 8 个查询头共享一组 K/V。Q、K 先归一化，每头 256 维中的 64 维参与旋转位置编码 |
| 全注意力的输出 | `o_proj` 4096 → 2048 | 将 GQA 输出与 sigmoid 门控逐元素相乘，再投影回残差宽度 |

两类层中都有两次残差相加。第一次将注意力输出加到层输入上，得到 h。第二次将 MoE 输出加到 h 上。MoE 的两个分支接收相同的归一化输入。

- **路由分支**从 256 个专家中选 8 个，将其输出按路由权重加权求和。
- **共享分支**固定执行 1 个共享专家，用独立的 sigmoid 门控调节输出，再与路由分支相加。

每个专家都是中间维度为 512 的 SwiGLU。单个专家的三个矩阵共 `3 × 2048 × 512 = 3,145,728` 个参数。40 层全部 257 个专家的矩阵合计约 **323.38 亿**个参数。一个 token 实际经过的 9 个专家跨 40 层合计约 **11.32 亿**个参数。后者仅统计专家矩阵，完整激活参数还包括注意力、输出投影等模块。部署时仍需为所有专家安排权重存储。

## Gated DeltaNet 的记忆与更新

GDN 将过去的键值关联写入一个固定大小的矩阵。每一步都先衰减旧记忆，随后根据当前键对应的预测误差修正矩阵。**衰减控制保留多少旧信息，误差更新控制本次该写入什么**。 这两种操作分别由模型为当前输入生成的系数控制。

### 从 Mamba2 和 DeltaNet 到 GDN

**Qwen3.5-35B-A3B 的语言主干没有独立的 Mamba 层**。 [模型配置](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json)将 40 层分为 30 层 `linear_attention` 和 10 层 `full_attention`。前者由 GDN 实现，后者使用门控全注意力。配置中的 `mamba_ssm_dtype` 指定递归状态的精度，不能据此推断还有第三种解码层。

<div style="text-align:center; margin:1em 0;">
<img src="/images/qwen3_5/Qwen3.5-GDN-origins.png" alt="Mamba2 的状态衰减与 DeltaNet 的误差修正共同构成 GDN" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">Mamba2 的状态衰减与 DeltaNet 的误差修正共同构成 GDN</p>
</div>

[查看 GDN 技术演进图 SVG](/images/qwen3_5/Qwen3.5-GDN-origins.svg)

[线性注意力](https://arxiv.org/abs/2006.16236)可以把历史键值关联累积到固定大小的矩阵中。随着写入次数增加，多个相似的键可能互相干扰。[GDN 论文第 3.1 节](https://arxiv.org/html/2412.06464v1#S3.SS1)将两种互补的更新机制结合起来。

| 机制来源 | 解决的问题 | 在 Qwen3.5 的 GDN 中如何实现 |
| --- | --- | --- |
| [Mamba](https://arxiv.org/abs/2312.00752) 与 [Mamba2](https://arxiv.org/abs/2405.21060) 的选择性状态更新 | 上下文切换时，过时的信息仍会影响后续预测 | `in_proj_a`、`A_log` 和 `dt_bias` 共同决定保留系数 α。每个头独立衰减整张旧矩阵 |
| [DeltaNet](https://arxiv.org/abs/2406.06484) 的误差修正 | 同一键对应的值变化时，直接累加会混合新旧值 | 先用当前键读出预测值，再用 `in_proj_b` 产生的 β 调节写入量，沿当前键的方向修正误差 |

例如，配置文件把某个服务的端口从 8000 改为 9000。用键值记忆做类比，单纯累加会留下两个端口的贡献，整体衰减又可能削弱同一头里其他服务的信息。GDN 可以保留大部分旧状态，再对该服务对应的预测误差做定向修正。若两个键很相似，修正仍可能影响其他关联。

### 混合主干的收益与取舍

- **长上下文下减少缓存增长**。 在头数和维度固定时，GDN 的单步更新只读写固定大小的状态。以本模型每层全注意力的 2 个 KV 头、每头 256 维和 BF16 精度为例，每层每个 token 增加 2 KiB 的 K/V。若 40 层全部沿用这一全注意力配置，增量为 80 KiB/token。实际只有 10 层保留历史 K/V，增量为 20 KiB/token，减少了 75%。这是 K/V 增量的理论对比，未计入 30 层 GDN 的固定状态。
- **减少逐步解码时的历史读取**。 GDN 每步读取短卷积窗口和递归矩阵，无需遍历全部历史位置。预填充时还可用分块并行算法处理已知序列。实际速度取决于上下文长度、批量、算子实现和硬件带宽。
- **保留按位置检索的能力**。 固定大小的矩阵会压缩历史，无法保证逐位置还原。每组的第 4 层仍能直接访问历史 K/V。短上下文下固定状态的开销也可能超过省下的 K/V，整套模型的缓存仍随序列长度增长。

### 单层 GDN 的完整前向传播

<div style="text-align:center; margin:1em 0;">
<img src="/images/qwen3_5/Qwen3.5-GDN-detailed.png" alt="Qwen3.5-35B-A3B 的 GDN 逐步解码，包含 Q、K、V、a、b、z 六路形状及卷积和递归状态的更新" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">Qwen3.5-35B-A3B 的 GDN 逐步解码，包含 Q、K、V、a、b、z 六路形状及卷积和递归状态的更新</p>
</div>

[放大查看 SVG 详细图](/images/qwen3_5/Qwen3.5-GDN-detailed.svg) · [查看高清 PNG](/images/qwen3_5/Qwen3.5-GDN-detailed.png)

图中展示一个 GDN 层处理一个新 token 的过程。B 为批大小，当前输入长度 T = 1。下表保留 T，方便对照预填充时的张量形状。[Transformers 实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py)从同一份归一化输入 `[B, T, 2048]` 计算四个投影。Q、K、V 共用一个投影，a、b、z 分别独立投影。

| 分支 | 投影或拆分后的形状 | 进入计算时的形状 | 用途 |
| --- | --- | --- | --- |
| Q | [B, T, 2048] | [B, T, 16, 128] → 逻辑上 [B, T, 32, 128] | 逐头做 L2 归一化，再除以 √128，用于读取新状态 |
| K | [B, T, 2048] | [B, T, 16, 128] → 逻辑上 [B, T, 32, 128] | 逐头做 L2 归一化，用于预测和修正 |
| V | [B, T, 4096] | [B, T, 32, 128] | 提供每个值头的写入目标 |
| a | [B, T, 32] | α 为 [B, T, 32] | 每个值头一个保留系数，乘到该头的整个旧矩阵上 |
| b | [B, T, 32] | β 为 [B, T, 32] | 每个值头一个写入系数，调节误差修正幅度 |
| z | [B, T, 4096] | [B, T, 32, 128] | 逐元素调节输出，不写入递归矩阵 |

Q/K 的头数从 16 到 32 表示共享关系。例如 V 头 0 和 1 共用 Q/K 头 0，V 头 2 和 3 共用 Q/K 头 1。两个值头各自保留一份递归矩阵。普通实现可以重复 Q/K，融合算子可以直接按头索引读取。

#### 卷积状态 C 的更新

`in_proj_qkv` 将输入投影到 8192 维，再转置为 `[B, 8192, T]`。记当前列为 u(t)。每个通道只沿时间轴做核宽为 4 的因果卷积。缓存保存卷积前的投影列，a、b、z 绕过此卷积。

```text
更新前 C(t−1)   [u(t−4), u(t−3), u(t−2), u(t−1)]
更新后 C(t)     [u(t−3), u(t−2), u(t−1), u(t)  ]
当前卷积输出     SiLU(逐通道卷积(C(t)))
```

序列开始时缺少的历史列补零。图中按四列窗口展示。只存三列历史的实现会临时拼入当前列，计算后留下最新三列，下一步使用的卷积输入相同。卷积和 SiLU 完成后，按 2048、2048、4096 拆出 Q、K、V。

#### 递归状态 S 的更新与门控输出

每层维护 `[B, 32, 128, 128]` 的递归状态。预填充结束时留下每个头的最终矩阵，随后每个解码步骤都先更新矩阵，再用当前查询读取。图中采用论文的“值 × 键”布局。Transformers 的参考递归函数按“键 × 值”存储，矩阵是下文 S 的转置。两种布局在本模型中的形状都是 128 × 128，但乘法方向不同。

控制分支计算 `g = −exp(A_log) × softplus(a + dt_bias)`、`α = exp(g)` 和 `β = sigmoid(b)`。读出后，每头分别计算 `RMSNorm(o) × SiLU(z)`，将 32 个头拼成 4096 维，再通过 `out_proj` 投影回 2048 维，与进入本子层前的残差相加。

### 单头状态更新示意

<div style="text-align:center; margin:1em 0;">
<img src="/images/qwen3_5/Qwen3.5-GDN.png" alt="单个头的 GDN 状态更新，绿色回路传递最新状态" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">单个头的 GDN 状态更新，绿色回路传递最新状态</p>
</div>

[查看 GDN 状态更新图 SVG](/images/qwen3_5/Qwen3.5-GDN.svg)

### 一个头在一个时间步的计算

以下沿用 Yang、Kautz 和 Hatamizadeh 的 [GDN 论文第 3.1 节公式（8）](https://arxiv.org/html/2412.06464v1#S3.SS1)，把矩阵乘法展开为四步。令查询和键为列向量，状态矩阵按“值维度 × 键维度”排列。35B-A3B 的每个状态矩阵为 128 × 128。以下公式聚焦递归核心，省略查询缩放、输出归一化和输出门控。

<div style="text-align:center">

$$
\begin{aligned}
A_t &= \alpha_t S_{t-1} \\
e_t &= v_t - A_t k_t \\
S_t &= A_t + \beta_t e_t k_t^\top \\
o_t &= S_t q_t
\end{aligned} \qquad (1)
$$

</div>

1. **衰减**。保留系数 α 越接近 1，旧状态保留得越多。实现中的 `in_proj_a` 参与计算对数衰减量 g，α = exp(g)。
2. **预测**。用键 k 从衰减后的矩阵 A 读出预测值。当前值 v 与预测值之差就是误差 e。
3. **写入**。误差与键的外积给出修正方向。写入系数 β 由 `in_proj_b` 的输出经过 sigmoid 得到。β 越接近 0，本次修正越小。
4. **读取**。用查询 q 读取更新后的状态。实现再通过 `in_proj_z` 控制输出强度。这个输出门与 α、β 的作用不同。

**数值示例**　将一个头简化为标量，令旧状态为 4，键和查询均为 1，目标值为 10。取 α = 0.5、β = 0.75，先得到 2，再算出误差 10 − 2 = 8，最后得到新状态 2 + 0.75 × 8 = 8。若目标值已经等于预测值，误差为零，本步就只保留衰减后的状态。

### 训练、预填充与逐步解码

在逐 token 解码中，GDN 只需读取上一步的状态。对长度为 T 的序列，在头数与维度固定时，递归核心处理整段的计算量随 T 线性增长，单步更新成本不随历史长度增长。训练与预填充已知一段连续输入，可用论文中的分块并行算法在块内并行计算、在块间传递等价状态。

全注意力能直接访问各历史位置的 K/V。GDN 将多个位置写入同一矩阵，相关的键可能相互干扰，无法保证从最终矩阵恢复任意历史位置。混合主干每四层保留一次全注意力，为模型提供直接读取历史位置的路径。**整个模型的缓存仍会随上下文增长**。

## 增量解码与 PD 分离

**GDN 计算 K 和 V，但只保留更新后的递归矩阵与短卷积状态**。 全注意力层逐位置保留历史 K/V。两种缓存均需在 Prefill 和 Decode 之间衔接。以下按单请求、无并行复制、无前缀快照、只保留最新递归状态估算。

| 缓存 | 单层逻辑形状或计算式 | 主干合计 |
| --- | --- | --- |
| 30 层 GDN 递归状态 | 32 × 128 × 128，FP32 每层 2 MiB | 60 MiB，与序列长度无关 |
| 30 层 GDN 卷积状态 | 按 8192 通道、4 个位置、BF16 估算 | 约 1.875 MiB，实际窗口布局取决于引擎 |
| 10 层全注意力 K/V | 每个 token 的 K 和 V 共 2 × 2 头 × 256 维 × 2 字节 | BF16 每 token 20 KiB，随长度线性增长 |

例如，32,768 个位置对应 640 MiB 的 K/V，加上两类 GDN 状态约 **702 MiB**。262,144 个位置对应 **5 GiB 的 K/V**，GDN 最新状态仍约 62 MiB。这里按合并后的语言序列长度计数，包括视觉 token。估算不含权重、临时张量、显存分配开销或辅助预测分支。

预填充（Prefill）与解码（Decode）分离部署时，Decode 实例若要免重算地接续请求，就需要获得上述三类状态及对应的序列位置。仅传输 10 层的 K/V 无法恢复其余 30 层的历史信息。前缀复用若要支持多个历史截断点，还需额外保存对应位置的 GDN 状态，或从较早的快照重算。

## 与 Qwen3、Qwen3-Next 的结构对照

关于稠密模型和混合专家模型的前向传播，参见[《Qwen3 模型结构》]({{< relref "tr_qwen3_4b.md" >}})。

| 语言主干 | GDN 层 | 全注意力层 | 每层路由专家 | 共享专家 | BF16 KV 每 token |
| --- | ---: | ---: | --- | ---: | ---: |
| [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json) | 0 | 48 | 128 选 8 | 0 | 96 KiB |
| [Qwen3-Next-80B-A3B](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B/blob/main/config.json) | 36 | 12 | 512 选 10 | 1 | 24 KiB |
| Qwen3.5-35B-A3B | 30 | 10 | 256 选 8 | 1 | 20 KiB |

最后一列仅表示随序列长度增加的缓存，不含 GDN 固定状态。三个模型的全注意力每层每个 token 均保存 512 个 K 元素和 512 个 V 元素，缓存增量的差异来自全注意力层数。


## Qwen3.6 官方技术资料解读

官方仓库记录了 2026 年 4 月 16 日发布的 [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) 和 4 月 22 日发布的 [Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B)。下表按相同规模跨代核对，列出的结构参数在各自两代配置中一致。

| 结构参数 | [3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json) 与 [3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/config.json) | [3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B/blob/main/config.json) 与 [3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B/blob/main/config.json) |
| --- | --- | --- |
| 视觉编码器 | 27 层，宽度 1152 | 27 层，宽度 1152 |
| 语言主干 | 10 组，30 层 GDN + 10 层全注意力 | 16 组，48 层 GDN + 16 层全注意力 |
| 隐藏维度 | 2048 | 5120 |
| 全注意力 Q / KV 头 | 16 / 2，每头 256 维 | 24 / 4，每头 256 维 |
| 前馈网络 | MoE，256 选 8 + 1 共享，专家中间维度 512 | Dense，中间维度 17408 |
| BF16 KV 增量 | 20 KiB/token | 64 KiB/token |

**前文的 35B-A3B 主干图同样适用于 Qwen3.6-35B-A3B**。 同等缓存精度、窗口布局和序列长度下，两代 35B-A3B 的主干缓存估算相同。

## GDN 论文与实现索引

1. Katharopoulos 等，2020，[Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236)。线性注意力的递归形式。
2. Yang 等，2024，[Parallelizing Linear Transformers with the Delta Rule over Sequence Length](https://arxiv.org/abs/2406.06484)。Delta 规则及序列分块并行。
3. Yang、Kautz、Hatamizadeh，2024，[Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464)。门控 Delta 规则、并行算法和混合架构实验。
4. [Hugging Face Transformers 的 Qwen3.5 MoE 实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py)。可搜索 `in_proj_qkv`、`in_proj_a`、`in_proj_b` 和 `shared_expert_gate` 对照投影与门控。
