---
title: "Qwen3.8-Next 报告总结"
date: 2026-12-25
draft: false
aliases: ["/notes/tf_qwen38_next/"]
weight: 7450
tags: ["TechReport"]
math: true
toc: true
summary: "Qwen3.8-Flash-Next 如何用 GDN 和 QSA 降低长上下文开销，用门控残差和 N-gram 嵌入扩展容量，以及这些改动如何影响 Muon 的学习率、批大小和训练稳定性。"
---

> paper: [https://arxiv.org/abs/2608.30320](https://arxiv.org/abs/2608.30320)
## 摘要总结

### 模型结构信息

* Qwen3.8-Flash-Next 是 MoE 模型，总参数量为 125B，每个 token 激活 6B 参数。
* **N-gram 嵌入表**：额外配备 51B 参数的 N-gram 嵌入表，这些嵌入表保存在主机内存中，在不显著增加每 token FLOPs 和延迟的情况下扩展容量。
* **混合注意力**：模型按层交替使用 Gated DeltaNet（GDN）和全局注意力，每四层包含一层全注意力。
* **QSA**：以微块（micro-block）粒度**对上下文进行评分**，并使用**压缩后的轻量级索引器**完成选择。
* **残差流**：**残差流被扩展为四个分支**，再通过逐元素门控读取，报告将该设计称为 Gated Residual（GR）。

### 训练策略

* 在**继续预训练阶段**，这些全注意力层被替换为 Qwen Sparse Attention（QSA）。
* **新架构与 Muon 优化器共同将**最优学习率和批大小推向更大的取值，使批大小预热变得没有必要，并显著改善压力测试下的稳定性。
* 训练稳定性方面：单独启用 GR 中的门控是相对于 Qwen3.5 架构提升稳定裕度的主要因素。

### 训练推理基础设施

* 使用 FlashQLA 实现 GDN，相较 Triton 基线实现（FLA）获得 2–3 倍前向加速和约 2 倍反向加速。
* Muon 也带来额外工程成本：其每参数 FLOPs 取决于**矩阵形状而非参数数量**，因此**数据并行梯度缓冲区**需要按估计的正交化成本重新划分。此外，拆分融合参数后，优化器步骤会分解为大量小内核，因此整个步骤被捕获到 CUDA Graph 中。
* QSA 通过将键序列压缩 $r$ 倍，将索引器成本从 $O(n^2)$ 降至 $O(n^2/r)$。
* QSA 的内核级 prefill 比密集注意力快 7.6 倍，decode 快 4.9 倍。

### 性能表现

* 在 14 个预训练基准上，该模型在 8 项上超过上一代 397B-A17B 模型，在其余基准上的差距最多为 2.6 分。
* 激活参数量约为上一代的三分之一，训练 token 数约为三分之一，训练 FLOPs 约为九分之一。

### 一些发现

* 扩大 N-gram 词表会持续降低损失，但下游准确率会逐渐饱和。
* 损失、基准、效率和稳定性共同构成一个设计问题。只有联合求解，才能得到同时更高效、更强且更稳定的方案。
* 从残差状态预测残差读取和写入权重只会带来很小的损失下降，却能明显提升基准表现。
* 将每个块限制为仅使用门控值最高的两个残差分支，在预训练损失上几乎没有代价，但继续训练后性能会下降。
* 从全注意力层中移除位置编码，在预训练阶段难以区分，却会影响后续生成质量。

## QSA 结构

### 标准线性注意力

线性注意力可以看作一种**快速权重记忆**，将键值关联存储于**矩阵状态**中。标准线性注意力去掉 softmax，递推写成：

<div style="text-align:center">

$$S_t=S_{t-1}+k_tv_t^\top,\qquad o_t=S_t^\top q_t \qquad (1)$$

</div>

展开得 $S_t=\sum_{i\le t}k_iv_i^\top$，于是 $o_t=\sum_{i\le t}(q_t^\top k_i)v_i$——与普通注意力只差把 $\exp(q^\top k)$ 换成线性核。

* **存储键值关联**

可以把 $S_t$ 看成一个键值存储器，$k_i$ 是检索键，$v_i$ 是存储内容。

* **写入**：通过外积 $k_iv_i^\top$ 将键和值关联起来，并累加到状态矩阵中。当两个向量都非零时，外积矩阵的各列都是 $k_i$ 的倍数，矩阵的秩为 1，因此称为秩一更新。
* **读取**：通过 $o_t=S_t^\top q_t=\sum_{i=1}^{t}(q_t^\top k_i)v_i$ 读取历史信息。其中，$q_t^\top k_i$ 是查询与历史键的匹配权重，决定了对应的 $v_i$ 对输出的贡献。

所有历史键值对共享同一个固定大小的矩阵，因此相似的键可能导致不同记忆之间相互干扰。

* **快速权重记忆**

模型自身参数是慢权重，梯度缓慢写入、推理时冻结。$S_t$ 是快速权重，在推理每一步由当前数据即时改写。线性注意力因此等价于一个在前向过程中现场学出来的联想矩阵。

* **缺陷**

固定大小的矩阵状态容量有限、写入互相串扰，只能软混合而无法精确检索任意历史 token，因此必须靠周期性全注意力层兜底。

### 门控 Delta

* Delta 规则本身是**误差修正学习**：写入前先算出“已有记忆给出的预测”与“想写入的目标”之差，只把这个差写进去。DeltaNet 在快速权重视角下引入线性注意力。
* 门控（衰减）来自状态空间模型与 Mamba 一系。Mamba 是**选择性状态空间模型**，递推为 $S_t=a_tS_{t-1}+b_tx_t$，衰减 $a_t$ 与输入 $b_t$ 都由当前数据算出。Mamba-2 进一步说明这类模型等价于**带对角衰减的线性注意力**。换句话说，Mamba-2 相当于“只有门控、没有 Delta”的线性注意力。
* 把两者合起来就是 Gated DeltaNet：在 Mamba-2 的门控之上加 Delta 规则。

<div style="text-align:center; margin:1em 0;">
<a href="/images/tf_qwen38_next/delta-comparison.html" title="查看大图"><img src="/images/tf_qwen38_next/delta-comparison.svg" alt="DeltaNet 按误差修正，Mamba-2 衰减后累加，GDN 衰减后再按误差修正" width="960" height="600" loading="lazy" style="display:block; margin:0 auto; max-width:100%; height:auto;"></a>
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">DeltaNet、Mamba-2 与 GDN 的状态更新对比<br>根据 <a href="https://arxiv.org/abs/2412.06464">Gated Delta Networks</a> 绘制 · <a href="/images/tf_qwen38_next/delta-comparison.html">查看大图</a></p>
</div>

### 混合注意力结构

对比全注意力和滑动注意力：

* 全注意力的 **token 混合成本**（跨位置交换信息的计算/访存代价）随**序列长度平方增长**，而且自回归生成期间的键值（KV）缓存**随长度线性增长**。
* 滑动窗口注意力**以有限的局部感受野替代全局访问**，从而降低计算和缓存消耗。然而窗口之外的信息只能通过**更深的网络间接传播**。

Qwen3.8 使用混合架构——GDN 与全局注意力混合：

1. GDN 将前缀压缩为固定大小的循环状态，并根据当前内容更新状态。
2. 交替插入的全局注意力层则保留直接 token 级检索能力。

每四层放置一层全注意力，其余三层使用 GDN。该安排在**效率和质量**之间取得了较好平衡，而周期性全注意力对**长上下文**性能尤为重要。

<div style="text-align:center; margin:1em 0;">
<img src="/images/tf_qwen38_next/Table-01_p05.png" alt="架构消融实验" loading="lazy" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">架构消融实验<br>Image source: <a href="https://arxiv.org/pdf/2608.30320#page=5">https://arxiv.org/pdf/2608.30320#page=5</a></p>
</div>

### GDN——Gated DeltaNet

对每个头，设 $q_t,k_t\in\mathbb{R}^{d_k}$、$v_t\in\mathbb{R}^{d_v}$。按照实现约定，GDN 维护状态 $S_t\in\mathbb{R}^{d_k\times d_v}$，并应用门控 Delta 规则：

<div style="text-align:center">

$$\tilde S_{t-1}=\alpha_t S_{t-1} \qquad (2)$$

</div>

<div style="text-align:center">

$$\tilde v_t=v_t-\tilde S_{t-1}^{\top}k_t \qquad (3)$$

</div>

<div style="text-align:center">

$$S_t=\tilde S_{t-1}+\beta_t k_t\tilde v_t^{\top} \qquad (4)$$

</div>

<div style="text-align:center">

$$y_t=S_t^{\top}q_t \qquad (5)$$

</div>

其中：

* $\alpha_t\in(0,1)$ 是数据相关的衰减。
* $\beta_t\in(0,1)$ 控制 Delta 更新。
* $y_t$ 是每个头的循环输出。

等价地，

<div style="text-align:center">

$$S_t=\alpha_t\left(I-\beta_t k_tk_t^{\top}\right)S_{t-1}+\beta_t k_tv_t^{\top} \qquad (6)$$

</div>

两个门控承担互补作用。衰减 $\alpha_t$ 全局控制已有状态的生命周期。Delta 项先估计与 $k_t$ 已关联的值，只写入残差误差。因此，**重复或相似的键会更新已有关联**，而不是不断累加无界外积。这种**有针对性的擦除与写入**操作使 GDN 区别于纯加性线性注意力。

**GDN 参数化**。给定归一化后的残差流输入 $x_t\in\mathbb{R}^d$，GDN 使用学习到的**投影**和**短深度因果卷积**计算内容特征：

<div style="text-align:center">

$$q_t=\operatorname{L2Norm}(\operatorname{SiLU}(\operatorname{ShortConv}(W_qx_t))) \qquad (7)$$

</div>

<div style="text-align:center">

$$k_t=\operatorname{L2Norm}(\operatorname{SiLU}(\operatorname{ShortConv}(W_kx_t))) \qquad (8)$$

</div>

<div style="text-align:center">

$$v_t=\operatorname{SiLU}(\operatorname{ShortConv}(W_vx_t)) \qquad (9)$$

</div>

短卷积在信息被压缩进循环状态之前提供显式的局部**归纳偏置**。L2 归一化约束 $q/k$ 的量级，并稳定秩一 Delta 转移。

> “归纳偏置”指模型无需从数据里学、结构本身就自带的先验。短卷积（核很小、因果）自带一条先验：相邻几个位置是相关的，局部模式值得显式建模。循环压缩有损且线性注意力本身没有局部性先验，所以在进入状态之前用便宜的短卷积把“邻近位置相关”这条先验显式补上。

写入强度和衰减参数化为：

<div style="text-align:center">

$$\beta_t=\sigma(W_\beta x_t) \qquad (10)$$

</div>

<div style="text-align:center">

$$\alpha_t=\exp\left[-\exp(A)\operatorname{softplus}(W_\alpha x_t+b_\alpha)\right] \qquad (11)$$

</div>

在各头独立应用循环后，头输出经过归一化，并由输入相关的输出门调制：

<div style="text-align:center">

$$o_t=W_o\left[\sigma(W_zx_t)\odot\operatorname{RMSNorm}(y_t)\right] \qquad (12)$$

</div>

原始 GDN 使用 SiLU 输出门，Qwen3.8 使用有界 sigmoid 门，并在实验中观察到持续提升。与 Qwen3-Next 一致，Qwen3.8 采用零中心 RMSNorm 约束 RMSNorm 权重增长。模型其他位置使用的 RMSNorm 层也统一采用相同形式。

<div style="text-align:center; margin:1em 0;">
<img src="/images/tf_qwen38_next/Figure-02_p03.png" alt="Gated DeltaNet token 混合器" loading="lazy" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">Gated DeltaNet token 混合器<br>Image source: <a href="https://arxiv.org/pdf/2608.30320#page=3">https://arxiv.org/pdf/2608.30320#page=3</a></p>
</div>

* 投影后的 query、key 和 value 流先经过短因果卷积。
* query 与 key 在进入门控 Delta 循环前进行 L2 归一化。
* 衰减门 $\alpha_t$ 和写入门 $\beta_t$ 控制循环更新，sigmoid 输出门调制零中心 RMS 归一化后的输出。

### QSA——Qwen Sparse Attention

**动机**：稀疏注意力通过只关注**重要上下文**，缓解长上下文场景下 softmax 注意力的二次计算瓶颈。DSA 使用**轻量级索引器**生成 token 级稀疏掩码，显著提升了推理速度。然而，随着序列长度增加，其 $O(n^2)$ 索引器的开销仍不可忽略。

为降低索引成本，Qwen3.8-Flash-Next 采用 QSA。QSA 使用**轻量级索引器**将序列压缩为**微块**表示，估计其重要性，并选择最相关上下文用于注意力计算。该设计在长输入上降低索引开销，同时兼顾任务性能和推理效率。与跨层共享索引的方法相比，QSA 的**层内序列压缩更少依赖跨层相似性**，因此更适合混合架构。

<div style="text-align:center; margin:1em 0;">
<img src="/images/tf_qwen38_next/Figure-03_p05.png" alt="QSA 结构概览（左为索引器，右为稀疏核心注意力）" loading="lazy" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">QSA 结构概览（左为索引器，右为稀疏核心注意力）<br>Image source: <a href="https://arxiv.org/pdf/2608.30320#page=5">https://arxiv.org/pdf/2608.30320#page=5</a></p>
</div>

上图展示了 QSA 架构。压缩轻量级索引器先以微块粒度估计上下文重要性，再**指导核心注意力模块**中的稀疏计算（通过索引器实现 attention 的稀疏计算）。

#### **压缩轻量级索引器**

给定输入隐藏状态 $x_i$，索引器采用 MQA 结构，包含 $H$ 个 query 头和 1 个共享 key 头。它首先应用独立轻量投影：

<div style="text-align:center">

$$\hat q_i^h=\operatorname{RMSNorm}(W_Q^hx_i),\qquad k_i=W_Kx_i \qquad (13)$$

</div>

为缩短序列，键被划分为每块 $r$ 个 token 的不重叠块，**并通过平均池化压缩**。设块 $b$ 的起始位置为 $p_b=b\cdot r$，对应压缩键为：

<div style="text-align:center">

$$\hat k_b=\operatorname{RMSNorm}\left(\operatorname{AvgPool}(k_{p_b:p_b+r-1})\right),\qquad 0\le b\lt \left\lceil\frac{n}{r}\right\rceil \qquad (14)$$

</div>

位置编码方面：

1. 每个索引器头的 128 维中有 **64 维**应用 partial RoPE，与核心注意力模块使用的旋转维度一致。
2. 键压缩在位置编码之前完成。因此，每个块先被汇总为内容表示，再被赋予一个块级位置。该顺序避免了**对具有不同旋转相位的 token 表示做平均**。**每个 query 保留其 token 位置 $i$，而每个压缩键被赋予其块的起始位置 $p_b$**：

<div style="text-align:center">

$$q_i^h=\operatorname{PRoPE}(\hat q_i^h,i),\qquad \bar k_b=\operatorname{PRoPE}(\hat k_b,p_b) \qquad (15)$$

</div>

随后通过块因果评分得到**块级重要性分数** $I$。对于 query token $i$ 和压缩块 $b$，将所有索引器头上的 ReLU 激活 query-key 相似度求和：

<div style="text-align:center">

$$I_{ib}=\begin{cases}\displaystyle\sum_{h=1}^{H}\operatorname{ReLU}\left(\left\langle q_i^h,\bar k_b\right\rangle\right),&p_b+r-1\le i,\\-\infty,&\text{otherwise}.\end{cases} \qquad (16)$$

</div>

**该块因果条件使每个 query 只能评分已经完整观测到的块**。给定 token 预算 $K$，每个 query 选择得分最高的压缩块。由于每块包含 $r$ 个 token，块预算为 $K_B=\lceil K/r\rceil$：

<div style="text-align:center">

$$B_i=\operatorname{TopK}_{K_B}(\{I_{ib}\}_b),\qquad K_B=\left\lceil\frac{K}{r}\right\rceil \qquad (17)$$

</div>

选中的块随后扩展为原始 token 索引，并截断至预算 $K$。这些 token 与最后一个不完整块中的 token（始终包含）一起构成核心注意力计算最终使用的集合。

#### 训练细节与实现

QSA 在 Qwen3.8-Flash-Next 的继续预训练（CPT）阶段引入，序列长度为 256K token。训练分为两个阶段：密集蒸馏和稀疏训练。

* **密集蒸馏**

首先**将主干的全序列注意力分布蒸馏到索引器中**。token 级教师分布通过对所有教师头的 softmax 注意力分布求和并执行 L1 归一化得到。设 query $i$ 到 token $j$ 的概率为 $a_{ij}$，完整 token 级分布为 $a_i\in\mathbb{R}^n$。使用最大池化将该分布与块级索引器分数对齐，从而保留可能在聚合过程中被稀释的显著 token 级信号：

<div style="text-align:center">

$$\bar a_{ib}=\operatorname{MaxPool}(a_{i,p_b:p_b+r-1}),\qquad \hat a_i=\frac{\bar a_i}{\|\bar a_i\|_1} \qquad (18)$$

</div>

令 $B=\lfloor n/r\rfloor$，池化后的教师分布 $\hat a_i\in\mathbb{R}^B$ 与索引器分数 $I_i\in\mathbb{R}^B$ 具有相同块维度。通过最小化下式将归一化教师分数蒸馏到索引器：

<div style="text-align:center">

$$L_{\mathrm{KL}}=\frac{1}{N}\sum_iD_{\mathrm{KL}}\left(\hat a_{i,:}\middle\|\operatorname{Softmax}(I_{i,:})\right) \qquad (19)$$

</div>

其中 $N$ 是 query token 数。每个 query 的 KL 损失只包含完整键块。在预热阶段，只训练索引器 1000 步，学习率为 $1\times10^{-3}$。每步包含 8 个 256K token 序列，共约 2B 训练 token。

* **稀疏训练**

索引器初始化后，**整个主干在索引器指导下训练，以适应稀疏注意力模式**。按照式（17），QSA 先选择 top-$K_B$ 块。这些块被扩展为 token 索引，并与最后一个不完整块中的尾部 token 合并：

<div style="text-align:center">

$$S_i=\operatorname{Expand}(B_i)\cup\left\{r\left\lfloor\frac{i+1}{r}\right\rfloor,\ldots,i\right\} \qquad (20)$$

</div>

$\operatorname{Expand}$ 算子将选中块映射为 token 索引。得到的集合 $S_i$ 用于核心注意力计算。该阶段中，索引器 KL 损失只在 $B_i$ 的 top-$K_B$ 块上计算。计算 KL 散度前，教师概率会在 $B_i$ 内重新归一化到总和为 1：

<div style="text-align:center">

$$L_{\mathrm{KL}}=\frac{1}{N}\sum_iD_{\mathrm{KL}}\left(\hat a_{i,B_i}\middle\|\operatorname{Softmax}(I_{i,B_i})\right) \qquad (21)$$

</div>

* **主干和索引器联合训练**

在 CPT 最后阶段，启用 QSA，主干和索引器联合训练 8000 步，学习率为 $2.5\times10^{-5}$。每步包含 96 个 256K token 序列，共约 200B 训练 token。

* **细节**

1. 在 token 预算 $K=2048$、压缩比 $r=4$ 的设置下（QSA 每个 query 最多选择 512 个完整块，并额外包含最后一个不完整块中的尾部 token）。
2. 主干和 MTP 模块中的所有全注意力层均替换为 QSA。

### QSA 实验效果

* **精度**

<div style="text-align:center; margin:1em 0;">
<img src="/images/tf_qwen38_next/Figure-04_p07.png" alt="训练损失的 200 步移动平均，插图为继续预训练末段的逐步损失差" loading="lazy" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">训练损失的 200 步移动平均，插图为继续预训练末段的逐步损失差<br>Image source: <a href="https://arxiv.org/pdf/2608.30320#page=7">https://arxiv.org/pdf/2608.30320#page=7</a></p>
</div>

* **效果**

<div style="text-align:center; margin:1em 0;">
<img src="/images/tf_qwen38_next/Table-02_p08.png" alt="在短上下文任务上的表现" loading="lazy" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">在短上下文任务上的表现<br>Image source: <a href="https://arxiv.org/pdf/2608.30320#page=8">https://arxiv.org/pdf/2608.30320#page=8</a></p>
</div>

<div style="text-align:center; margin:1em 0;">
<img src="/images/tf_qwen38_next/Table-03_p08.png" alt="在长上下文任务上的表现" loading="lazy" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">在长上下文任务上的表现<br>Image source: <a href="https://arxiv.org/pdf/2608.30320#page=8">https://arxiv.org/pdf/2608.30320#page=8</a></p>
</div>

<div style="text-align:center; margin:1em 0;">
<img src="/images/tf_qwen38_next/Table-04_p08.png" alt="4 步投机解码的平均接受长度" loading="lazy" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">4 步投机解码的平均接受长度<br>Image source: <a href="https://arxiv.org/pdf/2608.30320#page=8">https://arxiv.org/pdf/2608.30320#page=8</a></p>
</div>

* **消融实验——token 压缩比与索引器头数**

对比 IndexShare 的方法，其中 IndexShare 通过在混合模型的相邻全注意力层之间统一共享 top-K 索引来降低索引开销，IndexShare=0.5 表示在相隔三个 GDN 层的两个全注意力层之间共享一个索引（对应 Keep 2）。

<div style="text-align:center; margin:1em 0;">
<img src="/images/tf_qwen38_next/Figure-05_p09.png" alt="索引器延迟（左）和查询头数（右）与 RULER 得分的关系" loading="lazy" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">索引器延迟（左）和查询头数（右）与 RULER 得分的关系<br>Image source: <a href="https://arxiv.org/pdf/2608.30320#page=9">https://arxiv.org/pdf/2608.30320#page=9</a></p>
</div>

说明：

1. 左图索引器延迟是归一化后的索引器耗时（越小越省），纵轴是 RULER 分数：QSA 只花 0.25 的索引延迟就追平全注意力，而 IndexShare 花 0.5 仍低于基线。
2. 右图：Stage 1 表示直接使用索引器进行稀疏注意力计算，Stage 2 表示经过了联合训练（索引器+注意力）。

结果突出层内压缩在混合架构中的优势：跨层索引共享会受到层间相似性较低的限制。

<div style="text-align:center; margin:1em 0;">
<img src="/images/tf_qwen38_next/Figure-06_p09.png" alt="算子延迟对比" loading="lazy" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">算子延迟对比<br>Image source: <a href="https://arxiv.org/pdf/2608.30320#page=9">https://arxiv.org/pdf/2608.30320#page=9</a></p>
</div>

说明：

1. 上面两张图说明压缩比例的性能，通过以比例 $r$ 压缩键序列，QSA 将索引器复杂度从 $O(n^2)$ 降至 $O(n^2/r)$，在长序列上带来显著效率提升。
2. 下面两张图说明 QSA 相比密集注意力（使用 GQA 实现）有比较大的性能提升。

## 残差

### 标准残差

**问题出在预归一化共享一条流**。预归一化残差是：

<div style="text-align:center">

$$R^{(\ell+1)}=R^{(\ell)}+F^{(\ell)}\!\left(\operatorname{Norm}(R^{(\ell)})\right) \qquad (22)$$

</div>

只有一条 $R$，每层都从同一个累加器读、往同一个累加器写，于是有两个后果：

* 竞争：第 3 层写入的特征，之后要与第 4、5、…、56 层写入的全部内容挤在同一条流里。读取时无法指定“我要早期那个特征”，只能整体归一化后取回，**早期信号被稀释**——这就是“衰减每层接收到的信号”。
* 容量：一条 $d$ 维流是所有层共用的带宽，深度越深写入越拥挤。

**已有工作是加旁路，不改残差本身**。层间密集连接（DenseNet 式，每层可直接读到前面所有层输出）、给 attention 的 value 加额外残差路径、跨层复用缓存状态，本质都是多开几条绕开瓶颈的路，属缓解而非改造。

**直接改残差路径的两类做法**。

* 第一类保持一条流，让读写更具表达力，源自 highway networks：用**可学习门决定读多少、写多少**。
* 第二类扩展流本身：Alternating Updates 与 Hyper-Connections 用 $n_r$ 个**并行分支取代单个向量**，状态成为 $R\in\mathbb{R}^{n_r\times d}$。

**两者互补，这就是 GR 的定位**。扩展只增加容量，容量如何使用取决于读写机制。GR 把表达力放在读取（逐元素门控），并删掉 HC 的 $H_{\mathrm{res}}$，不增加矩阵乘即拿到收益，同时省掉每层一次全状态读取的内存流量。

### 扩展残差流

残差状态由一组 $n_r$ 个分支组成，$R^{(\ell)}\in\mathbb{R}^{n_r\times d}$，$R_i^{(\ell)}$ 是第 $i$ 个分支。每个层持有 $n_r$ 个可学习**标量** $h$

* **读取**

<div style="text-align:center">

$$x^{(\ell)}=\sum_{i=1}^{n_r}h_iR_i^{(\ell)} \qquad (23)$$

</div>

* **写入**

<div style="text-align:center">

$$R_i^{(\ell+1)}=R_i^{(\ell)}+\mathbf{1}\left[i=\ell\bmod n_r\right]y^{(\ell)} \qquad (24)$$

</div>

这里没有任何可学习门，读权重是静态标量，写入位置由层号决定，唯一变量就是宽度 $n_r$。成本是：每块只多 $n_r$ 个参数，不增加矩阵乘，额外开销是把 $n_r$ 个分支而非一个分支搬进搬出的内存流量。结论是在 400B token 的 25B-A3B MoE 上损失降约 0.01——仅加宽就有效，说明单流确实是瓶颈。同时也留下问题：在加宽之上还要加多少读写机制才划算。

### Hyper-Connections

HC 把上面两式推广为三个可学习算子：

1. 读取算子 $H_{\mathrm{mix}}$ 形成块输入。
2. 写入算子 $H_{\mathrm{combine}}$ 把块输出分配到各分支。
3. 混合算子 $H_{\mathrm{res}}$ 在分支之间交换信息。

<div style="text-align:center">

$$x^{(\ell)}=H_{\mathrm{mix}}^{\top}R^{(\ell)} \qquad (25)$$

</div>

<div style="text-align:center">

$$y^{(\ell)}=F^{(\ell)}\!\left(\operatorname{Norm}\left(x^{(\ell)}\right)\right) \qquad (26)$$

</div>

<div style="text-align:center">

$$R^{(\ell+1)}=H_{\mathrm{res}}R^{(\ell)}+H_{\mathrm{combine}}y^{(\ell)\top} \qquad (27)$$

</div>

三个算子由残差状态预测。令 $R=\operatorname{norm}(R^{(\ell)})$ 为分支的归一化视图。每个算子均为**静态项与数据相关项**之和：

<div style="text-align:center">

$$H_{\mathrm{mix}}=H_{\mathrm{mix}}^s+\lambda_m\odot\phi(RW_m) \qquad (28)$$

</div>

<div style="text-align:center">

$$H_{\mathrm{combine}}=H_{\mathrm{combine}}^s+\lambda_c\odot\phi(RW_c) \qquad (29)$$

</div>

<div style="text-align:center">

$$H_{\mathrm{res}}=H_{\mathrm{res}}^s+\lambda_r\odot\phi(RW_r) \qquad (30)$$

</div>

其中 $H_\star^s$ 是可学习静态项，$W_\star$ 投影归一化残差，$\phi$ 是激活函数，$\lambda_\star$ 是可学习缩放，$\star$ 可为三个算子中的任意一个。HC 使用 $\phi=\tanh$，并将 $\lambda_\star$ 初始化为 0.01。mHC 使用 sigmoid，并额外约束 $H_{\mathrm{res}}$ 位于双随机矩阵流形上。

当 $W_\star=0$ 时，该初始化使扩展网络从**预归一化基线精确**开始。当所有 $\lambda_\star=0$ 时，算子保持静态（static），扩展流不增加额外计算，从而恢复前述简化 AltUp 变体。

与扩展残差流相比，写入不再轮转、读取不再静态。代价是 $H_{\mathrm{res}}$ 需要对整个残差状态做一次完整读写，而这是扩展流最主要的推理成本。mHC 进一步把 $H_{\mathrm{res}}$ 约束为双随机矩阵。

### 残差消融实验结论

* sigmoid 门在损失和训练稳定性上均优于 tanh。这与 mHC 一致。
* 数据依赖性：让 $H_{\mathrm{mix}}$、$H_{\mathrm{combine}}$ 依赖数据（static → dynamic），损失只再降 0.002，而静态版相对预归一化基线降 0.021。benchmark 收益却倒过来（静态到 dynamic 提升 1.98 分，基线到静态 1.58 分）。**这是损失与下游准确率不同步的典型例子**。

<div style="text-align:center; margin:1em 0;">
<img src="/images/tf_qwen38_next/Table-05_p11.png" alt="固定四个残差分支时，静态读写、动态读写和 GR 的对比" loading="lazy" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">固定四个残差分支时，静态读写、动态读写和 GR 的对比<br>Image source: <a href="https://arxiv.org/pdf/2608.30320#page=11">https://arxiv.org/pdf/2608.30320#page=11</a></p>
</div>

* **读取粒度比写入粒度重要**：$H_{\mathrm{mix}}$ 从每分支一个标量细化为逐通道有效，同样处理 $H_{\mathrm{combine}}$ 几乎无收益，因此写入保持每分支标量。
* **读取所有分支**优于只读最后一个分支或先池化。对分支单独归一化（group RMSNorm）还有额外收益。
* $H_{\mathrm{res}}$ 收益很小：读写已足够有表达力时，$n_r\times n_r$ 的混合算子不带来显著提升。

最后一条正是 GR 的出发点：既然 $H_{\mathrm{res}}$ 没用，就删掉它换取效率与稳定性，把表达力集中投到逐元素的读取门控上。

### GR——**Gated Residual**

<div style="text-align:center; margin:1em 0;">
<a href="/images/tf_qwen38_next/residual.html" title="查看大图"><img src="/images/tf_qwen38_next/residual.svg" alt="标准残差、简化 AltUp、动态 mHC 和 GR 的读取权重、分支混合与写回方式" width="960" height="600" loading="lazy" style="display:block; margin:0 auto; max-width:100%; height:auto;"></a>
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">标准残差、简化 AltUp、mHC 和 GR 的读写对比<br>根据 <a href="https://arxiv.org/abs/2608.30320">Qwen3.8-Next 技术报告</a> 绘制 · <a href="/images/tf_qwen38_next/residual.html">查看大图</a></p>
</div>

GR 的来历是 GatedNorm：在 RMSNorm 之后乘一个逐元素、数据相关、过 sigmoid 的门（可显著改善训练稳定性）：

<div style="text-align:center">

$$\operatorname{GatedNorm}(u)=\operatorname{RMSNorm}(u)\odot\sigma\left(W_2\operatorname{SiLU}\left(W_1\operatorname{RMSNorm}(u)\right)\right) \qquad (31)$$

</div>

其中 $W_1$ 把 $d$ 维压到 $r$ 维、$W_2$ 再还原，$r\ll d$。上面的消融实验结论得到的“最优读取方式 = 逐元素、数据相关、sigmoid 门”与上式同形，于是作者把**读取算子直接写成 GatedNorm 的形式**，并把归一化一并吸收进来——**GR 因此替代层的预归一化，而不是位于它之前，扩展也不新增归一化层**。

一个 GR 模块的读取与写入共四步（$n_r=4$，注意力块与 MLP 块各一个）：

1. 分支各自归一化：$\hat R_i=\operatorname{RMSNorm}(R_i;\gamma_i)$，每个分支有自己的增益 $\gamma_i\in\mathbb{R}^d$。
2. 低秩算门控：把 $n_r$ 个分支摊平成 $n_rd$ 维向量，经 $W_d$ 压到秩 $r=d/8$，SiLU 后经 $W_u$ 还原并 reshape 回 $n_r\times d$，再取 sigmoid，**得到逐元素门** $G$。

<div style="text-align:center">

$$G=\operatorname{unvec}\left(\sigma\left(W_u\operatorname{SiLU}\left(\frac{1}{n_r}W_d\operatorname{vec}(\hat R)\right)\right)\right)\in\mathbb{R}^{n_r\times d} \qquad (32)$$

</div>

其中 $\operatorname{vec}$ 将分支堆叠为长度 $n_rd$ 的向量，$\operatorname{unvec}$ 为其逆操作。

3. 门控后取平均作为层输入：$x=\frac{1}{n_r}\sum_iG_i\odot\hat R_i$，层计算 $y=F(x)$。注意**读取用到了全部分支**，不是轮转或只取一条。
4. 写入所有分支：$s=2\sigma\!\left(\frac{1}{n_r}W_w\operatorname{vec}(\hat R)\right)\in\mathbb{R}^{n_r}$ 是每分支一个数据相关标量，$R_i'=R_i+s_iy$。因子 2 让 $s\in(0,2)$，以 1 为中心可放大也可抑制。

* **与 mHC 相比**

与 mHC（dynamic）相比，GR 只差两点：

1. 读取是逐元素的、没有 $H_{\mathrm{res}}$。在该规模下两者损失相当。
2. 收益在效率与稳定性：去掉 $H_{\mathrm{res}}$ 省掉每层对整个残差状态的一次完整读取（扩展流的主要推理成本，后续还用 FP8 存分支进一步减半字节数），同时少一个需要单独约束的不稳定来源，而 GatedNorm 本身就能改善稳定性。静态项 $H_\star^s$ 对 GR 无提升，权重用主干的标准随机初始化即可。

GR 与 HC、mHC 和 VWN 属于同一家族，区别在于**额外表达力的使用位置**。HC 和 mHC 保持读取与写入为每分支标量，将容量放入 $H_{\mathrm{res}}$，且 mHC 进一步约束其为双随机矩阵。VWN 同样保持这些标量，但**扩展 token 嵌入**，将其拆分为多个窄段。这种拆分同样追求**更细粒度的读取和写入**。GR 将表达力用于读取：**门控是逐元素的**，并完全去掉 $H_{\mathrm{res}}$。消融表明这样做没有损失，同时消除了每层对整个残差状态的一次读取，**而这是扩展流的主要推理成本**。

* **与 Attention Residual（AttnRes）相比**

AttnRes 使用对先前层输出的 softmax 注意力来决定每个子层的读取。Full AttnRes 对之前所有子层的输出做注意力。Block AttnRes 将 $L$ 个子层划分为大小为 $S$ 的块，将每块汇总为一个表示，再对这些表示做注意力。

<div style="text-align:center; margin:1em 0;">
<img src="/images/tf_qwen38_next/Table-06_p12.png" alt="不同残差结构加入 GatedNorm 前后的训练损失" loading="lazy" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">不同残差结构加入 GatedNorm 前后的训练损失<br>Image source: <a href="https://arxiv.org/pdf/2608.30320#page=12">https://arxiv.org/pdf/2608.30320#page=12</a></p>
</div>

GN 在所有设置下均降低损失，读取的输入更复杂时，门控帮助更大，这正是 GR 在读取内部携带的门控。

* **分支到底在干什么（为什么有效）**

要回答的问题很朴素：GR 多给了 4 条分支，模型到底拿它们干了什么？

打个比方。普通残差流是 1 个共享笔记本，56 个块轮流往上写字，后面的字压在前面的字上，读的时候只能整本一起看。GR 是 4 个笔记本，每个块都要翻全部 4 本、也往全部 4 本上写。于是可以直接问：第 15 层看到的内容里，有多少是第 0 层写的？有多少是第 14 层写的？

能问得这么清楚，是因为 GR 没有分支之间的混合算子，每个本子就是“原样往上加”，可以逐笔追溯。严格写就是：分支 $c$ 在第 $v$ 个块之前的内容等于初始的 token 嵌入加上此前所有块写进它的东西：

<div style="text-align:center">

$$R_c^{(v)}=R_c^{(0)}+\sum_{u\lt v}s_c^{(u)}y^{(u)} \qquad (33)$$

</div>

其中 $s_c^{(u)}$ 是第 $u$ 个块写进分支 $c$ 的力度。第 $v$ 个块读取时还要归一化、乘增益、乘门控，把这三步一并算进去，就得到第 $u$ 个块的输出在第 $v$ 个块输入里的实际占比：

<div style="text-align:center">

$$\pi_{uv}=\frac{\|a_{u\to v}\|}{\sum_{u'\lt v}\|a_{u'\to v}\|} \qquad (34)$$

</div>

分母是该块输入的总量，所以每个读取者的所有 $\pi$ 加起来正好是 1（误差 $3\times10^{-8}$），不是估的。最后再和“一模一样但不带 GR”的模型相减，把“相邻层本来就互相影响最大”这个所有残差网络都有的背景扣掉，剩下的 $\Delta_{uv}$ 才是 GR 带来的增量。

原文看出来的三件事：

1. 4 个本子有分工：1 个专门存远期信息（一笔能跨 10.9 层被读到），另外 3 个只管近处（3.4–3.9 层）。五个检查点都是这个格局，具体哪个本子供远无所谓，初始化时它们等价。
2. 远期信息主要被 softmax 注意力层读走。也就是说全局注意力才是真正“回看历史”的地方，GDN 层只会把历史压扁。最典型的一条：第 0 层写的东西到第 15 层还占 13.8%（无 GR 时只有 2.0%），而且第 10 到 19 层的读取者那里一直是 7%–14%，没有衰减。
3. 总信息量没变多，只是分配变了：相邻层合计 +0.96，超长程（>12 层）+0.91，中间那段（2–12 层）−3.21，平均跨越层数几乎没动（3.97 对 3.91）。GR 干的是“挑几条路重点加固”，代价是牺牲中程。

还有一个单本笔记本根本做不到的事：第 0 层 MLP 的同一个输出，在“远视”本子上以 5.8% 的强度送到第 15 层，在“近视”本子上以 19.2% 送到第 2 层。单一流对每个写入者只有一个衰减率，没法同时做到“对近处强、对远处弱但仍有”。

<div style="text-align:center; margin:1em 0;">
<img src="/images/tf_qwen38_next/Figure-07_p13.png" alt="GR 引入的跨层路径" loading="lazy" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">GR 引入的跨层路径<br>Image source: <a href="https://arxiv.org/pdf/2608.30320#page=13">https://arxiv.org/pdf/2608.30320#page=13</a></p>
</div>

图解释：

1. 骨架：横向 4 行 b0–b3 是 4 条残差分支，纵向是网络深度（0 到 19 层，越往上越深）。每条线是一条路径，线尾是写入者，线头是读取者。线越粗越深表示 $\Delta_{uv}$ 越大，即 GR 比无 GR 多送过去的份额越多。
2. 背景：竖向阴影带是 softmax 注意力层（每四层一个），其余是 GDN 层，命名如 `L03.attn`、`L00.GDN`、`L00.mlp`。长线的箭头几乎都落在阴影带里。
3. 分工：b0 上所有线都从第 0 层出发、落在第 10 层之后（11、15、19 层的 attn），是“远视”分支。b1–b3 的线都很短，跳跃中位数 1.2–3.5 层，负责邻域传递。
4. 筛选：780 个有序对里只画跳跃至少一层且 $\Delta_{uv}\ge0.05$ 的 21 条。0.05 的参照是第 15 层有 30 个写入者、平分各占约 0.03，画出的 0.13 约为平分值的四倍。所以这不是全部信息流，而是 GR 额外重点加固的路径。

额外宽度没有平摊，而是修出一条从第 0 层直达第 10 层以后各注意力层的长程高速路，另外三条分支继续做邻域传递。

* **GR 的推理优化**

原文尝试了两种优化：

1. 使用稀疏读取，如 $n=4$，即从零开始或在训练中途让每个块只读取门控值最高的两个分支，发现预训练不受影响，但是后训练质量下降明显。
2. 尝试以 FP8 保存残差状态，GR、门控注意力和 GDN 中的门控都约束写入流的值幅度，因此残差值保持较窄范围，适合低精度格式。

另外还把写入和读取融合为单个 kernel 实现。

## N-gram 嵌入

### 背景

扩展模型容量的常规做法是加参数在激活路径上——更多层、更宽的 FFN、更多专家，容量上去了，每 token FLOPs 也同步上去。基于嵌入的记忆走的是另一条路：参数以查找表的形式存在，每个 token 只取其中一行，几乎不增加 FLOPs，增加的是访存和内存容量。两者的成本落在不同资源上（算力 vs 内存带宽与容量），因此是互补而非替代。

另外形态也不同：专家是对隐藏状态做变换，嵌入表是原样取回一条记忆，可看成一个巨大的、可学习的查表式记忆，N-gram 表存在显式槽位里、按局部上下文精确寻址。

普通 embedding 是 unigram 查找：token id → 向量，同一个词在任何上下文里拿到同一个向量。N-gram 嵌入把键换成“以当前 token 结尾的最近 n 个 token”，这个组合有它自己的向量，查出来用于增强该位置的表示。**等于把“某些局部上下文该对应什么特征”从靠网络逐层计算，改成直接存在表里**。

它便宜的原因是操作性质：查表是访存而非矩阵乘，每 token FLOPs 几乎不增。键由 token 序列确定，寻址确定，因此表可放在主机内存并异步预取。代价是参数极多——本报告里 51B 参数，超过激活的 6B，但都在加速器之外。

两个实现选择沿用既有工作，非原文提出：

1. 多头哈希（多个哈希函数把 N-gram 散到不同槽位，降低碰撞）。
2. 上下文门控（查出的向量按当前上下文决定注入多少，再进残差流）。

<div style="text-align:center; margin:1em 0;">
<a href="/images/tf_qwen38_next/ngram.html" title="查看大图"><img src="/images/tf_qwen38_next/ngram.svg" alt="以 3-gram 为例，训练时并行查表，解码时只查新增位置，预取和第 1 层计算并行" width="960" height="600" loading="lazy" style="display:block; margin:0 auto; max-width:100%; height:auto;"></a>
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">N-gram 嵌入在训练与自回归解码时的查表过程<br>根据 <a href="https://arxiv.org/abs/2608.30320">Qwen3.8-Next 技术报告</a> 绘制 · <a href="/images/tf_qwen38_next/ngram.html">查看大图</a></p>
</div>

### 消融实验

* **消融 N-gram 嵌入层的位置和数量**

<div style="text-align:center; margin:1em 0;">
<img src="/images/tf_qwen38_next/Table-07_p15.png" alt="相同参数预算下，N-gram 嵌入位置和层数的消融实验" loading="lazy" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">相同参数预算下，N-gram 嵌入位置和层数的消融实验<br>Image source: <a href="https://arxiv.org/pdf/2608.30320#page=15">https://arxiv.org/pdf/2608.30320#page=15</a></p>
</div>

1. 浅层略好但差异很小，一层足够，分散到多层无稳定收益。
2. 第 2 层与第 25 层组合的损失下降没转化为下游提升。
3. 最终选第 2 层是工程理由——主机内存预取可与第 1 层计算重叠，把访存延迟藏掉。位置选择对全注意力还是 GDN 基本不敏感。

* **消融词表大小**

<div style="text-align:center; margin:1em 0;">
<img src="/images/tf_qwen38_next/Table-08_p15.png" alt="总参数量固定时，扩大嵌入表并减少专家数量的结果" loading="lazy" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">总参数量固定时，扩大嵌入表并减少专家数量的结果<br>Image source: <a href="https://arxiv.org/pdf/2608.30320#page=15">https://arxiv.org/pdf/2608.30320#page=15</a></p>
</div>

参考先前工作，原文扩展 N-gram 嵌入槽位，同时减少专家数量，以维持固定总参数预算。

1. 在 10×（占总参数 25%）最低，与既有工作一致，但下游没有对应最优点，甚至不及纯 MoE 基线。说明两种容量承担不同角色，不能只按损失换算。

* **消融词表大小（MoE 参数不变）**

<div style="text-align:center; margin:1em 0;">
<img src="/images/tf_qwen38_next/Table-09_p15.png" alt="保留专家参数并额外扩大 N-gram 词表的结果" loading="lazy" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">保留专家参数并额外扩大 N-gram 词表的结果<br>Image source: <a href="https://arxiv.org/pdf/2608.30320#page=15">https://arxiv.org/pdf/2608.30320#page=15</a></p>
</div>

单纯增加词表，不约束 MoE 参数。由于嵌入表访问**稀疏且寻址确定**，可以以几乎不增加每 token 计算的方式扩展，并存储在加速器之外。

1. 用额外参数扩（原文表 9）：词表从 $20V$ 到 $200V$（$V=250K$ 为 tokenizer 词表），损失单调降 1.585 → 1.526，下游很快饱和、部分基准波动，只有中文基准（C-Eval、CMMLU）持续受益。

此外文章还试过 token 归一化压缩词表、跨 N-gram 阶非均匀分配、按频率划分槽位，均未观察到稳定收益。

## 优化

### Muon 优化器

两种优化器：

1. AdamW 是逐元素的自适应方法：每个参数按自己的历史梯度缩放，与矩阵形状无关。
2. Muon 把二维权重当线性映射看，先取动量矩阵 $M$，再做正交化得到 $UV^\top$，用它作为更新方向。效果是让所有奇异值都为 1——更新在各个方向上的尺度一致，不会被少数主方向独占，实测收敛更快、压力测试下更稳。

正交化本身不便宜，所以用 Newton–Schulz 迭代近似。

* Frobenius 归一化：先除以动量矩阵的 Frobenius 范数，保证迭代收敛。
* $K=8$、Polar Express 系数：系数按 minimax 逐步调度，同样步数下正交化更准。
* Nesterov 动量 $\mu=0.95$：迭代的输入是 lookahead 动量。
* $\gamma(A,B)=0.2\sqrt{\max(A,B)}$：把更新 RMS 归一到与矩阵形状无关，避免不同形状的层有效学习率不一致。
* 常数 $10^{-14}$：防止归一化时除零。
* 为什么 8 步：步数越少越快但正交化越不准，大学习率下易出梯度尖峰。8 步是拿速度换稳定。

**哪些参数用 Muon**

原则是“真正作为线性映射的二维权重”才用：

* 注意力的 q/k/v 与输出投影。
* GDN 的输入输出投影。
* 路由专家与共享专家的 fc1/fc2。
* N-gram 嵌入层的 key/value 投影。

**仍用 AdamW 的**

* 输入嵌入与输出头：正交化不可行或无帮助。
* MoE 路由器：Muon 会加剧早期训练波动、破坏路由稳定性。中后期用没有收益。因为每个输出维度对应一个专家的分数、彼此基本独立，没有可供正交化利用的共享线性结构。
* GR 的两个低秩投影：形状过于细长。
* GDN 的 decay 与 beta 投影：每头只产生一个标量，是向量，正交化无意义。
* 输出门（注意力输出门与 GDN 的 z 投影）：消融显示 AdamW 相当或略好。
* N-gram 嵌入表：用 Adam 且关闭权重衰减。

**拆分融合参数**

Megatron 把 qkv、SwiGLU 的 fc1、GDN 输入投影各存成一个融合矩阵，但语义上是沿输出维拼接的独立算子。直接整体正交化有两个问题：

1. 迭代会混合无关子块的奇异方向。
2. $\gamma(A,B)$ 会按拼接形状而非真实算子形状计算。

因此先拆分、对每个子矩阵独立跑 NS（Newton–Schulz）、再聚合回原布局。qkv 与 GDN 输入投影按每头粒度拆分（同时改善损失和下游），fc1 拆成 gate 与 up 两半（损失基本不变、基准略升）。

**工程实现**

NS 迭代需要对完整参数矩阵做整体更新，与 Megatron 的分片冲突：TP 下没有 rank 持有完整矩阵，DP 下成本随较短边立方增长。文章开发了 **Canzona**，将逻辑优化器分配与物理参数布局解耦：

Canzona 把“哪张卡负责算哪张完整矩阵”和“参数物理上怎么切分存放”解耦，按估算 NS FLOPs 均衡分配所有者，再用 All-to-All 流水临时拼齐碎片，让每卡执行与单设备完全等价的 Muon。同时把整个优化器 step 录进 CUDA Graph，消除上百个小内核的启动开销。

### 超参数缩放

**选择接近最优的超参数对高效、稳定训练至关重要**。

1. 在以往几代 Qwen 模型中，原文为学习率（$\eta$）和批大小（$B$）等关键超参数拟合**缩放定律**。最优学习率和批大小取决于**模型架构和优化器**，因此适用于上一代模型的配方在架构和优化器均改变后可能不再最优。
2. 文章开发了更新后的超参数缩放定律。架构和优化器改动将预测近最优超参数推向显著**更大的批大小和学习率，并使学习率随模型规模增长的衰减更慢**。

两个超参数各自要放到“最容易暴露该超参数问题”的场景里测，批大小预测在训练 token 很多的小模型上评估（过大的批大小可能导致次优性能），学习率预测在 token 预算有限的大模型上评估（训练不稳定是主要风险）。

<div style="text-align:center; margin:1em 0;">
<img src="/images/tf_qwen38_next/Figure-08_p17.png" alt="批大小测试对比实验" loading="lazy" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">批大小测试对比实验<br>Image source: <a href="https://arxiv.org/pdf/2608.30320#page=17">https://arxiv.org/pdf/2608.30320#page=17</a></p>
</div>

* **批大小**
    * 测试场景：4T token 的 20 层 10.8B-A0.89B MoE（token 多，批太大最吃亏）。
    * 增大批大小（左图）：旧配方 12.6M → 预测 25.2M，损失改善 $7.2\times10^{-3}$。再加 1.5 倍到 37.7M 只退化 $4.3\times10^{-4}$。
    * 批大小爬升（右图）：通过爬升达到 $B=25.2\mathrm{M}$ 并不优于从一开始使用该批大小，且需要多 18.8% 的优化器步数。

* **批次预热变得不需要**
    * 从上图右图可以看出，**批大小预热不再必要**。大规模训练通常在早期爬升批大小，而不是直接采用最终值。理由是**临界批大小**（再加大批大小就基本不划算）**在训练早期较小并随时间增长**，因此一开始就使用大批量效率较低。此外，较小批次配合缩放学习率通常在初始步骤更容易稳定。
    * 原文观察到，**将批大小降至预测最优值以下比提高批大小带来更显著的性能损失**，**且 Muon 在 AdamW 性能退化的较大批大小下仍保持数据效率**。对于稀疏 MoE 模型，更大的批大小还能确保每个专家每步接收到足够且多样的 token 信号，这可能有助于专家专业化。
    * 预热运行的损失轨迹揭示了内在机制。在预热阶段，较小批大小在相同学习率下引入更高梯度噪声，导致损失高于恒定批大小基线。批大小达到目标后不久，预热变体可能因早期阶段积累更多优化步数而短暂表现更好。然而，随着学习率衰减并接近收敛，该步数优势被抵消。最终，恒定批大小基线超过预热运行，得到更好的最终损失。

<div style="text-align:center; margin:1em 0;">
<img src="/images/tf_qwen38_next/Figure-09_p18.png" alt="五组超参数下的训练损失和裁剪前梯度范数" loading="lazy" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">五组超参数下的训练损失和裁剪前梯度范数<br>Image source: <a href="https://arxiv.org/pdf/2608.30320#page=18">https://arxiv.org/pdf/2608.30320#page=18</a></p>
</div>

* **学习率**
    * 测试场景：48 层 156B-A7B、419B token（大模型 token 预算有限，不稳是主要风险）。
    * 学习率设置：预测最优值（$B=8.4\mathrm{M}$，$\eta=1.76\times10^{-3}$）、缩放为 $1/\sqrt{2}$ 和 $\sqrt{2}$ 的学习率、扩大 25% 的批大小及其匹配学习率。
    * loss 效果（左图）：旧配方比预测最优差 $7.8\times10^{-3}$。预测值附近四个设置（$\eta$ 上下 $\sqrt{2}$、$B$ +25%）互差仅 $7\times10^{-4}$，接近噪声。
    * 稳定性（右图）：所有配置的训练动态均非常稳定。五次运行中，**预热阶段后梯度裁剪从未触发**。此外，损失曲线非常平滑，没有损失尖峰。没有运行出现损失超过局部中位数 0.1 以上的单步。即使在该规模下进一步提高预测学习率，训练仍完全稳定。**这确认新缩放定律没有危险地过度外推，为大规模训练提供了高效、安全、稳健的超参数配方**。
    * 下游表现：新缩放定律拟合实现了稳健收敛。预测最优值取得最高平均准确率，在大多数评测任务上取得最佳或并列最佳分数，而先前配方明显落后。

<div style="text-align:center; margin:1em 0;">
<img src="/images/tf_qwen38_next/Table-10_p19.png" alt="相同 419B token 预算下五组配置的下游准确率" loading="lazy" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">相同 419B token 预算下五组配置的下游准确率<br>Image source: <a href="https://arxiv.org/pdf/2608.30320#page=19">https://arxiv.org/pdf/2608.30320#page=19</a></p>
</div>

### 稳定性压力测试

**动机**：当模型扩展到数**万亿参数**并在数十万亿 token 上训练时，会进入**小尺度实验完全不存在的稳定性挑战区间**。例如，长训练运行会在峰值学习率下花费更多优化器步数，增加不稳定出现的机会。此类不稳定常表现为**损失尖峰或发散，需要回滚检查点**。

原文设计一组压力测试，在较小预算内放大相关压力。当架构和优化器同时变化时，例如 Qwen3.8-Flash-Next 中的门控残差、GDN 混合和 Muon，这种验证尤为必要：这些改动都会**改变更新和激活的缩放方式**，确认它们在长期训练中保持稳定是可靠扩展的前提。

**实验设置**：参考通过**提高学习率**可在小模型中复现大规模不稳定的观察，原文将学习率保持为其最优值的**若干倍**，**绕过标准衰减调度**，以模拟生产运行中持续的峰值学习率。

<div style="text-align:center; margin:1em 0;">
<img src="/images/tf_qwen38_next/Figure-10_p19.png" alt="两档学习率下，Qwen3.5 架构使用 AdamW、Muon 和 Muon 加 GR 的训练损失" loading="lazy" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">两档学习率下，Qwen3.5 架构使用 AdamW、Muon 和 Muon 加 GR 的训练损失<br>Image source: <a href="https://arxiv.org/pdf/2608.30320#page=19">https://arxiv.org/pdf/2608.30320#page=19</a></p>
</div>

1. 在 2 倍最优学习率下，AdamW 基线开始出现尖峰（每 10000 步 4.3 次），而两种 Muon 配置均高度稳定（每 10000 步 0.2 次）。
2. 在 4 倍最优学习率下，差异变为类别性差异。AdamW 运行每 10000 步出现 183 次尖峰，并在 19932 步中有 213 步穿越裁剪阈值，持续触发裁剪器。相反，两种 Muon 运行从未穿越裁剪阈值，且带门控残差的配置记录到零损失尖峰。在相同压力下，新架构与优化器组合显著更稳定。

**门控的作用**

<div style="text-align:center; margin:1em 0;">
<img src="/images/tf_qwen38_next/Figure-11_p20.png" alt="压力测试中的裁剪前梯度范数和最大激活值" loading="lazy" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">压力测试中的裁剪前梯度范数和最大激活值<br>Image source: <a href="https://arxiv.org/pdf/2608.30320#page=20">https://arxiv.org/pdf/2608.30320#page=20</a></p>
</div>

1. 在 2 倍最优学习率下，Muon 运行的梯度范数中位数和最大激活均高于 AdamW，但损失尖峰远少于 AdamW。
2. 加入 GR 同时降低梯度范数尖峰的频率和幅度，以及激活离群值的幅度。

<div style="text-align:center; margin:1em 0;">
<img src="/images/tf_qwen38_next/Figure-12_p20.png" alt="单独切换 GatedNorm 后的损失、梯度范数与激活离群值" loading="lazy" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">单独切换 GatedNorm 后的损失、梯度范数与激活离群值<br>Image source: <a href="https://arxiv.org/pdf/2608.30320#page=20">https://arxiv.org/pdf/2608.30320#page=20</a></p>
</div>

1. 启用门控将尖峰率从每 10000 步 32.0 次降至 3.2 次，并将阈值穿越次数从 256 降至 20。
2. 无门控基线的学习率阶梯显示，激活离群值几乎与学习率成比例增长（右图），而尖峰率增长快得多。在最高学习率下启用门控后，离群值水平低于最低学习率下的无门控基线。这表明高学习率训练需要重新缩放机制：没有显式门控时，网络通过增长激活离群值实现该缩放，从而变得脆弱。乘性门控直接提供必要缩放，保持训练稳定。

**实际生产环境下的表现**

<div style="text-align:center; margin:1em 0;">
<img src="/images/tf_qwen38_next/Figure-13_p21.png" alt="正式训练前 276B token 的损失、梯度范数和残差最大值" loading="lazy" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">正式训练前 276B token 的损失、梯度范数和残差最大值<br>Image source: <a href="https://arxiv.org/pdf/2608.30320#page=21">https://arxiv.org/pdf/2608.30320#page=21</a></p>
</div>

* 在损失方面（上图），加入 GR 使 276B token 时损失降低 0.026，完整 Flash-Next 配方进一步降低 0.032，相较 Muon 基线总收益为 0.058。
* 在梯度范数方面（左下图），仅 Muon 的中位范数约为两个门控运行的两倍，且是唯一穿越裁剪阈值的运行。门控运行也更稳定。将残差读取与 LM head 前最终归一化融合为一个门控读取操作**进一步降低梯度范数**，这可能是 Flash-Next 与 Muon + GR 配置之间差距的主要贡献者。
* 在激活方面（右下图），加入 GR 显著降低整个网络的残差最大值，在所有探针深度均一致。这使得训练无需 qk-clip 和 SwiGLU-clip 等显式激活控制即可保持稳定。

## 测评结果

Qwen3.8-Flash-Next 以约上一代三分之一的激活参数、训练 token 和九分之一的训练 FLOPs，在 14 个预训练基准中 8 项超越上一代 397B-A17B 旗舰、其余差距不超过 2.6 分，且长上下文检索（RULER、MRCR）与后训练模型表现同样保持或更优。

<div style="text-align:center; margin:1em 0;">
<img src="/images/tf_qwen38_next/Table-11_p23.png" alt="Qwen3.8-Flash-Next、Qwen3.8-27B 和 Qwen3.7-Plus 三个基座模型的 14 项评测结果" loading="lazy" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">Qwen3.8-Flash-Next、Qwen3.8-27B 和 Qwen3.7-Plus 三个基座模型的 14 项评测结果<br>Image source: <a href="https://arxiv.org/pdf/2608.30320#page=23">https://arxiv.org/pdf/2608.30320#page=23</a></p>
</div>
