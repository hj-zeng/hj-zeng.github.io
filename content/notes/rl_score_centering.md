---
title: "Score-Centering 论文总结"
date: 2026-12-01
draft: false
weight: 3550
tags: ["强化学习"]
math: true
toc: true
summary: "Score-Centering（分数中心化）论文总结：训推不一致的来源、RL 对训推不一致敏感的原因（漂移项与信号项分解）、分数中心化方法及其与重要性采样、经典 baseline/控制变量技巧的区别、top-k 近似与尾部重建实现、实验结果，以及 slime / miles 框架支持情况。子标签：训推不一致、漂移、分数中心化、TIS、MIS。"
---

> paper: [https://arxiv.org/abs/2609.20807](https://arxiv.org/abs/2609.20807)

## 训推不一致的来源

1. 推理引擎和训练引擎使用不同的精度
2. 两套不同的引擎后端，会产生细微不同的输出
3. 浮点数不满足结合律
4. 采样是自回归的，训练通常在序列维度上并行，调用到的算子的规模不一样，规约顺序不同产生差异

> 文献：[https://arxiv.org/abs/2510.26788](https://arxiv.org/abs/2510.26788)，把两个引擎从 bf16 换成 fp16，可以大幅度减小失配，但依然无法完全消除
5. 异步运行，不同的训练批次数据可能来自不同的权重版本

> 论文观点：为了保持硬件利用率，应该在算法层面让训练对陈旧 rollout 保持稳定，而不是试图彻底消除陈旧。

## 重要性采样的修正

使用重要性采样进行训推不一致的修正：

<div style="text-align:center">

$$\nabla_\theta \mathbb{E}_{p_\theta}[R] = \mathbb{E}_{p_\theta}\big[R\,\nabla_\theta \log p_\theta(y)\big] = \mathbb{E}_{q_\theta}\!\left[\frac{p_\theta(y)}{q_\theta(y)} R\,\nabla_\theta \log p_\theta(y)\right] \qquad (1)$$

</div>

其中 $R$ 表示奖励，公式中按整个序列计算；token 由采样器 $q_\theta$ 采出，而训练器是 $p_\theta$，且 $q_\theta \neq p_\theta$。

重要性采样都以增大方差为代价来修正训推不一致。加权后的分数要乘以重要性比率 $r = \frac{p_\theta(y)}{q_\theta(y)}$，而该比率在稀有 token 上可能任意大，从而**放大梯度估计的方差**。直接用原始重要性比率训练并不稳定，因此实际方法都会对比率**加以上界约束**，这又不可避免地**引入了偏差**。

<div style="text-align:center; margin:1em 0;">
<img src="/images/rl_score_centering/image1.png" alt="相关修正方法一览" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">相关修正方法一览<br>Image source: <a href="https://arxiv.org/abs/2609.20807">https://arxiv.org/abs/2609.20807</a></p>
</div>

* **Level** 决定统计量是逐 token 还是逐序列计算
* **Outside** 说明超出 Low…High 区间时如何处理
* **Sign** 说明修正哪些优势符号：`both` 对每个 token 都施加权重；`neg` 只对优势为负的 token 施加（优势为正的 token 保持权重 1）；`ppo` 施加 PPO 的悲观截断，即取加权目标与截断目标中的较小者，使截断只在"会提升目标"的方向上起作用。双重截断遵循 verl 的 PPO 实现：比率大于 3 的负优势贡献被丢弃（对 GSPO 而言是整条回复）
* `P` 表示论文默认值，`V` 表示 verl 默认值

## RL 对训推不一致敏感的原因

### RL 与 SFT 的区别

SFT 哪怕数据是完全离线的、由另一个模型生成，也没有重要性采样修正，训练照样稳定。所以 RL 的不稳定一定来自 SFT 没有的两样东西：

1. **奖励模式**：RL 的奖励有正有负、还要做组中心化；SFT 相当于奖励恒为 +1（只拟合"正确样本"）。
2. **在线性（陈旧度）**：RL 的采样器每隔几步就换成新权重；SFT 的数据分布固定。

论文用 Qwen3-1.7B + Countdown 做实验：给采样器权重加一点点扰动 $\theta_{\text{sampler}} = \theta_{\text{trainer}} + \Delta\theta$，制造可控的训推不一致，然后交叉对比"离线/在线 × 三种奖励模式"：

<div style="text-align:center; margin:1em 0;">
<img src="/images/rl_score_centering/image2.png" alt="离线与在线训练在三种奖励模式下的表现" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">离线与在线训练在三种奖励模式下的表现<br>Image source: <a href="https://arxiv.org/abs/2609.20807">https://arxiv.org/abs/2609.20807</a></p>
</div>

||离线训练|在线训练（有训推不一致）|
|:---|:---|:---|
|+1/0 奖励|稳定|**最不稳定**|
|+1/−1 及组中心化|退化、崩溃|较稳定，组中心化最好|

两格结论方向相反，说明背后有**两个独立机制**：

* 一个让"离线 + 负奖励"崩（对数概率下无界，负梯度会把概率压到 −∞）
* 另一个让"在线 + 正奖励"崩。

### 把在线训练的策略梯度拆成"漂移 + 信号"

记号：token $y_t$ 由采样器采出（词表内概率 $q_v$），而分数 $s_v=\nabla_\theta\log p_v$ 由训练器计算（概率 $p_v$）；记 $\bar s=\sum_v q_v s_v$，即"采样器分布下的**期望分数**"。

**同策略时（$p=q$），奖励恒为 $+1$ 的期望梯度处处为零**：

<div style="text-align:center">

$$\mathbb{E}_p[s]=\sum_v p_v\nabla_\theta\log p_v=\nabla_\theta\sum_v p_v=\nabla_\theta 1=0 \qquad (2)$$

</div>

这很合理：奖励是常数，本来就没有可学的东西。

**有训推不一致时**，token 来自 $q$、分数来自 $p$，于是 $\bar s=\mathbb{E}_q[s]\neq 0$——**凭空多出一个非零的均值**。用协方差恒等式拆开：

<div style="text-align:center">

$$\mathbb{E}_q\big[R\,s\big]=\underbrace{\mathbb{E}_q[R]\cdot\bar s}_{\text{漂移（drift）}}+\underbrace{\mathrm{Cov}_q(R,s)}_{\text{信号（signal）}} \qquad (3)$$

</div>

两项的含义是本节的核心：

* **信号项** $\mathrm{Cov}_q(R,s)$：只有它知道"哪个 token 带来了哪个奖励"，这才是真正该学的东西。
* **漂移项** $\mathbb{E}_q[R]\cdot\bar s$：它**完全看不到是哪个 token 成功**，只通过奖励的均值 $\mathbb{E}_q[R]$ 依赖奖励。而 $\bar s=-\nabla_\theta H(q,p)$ 恰好是"以采样器为教师"的交叉熵（SFT）损失的负梯度——所以这一项做的事就是**朝采样器做一次蒸馏**，强度等于该前缀处的期望奖励。

### "蒸馏"反而有害

朝**固定**教师蒸馏是无害的：它不过收敛到该教师的最大似然拟合，这正是 SFT 稳定的原因。问题在于采样器**不是固定的**：

采样器是训练器的一个有偏副本（被量化，或落后若干步更新）→ 每一步把训练器拉向这个副本 → 训练器的权重再同步回采样器 → 下一步的"教师"就是刚被拉偏的自己 → **误差在正反馈回路里不断累积，而不是收敛**。

这个正反馈回路可以画成：

```mermaid
flowchart LR
    T["训练器权重 θ_trainer"]
    S["采样器权重 θ_sampler<br/>（量化或陈旧的有偏副本）"]
    T -- "同步权重" --> S
    S -- "漂移 = E_q[R]·s̄<br/>朝采样器蒸馏" --> T
    T -- "更新后的训练器被拉偏<br/>误差累积" --> T
    classDef blue fill:#E8F0FE,stroke:#4285F4,stroke-width:2px,color:#1a1a1a
    classDef red fill:#FCE4EC,stroke:#DB4437,stroke-width:2px,color:#1a1a1a
    class T blue
    class S red
```

这也解释了为什么上图"在线 + $+1/0$"最差：$+1/0$ 奖励下，各前缀的期望奖励处处非负，漂移在几乎所有前缀上都指向同一方向（朝采样器），没有反方向的拉力去抵消，累积最快。当奖励带负值或做组中心化时，漂移的强度与符号在各前缀间变化，部分相互抵消，因此更稳一些——但只是**变小，并未消失**。

### "组中心化"也不能完全消除不稳定

组中心化只保证**同一个 prompt 的若干条 rollout 的优势之和为零**，而漂移是在**单个前缀**上产生的，某前缀处的期望优势并不为零：

* 已经走在正确路上的前缀 → 期望优势为正 → 训练器被拉向采样器；
* 已经写错的前缀 → 期望优势为负 → 训练器被推离采样器。

于是**漂移恰恰集中在携带学习信号的那些前缀上**，而且方向取决于前缀的好坏，与相关 token 是否影响奖励无关。这既是"组中心化比 $+1/0$ 稳"的原因（漂移被缩小），也是它不够用的原因（漂移没有被消除）。

## score-centering 分数中心化方法

上述观察启发了论文的方法——分数中心化：即便在训推不一致情况下，也希望每个前缀处的期望分数为零，如同同策略时那样。做法很简单：从每个分数中减去采样器下的期望分数，把 $s_{y_t}$ 替换为中心化后的分数 $\tilde{s}_{y_t}$：

<div style="text-align:center">

$$\tilde{s}_{y_t} = s_{y_t} - \bar{s} \qquad (4)$$

</div>

采用分数中心化后的期望策略梯度更新变为：

<div style="text-align:center">

$$\mathbb{E}_q\big[R\,\tilde{s}_{y_t}\big] = \mathbb{E}_q[R]\underbrace{\mathbb{E}_q[\tilde{s}_{y_t}]}_{=\,0} + \mathrm{Cov}_q(R, \tilde{s}_{y_t}) = \mathrm{Cov}_q(R, \tilde{s}_{y_t}) = \mathrm{Cov}_q(R, s_{y_t}) \qquad (5)$$

</div>

式 (4) 定义的中心化分数在采样器下的均值为零，因为两个期望都在同一分布下取得——无论是否离策略，漂移在每个前缀处都被精确抵消。式 (5) 表明，分数中心化的期望更新与同策略期望更新相同，差别仅在于协方差是在哪个分布下测得的：

* 同策略时以及在训推不一致下使用重要性采样时，协方差都在训练分布 $p_\theta$ 下测得；
* 而分数中心化是在采样分布 $q_\theta$ 下测得。没有训推不一致（即 $p_\theta = q_\theta$）时，分数中心化不产生任何作用，因为式 (4) 的修正项恰好为零。

### 与重要性采样修正的区别

1. 重要性采样与分数中心化一样，也能精确抵消漂移。但重要性采样使用的是随机乘性修正项，这意味着它会增大梯度方差，且其取值依赖于被采样的 token。对稀有 token，重要性比率可能极大，这正是几乎所有实用实现都要以某种方式截断或掩码大比率的原因。
2. 分数中心化是加性修正项，给定前缀后完全确定：它不依赖被采样的 token，且可以精确计算。由于分数中心化与重要性采样以彼此独立的方式修正训推不一致，两者可以组合。

### 与经典做法的区别

> score-centering 从策略梯度里减掉东西，这不就是经典的 baseline/控制变量技巧吗？
> **两者表面上用同一个恒等式，目的却相反**，而且此前没人做过，是因为他们所处的设定并不常见。

**经典的两类做法：减零均值量，为了降方差**

策略梯度估计量是 $R\,s$，其中 $s=\nabla_\theta\log p_\theta(y)$。经典技巧是把它改成 $(R-b)\,s$，即：

<div style="text-align:center">

$$R\,s-b\,s, \qquad b=b(\text{prefix}) \qquad (6)$$

</div>

* **奖励基线**：$b$ 取状态/前缀的函数。合法性完全建立在恒等式 $\mathbb{E}_p[s]=0$ 上：因为 $b$ 不依赖被采样的 token，$\mathbb{E}_p[b\,s]=b\cdot\mathbb{E}_p[s]=0$。所以**减掉它不改变期望（无偏），只压方差**（取 $b\approx\mathbb{E}[R]$ 时通常方差更小）。
* **得分函数控制变量**：同样借助 $\mathbb{E}_p[\nabla\log p]=0$，减去 $c(\text{prefix})\cdot s$ 这类与奖励相关的零均值项，也是**无偏 + 降方差**。

共同特征：**减去的量在当前策略下期望为零**，因此不引入偏差，只降低方差。

**分数中心化：同一个式子，拧过来的目的**

SC 也是"从分数里减掉期望分数"，但期望是在采样器 $q$ 下取的：

<div style="text-align:center">

$$\tilde s=s-\bar s, \qquad \bar s=\sum_v q_v\nabla_\theta\log p_v \qquad (7)$$

</div>

三处关键差异：

||减去的量|依赖被采样 token？|有训推不一致时对均值的影响|对方差的影响|定性|
|:---|:---|:---|:---|:---|:---|
|奖励基线|$b(\text{prefix})\cdot s$|依赖|同策略不变|下降|**降方差**|
|控制变量|$c(\text{prefix})\cdot s$|依赖|同策略不变|下降|**降方差**|
|分数中心化|$\bar s(\text{prefix})$（一个向量）|**不依赖**|从 $\mathbb{E}[R]\bar s+\mathrm{Cov}$ 变为 $\mathrm{Cov}$|**不变**|**纠偏**|

要点：

* **传统中心化（如 Reward Centering）**：作用对象是**奖励信号（Reward）**。它的做法是从每个时间步的奖励中减去奖励的经验平均值，使奖励信号均值居中。其目的是减少奖励信号的方差，让算法更关注状态和动作之间的相对差异，从而提升对奖励常数偏移的鲁棒性。
* **分数中心化（Score Centering）**：作用对象是**策略梯度中的 Score 项（即对数概率的梯度）**。当训推不一致发生时，策略梯度的期望不再为零，而是产生了一个系统性的"漂移项（Drift）"。分数中心化通过计算采样端分布下该位置所有可能 token 的平均梯度，并将其从真实更新中**减去（纯加性修正）**，从而在数学上精确抵消掉这个漂移，恢复同策略梯度（on-policy）的零均值性质。

## 具体实现

### top-k 代替整个词表

核心矛盾很朴素：**分数中心化要减的是词表上的向量期望，而存下采样器的整个词表分布在显存上是不可行的。**

|项|数量|
|:---|:---|
|Qwen3 词表大小 $V$|152K|
|单个 token 的完整 logprobs（fp32）|$152\text{K}\times 4\text{B}\approx 608$ KB|
|一个 batch：1024 条 rollout × 32K 序列长度|$1024\times32768\times152\text{K}\times4\text{B}\approx 20$ TB|

只需约束"采样器记录什么"：只记 top-$k$ 对数概率（$k=128$），尾部缺失的部分用训练器的分布补。

### 尾部重建

记采样器 top-$k$ 词元集合为头部 $\mathcal{H}$，其余为尾部 $\mathcal{T}$。重建分布 $\hat q$ 与质量比 $\rho$ 为：

<div style="text-align:center">

$$\hat q_v=\begin{cases}q_v, & v\in\mathcal{H}\\ \rho\,p_v, & v\in\mathcal{T}\end{cases} \qquad
\rho=\frac{1-\sum_{v\in\mathcal{H}}q_v}{1-\sum_{v\in\mathcal{H}}p_v} \qquad (8)$$

</div>

头部用采样器的**真实**概率（精确、无近似），尾部用训练器的**形状**加一个标量质量比校正，$\rho$ 保证 $\sum_v\hat q_v=1$。$\rho$ 的另一个读法：采样器尾部质量 / 训练器尾部质量。

### 标量损失

<div style="text-align:center">

$$\mathcal{L}=-R\Big(\log p_{y_t}-\sum_{v\in\mathcal{H}}\mathrm{sg}\,[q_v-\rho\,p_v]\log p_v\Big) \qquad (9)$$

</div>

* **只有被采样 token 的 $\log p_{y_t}$ 承担"信号"**，修正项承担"减去期望分数"。
* **修正项里的 $\log p_v$ 要对 $\theta$ 求导，而系数 $q_v-\rho p_v$ 被冻结**（$\mathrm{sg}$／`.detach()`）。

求导后：

<div style="text-align:center">

$$-\nabla_\theta\mathcal{L}=R\Big(s_{y_t}-\sum_{v\in\mathcal{H}}(q_v-\rho p_v)\,s_v\Big)=R\,(s_{y_t}-\hat{\bar s}) \qquad (10)$$

</div>

正好是"原始分数减期望分数"。因此实现上不需要手工构造 $\bar s$ 向量，写成**标量损失 + 反向传播**即可。

### 代码实现

```python
import jax.numpy as jnp
from jax.lax import stop_gradient

def score_centering_loss(train_logp, samp_logp, topk_ids, sampled_token, advantage):
    train_head_logp = train_logp[topk_ids]
    tail_mass_ratio = (1 - jnp.exp(samp_logp).sum()) / (1 - jnp.exp(train_head_logp).sum())
    head_prob_residual = jnp.exp(samp_logp) - tail_mass_ratio * jnp.exp(train_head_logp)
    logp_correction = (stop_gradient(head_prob_residual) * train_head_logp).sum()
    return -advantage * (train_logp[sampled_token] - logp_correction)
```

`jax.lax.stop_gradient` 等价于 PyTorch 的 `.detach()`；`train_logp` 覆盖整个词表，`samp_logp` 只是采样器的 top-$k$。

## 分析和实验

Qwen3-0.6B-Instruct 在 Countdown 上训练、Qwen3-30B-A3B-Base 在 INTELLECT-2 数据集的数学子集上训练。

### 训推不一致程度

* 在轻度 TIM（训推不一致）下，需要更多训练步才能积累足够的漂移，而在那之前，表现最好的方法彼此重叠、难分高下。
* 而 TIM 越大，各方法越早崩溃，差距也随之拉大。由于无力在很长的训练中对各修正方法做具有统计显著性的消融，实验**索性刻意放大 TIM**。

实验发现"人为给采样器权重加上相对训练器权重的偏移"所引起的 TIM 很有用。具体即令 $\theta_{\text{sampler}} = \theta_{\text{trainer}} + \Delta\theta$，其中 $\Delta\theta$ 在训练开始时从**各向同性高斯分布采样**，并在训练过程中保持不变。这虽然是最不真实的设置，却能最快地引发崩溃并拉开方法差距，还能让 TIM 连续可调，因而成为初步实验中不可或缺的工具。

<div style="text-align:center; margin:1em 0;">
<img src="/images/rl_score_centering/image3.png" alt="不同权重噪声尺度下各修正方法的训练准确率" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">不同权重噪声尺度下各修正方法的训练准确率<br>Image source: <a href="https://arxiv.org/abs/2609.20807">https://arxiv.org/abs/2609.20807</a></p>
</div>

* 可以看到分数中心化（SC）、截断重要性采样（TIS）与掩码重要性采样（MIS）表现最好，它们的组合 MIS + SC 与 TIS + SC 同样出色。
* 在最强噪声下，只有分数中心化本身、以及它与 MIS 或 TIS 的组合能够稳定训练。
* 图中还展示了漂移随训练累积的过程——崩溃的方法在失配更大时崩溃得更早。例如 DPPO 在三个噪声尺度下分别于约第 160、80、20 步崩溃；TIS 在最小噪声下训练稳定，但在两个较大噪声下分别于约第 180 步与第 40 步崩溃。

### 量化与陈旧度

为了让不同修正方法在数百步训练内（使用较短序列）就能显现差距，刻意把两种失配都设置得很严重。在量化设置中，只量化采样器（权重、激活与 KV 缓存），训练器仍用 bf16 精度。陈旧度设置同样刻意加重：推理引擎每 64 步才更新一次。

> 实践中更可取的做法是尽可能频繁地更新推理引擎，并对采样器和训练器施加相同的量化方案。

<div style="text-align:center; margin:1em 0;">
<img src="/images/rl_score_centering/image4.png" alt="量化采样器与陈旧度设置下的训练准确率" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">量化采样器（左）与陈旧度设置（右）下的训练准确率<br>Image source: <a href="https://arxiv.org/abs/2609.20807">https://arxiv.org/abs/2609.20807</a></p>
</div>

* 量化设置下，分数中心化单独使用、或叠加在 TIS/MIS 之上都表现最好。
* 但在陈旧度设置下，分数中心化与 TIS/MIS 的组合表现最佳，优于朴素的分数中心化。论文把这归因于：分数中心化是在采样器（而非训练器）分布下测协方差，TIS 部分修正了采样分布，分数中心化则消除剩余的漂移。

因此论文建议：只要训练器在两次同步之间可能远离采样器，就把分数中心化与某种重要性采样修正组合使用。PPO 与 DAPO 能扛住陈旧度，但在量化与权重噪声下崩溃。这与"它们的截断是为策略移动所产生的比率而设计"相符：陈旧度会产生这类比率，数值误差则不会。

### 30B 的结果

由于 Qwen3-30B-A3B 是混合专家（MoE）模型，采样器与训练器还可能在专家路由上产生分歧；论文没有回放路由索引，尽管实践中这样做更好。使用 FP8 采样器时，即使不做任何修正的策略梯度也能稳定训练，训练准确率达到 58%。一旦 KV 缓存量化到 FP4，策略梯度在 200 步内崩溃，MIS 在训练后期崩溃，而分数中心化（52%）与 TIS（51%）保持稳定。使用 INT8 采样器加 INT4 KV 缓存时，分数中心化达到 30%，TIS 达 12%，其余方法全部低于 5%。

<div style="text-align:center; margin:1em 0;">
<img src="/images/rl_score_centering/image5.png" alt="Qwen3-30B-A3B 在三种量化配置下的训练准确率" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">Qwen3-30B-A3B 在三种量化配置下的训练准确率<br>Image source: <a href="https://arxiv.org/abs/2609.20807">https://arxiv.org/abs/2609.20807</a></p>
</div>

### 方法局限性

分数中心化消除了漂移，但更新中剩余的协方差是在采样器（而非训练器）下测得的。这一失配在**严重陈旧度**下会显现——此时分数中心化与重要性采样组合使用时效果最好。此外，论文最主要的结论来自短序列上刻意设置的严重失配，它只是"轻度失配下长时间训练"的理想表示。

## slime / miles 框架支持情况

### slime：没有实现 score-centering

slime 主仓库中没有任何 score-centering 相关代码。它针对训推不一致提供的是**乘性（重要性采样）修正**，全部在 `slime/backends/megatron_utils/loss.py` 中：

| 参数 | 作用 |
|:---|:---|
| `--use-tis` | 打开 TIS：`tis = exp(old_log_probs - rollout_log_probs)`，按 `--tis-clip` / `--tis-clip-low` 截断后乘到 PG loss 上（`vanilla_tis_function`） |
| `--custom-tis-function-path` | 加载自定义 TIS/RS 函数；官方示例 `examples/train_infer_mismatch_helper/mis.py` 提供 MIS（token/sequence/geometric 三种 level） |
| `--use-rollout-logprobs` | 不重算 logprobs，直接用 rollout 引擎的 logprobs 当 old policy（省一次前向） |
| `--get-mismatch-metrics` | 只输出 mismatch 监控指标（mismatch_kl、train_rollout_logprob_abs_diff 等），不改 loss |

关键缺口：slime 的 rollout 数据只记录**被采样 token** 的 `rollout_log_probs`，没有记录采样器 top-k 候选及其概率——而 score-centering 的加性修正项 $\sum_{v\in\mathcal{H}}(q_v-\rho p_v)s_v$ 需要 top-k 词表的 $q_v$，所以即使想通过 `--custom-tis-function-path` 挂自定义 loss 也拿不到必需的数据。

### miles：完整实现了论文方法

miles（同生态的 RL 训练框架）实现了论文 [arXiv:2609.20807](https://arxiv.org/abs/2609.20807) 的完整方法，官方文档：`examples/infra_features/score_centering/README.md`（docs 页 `/examples/infra-features/score-centering`）。核心代码：

* `miles/backends/training_utils/loss/hub/score_centering/estimator.py` — 中心化估计器
* `miles/backends/training_utils/loss/hub/score_centering/importance_sampling.py` — none/TIS/MIS 三种加权
* `miles/backends/training_utils/loss/hub/score_centering_loss.py` — microbatch 级 loss 组装（entropy、ref-KL 正则可叠加）

**开启方式**（在现有 GRPO recipe 上加）：

```bash
--loss-type score_centering \
--advantage-estimator grpo \
--rollout-top-logprobs-num 128 \
--score-centering-is none \
--use-rollout-logprobs \
--disable-grpo-std-normalization \
--calculate-per-token-loss
```

`--score-centering-is` 取 `none` / `tis` / `mis`。配套参数：`--score-centering-tis-clip`（默认 2）、`--score-centering-mis-low/high`（默认 0.5 / 5）。选 `--loss-type score_centering` 会自动打开 `--sglang-enable-fp32-lm-head`，避免 LM head logits 被低精度舍入。它是独立的 REINFORCE 式 loss，PPO clip 参数不适用。`--disable-grpo-std-normalization` 关闭 std 归一化，对应论文的组中心化奖励。

**实现要点**（对应论文 Eq. 12）：

```text
rho   = max(1 - sum(q[H]), 1e-6) / max(1 - sum(p[H]), 1e-6)   # 尾部质量比
alpha = rho * f(1 / rho)                                       # 尾部缩放
loss  = -A * (sg[f(p[t]/q[t])] * log p[t]
             - sum(sg[q[H]*f(p[H]/q[H]) - alpha*p[H]] * log p[H]))
```

采样器分布是固定数据，重要性权重与头部残差全部 detach（与"标量损失"一节的 `sg` 一致）。两种候选记录模式：

* **unfiltered 采样**（top-p 1.0 / top-k -1）→ `selected` 模式：只记采样器 top-K 作为头部 $\mathcal{H}$，尾部用 $\rho p$ 建模，$K$ 是真实截断（论文的 top-k 近似）；
* **filtered 采样**（top-p / top-k）→ `support` 模式：记录整个过滤后的采样 support，$\mathcal{H}$ 即完整采样分布，**没有近似**，此时 head mass 与 tail ratio 应 ≈ 1。

**监控指标**：`sc_correction`、`sc_train_head_mass`、`sc_rollout_head_mass`、`sc_tail_ratio`、`sc_importance_weight`，以及 `train_rollout_kl`、`train_rollout_logprob_abs_diff`。头部质量小说明更多分布交给尾部模型；尾部比例大说明两侧剩余质量失配明显。

测试覆盖：`tests/fast/backends/training_utils/test_score_centering*.py`，用独立的稠密分布 oracle 对三种加权模式校验梯度（含采样 token 落在头部之外、常数奖励、极小尾部等边界），并有 TP/CP 分布式测试。

### 结论

* 想直接用 score-centering → 目前只能用 **miles**（slime 没有实现，且其数据管线缺少 top-k logprobs 记录，短期难扩展）。
* 只想缓解训推不一致且接受乘性修正 → slime 的 `--use-tis`（+ `mis.py` 的 MIS）即可，对应论文对比实验中的 TIS/MIS 基线；按论文结论，严重陈旧度下 TIS/MIS + score-centering 组合最佳，slime 单用 TIS/MIS 在量化噪声大的场景可能不够。
