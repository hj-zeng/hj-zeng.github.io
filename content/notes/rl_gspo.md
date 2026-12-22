---
title: "GSPO 论文总结"
date: 2026-11-19
draft: false
weight: 3500
tags: ["强化学习"]
math: true
toc: true
summary: "GSPO（Sequence-level Importance Sampling）论文总结：GRPO token 级重要性采样的方差累积与模型崩溃问题、序列级重要性比率与裁剪、GSPO-token 变体、MoE 专家激活波动与 Routing Replay、slime 实现对比。子标签：GSPO、GRPO、序列级重要性采样、MoE、裁剪。"
---

> paper: [https://arxiv.org/abs/2507.18071](https://arxiv.org/abs/2507.18071)

## 总览

* GRPO 的问题

    1. GRPO 的重要性采样会引入高方差训练噪声，该噪声随响应长度增加而逐步累积，并被裁剪机制进一步放大，最终引发模型崩溃
    2. 奖励与优化 mismatch：重要性采样是 token 级别的，奖励是序列级别的

* GSPO

GSPO 基于**序列似然**定义重要性比率，并在序列层面执行裁剪、奖励和优化。相较于 GRPO 算法，GSPO 取得了更优的训练效率和性能，显著稳定了混合专家（MoE）的强化学习训练。

## GRPO 问题分析

符号表示：参数 $\theta$、策略 $\pi_\theta$、查询 $x$、查询集合 $\mathcal{D}$、响应 $y$，策略 $\pi_\theta$ 下的似然记为 $\pi_\theta(y|x)=\prod_{t=1}^{|y|}\pi_\theta(y_t|x,y_{\lt t})$，其中 $|y|$ 表示 $y$ 中 token 的数量。一个查询-响应对 $(x,y)$ 可由验证器（verifier）$r$ 打分，得到奖励 $r(x,y)\in[0,1]$。

* **GRPO 优化目标**

GRPO 的优化目标表示为：

<div style="text-align:center">

$$\mathcal{J}_\text{GRPO}(\theta) = \mathbb{E}_{x\sim\mathcal{D},\, \{y_i\}_{i=1}^G\sim\pi_{\theta_\text{old}}(\cdot|x)}
\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|y_i|}\sum_{t=1}^{|y_i|}
\min\left(w_{i,t}(\theta)\widehat{A}_{i,t},\, \mathrm{clip}\left(w_{i,t}(\theta),1-\varepsilon,1+\varepsilon\right)\widehat{A}_{i,t}\right)
\right], \qquad (1)$$

</div>

其中 $G$ 是每个查询 $x$ 生成的响应数量（即组大小），token $y_{i,t}$ 的重要性比率 $w_{i,t}(\theta)$ 和优势 $\widehat{A}_{i,t}$ 分别为：

<div style="text-align:center">

$$w_{i,t}(\theta)=\frac{\pi_\theta(y_{i,t}|x,y_{i,\lt t})}{\pi_{\theta_\text{old}}(y_{i,t}|x,y_{i,\lt t})},\quad
\widehat{A}_{i,t}=\widehat{A}_i=\frac{r(x,y_i)-\mathrm{mean}\left(\{r(x,y_i)\}_{i=1}^G\right)}{\mathrm{std}\left(\{r(x,y_i)\}_{i=1}^G\right)}, \qquad (2)$$

</div>

即 $y_i$ 中所有 token 共享同一优势 $\widehat{A}_i$。

* **GRPO/PPO clip**

模型规模、稀疏性（如 MoE 模型）以及响应长度的增长，要求强化学习使用较大的 rollout 批次以最大化硬件利用率。为提升样本效率，标准做法是将大批 rollout 数据划分为多个小批量（mini-batch）进行梯度更新。这一过程不可避免地引入了 off-policy 学习设定——响应 $y$ 采样自旧策略 $\pi_{\theta_\text{old}}$，而非当前被优化的策略 $\pi_\theta$。这也解释了 PPO 和 GRPO 中裁剪机制的必要性：**防止过于“off-policy”的样本参与梯度估计**。

* **GRPO 重要性采样**

重要性采样的原理是：通过对来自行为分布 $\pi_\text{beh}$ 的样本重新加权，来估计函数 $f$ 在目标分布 $\pi_\text{tar}$ 下的期望：

<div style="text-align:center">

$$\mathbb{E}_{z\sim\pi_\text{tar}}\left[f(z)\right]=\mathbb{E}_{z\sim\pi_\text{beh}}\left[\frac{\pi_\text{tar}(z)}{\pi_\text{beh}(z)}\,f(z)\right]. \qquad (3)$$

</div>

关键在于，这依赖于对来自行为分布 $\pi_\text{beh}$ 的多个样本（$N\gg 1$）取平均，重要性权重 $\frac{\pi_\text{tar}(z)}{\pi_\text{beh}(z)}$ 才能有效校正分布偏差。

* **GRPO 重要性采样偏差**

token 级重要性权重的失效揭示了一条核心原则：**优化目标的单元应当与奖励的单元相匹配**。既然奖励是授予整个序列的，在 token 层面施加 off-policy 校正便显得有问题。

GRPO 在每个 token 位置 $t$ 施加重要性权重 $\frac{\pi_\theta(y_{i,t}|x,y_{i,\lt t})}{\pi_{\theta_\text{old}}(y_{i,t}|x,y_{i,\lt t})}$。由于该权重仅基于**每个下一 token 分布** $\pi_{\theta_\text{old}}(\cdot|x,y_{i,\lt t})$ 的单个样本 $y_{i,t}$，它**无法起到预期的分布校正作用**。相反，它向训练梯度引入高方差噪声，在长序列上不断累积，并被裁剪机制进一步放大。这会导致往往不可逆的模型崩溃。一旦崩溃发生，恢复训练将无济于事——即使回退到先前检查点并精心调节超参数（如裁剪范围）、延长生成长度或更换强化学习查询集也无济于事。

## 序列级别的重要性采样

分析：在语言生成语境下，**序列级**重要性权重 $\frac{\pi_\theta(y|x)}{\pi_{\theta_\text{old}}(y|x)}$ 具有明确的理论含义：它反映了从 $\pi_{\theta_\text{old}}(\cdot|x)$ 采样的响应 $y$ 偏离 $\pi_\theta(\cdot|x)$ 的程度，这自然与**序列级奖励对齐**，并可作为**裁剪机制**的有意义指示器。

GSPO 采用以下序列级优化目标：

<div style="text-align:center">

$$\mathcal{J}_\text{GSPO}(\theta)=
\mathbb{E}_{x\sim\mathcal{D},\, \{y_i\}_{i=1}^G\sim\pi_{\theta_\text{old}}(\cdot|x)}
\left[
\frac{1}{G}\sum_{i=1}^{G}
\min\left(s_i(\theta)\widehat{A}_i,\, \mathrm{clip}\left(s_i(\theta),1-\varepsilon,1+\varepsilon\right)\widehat{A}_i\right)
\right], \qquad (4)$$

</div>

其中采用基于组的优势估计：

<div style="text-align:center">

$$\widehat{A}_i=\frac{r(x,y_i)-\mathrm{mean}\left(\{r(x,y_i)\}_{i=1}^G\right)}{\mathrm{std}\left(\{r(x,y_i)\}_{i=1}^G\right)}, \qquad (5)$$

</div>

并基于序列似然定义重要性比率 $s_i(\theta)$：

<div style="text-align:center">

$$\begin{aligned}
s_i(\theta)&=\left(\frac{\pi_\theta(y_i|x)}{\pi_{\theta_\text{old}}(y_i|x)}\right)^{\frac{1}{|y_i|}}\\
&=\exp\left(\frac{1}{|y_i|}\sum_{t=1}^{|y_i|}\log\frac{\pi_\theta(y_{i,t}|x,y_{i,\lt t})}{\pi_{\theta_\text{old}}(y_{i,t}|x,y_{i,\lt t})}\right). \qquad (6)
\end{aligned}$$

</div>

因此，GSPO 对**整个响应**而非单个 token 施加**裁剪**，以将过于“off-policy”的样本排除在梯度估计之外，这与序列级奖励和优化均相匹配（裁剪、奖励和重要性采样的维度都统一了）。另外，$s_i(\theta)$ 采用长度归一化以降低方差，并将 $s_i(\theta)$ 控制在统一的数值范围内。否则，少数 token 的似然变化会导致序列级重要性比率的剧烈波动，且不同长度响应的重要性比率将需要不同的裁剪范围。

## 梯度对比

GSPO 目标的梯度可推导如下（为简洁起见省略裁剪）：

<div style="text-align:center">

$$\begin{aligned}
\nabla_\theta \mathcal{J}_\text{GSPO}(\theta)
&=\nabla_\theta \mathbb{E}_{x\sim\mathcal{D},\, \{y_i\}_{i=1}^G\sim\pi_{\theta_\text{old}}(\cdot|x)}
\left[\frac{1}{G}\sum_{i=1}^{G}s_i(\theta)\widehat{A}_i\right] \\
&=\mathbb{E}_{x\sim\mathcal{D},\, \{y_i\}_{i=1}^G\sim\pi_{\theta_\text{old}}(\cdot|x)}
\left[\frac{1}{G}\sum_{i=1}^{G}s_i(\theta)\widehat{A}_i\cdot\nabla_\theta\log s_i(\theta)\right] \\
&=\mathbb{E}_{x\sim\mathcal{D},\, \{y_i\}_{i=1}^G\sim\pi_{\theta_\text{old}}(\cdot|x)}
\left[\frac{1}{G}\sum_{i=1}^{G}
\left(\frac{\pi_\theta(y_i|x)}{\pi_{\theta_\text{old}}(y_i|x)}\right)^{\frac{1}{|y_i|}}\widehat{A}_i
\cdot\frac{1}{|y_i|}\sum_{t=1}^{|y_i|}\nabla_\theta\log\pi_\theta(y_{i,t}|x,y_{i,\lt t})
\right]. \qquad (7)
\end{aligned}$$

</div>

作为对比，GRPO 目标的梯度如下（注意 $\widehat{A}_{i,t}=\widehat{A}_i$）：

<div style="text-align:center">

$$\begin{aligned}
\nabla_\theta \mathcal{J}_\text{GRPO}(\theta)
&=\nabla_\theta \mathbb{E}_{x\sim\mathcal{D},\, \{y_i\}_{i=1}^G\sim\pi_{\theta_\text{old}}(\cdot|x)}
\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|y_i|}\sum_{t=1}^{|y_i|}w_{i,t}(\theta)\widehat{A}_{i,t}\right] \\
&=\mathbb{E}_{x\sim\mathcal{D},\, \{y_i\}_{i=1}^G\sim\pi_{\theta_\text{old}}(\cdot|x)}
\left[\frac{1}{G}\sum_{i=1}^{G}\widehat{A}_i
\cdot\frac{1}{|y_i|}\sum_{t=1}^{|y_i|}
\frac{\pi_\theta(y_{i,t}|x,y_{i,\lt t})}{\pi_{\theta_\text{old}}(y_{i,t}|x,y_{i,\lt t})}
\nabla_\theta\log\pi_\theta(y_{i,t}|x,y_{i,\lt t})
\right]. \qquad (8)
\end{aligned}$$

</div>

因此，GSPO 与 GRPO 的根本区别在于**它们如何对 token 对数似然的梯度进行加权**。在 GRPO 中，各 token 依据其各自的“重要性权重” $\frac{\pi_\theta(y_{i,t}|x,y_{i,\lt t})}{\pi_{\theta_\text{old}}(y_{i,t}|x,y_{i,\lt t})}$ 加权。然而这些不相等的权重可取值于 $(0,1+\varepsilon]$（当 $\widehat{A}_i>0$）或 $[1-\varepsilon,+\infty)$（当 $\widehat{A}_i<0$），其影响不可忽略，并会随训练推进而累积、产生不可预测的后果。相比之下，GSPO 对一个响应中的所有 token 等权加权，消除了 GRPO 的这一不稳定性因素。

## GSPO-token

在多轮强化学习（multi-turn RL）等场景中，希望获得比序列级更细粒度的优势调节。为此，论文还引入 GSPO 的 token 级目标变体，即 **GSPO-token**，以允许逐 token 的优势定制：

<div style="text-align:center">

$$\mathcal{J}_\text{GSPO-token}(\theta)=
\mathbb{E}_{x\sim\mathcal{D},\, \{y_i\}_{i=1}^G\sim\pi_{\theta_\text{old}}(\cdot|x)}
\left[
\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|y_i|}\sum_{t=1}^{|y_i|}
\min\left(s_{i,t}(\theta)\widehat{A}_{i,t},\, \mathrm{clip}\left(s_{i,t}(\theta),1-\varepsilon,1+\varepsilon\right)\widehat{A}_{i,t}\right)
\right], \qquad (9)$$

</div>

其中

<div style="text-align:center">

$$s_{i,t}(\theta)=\mathrm{sg}\left[s_i(\theta)\right]\cdot\frac{\pi_\theta(y_{i,t}|x,y_{i,\lt t})}{\mathrm{sg}\left[\pi_\theta(y_{i,t}|x,y_{i,\lt t})\right]}, \qquad (10)$$

</div>

$\mathrm{sg}[\cdot]$ 表示仅取数值但停止梯度，对应 PyTorch 中的 `detach` 操作。GSPO-token 的梯度可推导为：

<div style="text-align:center">

$$\begin{aligned}
\nabla_\theta \mathcal{J}_\text{GSPO-token}(\theta)
&=\nabla_\theta \mathbb{E}_{x\sim\mathcal{D},\, \{y_i\}_{i=1}^G\sim\pi_{\theta_\text{old}}(\cdot|x)}
\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|y_i|}\sum_{t=1}^{|y_i|}s_{i,t}(\theta)\widehat{A}_{i,t}\right] \\
&=\mathbb{E}_{x\sim\mathcal{D},\, \{y_i\}_{i=1}^G\sim\pi_{\theta_\text{old}}(\cdot|x)}
\left[\frac{1}{G}\sum_{i=1}^{G}s_i(\theta)\cdot\frac{1}{|y_i|}\sum_{t=1}^{|y_i|}
\widehat{A}_{i,t}\frac{\nabla_\theta\pi_\theta(y_{i,t}|x,y_{i,\lt t})}{\pi_\theta(y_{i,t}|x,y_{i,\lt t})}\right] \\
&=\mathbb{E}_{x\sim\mathcal{D},\, \{y_i\}_{i=1}^G\sim\pi_{\theta_\text{old}}(\cdot|x)}
\left[\frac{1}{G}\sum_{i=1}^{G}\left(\frac{\pi_\theta(y_i|x)}{\pi_{\theta_\text{old}}(y_i|x)}\right)^{\frac{1}{|y_i|}}
\cdot\frac{1}{|y_i|}\sum_{t=1}^{|y_i|}
\widehat{A}_{i,t}\nabla_\theta\log\pi_\theta(y_{i,t}|x,y_{i,\lt t})
\right]. \qquad (11)
\end{aligned}$$

</div>

注意 $\frac{\pi_\theta(y_{i,t}|x,y_{i,\lt t})}{\mathrm{sg}[\pi_\theta(y_{i,t}|x,y_{i,\lt t})]}$ 的数值为 1，故 $s_{i,t}(\theta)$ 在数值上等于 $s_i(\theta)$。对比 GSPO 与 GSPO-token 的目标与梯度可知：当将响应 $y_i$ 中所有 token 的优势设为同一值（即 $\widehat{A}_{i,t}=\widehat{A}_i$）时，GSPO-token 与 GSPO 在优化目标、裁剪条件和理论梯度上数值完全一致，而 GSPO-token 仍享有逐 token 调节优势的更高灵活性。

## 实验分析

* 实验结果

<div style="text-align:center; margin:1em 0;">
<img src="/images/rl_gspo/image1.png" alt="训练效果比较" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">训练效果比较<br>Image source: <a href="https://arxiv.org/abs/2507.18071">https://arxiv.org/abs/2507.18071</a></p>
</div>

* clip 的解释性

<div style="text-align:center; margin:1em 0;">
<img src="/images/rl_gspo/image2.png" alt="裁剪比例比较" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">裁剪比例比较<br>Image source: <a href="https://arxiv.org/abs/2507.18071">https://arxiv.org/abs/2507.18071</a></p>
</div>

尽管 GSPO 裁剪了显著更多的 token、从而用于训练（梯度估计）的 token 更少，它仍取得了高于 GRPO 的训练效率。这一反直觉的发现——裁剪更大比例的 token 反而带来更优的训练效率——进一步表明 GRPO 的 token 级梯度估计本身是含噪且低效的。相比之下，GSPO 的序列级方法提供了更可靠、更有效的学习信号。

* MOE 训推不一致的影响

MoE 模型的**专家激活波动性**会阻碍强化学习训练正常收敛。具体而言，在一次或多次梯度更新后，同一响应所激活的专家会发生显著变化。例如，对于 48 层的 Qwen3-30B-A3B-Base 模型，每次强化学习梯度更新后，对于同一 rollout 样本，新策略 $\pi_\theta$ 下激活的专家约有 10% 与旧策略 $\pi_{\theta_\text{old}}$ 下不同。这一现象在更深的 MoE 模型中更为突出，使得 token 级重要性比率 $w_{i,t}(\theta)=\frac{\pi_\theta(y_{i,t}|x,y_{i,\lt t})}{\pi_{\theta_\text{old}}(y_{i,t}|x,y_{i,\lt t})}$ 剧烈波动并进一步使其失效，从而阻碍强化学习训练的正常收敛。

GRPO 需要 Routing Replay 训练策略才能使 MoE 强化学习正常收敛。

**Routing Replay** 训练策略：缓存 $\pi_{\theta_\text{old}}$ 中激活的专家，并在计算重要性比率 $w_{i,t}(\theta)$ 时于 $\pi_\theta$ 中“重放”这些路由模式。这样，对每个 token $y_{i,t}$，$\pi_\theta(y_{i,t}|x,y_{i,\lt t})$ 与 $\pi_{\theta_\text{old}}(y_{i,t}|x,y_{i,\lt t})$ 共享同一激活网络，从而恢复 token 级重要性比率的稳定性，并保证跨梯度更新对一致激活网络进行优化。实验表明，Routing Replay 是 MoE 模型 GRPO 训练正常收敛的必备技术。

<div style="text-align:center; margin:1em 0;">
<img src="/images/rl_gspo/image3.png" alt="路由重放的效果" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">路由重放的效果<br>Image source: <a href="https://arxiv.org/abs/2507.18071">https://arxiv.org/abs/2507.18071</a></p>
</div>

尽管 Routing Replay 使 MoE 模型的 GRPO 训练能够正常收敛，但其重用路由模式的做法带来额外的**内存与通信开销**，并可能限制 MoE 模型的实际容量。相比之下，GSPO 消除了对 Routing Replay 的依赖，完全能够以常规方式计算重要性比率 $s_i(\theta)$、正常收敛并稳定优化。GSPO 只关注序列似然 $\pi_\theta(y_i|x)$，对单个 token 似然 $\pi_\theta(y_{i,t}|x,y_{i,\lt t})$ 不敏感。由于 MoE 模型始终维持其语言建模能力，序列似然不会剧烈波动。所以，GSPO 从根本上解决了 MoE 模型的专家激活波动问题，免除了 Routing Replay 等复杂权宜之计。这不仅简化并稳定了训练过程，还允许模型在不受人为约束的情况下发挥其全部容量。

除了 MOE 训推不一致，还有推理引擎和训练引擎带来的不一致性：

鉴于训练引擎（如 Megatron）与推理引擎（如 SGLang 和 vLLM）之间的精度差异，实践中通常使用训练引擎重新计算采样响应在旧策略 $\pi_{\theta_\text{old}}$ 下的似然。然而，GSPO 仅使用序列级（而非 token 级）似然进行优化，而直觉上前者对精度差异的**容忍度要高得多**。因此，GSPO 使得**直接使用推理引擎返回的似然**进行优化成为可能，从而避免用训练引擎重新计算。这在部分 rollout（partial rollout）、多轮强化学习以及训练-推理分离（disaggregated）框架等场景中尤为有益。

## slime 实现

### 对比总结

|对比项|GRPO|GSPO|PPO|
|:---|:---|:---|:---|
|IS ratio 粒度|**token 级**，每个 token 一个 ratio|**序列级**，整条 response 共享一个 ratio|**token 级**，与 GRPO 完全相同|
|ratio 公式|$r_t=\dfrac{\pi_\theta(y_t\mid s_t)}{\pi_{old}(y_t\mid s_t)}$|$s_i=\left(\dfrac{\pi_\theta(y_i\mid x)}{\pi_{old}(y_i\mid x)}\right)^{1/\lvert y_i\rvert}=\exp\!\Big(\dfrac{1}{\lvert y_i\rvert}\sum_t \log\dfrac{\pi_\theta(y_t\mid s_t)}{\pi_{old}(y_t\mid s_t)}\Big)$|$r_t=\dfrac{\pi_\theta(y_t\mid s_t)}{\pi_{old}(y_t\mid s_t)}$|
|代码入口|`loss.py:1033` 逐 token 算 `ppo_kl`|`ppo_utils.py:95-121` `compute_gspo_kl` 序列内求均值再 expand|与 GRPO 共用 `loss.py:1030-1033`|
|CP 需求|无|必须 all-gather 完整 response|无|
|奖励加工|序列标量**原样广播**到每个 token|同 GRPO|每 token 加 KL 惩罚，**序列标量只加到末 token**（`loss.py:769-781`）|
|优势来源|组内归一化，序列内常数|同 GRPO|GAE($\gamma,\lambda$) + critic baseline，**逐 token 不同**|
|典型 `--eps-clip`|`0.2`（默认）|`3.5e-4` ~ `4e-4`|`0.2`（默认，另有 value clip）|

**PPO 与 GRPO 的 IS ratio 完全相同（token 级），真正的区别在 advantage——PPO 用“稠密 per-token 奖励 + GAE + critic”，GRPO/GSPO 用“序列常数奖励 + 组内 baseline”；GSPO 再进一步把 ratio 换成序列级。**

也就是说，有三个彼此独立的设计轴：

1. **奖励如何分摊到 token**：PPO 做时序分摊（末端注入 + GAE + critic），GRPO/GSPO 不做分摊（常数广播）。
2. **advantage 粒度**：PPO 逐 token 不同；GRPO/GSPO 序列内常数。
3. **IS ratio 粒度**：PPO/GRPO token 级；GSPO 序列级。

三者的组合：PPO = token ratio + per-token advantage；GRPO = token ratio + 序列常数 advantage；GSPO = 序列 ratio + 序列常数 advantage。

### clip 量级比较

token ratio 的典型波动是 O(0.1) 量级，用 0.2 的 clip 区间才有意义——GRPO 与 PPO 都用 token ratio，所以默认 `0.2` 适用。而 $s_i$ 是 $|y_i|$ 个 token ratio 的**几何平均**，$\log s_i$ 近似为 token 级 log-ratio 的均值——若 token 间偏差近似独立，其标准差会按 $1/\sqrt{|y_i|}$ 缩小；再叠加训练早期策略变化很小，$s_i$ 通常非常接近 1。若仍用 0.2，clip 几乎永远不触发，等价于无 clip 的普通策略梯度。

* token ratio 的波动

记逐 token log-ratio 为 $d_t=\ell_t-\ell_t^{old}$，则

<div style="text-align:center">

$$r_t=e^{d_t}\approx 1+d_t \qquad (12)$$

</div>

一次 rollout 后策略只更新一点点，$d_t$ 的典型量级约 $10^{-2}\sim10^{-1}$，即 token ratio 大致落在 $0.9\sim1.1$。因此 GRPO/PPO 的 `--eps-clip 0.2` 覆盖 $[0.8,1.2]$，正好筛掉分布两端少量越界 token——clip 有实际作用。

* 序列 ratio 的波动：$\sqrt{T}$ 压缩

GSPO 的序列 ratio 是 token ratio 的几何平均：

<div style="text-align:center">

$$s_i=\Big(\prod_t r_t\Big)^{1/T}=\exp\Big(\frac{1}{T}\sum_t d_t\Big)=\exp(\bar d) \qquad (13)$$

</div>

取 log 后就是 token 级 log-ratio 的均值：$\log s_i=\bar d$。若各 token 的 $d_t$ 近似独立、标准差为 $\sigma$，则

<div style="text-align:center">

$$\mathrm{std}(\log s_i)=\mathrm{std}(\bar d)=\frac{\sigma}{\sqrt{T}} \qquad (14)$$

</div>

序列越长，波动被压得越厉害。假设 $\sigma=0.1$：

|response 长度 $T$|$\mathrm{std}(\log s_i)=\sigma/\sqrt{T}$|$s_i$ 大致范围|`eps=0.2` 是否触发|
|:---|:---|:---|:---|
|1|0.1|0.90 ~ 1.11|偶尔（约 2σ）|
|100|0.01|0.98 ~ 1.02|几乎不|
|1024|0.0031|0.994 ~ 1.006|几乎从不|
|8192|0.0011|0.998 ~ 1.002|从不|

token ratio 的 $\sigma$ 与序列 ratio 的 $\sigma/\sqrt{T}$ 相差约 $\sqrt{T}$ 倍。若两者用同一个 `eps`，必然一个太松、一个太紧：对 token ratio 合适的 `0.2`，用在 $T=1024$ 的 $s_i$ 上等于“永不 clip”。

**token ratio 的波动是 $\sigma$，序列 ratio 的波动（独立部分）是 $\sigma/\sqrt{T}$；clip 阈值必须与“被 clip 的那个量的实际波动尺度”同量级——所以 GRPO/PPO 用 0.2，GSPO 用 3e-4。**

### PPO 的公式：token 级 ratio + 稠密 per-token advantage

PPO 的 IS ratio 与 GRPO 完全相同，仍是 token 级：

<div style="text-align:center">

$$r_t(\theta)=\exp(\ell_t-\ell_t^{old}),\qquad
\mathcal{L}_{PPO}=-\frac{1}{|y|}\sum_t \min\!\big(r_t \hat A_t,\ \mathrm{clip}(r_t,1-\varepsilon,1+\varepsilon_{high})\,\hat A_t\big) \qquad (15)$$

</div>

但 $\hat A_t$ 的来源不同。RM 给的原始奖励 $R(x,y)$ 是序列级标量，PPO 分支先把它加工成 per-token 奖励：

<div style="text-align:center">

$$\tilde r_t=-\beta_{kl}\,\widehat{KL}_t,\qquad
\tilde r_{T}\mathrel{+}=R(x,y)\quad(\text{仅最后一个 response token}) \qquad (16)$$

</div>

再用 critic 的 value 做 GAE：

<div style="text-align:center">

$$\delta_t=\tilde r_t+\gamma V(s_{t+1})-V(s_t),\qquad
\hat A_t=\delta_t+\gamma\lambda\,\hat A_{t+1} \qquad (17)$$

</div>

于是**序列奖励通过 bootstrap 从末端反向分摊到每个 token**，得到逐 token 不同的 advantage。这也是 PPO 与 GRPO/GSPO 最本质的区别：PPO 改变的是 advantage 的稠密程度，而不是 ratio 的粒度。

补充：slime 的 GAE 默认 $\gamma=\lambda=1$；critic 侧用 PPO-style value clip 计算 value loss（阈值 `--value-clip`）；策略侧可选 dual clip `--eps-clip-c`，对负 advantage 的 token ratio 再设一个更宽的截断上界。

### 区分两种“重要性采样”

slime 里出现 IS 的地方有两类，不要混淆：

1. **训练内的 PPO ratio**：当前策略 $\pi_\theta$ 相对训练开始时旧策略 $\pi_{old}$ 的比值，用于 PPO clip。GRPO / GSPO / PPO 在 ratio 层面的差异全部在这里。
2. **推理-训练失配修正（TIS / ICE）**：训练侧 log-prob 相对 **rollout engine（sglang）** log-prob 的比值，用于校正 fp8 / 推理引擎数值差异。实现在 `vanilla_tis_function`（`loss.py:884-905`）和 `icepop_function`（`loss.py:908-931`），**所有 estimator 下都是 token 级**，与本文的 GRPO/GSPO/PPO 差异正交。

具体差别参见：[slime 中 π_theta / π_old 的来源与两类重要性采样]({{< relref "slime_is.md" >}})，本文讨论是第一类。

### 代码路径

#### $\pi_{old}$ 的来源

`policy_loss_function`（`loss.py:934`）开头：

```python
old_log_probs = batch["rollout_log_probs"] if args.use_rollout_logprobs else batch.get("log_probs")
```

* 默认（不传 `--use-rollout-logprobs`）：$\pi_{old}$ 是本轮 rollout 结束后、训练开始前用训练侧前向重新算的 log-prob；
* 传 `--use-rollout-logprobs`：直接用 rollout engine 的 log-prob。

#### **GRPO / PPO 分支（token 级）**

`loss.py:1030-1033`（`advantage_estimator` 不是 `gspo` 时的公共 `else` 分支，GRPO 与 PPO 都走这里）：

```python
old_log_probs = torch.cat(old_log_probs, dim=0)
log_probs = torch.cat(log_probs, dim=0)
ppo_kl = old_log_probs - log_probs      # 逐 token
```

随后 `compute_policy_loss`（`ppo_utils.py:124-148`）：

```python
ratio = (-ppo_kl).exp()                 # = exp(logp_theta - logp_old)，token 级
pg_losses1 = -ratio * advantages
pg_losses2 = -ratio.clamp(1 - eps_clip, 1 + eps_clip_high) * advantages
```

#### GSPO 分支

`loss.py:1021-1029` 调用 `compute_gspo_kl`（`ppo_utils.py:95-121`）：

```python
# 序列内按 loss_mask 求平均 log-ratio
ppo_kl = [
    ((old_logprob - log_prob) * loss_mask).sum() / torch.clamp_min(loss_mask.sum(), 1)
    for log_prob, old_logprob, loss_mask in zip(...)
]
# 广播回每个 token（local 形状，供 CP 下使用）
ppo_kl = [kl.expand_as(log_prob) for kl, log_prob in zip(ppo_kl, local_log_probs, ...)]
```

之后仍然走**同一个** `compute_policy_loss`，于是 `ratio = (-ppo_kl).exp()` 就是广播后的 $s_i$。也就是说 loss 计算函数不区分 GRPO/GSPO/PPO，区分发生在 `ppo_kl` 的构造方式上。

因为需要跨整条 response 求和，GSPO 必须先 all-gather：

```python
need_full_log_probs = args.use_opsm or args.advantage_estimator == "gspo"   # loss.py:992
full_log_probs = [all_gather_with_cp(...) for ...]                          # loss.py:997-1008
```

`all_gather_with_cp` 定义在 `slime/backends/megatron_utils/cp_utils.py:127`，会把各 CP rank 的 log-prob 片段按全局位置拼回完整 response（空位补 0），保证 $\sum_t$ 是对完整序列求的，而不是某个 CP 分片。GRPO/PPO 不需要这一步，token 级 ratio 天然可以在 CP 分片内独立完成。

#### PPO 分支：奖励加工 + GAE

`loss.py:769-781`：

```python
elif args.advantage_estimator == "ppo":
    kl_coef = -args.kl_coef
    for reward, per_token_kl in zip(old_rewards, kl, strict=False):
        token_level_rewards = per_token_kl * kl_coef      # 每 token KL 惩罚
        if cp_rank == 0:
            token_level_rewards[-1] += reward             # 序列 reward 只加在末 token
        rewards.append(token_level_rewards)
    advantages, returns = get_advantages_and_returns_batch(
        total_lengths, response_lengths, values, rewards, args.gamma, args.lambd
    )
```

要点：

* `--kl-coef` 在 PPO 分支才真正进入训练信号（每 token 的 KL 惩罚）；GRPO/GSPO/CISPO 分支的 `get_grpo_returns` 忽略 `kl`（`loss.py:763-767`），此时 `--kl-coef` 只影响日志。
* 序列 reward 只加到 CP rank 0 的最后一个 token，其余 token 靠 GAE 反向传播拿到信用。
* `advantage_estimator == "ppo"` 需要 critic（`values`）；GRPO/GSPO 不需要。
* GAE 实现为 `get_advantages_and_returns_batch` / `chunked_gae`（`ppo_utils.py:478-560`），CP 下同样先 all-gather values 和 rewards。

#### 相关指标

|指标|GRPO 下含义|GSPO 下含义|PPO 下含义|
|:---|:---|:---|:---|
|`train/ppo_kl`|逐 token 的 $\ell^{old}-\ell$ 的 token 平均|逐序列 KL 的 token 加权平均（序列内所有 token 同值）|同 GRPO（token 级）|
|`train/pg_clipfrac`|被 clip 的 token 占比|被 clip 的 **序列**所包含的 token 占比（token 加权）|被 clip 的 token 占比|
|`train/ois`|`exp(-ppo_kl)`，token 级 ratio 均值|序列级 ratio 的 token 加权均值（`loss.py:1063`）|同 GRPO|
|`train/tis` / `tis_clipfrac`|训练 vs rollout engine 的 token 级比值|**同左，不变**|**同左，不变**|
|`train/value_loss` / `value_clipfrac`|无|无|critic 的 clipped value loss（`loss.py:1199-1219`）|

注意 `ppo_kl` 是 old-vs-current 的策略漂移，**不是** ref KL；ref KL 只在 `--use-kl-loss` 时以 `train/kl_loss` 出现。
