---
title: "Tree-GRPO 论文总结"
date: 2026-12-03
draft: false
weight: 3600
tags: ["强化学习"]
math: true
toc: true
summary: "Tree-GRPO（基于树的组相对策略优化）论文总结：链式智能体 RL 的 rollout 开销与监督稀疏问题、以智能体交互步骤为树节点的树搜索采样（先初始化后扩展）、树内/树间两级组相对优势估计、树内 GRPO 与步骤级 DPO 的梯度等价性、预算受限与消融实验。子标签：树搜索、组相对优势、过程监督、智能体 RL、DPO。"
---

> paper: [https://arxiv.org/abs/2509.21240](https://arxiv.org/abs/2509.21240)

## 概要

1. 在长程、多轮智能体任务中，仅由**结果奖励驱动**的方法往往受困于监督信号稀疏的问题。
2. 论文提出基于树的组相对策略优化（Tree-based Group Relative Policy Optimization, Tree-GRPO）——一种以树搜索为骨架的组式智能体 RL 方法，其中每个**树节点**对应一个完整的智能体交互步骤。

方法特点：

* 采样效率高：树搜索采样让多条轨迹共享公共前缀，从而在固定的 token 或工具调用预算下获得**更多 rollout**。
* 优势校准：树状轨迹天然支持仅凭结果奖励就构造出步骤级的过程监督信号。基于此，Tree-GRPO 在**树内与树间**两个层级上分别估计组相对优势。
* 直接偏好优化：理论分析表明，树内层级的组相对策略优化目标与步骤级直接偏好学习的目标等价。

## 树式与传统链式的对比

<div style="text-align:center; margin:1em 0;">
<img src="/images/rl_tree_grpo/image1.png" alt="链式与树式智能体 RL 的对比" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">链式与树式智能体 RL 的对比：左一为链式采样、右一为树式采样，左二为采样效率对比（更少 rollout 预算）、右二为性能对比（更高性能）<br>Image source: <a href="https://arxiv.org/abs/2509.21240">https://arxiv.org/abs/2509.21240</a></p>
</div>

### 链式的特点

1. **rollout 开销沉重**。为每个任务独立采样多条轨迹，采样过程中存在大量冗余。落到实际的智能体 RL 中，这表现为 rollout 阶段主导了整体训练时间，而且工具调用本身可能代价不菲。
2. **长程多轮轨迹中的监督稀疏**。智能体轨迹随轮数增长，但当前的智能体 RL 仍然主要由结果奖励驱动。这种轨迹级的稀疏信号很难指明：在一段多轮、前后相依的序列中，究竟是哪一步、哪个动作促成了成功或导致了失败。这意味着即使大幅增加 rollout 预算，采样到的轨迹仍然只受同样有限的训练信号监督，学习过程因此严重失衡，甚至导致训练崩溃。

### 树式的特点

1. 得到的轨迹彼此交错、共享前缀片段。
2. 在相同预算下，树式可获得的样本量约为链式方法的 1.5 倍（取决于树的结构），这对 rollout 成本高昂的多轮智能体 RL 训练意义重大。

### 论文特点

1. 已有的树式 RL 方法多以 token 或句子为树节点。而在具有清晰步骤结构的智能体任务中，把一个完整的"**思考—动作—观测**"步骤作为树节点单位是自然而然的做法。这种边界清晰的上下文切分更适合智能体 RL，并且能在 token 与工具调用两个维度上显式约束 rollout 预算。
2. 借助树结构估计相对优势，构造出更细粒度的过程监督信号。具体而言：

* 在树的每个分叉点，把各子树叶子节点的结果奖励回传汇聚；
* 兄弟分支之间的差异就构成一个偏好学习目标，从而在子树之间提供过程级监督信号，而子树的深度决定了过程信号的粒度；
* 由于树搜索采用随机扩展，它天然会产生不同粒度的过程信号，使模型得以学习中间的决策过程。

## Tree-GRPO 方法实现

<div style="text-align:center; margin:1em 0;">
<img src="/images/rl_tree_grpo/image2.png" alt="Tree-GRPO 总体框架" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">Tree-GRPO 总体框架：智能体步骤级树搜索 rollout 与树内/树间两级分组优势估计<br>Image source: <a href="https://arxiv.org/abs/2509.21240">https://arxiv.org/abs/2509.21240</a></p>
</div>

### rollout 实现

采用"先初始化、后扩展"的做法：先并行初始化多条链，再迭代地采样节点进行扩展。

树中每个节点对应一个 $(\tau, \alpha, o)$ 三元组，分别表示思考、动作和新的观测。树搜索采样的完整流程如下：

1. **初始化。** 对每个 prompt $x_i$，先用策略模型 $\pi_\theta$ 生成 $M$ 条独立的**链式轨迹** $\mathcal{Y} = \{\mathcal{H}_i \sim \pi_\theta(\cdot\mid x_i)\}^M$，作为 $M$ 棵树 $\mathcal{T}$ 的初始状态。
2. **采样。** 然后从每棵树 $\mathcal{T}_i$ 中随机采样 $N$ 个节点 $\mathcal{P}_i = \{p_{i,j} \in \mathcal{T}_i\}^N$（叶节点，智能体答案除外）用于扩展。
3. **扩展。** 对每个被选中的节点 $p_{i,j}$，以**从根到该节点的完整上下文** $\mathcal{H}^{\lt t}_{i,j} = \{p^{\text{root}}_{i,j}, \dots, p^{\text{father}}_{i,j}, p_{i,j}\}$ 和**原始 prompt** $x_i$ 为输入，继续生成后续回复 $\mathcal{Y}_{\text{new}} = \{\mathcal{H}^{\ge t}_i \sim \pi_\theta(\cdot \mid x_i, \mathcal{H}^{\lt t}_i)\}^N$，再以 $\mathcal{T}_i \leftarrow \mathcal{T}_i \cup \mathcal{Y}_{\text{new}}$ 的方式作为新分支插入源树。

重复步骤 2 与步骤 3 共 $L$ 轮，树搜索过程为单个 prompt 产生的 rollout 总数为 $M \times (L \times N + 1)$。

> 解释：
> **初始化（第 0 轮）**：$M$ 棵树 × 1 条种子链 = $M$ 条 rollout。
> **每一轮扩展**（共 $L$ 轮）：第 $k$ 轮时，从**每棵树**中随机采 $N$ 个非叶节点，对每个节点以"根→该节点"的上下文为输入**接着往下写到终止**，得到一条新轨迹，挂成该节点的新分支。每棵树每轮新增 $N$ 条 rollout。
> 注意这里的累加是**线性**的，不是倍增。扩展出来的新分支在下一轮也可以被再次选中继续扩展，但"每轮只新采 $N$ 个节点"是硬性配额，所以每轮新增数恒为 $N$（每棵树）。
> **汇总**：$G = \underbrace{M}_{\text{种子}} + \underbrace{L \times N \times M}_{L \text{ 轮，每轮每棵 } N \text{ 条}} = M\,(LN + 1)$。

rollout 总数就是最终的组大小 $G$；这些 rollout 均匀分布在 $M$ 棵树上。设单条智能体轨迹的期望 rollout 预算（token 与工具调用）为 $B$。由于随机选中的节点期望深度约为最大深度的一半，单次树扩展的期望开销为 $\frac{B}{2}$。具体地，树搜索采样的总期望预算为：

<div style="text-align:center">

$$\mathbb{E}[B_{\text{tree}}] = M \cdot B + M \cdot L \cdot N \cdot \frac{B}{2} \qquad (1)$$

</div>

> 解释：
> **(a) 种子部分**：$M$ 条完整链，每条从零走到尾，成本 $B$ → $M \cdot B$。
> **(b) 扩展部分**：关键在单次扩展只要 $B/2$。扩展时前缀（包括此前所有思考、动作、以及**工具调用的返回结果**）直接复用，模型只需生成剩余后缀。论文的假设是：随机选中节点的期望深度约为最大深度的一半，而成本近似与"剩余长度"成比例，所以 $\mathbb{E}[\text{单次扩展成本}] \approx B/2$。单次扩展产出 1 条新轨迹，故每条新增轨迹只花半价。
> **(c) 扩展次数**："每棵树采 $N$ 个节点"，每轮共 $M \cdot N$ 次扩展，$L$ 轮共 $L \cdot M \cdot N$ 次。于是 $\mathbb{E}[B_{\text{tree}}] = M \cdot B + L \cdot M \cdot N \cdot B/2$。

在固定采样预算下，减小树数 $M$、增大扩展数 $N$ 与轮数 $L$ 可以增加 rollout 数量，但探索范围也随之收窄——更多轨迹共享同一前缀。

注意，式 (1) 是 $M \cdot B$ 加上扩展项的形式，并不是说该预算就比链式的 $M \cdot B$ 多。式 (1) 对应的轨迹数不止 $M$ 个，而是 $M \times (LN+1)$ 个——对比的链式预算应该是 $M \times (LN+1) \times B = M \cdot B + M \cdot N \cdot L \cdot B$。相比之下，在相同 rollout 数目下，树式可以节省 $M \cdot N \cdot L \cdot B / 2$ 的预算。

### 树式相对优势

链式的相对优势只停留在轨迹级，多个步骤的整条多轮轨迹被赋予同一份信用：

<div style="text-align:center">

$$A(\mathcal{H}) = A(\{(\tau_0,\alpha_0,o_0), \dots, (\tau_T,\alpha_T,o_T)\}) = A(\tau_0,\alpha_0,o_0) = \dots = A(\tau_T,\alpha_T,o_T) \qquad (2)$$

</div>

在树的每个分叉点，各子树叶子回传的结果奖励之间的差异，自然构成针对不同子树的偏好学习目标。这种偏好学习所产生的过程信号，其粒度由**子树深度调制**。为实现这种基于树的信用分配，我们在每棵树内部做**分组优势估计**，组记为 $\mathcal{G}_{\text{Intra-tree}}(\mathcal{T}_i)$：

<div style="text-align:center">

$$\hat{A}_{\text{Intra/Inter-tree}}(\mathcal{H}_i) = \frac{R(\mathcal{H}_i) - \text{mean}(\{R(\mathcal{H}_j)\}_{j \in \mathcal{G}_{\text{Intra/Inter-tree}}(\mathcal{T}_i)})}{\text{std}(\{R(\mathcal{H}_j)\}_{j \in \mathcal{G}_{\text{Intra/Inter-tree}}(\mathcal{T}_i)})} \qquad (3)$$

</div>

下图的示例中：橙色虚线框是树内组（每棵树一个，大小 $1 + L \times N = 3$），蓝色虚线框是树间组（两棵树的 6 片叶并集，$G = M \times (L \times N + 1)$）。

```mermaid
flowchart TB
    subgraph INTER["𝒢_Inter-tree ＝ 下面各树叶子汇总成一组，大小 G = M×(L×N+1) = 6"]
        direction TB

        subgraph T1["树 𝒯₁（1 条种子链 + L×N = 2 次扩展）"]
            direction TB
            X1(["prompt xᵢ"]) --> A1["种子链·步骤1"]
            A1 --> A2["步骤2"]
            A2 --> A3["步骤3"]
            A1 --> AE1["扩展 ①·步骤2′"]
            A2 --> AE2["扩展 ②·步骤2″"]
            subgraph G1["𝒢_Intra-tree(𝒯₁)　mean/std 只在树 1 内算 → (1,0,1) 得 +0.71 / −1.41 / +0.71"]
                AL1["叶1　R = 1"]
                AL2["叶2　R = 0"]
                AL3["叶3　R = 1"]
            end
            A3 --> AL1
            AE1 --> AL2
            AE2 --> AL3
        end

        subgraph T2["树 𝒯₂"]
            direction TB
            X2(["prompt xᵢ"]) --> B1["种子链·步骤1"]
            B1 --> B2["步骤2"]
            B2 --> B3["步骤3"]
            B1 --> BE1["扩展 ①·步骤2′"]
            B2 --> BE2["扩展 ②·步骤2″"]
            subgraph G2["𝒢_Intra-tree(𝒯₂)　mean/std 只在树 2 内算 → (1,0,0) 得 +1.41 / −0.71 / −0.71"]
                BL1["叶1　R = 1"]
                BL2["叶2　R = 0"]
                BL3["叶3　R = 0"]
            end
            B3 --> BL1
            BE1 --> BL2
            BE2 --> BL3
        end
    end

    NOTE["橙色虚线框 ＝ 树内组（每棵树一个，大小 1+L×N = 3）<br/>蓝色虚线框 ＝ 树间组（两棵树的 6 片叶并集，G = M×(L×N+1)）<br/>注：蓝框只示意「并集」这一集合关系，实际只取叶子，不含中间步骤节点"]

    style INTER stroke-dasharray: 6 4,stroke:#1565c0,stroke-width:2px,fill:#e8f0fe
    style G1 stroke-dasharray: 6 4,stroke:#e67e22,stroke-width:2px,fill:#fff4e5
    style G2 stroke-dasharray: 6 4,stroke:#e67e22,stroke-width:2px,fill:#fff4e5
    style NOTE fill:#ffffff,stroke:#9e9e9e,stroke-dasharray: 3 3
```

最终优势是树内与树间的加权：

<div style="text-align:center">

$$\hat{A}_{\text{tree}}(\mathcal{H}_i) = \hat{A}_{\text{Intra-tree}}(\mathcal{H}_i) + \hat{A}_{\text{Inter-tree}}(\mathcal{H}_i) \qquad (4)$$

</div>

最终的树式组相对策略优化目标为：

<div style="text-align:center">

$$J_{\text{Tree-GRPO}}(\theta) = \mathbb{E}_{x\sim\mathcal{D},\;\mathcal{H}_{\text{tree-search}}\sim\pi_{\text{old}}(\cdot\mid x)}\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|\mathcal{H}_i|}\sum_{t=1}^{|\mathcal{H}_i|}\min\Big(r_{i,t}(\theta)\hat{A}_{\text{tree}}(\mathcal{H}_i),\; \text{clip}\big(r_{i,t}(\theta), 1-\epsilon, 1+\epsilon\big)\hat{A}_{\text{tree}}(\mathcal{H}_i)\Big) - \beta\, D_{\text{KL}}\big(\pi_\theta(\mathcal{H}\mid x)\,\Vert\,\pi_{\text{ref}}(\mathcal{H}\mid x)\big)\right] \qquad (5)$$

</div>

其中 $\pi_{\text{ref}}$ 与 $\pi_{\text{old}}$ 分别是参考 LLM 与上一代策略 LLM，$D_{\text{KL}}$ 表示 KL 散度。重要性采样比 $r_{i,t}(\theta)$ 定义在 token 级 $t$ 上。

## 方法理论解释

树内 GRPO 与步骤级 DPO 具有相同的梯度结构，差异只在于权重项。

对每个中间树节点 $(x, \mathcal{H}_{\lt t})$，其后续轨迹按奖励可分为两类，记为 $\mathcal{H}^{\text{win}}_{\ge t}$ 与 $\mathcal{H}^{\text{loss}}_{\ge t}$，对应奖励 $\{1, 0\}$。轨迹概率定义为：

<div style="text-align:center">

$$p_\theta(\mathcal{H}^{\text{win}}_{\ge t}) = 1 - p_\theta(\mathcal{H}^{\text{loss}}_{\ge t}) = \prod_{\tau=t}^{T}\pi_\theta(\mathcal{H}^{\text{win}}_{\tau} \mid x, \mathcal{H}_{\lt \tau}) \qquad (6)$$

</div>

步骤级 DPO 的目标：

<div style="text-align:center">

$$\nabla_\theta J_{\text{step-DPO}}(\theta) = \mathbb{E}_{(x,\mathcal{H}_{\lt t},\mathcal{H}^{\text{win}}_{\ge t},\mathcal{H}^{\text{loss}}_{\ge t})\sim\mathcal{D}}\Big[\underbrace{\beta\, p_\theta(\mathcal{H}^{\text{loss}}_{\ge t}\mid x,\mathcal{H}_{\lt t})}_{\text{权重}}\cdot\big(\nabla_\theta \log p_\theta(\mathcal{H}^{\text{win}}_{\ge t}\mid x,\mathcal{H}_{\lt t}) - \nabla_\theta \log p_\theta(\mathcal{H}^{\text{loss}}_{\ge t}\mid x,\mathcal{H}_{\lt t})\big)\Big] \qquad (7)$$

</div>

相应地，树内 GRPO 的梯度也可整理为由 $\mathcal{H}^{\text{win}}_{\ge t}$ 与 $\mathcal{H}^{\text{loss}}_{\ge t}$ 组合而成的形式：

<div style="text-align:center">

$$\nabla_\theta J_{\text{Intra-tree}}(\theta) = p_\theta(\mathcal{H}^{\text{win}}_{\ge t}) \cdot p_\theta(\mathcal{H}^{\text{loss}}_{\ge t}) \cdot \Big[\nabla_\theta \log p_\theta(\mathcal{H}^{\text{win}}_{\ge t}\mid x, \mathcal{H}_{\lt t}) - \nabla_\theta \log p_\theta(\mathcal{H}^{\text{loss}}_{\ge t}\mid x, \mathcal{H}_{\lt t})\Big] \qquad (8)$$

</div>

步骤级 DPO 与树内 GRPO 的梯度估计量都可写成如下形式：

<div style="text-align:center">

$$\nabla_\theta J_{\text{unified}}(\theta) = \underbrace{w}_{\text{权重}} \cdot \underbrace{\Big(\nabla_\theta \log p_\theta(\mathcal{H}^{\text{win}}_{\ge t}) - \nabla_\theta \log p_\theta(\mathcal{H}^{\text{loss}}_{\ge t})\Big)}_{\text{偏好优势梯度}} \qquad (9)$$

</div>

唯一的差别在于权重项 $w$ 的取法。

这表明，树内 GRPO 可以理解为隐式地执行步骤级偏好优化：它继承了步骤级 DPO 的关键性质，却工作在在线 rollout 设定之下。

## 实验

### 问答测试

* **单跳问答**：与链式 RL 方法相比，Tree-GRPO 依然稳定提升，在小模型（如 Qwen2.5-1.5B、Qwen2.5-3B）上尤为明显。不过对大多数单跳问题来说，智能体并不需要多轮 ReAct 式交互，通常一轮检索加一轮作答即可解决。由于该设定下的树深有限（通常为 2），过程级信号相对轨迹级信号的额外收益也有限。
* **网页智能体问答**：Tree-GRPO 在四个测试集上依然一致优于链式 GRPO。

### 限定预算

* 树式方法在不同预算设定下都稳定提升。特别是在 rollout 预算极为紧张时，链式 RL 几乎学不会多轮交互，而树式方法的结果明显更好（相对提升 112%）。
* 随着 rollout 预算增加，树式方法"训练轨迹更多"的优势在单跳设定中逐渐减弱，而"过程监督更细"的优势在多跳设定中依然存在。Tree-GRPO 只用四分之一的 rollout 预算就超过了链式方法。此外，预算较大时，树式采样在参数选择上更灵活。

### 平均动作数改善

<div style="text-align:center; margin:1em 0;">
<img src="/images/rl_tree_grpo/image3.png" alt="与链式对比，在 reward 和平均动作数上的改善" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">与链式方法对比，在奖励和平均动作数上的改善（Qwen2.5-3B 与 Llama3.2-3B-it）<br>Image source: <a href="https://arxiv.org/abs/2509.21240">https://arxiv.org/abs/2509.21240</a></p>
</div>

除训练奖励的提升之外，树式方法还促使 LLM 智能体进行更长的交互（即更多次工具调用）——解决每个多跳问题的平均动作数从 2.4 增至 3.0。这对训练能够处理更复杂长程任务的智能体尤为有意义。

<div style="text-align:center; margin:1em 0;">
<img src="/images/rl_tree_grpo/image4.png" alt="不同学习率预热与 KL 散度设置下的效果对比" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">不同学习率预热比例与 KL 系数设置下的效果对比<br>Image source: <a href="https://arxiv.org/abs/2509.21240">https://arxiv.org/abs/2509.21240</a></p>
</div>

在训练 3B 以下的小模型时，学习率预热是格外敏感的超参数。在所有预热比例设置下，树式方法都优于链式方法。论文还对 KL 项的系数做了消融——它往往是 LLM RL 中的关键。结果同样表明，树式方法在不同设定下都能保持稳定，而权重适当的 KL 项有助于模型在受限的探索空间内学得更好。

### 树式优势的消融

<div style="text-align:center; margin:1em 0;">
<img src="/images/rl_tree_grpo/image5.png" alt="树式优势估计的消融实验" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">树式优势估计的消融实验：不同 rollout 预算下 Intra-tree、Inter-tree 及其组合的表现<br>Image source: <a href="https://arxiv.org/abs/2509.21240">https://arxiv.org/abs/2509.21240</a></p>
</div>

* 当 rollout 预算较为有限时（例如 $M=2, N=2, L=1$），单棵树内的分支数很少。树内分组回复的稀缺使 $\hat{A}_{\text{Intra-tree}}$ 方差很大、基线估计不稳，RL 训练极易崩溃。当树内分支足够多时（例如 $N=6$）这一问题便不复存在。
* 借助 $\hat{A}_{\text{Intra-tree}}$ 所具有的对称步骤级偏好学习性质，$\hat{A}_{\text{Inter-tree}}$ 可以在树内分支不足时充当后备的基线与估计器。实验中，把 $\hat{A}_{\text{Intra-tree}}$ 与 $\hat{A}_{\text{Inter-tree}}$ 结合，在多种 $M, N, L$ 配置下都带来更稳定、更好的训练表现。

Tree-GRPO 这一做法让智能体 RL 既具备步骤级偏好学习的性质，又保留了更好的稳定性。值得一提的是，由于树搜索在同一预算下采样更高效，即使只使用最朴素的全局组相对优势（即 $\hat{A}_{\text{Inter-tree}}$），树式方法的结果仍优于链式 GRPO。
