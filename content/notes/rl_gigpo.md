---
title: "GiGPO 论文总结"
date: 2026-11-23
draft: false
weight: 3500
tags: ["强化学习"]
math: true
toc: true
summary: "GiGPO（Group-in-Group Policy Optimization）论文总结：多轮 LLM agent 训练的信用分配问题、回合级 + 步骤级两层分组优势估计、整体方法、实验与消融、slime 的支持情况。子标签：GIGPO、GRPO、多轮智能体、信用分配。"
---

> paper: [arXiv:2505.10978](https://arxiv.org/abs/2505.10978)

## 背景

GIGPO（Group-in-Group Policy Optimization，组中组策略优化）在 GRPO 的基础上，更新了组内的优势估计计算方式，细分为回合层面的优势（原 GRPO 计算）和步骤层面（更细粒度的划分）的优势，提高了多轮 LLM 智能体训练的整体性能。

**多轮 agent 训练的特点**

> 与之对比的静态任务

1. 智能体与环境的交互在多个步骤中展开，通常只产生**稀疏或延迟**的奖励；
2. 各个步骤的信用分配较为困难。

GRPO 的优势：低内存开销、无评论家优化和可扩展到大模型等优良特性。

GRPO 的劣势：其优势主要集中在**数学问题求解**和**代码生成**等单轮任务上，这些任务中奖励立即产生且信用分配简单直接。

GiGPO 的关键观察：在相同任务和初始环境条件下，组内许多轨迹由于无效动作或循环（如重新访问同一网页、房间或游戏场景）而多次遇到相同状态。**这些共享状态为步骤级分组构建和计算更细粒度的优势估计提供了天然基础**。GiGPO 利用这些步骤级分组，基于动作在同一状态下的相对表现为**动作分配局部信用**，在避免每步额外 rollout 的成本爆炸的同时实现更精确的优化。因此，GiGPO 保持完全无评论家且不需要辅助价值模型，同时为训练 LLM 智能体引入了更精细的信用信号。

## 整体方法

虽然基于组的 RL 算法已被证明在单轮任务中训练 LLM 非常有效，但将其扩展到**多步智能体**场景在**信用分配**方面面临关键挑战。

<div style="text-align:center; margin:1em 0;">
<img src="/images/rl_gigpo/image1.png" alt="GRPO 与 GiGPO 对比示意图" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">GRPO 与 GiGPO 对比示意图<br>Image source: <a href="https://arxiv.org/abs/2505.10978">https://arxiv.org/abs/2505.10978</a></p>
</div>

左：GRPO 示意图，将每条轨迹视为整体，为整个回合计算单一相对优势，无法为各个步骤提供可操作的反馈。

中：针对 GRPO 的补救，通过 $\pi_{\theta_{\text{old}}}$ 对每个状态 $s_t$ 进行多个单步动作的 rollout，缺陷是需要额外的前向传播，以及评估从未实际执行的假设性动作奖励的困难。

右：GiGPO 示意图，引入两层分组结构：保留回合级分组以进行整体性能比较，同时通过回溯性地**聚合遇到相同环境状态的动作**，动态构建一组额外的步骤级分组。这种“组中组”构建产生两种互补优势：(1) 回合相对优势捕获每条轨迹的整体效果，提供稳定的全局训练信号；(2) 步骤相对优势聚焦于哪些动作在同一状态中优于其同类，赋予梯度细粒度信用。

## 实现细节

<div style="text-align:center; margin:1em 0;">
<img src="/images/rl_gigpo/image2.png" alt="GiGPO 整体框架图" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">GiGPO 整体框架图<br>Image source: <a href="https://arxiv.org/abs/2505.10978">https://arxiv.org/abs/2505.10978</a></p>
</div>

左边表示 agent 与环境交互，右边表示产生的 rollout 数据，以及两个层次的分组：1）Episode-level 回合层面，在每条轨迹层面计算优势；2）Step-level 步骤层面，对相同状态、不同动作及不同奖励进行分组，产生更细粒度的优势。

### 回合相对优势

> GRPO 原始的优势计算。

固定任务 $x$ 和相同初始状态下，通过 rollout 智能体策略 $\pi_{\theta_{\text{old}}}$ 收集 $N$ 条完整轨迹。其中每条轨迹表示为 $\tau_i = \{(s_1^{(i)}, a_1^{(i)}, r_1^{(i)}), \ldots, (s_T^{(i)}, a_T^{(i)}, r_T^{(i)})\}$，初始状态满足 $s_1^{(1)} = s_1^{(2)} = \ldots = s_1^{(N)}$。对于每条轨迹，利用总回报 $R(\tau_i) = \sum_t r_t^{(i)}$ 作为智能体完成任务有效性的整体度量。然后，将轨迹及其对应回报组织为回合级分组：

<div style="text-align:center">

$$G^E = \left\{\langle \tau_1, R(\tau_1)\rangle, \langle \tau_2, R(\tau_2)\rangle, \ldots, \langle \tau_N, R(\tau_N)\rangle\right\} \qquad (1)$$

</div>

为评估组内每条轨迹的全局相对质量，通过将总回报用组均值和归一化因子归一化，为每条 $\tau_i$ 计算回合相对优势 $A^E(\tau_i)$：

<div style="text-align:center">

$$A^E(\tau_i) = \frac{R(\tau_i) - \text{mean}\{R(\tau_j)\}_{j=1}^{N}}{F_{\text{norm}}\{R(\tau_j)\}_{j=1}^{N}} \qquad (2)$$

</div>

在 GRPO 中，默认归一化因子定义为标准差，即 $F_{\text{norm}} = \text{std}$。然而，这可能引入难度偏差，即来自低方差组（如非常简单或困难任务）的轨迹会获得不成比例的大梯度。在 LLM 智能体场景中，任务通常涉及非常长的时程，这种效应往往会频繁出现，可能影响更新的稳定性。作为替代，论文还考虑固定归一化因子 $F_{\text{norm}} = 1$，这产生无偏的留一估计器（Leave-One-Out estimator）。这一简单调整有助于在某些具有挑战性的智能体场景中稳定训练。

### 步骤相对优势

回合相对优势提供了宏观的、贯穿轨迹的信号，但它无法区分轨迹内**各个动作的贡献**。步骤级分组：对于同一状态，收集不同动作并比较其结果，从而学习哪些选择相对更好或更差。论文的做法是引入锚点状态分组，避免额外 LLM 开销。

**锚点状态分组。** 由于所有轨迹 $\{\tau_1, \ldots, \tau_N\}$ 来自相同任务 $x$ 和相同初始条件，许多环境状态自然地跨回合出现，甚至在单条轨迹内跨时间步出现。令 $U = \{\tilde{s}_1, \tilde{s}_2, \ldots, \tilde{s}_U\}$ 表示出现在轨迹组 $\{\tau_1, \ldots, \tau_N\}$ 中的所有不同环境状态的集合。将每个唯一状态 $\tilde{s} \in U$ 视为隐式锚点，用它来收集该状态的所有匹配出现，因此称 $\tilde{s}$ 为“锚点状态”。基于此，可以构建 $|U|$ 个步骤级分组（每个唯一锚点状态 $\tilde{s}$ 对应一个），定义如下：

<div style="text-align:center">

$$G^S(\tilde{s}) = \left\{\langle a_t^{(i)}, r_t^{(i)}\rangle \;\middle|\; s_t^{(i)} = \tilde{s},\; 1 \leq i \leq N,\; 1 \leq t \leq T\right\} \qquad (3)$$

</div>

注：

1. 每一步及时奖励来源于环境反馈；
2. $i$ 表示轨迹索引，$t$ 表示动作索引，（$i, t$）表示第 $i$ 条轨迹第 $t$ 次动作。

与逐状态 rollout 不同，此过程不产生额外 rollout：它完全是离线的，只需使用哈希表进行轻量级的基于键的分组。每个分组 $G^S(\tilde{s})$ 包含同一环境状态的多个实例，配对潜在不同的动作。因此，该结构有效地构建了步骤级分组，为后续步骤级优势估计奠定基础。

**相对优势计算。** 虽然每个元组 $\langle a_t^{(i)}, r_t^{(i)}\rangle$ 包含即时奖励 $r_t^{(i)}$，但它可能是稀疏的，尤其在长程任务中。为更好地捕获长期影响，论文为每个步骤关联一个折扣回报。令 $\gamma \in (0, 1]$ 为标准 RL 折扣因子。对于 $G^S(\tilde{s})$ 中的每个元素，我们计算其折扣回报 $R_t^{(i)}$：

<div style="text-align:center">

$$R_t^{(i)} = \sum_{k=t}^{T} \gamma^{k-t} r_k^{(i)} \qquad (4)$$

</div>

该量捕获动作 $a_t^{(i)}$ 对后续奖励的未来影响，而非仅依赖即时奖励 $r_t^{(i)}$。相应地，每个 $\tilde{s} \in U$ 的步骤级分组变为：

<div style="text-align:center">

$$G^S(\tilde{s}) = \left\{\langle a_t^{(i)}, R_t^{(i)}\rangle \;\middle|\; s_t^{(i)} = \tilde{s},\; 1 \leq i \leq N,\; 1 \leq t \leq T\right\} \qquad (5)$$

</div>

一旦形成步骤级分组，我们为每个 $\tilde{s} \sim U$ 和 $G^S(\tilde{s})$ 中的每个动作 $a_t^{(i)}$ 计算步骤相对优势：

<div style="text-align:center">

$$A^S\left(a_t^{(i)}\right) = \frac{R_t^{(i)} - \text{mean}\left\{R_t^{(j)} \;\middle|\; (a_t^{(j)}, R_t^{(j)}) \in G^S(\tilde{s})\right\}}{F_{\text{norm}}\left\{R_t^{(j)} \;\middle|\; (a_t^{(j)}, R_t^{(j)}) \in G^S(\tilde{s})\right\}} \qquad (6)$$

</div>

$A^S$ 提供**微观信用分配**和对从**同一状态出发的各个动作相对质量的细粒度反馈**。与 $A^E$ 的粗粒度、贯穿轨迹的信号相比，它提供步骤级指导，这对于在长程智能体任务中精炼决策至关重要。

**步骤级分组如何工作？**

<div style="text-align:center; margin:1em 0;">
<img src="/images/rl_gigpo/image3.png" alt="步骤级分组工作示意" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">步骤级分组工作示意<br>Image source: <a href="https://arxiv.org/abs/2505.10978">https://arxiv.org/abs/2505.10978</a></p>
</div>

上图中给出直观说明，展示步骤相对优势的效用。考虑来自集合 $\{\tau_i\}_{i=1}^{N}$ 的两条示例轨迹。在 $\tau_1$ 中，智能体首先选择第 2 个商品（错误），然后返回上一页并选择第 1 个商品（正确），成功完成任务。由于时间折扣，较早的动作（第 2 个商品）获得比较晚正确动作（第 1 个商品）更低的折扣回报。在 $\tau_2$ 中，智能体点击“下一页”，最终未能找到目标且未获得奖励。通过基于共享锚点状态将这些动作聚合到同一步骤级分组，GiGPO 计算其相对优势并产生明确的偏好排序：

<div style="text-align:center">

$$A^S(\text{第 1 个商品}) > A^S(\text{第 2 个商品}) > A^S(\text{下一页}) \qquad (7)$$

</div>

这一排序成功捕获了先前基于组的 RL 方法（GRPO 等）所遗漏的**长期效用的细粒度区别**。

## 整体优势

最终将两个级别的优势信号合并为单一的组中组优势，以在全局（回合）和局部（步骤）尺度上分配信用：

<div style="text-align:center">

$$\mathcal{J}_{\text{GiGPO}}(\theta) = \mathbb{E}_{x \sim p(X)}\left[\frac{1}{N}\sum_{i=1}^{N}\frac{1}{T}\sum_{t=1}^{T} \min\left(\rho_\theta\left(a_t^{(i)}\right) A\left(a_t^{(i)}\right),\; \mathrm{clip}\left(\rho_\theta\left(a_t^{(i)}\right), 1-\epsilon, 1+\epsilon\right)A\left(a_t^{(i)}\right)\right) - \beta D_{\text{KL}}\left(\pi_\theta(\cdot \mid x) \| \pi_{\text{ref}}(\cdot \mid x)\right)\right] \qquad (8)$$

</div>

其中 $\omega \in \mathbb{R}_{\geq 0}$ 是平衡回合相对优势和步骤相对优势的加权系数，组合优势为 $A(a_t^{(i)}) = A^E(\tau_i) + \omega A^S(a_t^{(i)})$。$A^E(\tau_i)$ 捕获一个回合相对于组内其他回合的优劣，而 $A^S(a_t^{(i)})$ 在共享环境状态条件下精炼步骤级性能，二者联合为 LLM 智能体的策略优化提供层次化监督。其中 $\rho_\theta(a_t^{(i)}) = \frac{\pi_\theta(a_t^{(i)} \mid s_t^{(i)}, x)}{\pi_{\theta_{\text{old}}}(a_t^{(i)} \mid s_t^{(i)}, x)}$ 是重要性采样比率（importance sampling ratio），$\beta$ 控制 KL 惩罚的强度，鼓励接近参考策略 $\pi_{\text{ref}}$。

## 实验

### 实验设置

1. 锚点状态分组通过在两个状态的相似度（最长匹配子序列）超过阈值 0.9 时将其分组来执行；
2. Qwen2.5-1.5B/3B/7B-Instruct 作为基础模型；
3. 加权系数 $\omega$ 设为 1；
4. rollout 组大小 $N$ 设为 8；
5. 搜索问答遵循 Search-R1 中的相同设置：使用 E5 作为检索器；rollout 组大小 $N$ 设为 5；最大轮数设为 4。

### 实验结果

两个 benchmark 都是最优。

<div style="text-align:center; margin:1em 0;">
<img src="/images/rl_gigpo/image4.png" alt="GiGPO 实验结果" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">GiGPO 实验结果<br>Image source: <a href="https://arxiv.org/abs/2505.10978">https://arxiv.org/abs/2505.10978</a></p>
</div>

GiGPO$_{\text{w/ std}}$ 表示使用 $F_{\text{norm}} = \text{std}$，而 GiGPO$_{\text{w/o std}}$ 使用 $F_{\text{norm}} = 1$。

搜索任务的表现：

<div style="text-align:center; margin:1em 0;">
<img src="/images/rl_gigpo/image5.png" alt="搜索任务表现" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">搜索任务表现<br>Image source: <a href="https://arxiv.org/abs/2505.10978">https://arxiv.org/abs/2505.10978</a></p>
</div>

从结果可以看出：

1. 归一化因子 $F_{\text{norm}}$ 是任务相关的，而非普适有益。在相对困难的任务（如 Look、Pick2 和 WebShop）上，标准差缩放（$F_{\text{norm}} = \text{std}$）可能放大来自过于困难样本或高度不平衡组的梯度，损害更新稳定性；因此固定 $F_{\text{norm}} = 1$ 获得更高成功率。然而，$F_{\text{norm}} = 1$ 在其他任务上没有明显优势，两种变体表现相近。这表明 $F_{\text{norm}} = \text{std}$ 在奖励方差稳定时仍然可以有益。
2. **虽然搜索增强问答相对短程**，但 GiGPO 的步骤级信号仍然产生了有意义的改进。此外，GiGPO 在工具使用上明显更高效。在每次查询最多 3 次工具调用的限制下，7B 模型在单跳任务上平均仅需约 0.9 次调用，在多跳任务上平均约 1.6 次调用。这种效率可能源于 **GiGPO 有效识别和抑制多轮决策中冗余查询的能力**。例如，在重复模式如 query1 → info1 → query1 → info1 → query1 → info1 中，GiGPO 将其分组到同一步骤级分组并在训练中消除不必要的重复调用。

### 消融实验

<div style="text-align:center; margin:1em 0;">
<img src="/images/rl_gigpo/image6.png" alt="消融实验" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">消融实验<br>Image source: <a href="https://arxiv.org/abs/2505.10978">https://arxiv.org/abs/2505.10978</a></p>
</div>

1. 移除回合相对优势（GiGPO$_{\text{w/o } A^E}$）导致所有任务大幅下降，因为策略不再接收稳定的贯穿轨迹的信号来鼓励长程一致性。
2. 丢弃步骤相对优势（GiGPO$_{\text{w/o } A^S}$）导致明显下降，尤其在 Cool、Pick2 和 WebShop 等更复杂和苛刻的任务上，这些任务可能需要在每个决策步骤进行细致的训练反馈。在这种情况下，精确的逐步信用分配对于有效学习和策略精炼至关重要。
3. GiGPO$_{\text{w/ std}}$ 和 GiGPO$_{\text{w/o std}}$ 之间的**相对性能差距与结构消融中观察到的相比相对较小**。这表明**回合级和步骤级信号的组合**是性能增益的主要驱动因素。

### 步骤级分组分布在整个训练过程中的演变

<div style="text-align:center; margin:1em 0;">
<img src="/images/rl_gigpo/image7.png" alt="步骤级分组分布演变" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">步骤级分组分布演变<br>Image source: <a href="https://arxiv.org/abs/2505.10978">https://arxiv.org/abs/2505.10978</a></p>
</div>

1. 大小为 1 的步骤级分组（即 $|G^S(\tilde{s})| = 1$ 的分组）在整个训练过程中仅占 < 35%。这表明大多数状态（超过 65%）跨轨迹重复出现，因此对锚点状态分组有贡献。
2. 第 10 次迭代时，大分组大小 $|G^S(\tilde{s})| \geq 10$ 占超过 20%，反映了**训练早期的行为冗余**。这与不成熟策略经常产生无效动作或陷入重复循环的事实一致。
3. 随着训练进展，分组大小分布发生显著变化。到第 75 次迭代时，观察到极端分组大小的实质性减少：$10 \leq |G^S(\tilde{s})| < 50$ 从 16.2% 降至 12.1%，$|G^S(\tilde{s})| \geq 50$ 从 5.6% 降至 3.1%。这一变化表明智能体正在学习避免先前常见的死胡同和无效动作，并开始展现出更多样化和有目的的决策。
4. 到第 140 次迭代时，分布紧密集中在分组大小 6 到 8 之间。鉴于 $N$ 设为 8，这种收敛意味着回合分组内所有 8 条轨迹现在行为一致：LLM 智能体已学到完成任务的连贯且鲁棒的策略，与成功率（> 80%）的平台期一致。

### 计算预算与局限

* **预算**

  锚点状态分组（涉及哈希表查找）每迭代仅需 0.01s，步骤相对优势计算（涉及简单算术运算）仅增加 0.53s。这些操作占每次迭代训练总时间的 < 0.002%。

* **局限**

  GiGPO 的一个潜在局限性是依赖状态匹配来构建锚点分组。在高度复杂的环境中，由于噪声或细微差异，相同状态可能难以检测。

## slime 对 GiGPO 的支持

**总体结论**：slime 目前**没有内置名为 GiGPO 的 advantage estimator**，但其架构恰好覆盖了 GiGPO 的全部组成：回合级优势（$A^E$ 部分）原生支持；步骤级优势（$A^S$ 部分）可通过自定义优势函数钩子插件化实现；多轮 agent 的数据生成与稀疏奖励链路也已原生支持。

### 回合级优势 $A^E$：原生支持

GiGPO 的回合级部分就是 GRPO，slime 直接支持：

* `--advantage-estimator grpo` 选择 GRPO 优势估计（`docs/zh/get_started/usage.md`）；
* rollout 侧 `_post_process_rewards`（`slime/ray/rollout.py`）在奖励送入训练前做**组内归一化**：
  * 组内减均值（`rewards_normalization`，默认开启，`--disable-rewards-normalization` 关闭）——对应论文 $F_{\text{norm}} = 1$（无偏 Leave-One-Out）变体；
  * 再除以组内标准差（`grpo_std_normalization`，默认开启，`--disable-grpo-std-normalization` 关闭）——对应论文默认的 $F_{\text{norm}} = \text{std}$ 变体；
  * 组大小 $N$ 即 `--n-samples-per-prompt`；
* 训练侧 `compute_advantages_and_returns`（`slime/backends/megatron_utils/loss.py`）把标量 reward 广播到样本的每个 token。

### 步骤级优势 $A^S$：通过 `--custom-advantage-function-path` 插件化

slime 训练侧提供优势计算替换钩子：

* `--custom-advantage-function-path`（`slime/utils/arguments.py`）指定一个函数 `fn(args, rollout_data)`，一旦设置就**完全替代**内置的 advantage/return 计算（`slime/backends/megatron_utils/loss.py`）；
* 该函数需要就地写入 `rollout_data["advantages"]` 与 `rollout_data["returns"]`，之后 policy loss 原样消费，无需改动损失代码（`loss.py`）。

GiGPO 的步骤级逻辑——锚点状态分组、折扣回报、组内归一化、加权合并 $A(a_t^{(i)}) = A^E(\tau_i) + \omega A^S(a_t^{(i)})$——可以完整实现在这个钩子里。

### 多轮 agent 数据基础：原生支持

GiGPO 面向多轮 agent 训练，slime 提供了对应的 agent-first 数据链路：

* `slime/agent/trajectory.py` 的 `TrajectoryManager`：把多轮消息树线性化为带 loss mask 的 `list[Sample]`，每个 turn 是一个训练样本，**轨迹的结局 reward 广播给该轨迹的每个 turn**（`trajectory.py`）——正对应论文中“稀疏/延迟奖励”的设定；
* 现成示例：`examples/multi_agent`、`examples/tau-bench`、`examples/retool`、`examples/coding_agent_rl`、`examples/search-r1`；
* 奖励来自 `slime/rollout/rm_hub/` 的 rule-based RM（math/dapo/deepscaler/f1/gpqa/ifbench）或 `--custom-rm-path` 自定义奖励函数（单样本 `async_rm` / 组级 `batched_async_rm`）。

### 接入 GiGPO 需要补的拼图

* slime 默认训练数据里 reward 是**每样本一个标量**（`Sample.reward`），不携带逐步骤奖励 $r_t$ 与状态序列 $s_t$；要做步骤级锚点分组，需要在自定义 generate/rm 里把每步的 $(s_t, a_t, r_t)$ 写入 `Sample.metadata`（或通过 `--custom-convert-samples-to-train-data-path` 传递到训练侧），供自定义优势函数读取；
* 锚点状态分组需要状态等价判定（论文使用最长公共子序列相似度 > 0.9 分组），属于自定义逻辑；
* 加权系数 $\omega$、折扣因子 $\gamma$ 需要由自定义优势函数自行读取/扩展参数；
* 若需要，`--custom-reward-post-process-path` 可在优势计算前改写 reward，用于逐步骤 reward 整形。

**小结**：slime 以「GRPO 组归一化 + 自定义优势函数钩子 + 多轮 agent 数据链路」三个机制覆盖了 GiGPO 的全部组成：回合级优势开箱即用，步骤级优势通过 `--custom-advantage-function-path` 插件化实现，多轮数据与稀疏奖励由 agent 模块原生产出。
