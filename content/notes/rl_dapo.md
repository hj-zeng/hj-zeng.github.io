---
title: "DAPO 论文总结"
date: 2026-11-20
draft: false
weight: 3500
tags: ["强化学习"]
math: true
toc: true
summary: "DAPO（Decoupled Clip and Dynamic sAmpling Policy Optimization）论文总结：GRPO 训练存在的问题、四项关键改进（解耦裁剪、动态采样、token 级损失、超长奖励塑形）、算法流程与强化学习训练经验。子标签：DAPO、GRPO、PPO、动态采样、Token-level Loss。"
---

> paper: [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)

## 背景

很多开源的 RL 算法没有披露具体的训练细节，使得 RL 算法难复现，经常会出现不稳定的情况。DAPO（Decoupled Clip and Dynamic sAmpling Policy Optimization，解耦裁剪与动态采样策略优化）在 GRPO 训练基础上加上几个关键的细节，让训练更快、更稳定。

GRPO 训练存在的问题：

1. 熵坍塌
2. 奖励噪声
3. 训练不稳定

DAPO 提出的有效解决方法：

1. 提高上界裁剪（Clip-Higher）
2. 动态采样（Dynamic Sampling）
3. token 级别的梯度损失（Token-level Loss）
4. 超长奖励塑形（Overlong Reward Shaping）

## 总体算法流程图

```mermaid
flowchart TD
    Start(["开始"]) --> Input["输入：初始策略 π_θ、奖励函数 R、提示集 D、超参 ε_low / ε_high"]
    Input --> Step{"step ≤ M ?"}
    Step -- "否" --> Finish(["输出：π_θ"])
    Step -- "是" --> Sync["同步旧策略：π_θold ← π_θ"]
    Sync --> Sample["从 D 采样提示批次 D_b"]
    Sample --> Gen["对每个 q ∈ D_b 采样 G 条输出<br/>o^i ~ π_θold( · ∣ q )"]
    Gen --> Reward["用 R 计算每条输出的奖励 r_i"]
    Reward --> Filter["动态采样过滤：丢弃全对（c = G）或全错（c = 0）的组<br/>保留满足 0 < c < G 的组并放入 buffer"]
    Filter --> Check{"buffer 中有效样本数 n_b ≥ N ?"}
    Check -- "否" --> Sample
    Check -- "是" --> Adv["计算 token 级优势<br/>Â_i,t = (R_i − mean) / std"]
    Adv --> Inner["内层迭代：iteration = 1 … μ"]
    Inner --> Update["最大化 DAPO 目标更新 π_θ<br/>解耦裁剪 [1 − ε_low, 1 + ε_high]<br/>token 级损失聚合"]
    Update --> InnerCheck{"iteration < μ ?"}
    InnerCheck -- "是" --> Update
    InnerCheck -- "否" --> Next["step ← step + 1，清空 buffer"]
    Next --> Step
```

## 解决方法

### 提高上界裁剪

* PPO 裁剪

PPO 通过裁剪操作约束策略更新，从而保证训练稳定：

<div style="text-align:center">

$$J_{\mathrm{PPO}}(\theta) = \mathbb{E}_{(q,a)\sim\mathcal{D},\, o_{\le t}\sim\pi_{\theta_{\mathrm{old}}}(\cdot|q)} \min\!\left[ \frac{\pi_\theta(o_t\mid q, o_{\lt t})}{\pi_{\theta_{\mathrm{old}}}(o_t\mid q, o_{\lt t})}\,\hat{A}_t,\; \mathrm{clip}\!\left(\frac{\pi_\theta(o_t\mid q, o_{\lt t})}{\pi_{\theta_{\mathrm{old}}}(o_t\mid q, o_{\lt t})},\, 1-\varepsilon,\, 1+\varepsilon\right)\hat{A}_t \right] \qquad (1)$$

</div>

其中 $(q, a)$ 是来自数据分布 $\mathcal{D}$ 的问答对，$\varepsilon$ 是重要性采样比率的裁剪范围，$\hat{A}_t$ 是时间步 $t$ 处优势的估计值。给定价值函数 $V$ 和奖励函数 $R$，$\hat{A}_t$ 可以通过广义优势估计（GAE）方法计算获取。

* GRPO 裁剪

GRPO 沿用了这种裁剪操作：

<div style="text-align:center">

$$J_{\mathrm{GRPO}}(\theta) = \mathbb{E}_{(q,a)\sim\mathcal{D},\,\{o^i\}_{i=1}^{G}\sim\pi_{\theta_{\mathrm{old}}}(\cdot|q)} \left[ \frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o^i|}\sum_{t=1}^{|o^i|} \min\!\left( r_{i,t}(\theta)\,\hat{A}_{i,t},\; \mathrm{clip}\!\left(r_{i,t}(\theta),\,1-\varepsilon,\,1+\varepsilon\right)\hat{A}_{i,t} \right) - \beta\,\mathbb{D}_{\mathrm{KL}}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right) \right] \qquad (2)$$

</div>

* DAPO 总体优化目标

<div style="text-align:center">

$$J_{\mathrm{DAPO}}(\theta) = \mathbb{E}_{(q,a)\sim\mathcal{D},\,\{o^i\}_{i=1}^{G}\sim\pi_{\theta_{\mathrm{old}}}(\cdot|q)} \left[ \frac{1}{\sum_{i=1}^{G}|o^i|}\sum_{i=1}^{G}\sum_{t=1}^{|o^i|} \min\!\left( r_{i,t}(\theta)\,\hat{A}_{i,t},\; \mathrm{clip}\!\left(r_{i,t}(\theta),\,1-\varepsilon_{\mathrm{low}},\,1+\varepsilon_{\mathrm{high}}\right)\hat{A}_{i,t} \right) \right] \qquad (3)$$

</div>

<div style="text-align:center">

$$\text{s.t.}\quad 0 \lt \bigl|\{o^i \mid \text{is\_equivalent}(a, o^i)\}\bigr| \lt G \qquad (4)$$

</div>

* PPO/GRPO clip 问题分析

当 $\varepsilon = 0.2$（多数算法的默认值）且 $\hat{A}_{i,t} > 0$（系统试图提高概率）时，考虑两个概率分别为 $\pi_{\theta_{\mathrm{old}}}(o_i\mid q) = 0.01$ 和 $0.9$ 的动作。提高后概率 $\pi_\theta(o_i\mid q)$ 的上界分别为 $0.012$ 和 $1.08$（即 $\pi_{\theta_{\mathrm{old}}}\cdot(1+\varepsilon)$）。这意味着：

1. 具有较高概率（如 0.9）的“利用”token 不受约束，可以获得甚至极端更大的概率如 0.999。
2. 低概率的“探索”token，要获得非平凡的概率提升则困难得多（限制了低概率“探索”token 的概率提升，从而可能约束系统的探索能力）。

<div style="text-align:center; margin:1em 0;">
<img src="/images/rl_dapo/image1.png" alt="上裁剪概率分布" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">上裁剪概率分布<br>Image source: <a href="https://arxiv.org/abs/2503.14476">https://arxiv.org/abs/2503.14476</a></p>
</div>

图中表示：上裁剪的 token 的平均概率较低，说明对大部分高概率 token 的裁剪无效，而且会影响低概率动作的探索。

* DAPO 解决

参考式 (3)，DAPO 将下裁剪和上裁剪范围解耦为 $\varepsilon_{\mathrm{low}}$ 和 $\varepsilon_{\mathrm{high}}$，通过：

1. 增大 $\varepsilon_{\mathrm{high}}$ 的值，为低概率 token 的概率提升留出更多空间；
2. 保持 $\varepsilon_{\mathrm{low}}$ 不变，因为增大它会将这些 token 的概率压至 0，导致采样空间的坍塌。

### 动态采样

公式中体现：式 (4) 的约束——组内答对数 $c$ 必须满足 $0 \lt c \lt G$。

对 GRPO 而言，若某一特定提示的所有输出 $\{o^i\}_{i=1}^{G}$ 均正确并获得相同奖励，则该组的优势为零。**零优势导致零策略梯度**，从而缩小批量梯度的幅值并增大其对噪声的敏感性，进而降低样本效率。

<div style="text-align:center; margin:1em 0;">
<img src="/images/rl_dapo/image2.png" alt="批次准确率为 100% 的比例" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">批次准确率为 100% 的比例<br>Image source: <a href="https://arxiv.org/abs/2503.14476">https://arxiv.org/abs/2503.14476</a></p>
</div>

图中批次准确率为 100% 的比例呈现上升趋势，意味着每个批量中有效提示的数量不断减少，可能导致梯度方差增大并削弱用于模型训练的梯度信号。

DAPO 的做法是：在训练前过滤掉准确率都等于 1 或都等于 0 的整组数据，持续采样直到批量被准确率既不全为 0 也不全为 1 的样本填满。

注意这里过滤掉的是整个组，查看目标函数下面的约束：

<div style="text-align:center">

$$\underbrace{0}_{>0} \lt \underbrace{\bigl|\{o^i \mid \text{is\_equivalent}(a, o^i)\}\bigr|}_{c:\ \text{组内答对的条数}} \lt \underbrace{G}_{\text{每个 prompt 采样条数}} \qquad (5)$$

</div>

记组内答对的条数为 $c$。约束要求 $0<c<G$：

* $c=0$：全错，组内奖励全相同（DAPO 的奖励是 $\pm1$，即全 $-1$）；
* $c=G$：全对，组内奖励全 $+1$。

**动态采样对性能的影响**

值得说明的是，过滤掉全 1 或全 0 的组内数据会作废这部分推理，浪费推理时间；但是可以从较快收敛中找回端到端时间。

关键在于：**同步、未流水线化的 RL，一个 step 的生成时间由长尾决定，而不是由平均长度决定。**

<div style="text-align:center">

$$T_{\text{step}} \approx \underbrace{\max_{i} T_i}_{\text{生成长尾}} + T_{\text{train}} \qquad (6)$$

</div>

一个 batch 必须等最慢的那条（或最慢的那组）生成完才能开始训练，所以生成阶段的墙钟时间由 $\max_i T_i$ 决定，而不是 $\frac{1}{N}\sum_i T_i$。LLM 的 response 长度是典型长尾分布：绝大多数请求早就结束了，少数超长 CoT 还在跑，此时大量推理槽位是**空转**的。

在这个前提下，过采样的成本很低：

1. 新增请求与已经在跑的长尾请求是**并发**的，填的正是那些空转槽位；
2. batch 的生成时间本来就是 $\max$，而 $\max$ 随请求数 $N$ 增长得非常慢（极值统计，大致是 $O(\log N)$ 量级），所以把 prompt 数从 32 提到 64，墙钟时间增加远小于 2 倍；
3. 被过滤掉的组，其生成 token 确实浪费了，但这部分浪费发生在“本来就要等的尾巴”里，边际成本低。

而收益是**每个 step 的梯度都是有效梯度**：

* 不过滤时，随着训练进行，全对的比例越来越高，batch 里有效 prompt 越来越少，梯度被零梯度样本稀释、方差变大，**需要更多 step** 才能获得同样的有效更新；
* 过滤后，每个 step 都是固定数量的有效组，梯度信号更“浓”，**达到同样精度所需的 step 数减少**。

> **关键前提**：这套论证只成立于“同步 + 生成未流水线化”。一旦做了异步/流水线（训练当前 step 时，下一个 step 的生成已经在跑），长尾本来就被隐藏了，过滤掉的数据就是实打实的吞吐损失。这也是 slime 这类异步系统要用 `abort_request` + partial rollout 来减少浪费的原因——它的“更快”更多来自“每步有效样本比例”，而不是同步尾延迟。

如下图所示，加上动态采样，更容易收敛：

<div style="text-align:center; margin:1em 0;">
<img src="/images/rl_dapo/image3.png" alt="动态采样收敛对比" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">动态采样收敛对比<br>Image source: <a href="https://arxiv.org/abs/2503.14476">https://arxiv.org/abs/2503.14476</a></p>
</div>

### token 级别的梯度损失

> 针对长 CoT RL 场景。

原 GRPO 算法采用样本级损失计算，即先在每个样本内按 token 平均损失，再跨样本聚合损失。在这种方法中，每个样本在最终损失计算中被赋予相同权重。

由于所有样本在损失计算中被赋予相同权重，较长响应内的 token（包含更多 token）对总体损失的贡献可能不成比例地偏低，影响：

1. 对高质量的长样本，这种效应会阻碍模型学习其中与推理相关的模式。
2. 过长的样本通常表现出低质量模式，如胡言乱语（gibberish）和重复词语。因此，样本级损失计算由于无法有效惩罚长样本中这些不良模式，会导致熵和响应长度的不健康增长。

<div style="text-align:center; margin:1em 0;">
<img src="/images/rl_dapo/image4.png" alt="token 级损失对熵的影响（左）和对平均回答长度的影响（右）" style="display:block; margin:0 auto; max-width:100%; height:auto;">
<p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">token 级损失对熵的影响（左）和对平均回答长度的影响（右）<br>Image source: <a href="https://arxiv.org/abs/2503.14476">https://arxiv.org/abs/2503.14476</a></p>
</div>

较长序列相比较短序列可以对总体梯度更新产生更大影响。此外，从单个 token 的角度看，若某种生成模式能导致奖励的增加或减少，则无论其出现在多长的响应中，都将被同等程度地被鼓励或抑制。

#### 公式解释

* 公式上只差一个归一化系数

GRPO：

<div style="text-align:center">

$$\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o^i|}\sum_{t=1}^{|o^i|}\min(\cdots) \qquad (7)$$

</div>

DAPO：

<div style="text-align:center">

$$\frac{1}{\sum_{i=1}^{G}|o^i|}\sum_{i=1}^{G}\sum_{t=1}^{|o^i|}\min(\cdots) \qquad (8)$$

</div>

被 $\min(\cdot)$ 包住的内容——$r_{i,t}(\theta)\hat{A}_{i,t}$、clip、$\hat{A}_{i,t}$——**完全一样**，变的只是最外层的聚合系数。

所以“token 级梯度”不是给每个 token 单独估一个优势，而是**改变每个 token 在总损失里的权重**。这一点很重要：DAPO 的 $\hat{A}_{i,t}$ 在一个样本内部所有 $t$ 上仍然是同一个值（outcome reward 广播），它并没有做 token 级 credit assignment。所谓 token-level，指的是 **token-level loss aggregation**。

* “所有样本权重相同”指样本之间，不是样本内的 token

  * GRPO：每个**样本**权重 $1/G$，与长度无关；样本**内部**每个 token 权重 $1/|o^i|$。
  * 因此长度为 100 的样本里，每个 token 权重是 $1/(G\cdot100)$；长度为 1000 的样本里，每个 token 权重是 $1/(G\cdot1000)$——**长样本里的 token 被摊薄了 10 倍。**

数值例子（$G=2$，长度分别为 100 和 1000）：

* GRPO：每个样本权重 $1/2$；短样本 token 权重 $1/200$，长样本 token 权重 $1/2000$；
* DAPO：总 token 数 1100，每个 token 权重 $1/1100$；短样本整体贡献 $100/1100\approx9\%$，长样本整体贡献 $1000/1100\approx91\%$。

等价地，式 (3) 可以改写成“样本权重 $\times$ 样本内 token 平均”：

<div style="text-align:center">

$$\sum_i \underbrace{\frac{|o^i|}{\sum_j |o^j|}}_{\text{样本权重}\propto\text{长度}}\cdot\frac{1}{|o^i|}\sum_t \min(\cdots) \qquad (9)$$

</div>

这就把“长样本权重更大”写得很直白了。

* 为什么这样更好

  * 样本级损失下，长度 1000 的样本整体只占 $1/2$ 权重，它内部即使有大量重复、胡言乱语，被惩罚的力度也被“除以长度”稀释了，模型会倾向于把长度拉长而不受控；
  * token 级损失下，坏模式有多少 token 就被惩罚多少，长样本的整体影响力正比于长度，对“又长又烂”的抑制更有效；
  * 同时，好的长样本里的推理模式也会按 token 数被同等强度地学习，不会被“平均”掉。

一句话总结：**GRPO 是“每个样本一票”，DAPO 是“每个 token 一票”。**

### 超长奖励塑形

对截断样本的不当奖励塑形会引入奖励噪声并显著扰乱训练过程；默认地，直接对截断样本赋予惩罚性奖励。这种做法可能向训练过程引入噪声，因为一个合理的推理过程可能仅仅由于过长而被惩罚。此类惩罚可能使模型对其推理过程的有效性产生困惑。

DAPO 的解决：

1. 应用 Overlong Filtering 策略，即对截断样本的损失进行掩码（mask）。该方法显著稳定了训练并提升了性能。

   <div style="text-align:center; margin:1em 0;">
   <img src="/images/rl_dapo/image5.png" alt="超长样本过滤（左）对正确率和熵（右）的影响" style="display:block; margin:0 auto; max-width:100%; height:auto;">
   <p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">超长样本过滤（左）对正确率和熵（右）的影响<br>Image source: <a href="https://arxiv.org/abs/2503.14476">https://arxiv.org/abs/2503.14476</a></p>
   </div>

2. 采用软超长惩罚（Soft Overlong Punishment），一种长度感知的惩罚机制，用于对截断样本的奖励进行 shaping。具体而言，当响应长度超过预定义的最大值时，定义一个惩罚区间。在该区间内，响应越长，受到的惩罚越大。该惩罚被加到原始的基于规则的正确性奖励之上，从而向模型传达避免过长响应的信号。

<div style="text-align:center">

$$R_{\mathrm{length}}(y) = \begin{cases} 0, & |y| \le L_{\max} - L_{\mathrm{cache}} \\ \dfrac{(L_{\max} - L_{\mathrm{cache}}) - |y|}{L_{\mathrm{cache}}}, & L_{\max} - L_{\mathrm{cache}} \lt |y| \le L_{\max} \\ -1, & L_{\max} \lt |y| \end{cases} \qquad (10)$$

</div>

## 其他细节

1. **去除 KL 散度**

   在训练长 CoT 推理模型时，模型分布可能与初始模型显著发散，因此这一限制并非必要。

2. **基于规则的奖励**

   使用奖励模型（reward model）通常会遭遇奖励黑客（reward hacking）问题；按以下规则计算奖励，其中 $y$ 是真值答案，$\hat{y}$ 是模型预测答案：

   <div style="text-align:center">

   $$R(\hat{y}, y) = \begin{cases} 1, & \text{is\_equivalent}(\hat{y}, y) \\ -1, & \text{otherwise} \end{cases} \qquad (11)$$

   </div>

3. **数据采集**

   开源了 DAPO-Math-17K 数据集。

4. **实验设置**

   * rollout：批量大小为 512，每个提示采样 16 个响应；train：小批量（mini-batch）大小设为 512，即每个 rollout 步进行 16 次梯度更新。
   * 期望最大长度设为 16,384 个 token，并额外分配 4,096 个 token 作为软惩罚缓存。因此，生成的最大 token 数设为 20,480。
   * 裁剪参数 $\varepsilon_{\mathrm{low}}$ 设为 0.2，$\varepsilon_{\mathrm{high}}$ 设为 0.28，有效地平衡了探索与利用之间的折中。
   * 评估集重复 32 次并报告 avg@32 以确保结果稳定性。

5. **实验结果**

   |模型|AIME24 avg@32|
   |:---|:---|
   |DeepSeek-R1-Zero-Qwen-32B|47|
   |朴素 GRPO|30|
   |　+ Overlong Filtering|36|
   |　+ Clip-Higher|38|
   |　+ Soft Overlong Punishment|41|
   |　+ Token-level Loss|42|
   |　+ Dynamic Sampling（DAPO）|50|

## 强化学习训练经验

大语言模型上的强化学习是一个本质上复杂的系统工程挑战，其特征在于各子系统之间的相互依赖。**对任何单一子系统的修改都可能通过系统传播**，由于这些组件之间复杂的相互作用而导致不可预见的后果。即使是初始条件中的看似微小的变化，如数据和超参数的变动，也可以通过迭代强化学习过程放大，产生结果的显著偏差。这种复杂性常使研究者面临两难：**即使在细致分析并有充分理由认为某项修改将改善训练过程的特定方面之后，实际结果常常偏离预期轨迹**。因此，在实验过程中对关键中间结果进行监测，对于迅速识别差异来源以及最终精炼系统至关重要。

* **响应长度指标是关键指标**

  **响应长度**是与训练稳定性和性能密切相关的指标：

  1. 长度的增加为模型提供了更大的探索空间，使更复杂的推理行为能被采样并通过训练逐渐强化。
  2. 长度在训练过程中并不总是保持持续上升趋势。在相当长的时期内，它可能呈现停滞甚至下降的趋势。

  通常将长度与验证准确率结合使用，作为评估实验是否恶化的指标。

  <div style="text-align:center; margin:1em 0;">
  <img src="/images/rl_dapo/image6.png" alt="训练指标变化图：响应长度变化（左上）、奖励变化（右上）、熵变化（左下）、生成概率变化（右下）" style="display:block; margin:0 auto; max-width:100%; height:auto;">
  <p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">训练指标变化图：响应长度变化（左上）、奖励变化（右上）、熵变化（左下）、生成概率变化（右下）<br>Image source: <a href="https://arxiv.org/abs/2503.14476">https://arxiv.org/abs/2503.14476</a></p>
  </div>

* **奖励一般稳定增长，但可能存在过拟合**

  大多数实验中，奖励增长的趋势相对稳定，不会因实验设置的调整而显著波动或下降。这表明，在**奖励信号可靠的前提下**，语言模型能够稳健地拟合训练集的分布。然而，当训练集上的最终奖励常常与验证集上的准确率几乎没有相关性时，这表明对训练集存在过拟合。

* **熵和生成概率的相关性**

  **Actor 模型的熵与生成概率**与模型的探索能力相关：

  模型的熵需要保持在适当范围内。过低的熵表明概率分布过于尖锐，导致探索能力丧失。反之，过高的熵通常与过度探索问题相关，如胡言乱语和重复生成。而对于生成概率，情况与模型的熵恰好相反。

  **生成概率的定义：**

  **Actor 模型对“实际采样出来的那些 token”所赋予的条件概率的平均值**，即

  <div style="text-align:center">

  $$\exp\!\left(\frac{1}{|o|}\sum_t \log \pi_\theta(o_t\mid q,o_{\lt t})\right) \qquad (12)$$

  </div>

  工程上通常就是 rollout 时记录的 `output_token_logprobs` 取平均后再 exp。

  它不是 top-1 概率、不是 top-p 概率，也不是词表上某个固定 token 的概率，而是“模型对自己刚刚生成的这句话有多确信”。

  和熵负相关的原因在定义层面：

  * 熵高 = 概率分布平坦 = 概率质量摊在很多 token 上 → 被采样到的那个 token 分到的概率就低；
  * 熵低 = 分布尖锐 = 概率集中在少数 token 上 → 采样到的 token 概率就高。

  所以两条曲线大体是镜像的。论文把它当**诊断指标**（不是 loss 项）：

  * 熵太低 / 生成概率太高：分布过尖，探索消失（entropy collapse），模型只会重复已会的模式；
  * 熵太高 / 生成概率太低：过度探索，容易胡言乱语、重复生成；
  * Clip-Higher 的作用就是让低概率的“探索 token”有机会把概率提上来，从而避免熵一路塌下去（Fig 2）；DAPO 观察到“熵缓慢上升”是有利的（Fig 7c/7d）。

  > 注意：熵和生成概率只是**经验上**负相关，不是严格的函数关系（不同 prompt 的分布形状不同）。监控时看趋势，不要看单点。

* **模型真的实现了进化**

  模型训练的早期阶段，几乎不存在对先前推理步骤的检查和反思。然而，随着训练推进，模型表现出明显的反思和回溯行为。

  <div style="text-align:center; margin:1em 0;">
  <img src="/images/rl_dapo/image7.png" alt="模型优化后的反思能力（红色标注部分）" style="display:block; margin:0 auto; max-width:100%; height:auto;">
  <p style="color:#888; font-size:0.92em; margin:0.25em 0 0;">模型优化后的反思能力（红色标注部分）<br>Image source: <a href="https://arxiv.org/abs/2503.14476">https://arxiv.org/abs/2503.14476</a></p>
  </div>

## slime 对 DAPO 的支持与差异

> 对照代码：`slime/utils/ppo_utils.py`、`slime/utils/arguments.py`、`slime/rollout/filter_hub/dynamic_sampling_filters.py`、`slime/backends/megatron_utils/{loss.py,cp_utils.py}`。

**1. Clip-Higher：一致，但需显式开启**

* 参数：`--eps-clip 0.2 --eps-clip-high 0.28`。
* 实现：`compute_policy_loss` 中 `ratio = exp(old_logp - new_logp)`，用 `ratio.clamp(1 - eps_clip, 1 + eps_clip_high)`；未设置 `--eps-clip-high` 时默认等于 `--eps-clip`，即退回普通 PPO/GRPO 的对称裁剪。
* 额外能力：`--eps-clip-c` 支持 dual-clip PPO（负优势时给 ratio 一个下界）；`--advantage-estimator cispo` 支持 CISPO。

**2. Dynamic Sampling：组级过滤 + 异步过采样**

* 参数：`--over-sampling-batch-size 64` 与 `--dynamic-sampling-filter-path slime.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std`。
* 过滤单位是**组**（一个 prompt 的 `n_samples_per_prompt` 条响应），与 DAPO 的 $0 < c < G$ 一致；实现用组内 reward 的 `std > 1e-6`，在 ±1 / 0-1 奖励下与“全对/全错”等价，也能推广到连续奖励。
* 与论文的差异：
  * slime 是异步采样：先提交 `over_sampling_batch_size` 个 prompt，每组完成就立刻判定；攒够 `rollout_batch_size` 个有效组就停止并 abort 剩余请求（`/abort_request`），不等待所有请求跑完。
  * `--partial-rollout` 把被 abort 的半成品放回 buffer，下一轮继续生成；`--mask-offpolicy-in-partial-rollout` 可以 mask 掉旧策略生成的部分，进一步减少浪费。
  * `check_reward_nonzero_std_with_fallback`：过采样候选填不满 batch 时保留被拒绝的组，避免再开一轮采样；论文原版是持续采样直到填满。
  * 没有强制的“必须严格用有效组填满”语义，是否丢弃由 filter 函数和 fallback 策略决定。

**3. Token-Level Loss：默认不是 DAPO 版本，需要手动切换**

* slime 默认是 **sample-level**：每个样本用自己的 `loss_mask.sum()` 做分母，再在样本间平均（`cp_utils.py:get_sum_of_sample_mean`），即 GRPO 的式 (2)。
* 打开 `--calculate-per-token-loss` 后，整个训练 step 共用一个分母：`sum(所有 token loss) / sum(所有 token 数)`。
* 这和 DAPO 式 (3) **不完全等价**：DAPO 是“每个 prompt 的 G 条响应内部按 token 归一化，再对 prompt 等权平均”；slime 的 per-token 是“整个 batch 统一按 token 归一化”，长 prompt 权重更大。要严格复现式 (3)，可以用 `--custom-pg-loss-reducer-function-path` 自定义 reducer（按 rollout/组做 token 归一化），或接受近似。
* 补充：slime 的 reducer 支持“同一 `rollout_id` 的多个训练样本共享分母”的分组归一化（`rollout_mask_sums`），这是给 compact/subagent 等“一次 rollout 产出多条训练样本”的路径用的；默认 GRPO 路径每个样本的 `rollout_id` 不同，所以退化为 per-sample。

**4. Overlong Reward Shaping：只做了截断标记，策略要自己加**

* `--rollout-max-response-len` 是 sglang 的 `max_new_tokens`；超长样本被标记为 `Sample.Status.TRUNCATED`，并记录 `truncated_ratio`，**不会自动 mask loss，也没有软惩罚**。
* 复现 Overlong Filtering：用 `--rollout-sample-filter-path` 把截断样本的 `sample.remove_sample = True`（loss_mask 置 0）。该属性不改变组内 advantage 的归一化，和 DAPO 的 mask 语义一致。
* 复现 Soft Overlong Punishment：用 `--custom-rm-path` 或在 `--rollout-sample-hook-path` 中按 `response_length` 给 reward 加分段惩罚；slime 没有内置的 $L_{\mathrm{cache}}$ 惩罚区间。

**5. 其他对应关系**

* 去 KL：`--kl-coef` 默认 0；脚本中 `--use-kl-loss --kl-loss-coef 0.00` 只是加载 ref 模型并把 KL 当监控指标，不进 loss，等价于 DAPO 去掉 KL。
* 规则奖励：`--rm-type dapo|math|deepscaler`，不依赖 reward model。
* 优势：组内减均值，默认再除 std（`--disable-grpo-std-normalization` 可关），对应论文式 (9)；std=0 时用 `+1e-6` 兜底，得到 0 优势而不是 NaN，因此不开动态采样也不会崩，只是那组梯度为 0。
* 数据：DAPO-Math-17K（`zhuzilin/dapo-math-17k`）。
* 系统前提不同：论文的分析假设“同步、生成未流水线化”；slime 的 rollout 是异步的，用 abort + partial rollout 处理动态采样带来的浪费，所以“更快”在 slime 中主要体现为**每个 step 的有效样本比例**与**收敛步数**，而不是同步尾延迟。
