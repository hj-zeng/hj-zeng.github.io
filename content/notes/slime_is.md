---
title: "slime 中 π_theta / π_old 的来源与两类重要性采样"
date: 2026-11-26
draft: false
weight: 4500
tags: ["slime"]
math: true
toc: true
summary: "slime 中 π_theta 与 π_old 的来源与两类重要性采样：PPO/GRPO ratio 的分子分母来源、TIS 训推不一致修正、四种 π_old 路径（默认重算 / use-rollout-logprobs / keep-old-actor / 复用训练前向）、多步训练时序与来源对照。子标签：PPO、GRPO、TIS、ratio、重要性采样。"
---

本文说明 slime 的 PPO/GRPO 训练里，ratio 的分子 $\pi_\theta$ 与分母 $\pi_{old}$ 分别从哪里来，以及它和另一类重要性采样（TIS，训练与推理不一致修正）的区别。分析依据 slime 代码仓，涉及训练侧 Megatron 与推理侧 SGLang。

## 1. 两类重要性采样

slime 里有两个独立的比值。

第一类是 PPO/GRPO 的 ratio，$\rho_t = \pi_\theta(y_t|s_t) / \pi_{old}(y_t|s_t)$，用于 clip 和信任域约束，衡量从更新前快照到当前参数的策略漂移。

第二类是 TIS（Truncated Importance Sampling），$\exp(\log \pi_{megatron} - \log \pi_{sglang})$，用来修正训练引擎和推理引擎对同一个 token 给出的 log-prob 差异。

两者分母不同：第一类的 $\pi_{old}$ 默认来自训练引擎，第二类的分母固定来自 SGLang。把两者混在一起，会误以为 $\pi_{old}$ 就是 SGLang 的采样概率。

两类比值涉及的数据流如下：

```mermaid
flowchart TB
    R["SGLang rollout"] --> S["Sample.rollout_log_probs<br/>π_sglang（真实采样分布）"]
    S --> BR["batch[rollout_log_probs]"]
    S --> TIS["TIS: exp(π_megatron - π_sglang)"]
    MF["Megatron forward-only（更新前）"] --> BL["batch[log_probs]<br/>π_old（默认）"]
    BL --> TIS
    BL --> RATIO["ratio = exp(π_theta - π_old)"]
    BR --> RATIO
    TF["训练前向 logits（可微）"] --> PT["π_theta"]
    PT --> RATIO
    classDef blue fill:#E8F0FE,stroke:#4285F4,stroke-width:2px,color:#1a1a1a
    classDef green fill:#E6F4EA,stroke:#34A853,stroke-width:2px,color:#1a1a1a
    classDef yellow fill:#FFF8E1,stroke:#F9AB00,stroke-width:2px,color:#1a1a1a
    classDef red fill:#FCE4EC,stroke:#DB4437,stroke-width:2px,color:#1a1a1a
    class R,S,BR,TF,PT blue
    class MF,BL green
    class TIS red
    class RATIO yellow
```

## 2. $\pi_\theta$ 的来源

$\pi_\theta$ 是**当前正在优化的策略在训练前向中的 log-prob**，来自 Megatron 训练前向产生的 logits，并通过可微的 log-softmax 得到。它不来自 SGLang，也不会提前落盘。

> logits 是未归一化的打分，logprob 是 logits 经过温度缩放和 log-softmax 之后的对数概率。

设训练前向在位置 $t$ 产生的 logits 为 $z_t^{train}$，采样温度为 $\tau$，$\mathcal{K}_t$ 是 top-p 保留的 token 集合（未开启 top-p 时等于整个词表，采样 token 始终保留），则

<div style="text-align:center">

$$\pi_\theta(y_t|s_t) = \frac{\exp\left(z_{t,y_t}^{train}/\tau\right)}{\sum_{v\in\mathcal{K}_t}\exp\left(z_{t,v}^{train}/\tau\right)},\qquad
\log \pi_\theta(y_t|s_t) = \frac{z_{t,y_t}^{train}}{\tau} - \log\sum_{v\in\mathcal{K}_t}\exp\left(\frac{z_{t,v}^{train}}{\tau}\right). \qquad (1)$$

</div>

这里 $\pi_\theta$ 也记作 $\pi_{train}(\theta)$，表示训练引擎在权重 $\theta$ 下的策略分布。

`policy_loss_function` 在 loss 计算中拿到本次前向的 logits，调用 `get_log_probs_and_entropy` 得到每个 response token 的 log-prob，并保留计算图。真正的 log-softmax 在 vocab-parallel 的自定义 autograd 函数里完成，因此梯度可以从 loss 回传到模型参数。

公式里的 $\tau$ 就是 `rollout_temperature`；$\mathcal{K}_t$ 来自 rollout 时记录的 top-p token 集合，未开启 top-p 时取整个词表。$\pi_\theta$ 是按 rollout 采样配置重放后的分布，不是裸 softmax。

## 3. $\pi_{old}$ 的来源

$\pi_{old}$ 在 loss 入口处按配置选择：默认取 `batch["log_probs"]`，开启 `--use-rollout-logprobs` 时取 `batch["rollout_log_probs"]`。这两份数据来自不同的引擎，对应四种实际路径。

把任意引擎 $E$ 在温度 $\tau$ 下的 log-prob 记为

<div style="text-align:center">

$$\log \pi_E(y_t|s_t) = \frac{z_{E,t,y_t}}{\tau} - \log\sum_{v\in\mathcal{K}_t}\exp\left(\frac{z_{E,t,v}}{\tau}\right). \qquad (2)$$

</div>

$\pi_{old}$ 的公式就是把 $E$ 和权重替换成下面对应的来源。

### 3.1 默认路径：更新前用 Megatron 重算

rollout 结束后、训练开始前，`train_actor` 会调用 `compute_log_prob`，对整批数据做一次 forward-only，把结果写入 `rollout_data["log_probs"]`。这次前向使用当前 actor 的权重，也就是刚同步给 SGLang 的那份权重。

<div style="text-align:center">

$$\log \pi_{old}(y_t|s_t) = \frac{z_{t,y_t}^{megatron}(\theta_{old})}{\tau} - \log\sum_{v\in\mathcal{K}_t}\exp\left(\frac{z_{t,v}^{megatron}(\theta_{old})}{\tau}\right). \qquad (3)$$

</div>

其中 $\theta_{old}$ 是第一次 `optimizer.step()` 之前的 actor 权重，也就是本轮 rollout 使用的权重。它是更新前策略快照，不是 SGLang 实际采样时的分布。二者之间的数值差异由 TIS 单独修正。

### 3.2 use-rollout-logprobs：直接使用 SGLang 的 log-prob

SGLang 在 rollout 请求里开启 `return_logprob`，逐 token 返回采样时的 log-prob。这些值写入 `Sample.rollout_log_probs`，再随训练数据打包成 `rollout_log_probs`，按上下文并行切分后送到各训练 rank。

<div style="text-align:center">

$$\log \pi_{old}(y_t|s_t) = \log \pi_{sglang}(y_t|s_t). \qquad (4)$$

</div>

即 SGLang 返回的 `output_token_logprobs` 直接作为 $\log \pi_{old}$。

这条路径下 $\pi_{old}$ 是真实行为策略 $\pi_{sglang}$，PPO ratio 本身就开始承担训练/推理不一致的修正，不再需要额外的 TIS 来修正同一件事。

### 3.3 keep-old-actor：使用上一轮 rollout 的权重快照

开启 `--keep-old-actor` 后，重算 log-prob 前会把模型切换到 `old_actor` 标签，使用上一轮 rollout 的权重，而不是当前 actor。权重按 `actor → rollout_actor → old_actor` 的队列维护。

<div style="text-align:center">

$$\log \pi_{old}(y_t|s_t) = \log \pi_{\theta_{prev}}(y_t|s_t), \qquad (5)$$

</div>

其中 $\theta_{prev}$ 是上一轮 rollout 使用的 actor 权重。

这条路径下的 $\pi_{old}$ 是真正的上一版策略，适合多轮 rollout、队列式 off-policy 训练。

### 3.4 复用训练前向：$\pi_{old}=\pi_\theta$ 的 detach

当一次 rollout 只包含一次 optimizer step，且没有 KL、TIS、GSPO、critic、keep-old-actor 等额外需求时，slime 会跳过单独的 old 前向，在 loss 里直接把当前 log-probs detach 成 $\pi_{old}$。

<div style="text-align:center">

$$\log \pi_{old}(y_t|s_t) = \mathrm{sg}\left[\log \pi_\theta(y_t|s_t)\right], \qquad (6)$$

</div>

其中 $\mathrm{sg}[\cdot]$ 表示 stop-gradient，对应代码里的 `detach()`。

这时 ratio 恒等于 1，等价于单步 on-policy 更新。这个分支说明：同权重、同输入下，训练前向与 old 重算本来就应该给出相同结果。

## 4. ratio 的计算

除 GSPO 外，先计算逐 token 的 log-ratio，再取指数得到 ratio：

<div style="text-align:center">

$$\mathrm{ppo\_kl}_t = \log \pi_{old}(y_t|s_t) - \log \pi_\theta(y_t|s_t),\qquad
\rho_t = \exp(-\mathrm{ppo\_kl}_t) = \frac{\pi_\theta(y_t|s_t)}{\pi_{old}(y_t|s_t)} \qquad (7)$$

</div>

GSPO 先对整条 response 的 log-ratio 求平均，得到序列级 KL，再广播回每个 token。序列级 KL 经过同一个 `compute_policy_loss`，所以 ratio 变成整条序列共享的值。

CISPO 使用单独的实现，但 ratio 的构造仍来自同一组 $\pi_\theta$ 和 $\pi_{old}$。

## 5. 训练/推理不一致修正（TIS）

TIS 只在 `--use-tis` 或 `--get-mismatch-metrics` 时计算。默认实现 `vanilla_tis_function` 计算：

<div style="text-align:center">

$$w_t = \mathrm{clamp}\left(\exp(\log \pi_{megatron}(y_t|s_t) - \log \pi_{sglang}(y_t|s_t)),\ w_{low},\ w_{high}\right) \qquad (8)$$

</div>

其中 `train_log_probs` 优先取 Megatron 前向得到的 `batch["log_probs"]`，没有时回退到 $\pi_\theta$ 的 detach；`rollout_log_probs` 固定取 SGLang 的返回值。权重再乘到 `pg_loss` 上，默认裁剪区间是 `[0, 2]`。

`--get-mismatch-metrics` 只统计 `tis`、`tis_clipfrac`、`tis_abs` 等指标，不改变 loss；`--use-tis` 才真正乘权重。另有 `icepop_function`，把越界样本的权重直接置 0，相当于拒绝采样。需要自定义方法时，可以用 `--custom-tis-function-path` 替换。

TIS 中来自训练侧 Megatron 的 log-prob（分子）与 `--use-rollout-logprobs` 无关。这样两条 IS 各自负责一件事：PPO ratio 管策略更新幅度，TIS 管引擎差异。

## 6. 为什么权重相同仍然需要 $\pi_{old}$

单次 optimizer step 内，权重没有变化，训练前向和 old 重算确实应该得到相同的 log-prob。slime 也正是在这种情况下复用训练前向，避免重复计算。

问题出现在**一次 rollout 对应多次 optimizer step 的场景**。训练步数由 `rollout_batch_size * n_samples_per_prompt // global_batch_size` 决定，每一步结束时都会执行 `optimizer.step()`。$\pi_{old}$ 必须在第一次更新前算好并固定，供后续所有 step 共用。

如果每个 step 都拿当前前向的 detach 当 $\pi_{old}$，那么每一步的 ratio 都会回到 1（**$\pi_{old}$ 和 $\pi_\theta$ 数值一样**），PPO 的 clip 永远不触发，算法退化成普通策略梯度。$\pi_{old}$ 的 old 是时间意义上的更新前快照，不是另一个模型。

另一点是显存。old 前向不需要梯度，只保存每个 token 一个浮点数；若想复用第一次训练前向的计算图，就要保留整条模型的激活，代价高得多。

## 7. 时序图：一次 rollout 对应多次 train

下面的时序图展示默认多步训练的流程。`num_microbatches` 是一个列表，每个元素对应一次 optimizer step；旧策略 log-prob 只在循环开始前计算一次。

```mermaid
sequenceDiagram
    autonumber
    participant R as Rollout / SGLang
    participant D as rollout_data
    participant F as Megatron forward-only
    participant T as Megatron train step

    R->>D: 采样 tokens 与 rollout_log_probs（π_sglang）
    Note over D: num_microbatches = [m1, m2, ...]，共 N 次 optimizer step

    Note over R,D: alt 表示条件分支：下面三种 π_old 来源互斥，只执行一种
    alt 默认且需要独立 old 前向
        D->>F: 更新前对整批数据做 forward-only
        F->>D: log_probs（π_old，no grad）
    else 单步且满足复用条件
        Note over D: 跳过 old 前向，loss 内用 π_theta.detach()
    else 开启 use-rollout-logprobs
        Note over D: π_old 直接取 rollout_log_probs（π_sglang）
    end

    loop 第 i 次 train step（i = 1..N）
        D->>T: 取第 i 个 step 的 batch
        T->>T: 前向得到 logits，计算 π_theta
        T->>T: ratio = exp(π_theta - π_old)
        opt 需要 TIS
            T->>T: TIS = exp(π_megatron - π_sglang)，乘到 pg_loss
        end
        T->>T: 反向传播并执行 optimizer.step()
    end
```
图里的 alt 表示三选一的条件分支，loop 表示一次 rollout 内的多次 train step，opt 表示只有开启 TIS 时才执行的修正。

单步且可复用时，图中的 old 前向被省略，第一次 train step 的 ratio 为 1；多步时，后面的 step 使用同一份 $\pi_{old}$，ratio 开始偏离 1，clip 才开始起作用。

## 8. 来源对照

|配置|$\pi_{old}$ 来源|典型用途|
|:---|:---|:---|
|默认、单步|$\pi_\theta$.detach()|单步 on-policy，省一次前向|
|默认、多步|更新前 Megatron forward-only 的 log_probs|一次 rollout 多次更新|
|`--use-rollout-logprobs`|SGLang 的 rollout_log_probs|让 PPO ratio 直接修正训推差异|
|`--keep-old-actor`|上一轮 rollout 的 old_actor 权重|队列式 off-policy|
|`--get-mismatch-metrics` / `--use-tis`|仍需 Megatron 的 log_probs 计算 TIS|修正引擎差异|

把前面几种来源合起来写：

<div style="text-align:center">

$$\pi_\theta = \pi_{train}(\theta),\qquad
\pi_{old} =
\begin{cases}
\pi_{megatron}(\theta_{old}) & \text{default} \\
\pi_{sglang} & \text{use-rollout-logprobs} \\
\pi_{megatron}(\theta_{prev}) & \text{keep-old-actor} \\
\mathrm{sg}[\pi_\theta] & \text{single-step reuse}
\end{cases} \qquad (9)$$

</div>

这里的 $\pi_E$ 是 log 形式的指数，即 $\pi_E(y_t|s_t)=\exp(\log \pi_E(y_t|s_t))$。

`--keep-old-actor` 和多步训练是两件不同的事：前者换的是哪一版权重，后者决定同一版权重要被多少个 step 共用。

相关实现集中在 `loss.py`、`actor.py`、`model.py`、`ppo_utils.py`、`sglang_rollout.py` 和 `arguments.py`。

## 9. 总结

$\pi_\theta$ 来自训练前向 logits 的可微 log-softmax，永远代表当前参数。$\pi_{old}$ 是一个在 optimizer 更新前固定的策略快照，默认由 Megatron 重算，也可以通过 `--use-rollout-logprobs` 换成 SGLang 的真实采样概率，或通过 `--keep-old-actor` 换成上一轮权重。

同权重、单步更新时两者相同，slime 会直接复用；多步更新时 $\pi_{old}$ 必须提前冻结，否则 ratio 恒为 1、PPO clip 失效。TIS 是另一条独立的 IS，训练侧固定用 Megatron、分母固定用 SGLang，专门修正训练与推理引擎的数值差异。