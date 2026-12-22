# RL under Implicit Reward: Sample- and Group-wise Updates as Two Sides of the Same Coin

## Introduction and notation

When we fine-tune a diffusion model with a reward model, the goal is to increase the expected reward of the generated samples. The reward may come from an aesthetic scorer, a learned human-preference model, human ratings, or optical character recognition (OCR) matching. Such rewards are often not differentiable, and when they are, their gradients can be unreliable. We call a reward implicit when we can evaluate it on a sample but do not have, or do not use, its gradient with respect to the sample. This post studies reinforcement learning (RL) under an implicit reward. The methods for diffusion models discussed here fall into two families:

- **Sample-wise updates** (DPOK, Flow-GRPO): each sample contributes its own gradient term, and the terms are averaged.
- **Group-wise updates** (DiffusionART, abbreviated ART; finite difference flow optimization, FDFO): the samples generated for one prompt are first combined into a single direction, and the model is updated along that direction.

This post starts from REINFORCE and introduces the two families as two sides of the same coin. It then connects the two sides with a matrix of sample-dependent weights, and gives a necessary and sufficient condition for combining samples to leave the update unchanged.

Throughout, we fix one prompt. All distributions and expectations are conditional on it, and we do not write it. Several prompts add an average over prompts.

**Table 1.** Symbols used throughout the post.

| Symbol | Meaning |
|---|---|
| $\theta$ | model parameters |
| $x\in\mathbb R^D$ | generated sample, the endpoint of the sampling trajectory; $D$ is its dimension |
| $p_\theta(x)$ | distribution of generated samples |
| $r(x)$ | scalar reward; we only need to evaluate it |
| $R(\theta)=\mathbb E_{x\sim p_\theta}[r(x)]$ | expected reward, the objective |
| $\phi_\theta(x)=\nabla_\theta\log p_\theta(x)$ | parameter score (the score function with respect to $\theta$) |
| $K$ | number of samples per prompt; these samples form a group $x^{(1)},\dots,x^{(K)}$ with rewards $r^{(i)}=r(x^{(i)})$, independent unless stated otherwise (FDFO's pair is only conditionally independent, Section 3.4). Parenthesized superscripts index samples ($i,j,l$), while subscripts denote time ($t$, and $k$ for the time grid); matrix entries $w_{ij}$ in Chapter 4 use standard matrix subscripts |
| $\partial f_\theta/\partial\theta$ | Jacobian of a vector model output $f_\theta\in\mathbb R^D$ with respect to $\theta$ (shape $D\times\dim(\theta)$); Jacobians are always written in this form, never abbreviated to a single letter |
| $\operatorname{sg}(f_\theta)$ | value of $f_\theta$ at sampling time, treated as a constant |

**Convention for $\operatorname{sg}$ and pseudocode.** During sampling we compute some quantities with the current parameters (denoising means, velocities, log-probabilities) and treat them as constants during training. We write such a quantity as $\operatorname{sg}(f_\theta)$ (stop-gradient). In code it is a tensor computed at sampling time, detached and stored, so that it keeps its value across parameter updates. At sampling time $f_\theta$ and $\operatorname{sg}(f_\theta)$ have the same value, but only $f_\theta$ carries a gradient. After a parameter update $f_\theta$ changes, while $\operatorname{sg}(f_\theta)$ keeps its sampling-time value. More generally, $\operatorname{sg}(\cdot)$ marks any quantity that is treated as a constant during differentiation, such as an advantage computed from rewards.
 In all Python pseudocode, each sample or state vector is flattened to shape `(D,)`, and a batch of `K` samples has shape `(K, D)`.

**Convention for diffusion and flow models.** We use one noising process and one network output throughout. The noising process is $x_t=(1-t)\,x_0+t\,\varepsilon$, with time $t\in[0,1]$ and $\varepsilon\sim\mathcal N(0,I_D)$ independent of the clean sample $x_0$, where $I_D$ is the $D\times D$ identity matrix. Its two ends are the sample and the noise themselves, $x_0$ and $x_1=\varepsilon$.

The network outputs the velocity $v_\theta(x_t)$ (suppressing its time argument $t$, as we suppress $\theta$ in $\phi_{t_k}$ below), trained by squared-error regression onto $\varepsilon-x_0$, so that it estimates the exact velocity $v(x_t)=\mathbb E[\varepsilon-x_0\mid x_t]$. Write $p_t$ for the density of $x_t$ under this noising process. Since $x_0=x_t-t(\varepsilon-x_0)$, taking conditional expectations given $x_t$ turns the velocity into the clean-sample prediction, and, for $t>0$, into the score of $p_t$:

$$
\mu_0(x_t,v_\theta)=x_t-t\,v_\theta(x_t),\qquad\qquad \nabla_x\log p_t(x_t)=-\frac{x_t+(1-t)\,v(x_t)}{t}.\tag{1}
$$

The two relations carry different velocities, and the difference is deliberate. The score identity is exact, and holds for the exact velocity only: $\nabla_x\log p_t(x_t)=\mathbb E\big[\nabla_x\log p(x_t\mid x_0)\mid x_t\big]$, and the Gaussian kernel $p(x_t\mid x_0)=\mathcal N\big((1-t)x_0,\,t^2I_D\big)$ has $\nabla_x\log p(x_t\mid x_0)=-\varepsilon/t$, so that $-t\,\nabla_x\log p_t(x_t)=\mathbb E[\varepsilon\mid x_t]=x_t+(1-t)v(x_t)$. The clean-sample prediction is instead written with the network, $\mu_0(x_t,v_\theta)$, with its two arguments spelled out so that its dependence on $\theta$ through $v_\theta$ stays visible; the exact velocity would make it $\mathbb E[x_0\mid x_t]$. Substituting $v_\theta$ for $v$ in the score replaces it by the model's estimate of it, which is what every formula below uses: whenever a formula contains a clean-sample prediction, a noise prediction or a score, we substitute these expressions, so that the only network output is $v_\theta$.

Two densities appear below and are kept apart. $p_t$ is the noising density above, built from the data; $p_{\theta,t}$ is the density of $x_t$ when the clean sample is drawn from the model, $x_0\sim p_\theta$. Training drives $v_\theta$ toward $v$ and $p_{\theta,t}$ toward $p_t$, but only $p_{\theta,t}$ depends on $\theta$, which matters in Section 3.3.

**Sampling, trajectories and the joint density.** Diffusion and flow models generate $x$ by multi-step sampling. Divide $[0,1]$ into $T$ intervals, $0=t_0<t_1<\dots<t_T=1$. Sampling starts from Gaussian noise at time $t_T=1$ and moves down the grid one interval per step, until it reaches time $t_0=0$. A generic step goes from the grid time $t_k$ to the previous grid time $t_{k-1}$; moving backward in time, we call $x_{t_{k-1}}$ the next state. (On a uniform grid the step size is $\Delta t=t_k-t_{k-1}$; we use it only where coefficients are written out, in Appendices A and B.) A stochastic sampler makes each step a Gaussian transition with fresh noise $\varepsilon_{t_k}$ independent of $(x_{t_T},\dots,x_{t_k})$:

$$
x_{t_{k-1}}=\mu_{t_{k-1}}(x_{t_k},v_\theta)+\sigma_{t_k}\,\varepsilon_{t_k},\quad \varepsilon_{t_k}\sim\mathcal N(0,I_D),\qquad\text{i.e.}\quad p_\theta(x_{t_{k-1}}\mid x_{t_k})=\mathcal N\big(\mu_{t_{k-1}}(x_{t_k},v_\theta),\,\sigma_{t_k}^2 I_D\big),\tag{2}
$$

where $\mu_{t_{k-1}}(x_{t_k},v_\theta)$ is the denoising mean computed from the network output and $\sigma_{t_k}\ge0$ is a noise level set by the sampler that does not depend on $\theta$. The final state $x_0$ is the generated sample $x$. We call the sequence of all states visited during sampling, $x_{t_0:t_T}=(x_{t_T},x_{t_{T-1}},\dots,x_{t_0})$, the trajectory; it starts from the noise $x_{t_T}$ and ends at $x_{t_0}=x_0$. With several trajectories, $x^{(i)}_{t_0:t_T}$ denotes the trajectory of sample $i$, $x^{(i)}_{t_k}$ its state at time $t_k$, and $x^{(i)}_0=x^{(i)}$ its endpoint. As everywhere in this post, the superscript in parentheses indexes the sample and the subscript the time; the sample indices are $i,j,l$, and $k$ is reserved for the time grid.

The density of a trajectory is the density $p(x_{t_T})$ of the initial noise, which does not depend on $\theta$, times the transitions (2), and the density of the generated sample marginalizes out every other state:

$$
P_\theta(x_{t_0:t_T})=p(x_{t_T})\prod_{k=1}^T p_\theta\big(x_{t_{k-1}}\mid x_{t_k}\big),\qquad p_\theta(x_0)=\int P_\theta(x_{t_0:t_T})\,dx_{t_1}\cdots dx_{t_T}.\tag{3}
$$

We write $P_\theta$ for the trajectory density to distinguish it from the density $p_\theta$ of the generated sample. For typical nonlinear networks the integral in (3), over $T$ states each in $\mathbb R^D$, has no tractable closed form, so in general neither $\log p_\theta(x_0)$ nor its gradient can be evaluated. Chapter 2 takes up that difficulty.

**The mean map and its Jacobian.** Equations (1) and (2) are instances of one object. For a target time $s\in[0,1]$, write $\mu_s(x_t,v_\theta)$ for the mean of the state at time $s$ predicted from the state $x_t$. For $s=t_{k-1}$ this is the mean of the sampler's own transition (2). For $s\in\{0,1\}$ it is the conditional mean of the noising process that the velocity network is trained to represent, as in (1). Because the state $x_t$ is stored and $\theta$ enters only through $v_\theta(x_t)$, every such mean in this post is affine in the state and the velocity, with a Jacobian proportional to that of the velocity:

$$
\mu_s(x_t,v_\theta)=\alpha_{t,s}\,x_t-\beta_{t,s}\,v_\theta(x_t),\qquad \frac{\partial\mu_s(x_t,v_\theta)}{\partial\theta}=-\beta_{t,s}\,\frac{\partial v_\theta(x_t)}{\partial\theta}.\tag{4}
$$

This fixes the coefficients of every sampler in this post.

**Table 2.** Coefficients of the mean map (4) for the conditional mean of the noising process and for the two stochastic samplers used below.

| Mean | $\alpha_{t,s}$ | $\beta_{t,s}$ |
|---|---|---|
| Conditional mean $\mathbb E[x_s\mid x_t]$ of the noising process, for any $s$; equivalently a noiseless step | $1$ | $t-s$ |
| DDIM step, $t=t_k$ and $s=t_{k-1}$ (Appendix A) | $1-s+\sqrt{s^2-\sigma_{t_k}^2}$ | $t(1-s)-(1-t)\sqrt{s^2-\sigma_{t_k}^2}$ |
| SDE step, $t=t_k$ and $s=t_{k-1}$ (Appendix B) | $1-\dfrac{\sigma_{t_k}^2}{2t}$ | $(t-s)+\dfrac{(1-t)\,\sigma_{t_k}^2}{2t}$ |

<details>
<summary><b>Tips for Table 2</b> (click to expand)</summary>

Here $\sigma_{t_k}\ge0$ is the noise level of the step that starts at $t_k$, as in (2). The first row is exact for the noising process, because $x_s=(1-s)x_0+s\,\varepsilon$ is linear in $(x_0,\varepsilon)$, and it contains three cases: $\mu_0(x_t,v_\theta)$ of (1) at $s=0$; the Euler step $x_t-(t-s)\,v_\theta(x_t)$ of the ODE $dx_t=v_\theta(x_t)\,dt$; and, at $s=1$, the noise prediction

$$
\mu_1(x_t,v_\theta)=x_t+(1-t)\,v_\theta(x_t),
$$

written $\varepsilon_\theta$ in the noise-prediction literature. It is the one mean in this post whose target time is later than the state it is computed from, so it points toward the noise end, not along the sampling direction; Appendices A and B use it to write the two stochastic steps as mixtures of the two end predictions. The other two rows are stochastic steps, derived in Appendices A and B; setting $\sigma_{t_k}=0$ returns both of them to the first row.

</details>

**The toy model behind the figures.** Every figure in this post comes from one two-dimensional example, where the data are two moons, standardized to unit scale, and the base model is a velocity network trained by flow matching on the noising process above and sampled with $T=16$ Euler steps. The reward is a pair of Gaussian bumps, $R_{\rm s}(x)=\exp\big(-\|x-\mu_{\rm hi}\|^2/2s^2\big)+\tfrac12\exp\big(-\|x-\mu_{\rm lo}\|^2/2s^2\big)$ with $s=0.5$ and the two peaks at the midpoints of the two arcs, so that the lower arc carries a second maximum worth half the first. What the methods below actually optimize is its staircase, $R(x)=\lfloor 10\,R_{\rm s}(x)\rfloor/10$, which ranks samples almost as $R_{\rm s}$ does and has no usable gradient. Every iteration draws 64 samples, in groups of $K=8$ for the sample-wise methods, $K=4$ for ART and $K=2$ for FDFO's branched pairs, and every run lasts 300 iterations.

A run that travels further from the base model collects more reward, so no comparison here is made at a fixed KL weight. The weight of each run is tuned instead until that run settles one nat away from the base model, measured by a $k$-nearest-neighbour estimate of the KL divergence between their samples, and the methods are compared at that common distance. The code is [`demo/toy.py`](https://github.com/EDAPINENUT/rl_implicit_reward/blob/main/demo/toy.py).

![The two moons, the base model's samples, and the two rewards. The low peak is a second maximum the reward also likes, and the staircase rounds the same surface down to ten levels: it ranks samples almost as the smooth reward does, while its gradient is zero almost everywhere.](materials/toy_base.png)

![One rollout of the base model: $T=16$ Euler steps carrying Gaussian noise at $t_T=1$ down the grid to the samples at $t_0=0$. The blue density is the data the model was trained on, drawn in blue throughout so that it is never confused with the yellow-to-green reward. These are the states $x^{(i)}_{t_k}$ that every method below stores and reuses.](materials/toy_rollout.gif)

---

## 1. REINFORCE

This chapter works with a generic model $p_\theta(x)$ and an implicit reward $r(x)$; nothing in it is specific to diffusion models. Section 1.1 derives REINFORCE, and Section 1.2 explains why a baseline can be subtracted.

### 1.1 Gradients under an implicit reward

We want to run gradient ascent $\theta\leftarrow\theta+\eta\nabla_\theta R(\theta)$ with learning rate $\eta>0$. The most direct approach writes sampling as a deterministic function of noise, $x=F_\theta(\varepsilon)$ (reparameterization), and differentiates $r(F_\theta(\varepsilon))$. This requires the reward to be differentiable in $x$, and it requires backpropagation through the whole sampling process. The first requirement fails for rewards such as human ratings or OCR matching, and learned reward models, although differentiable, can have unreliable gradients. The second requirement is expensive for diffusion samplers with tens of steps. We therefore need an expression for the gradient that uses only the value of the reward, not $\nabla_x r$; in other words, one that works under an implicit reward.

![Differentiating the reward through the sampler, with the same step size and the same KL penalty on both rewards. On the smooth bump the samples climb toward the peak; on the staircase the same code leaves the model where it started, because the reward gradient is zero between the steps and undefined on them. The rest of this post never differentiates the reward.](materials/toy_refl_samples.gif)

![The two runs behind the animation, scored by the smooth reward of their samples so that both are on one scale. The staircase run is flat: rounding a reward keeps almost all of its ranking information and destroys all of its gradient.](materials/toy_refl.png)

Write the expectation as an integral, $R(\theta)=\int r(x)\,p_\theta(x)\,dx$, in which $\theta$ appears only in $p_\theta$. Assuming that the support of $p_\theta$ does not depend on $\theta$ and that differentiation and integration can be interchanged, the derivative $\int r(x)\,\nabla_\theta p_\theta(x)\,dx$ differentiates no reward, but it is not an expectation either. The identity $\nabla_\theta p_\theta=p_\theta\nabla_\theta\log p_\theta$ turns it back into one:

$$
\nabla_\theta R(\theta)=\int r(x)\,p_\theta(x)\,\nabla_\theta\log p_\theta(x)\,dx=\mathbb E_{x\sim p_\theta}\big[r(x)\,\phi_\theta(x)\big].\tag{5}
$$

Equation (5) is the score-function (likelihood-ratio) gradient; in reinforcement learning it is REINFORCE [[1]](https://doi.org/10.1007/BF00992696). Under these regularity conditions it requires only that $\log p_\theta(x)$ be differentiable in $\theta$; no derivative of $r$ appears. The sample $x$ is treated as fixed data, and the reward enters only as a scalar weight.

The problem with (5) is its variance. Adding a constant $a$ to the reward changes $R(\theta)$ only by a constant, so the gradient is unchanged; but the single-sample estimate $(r(x)+a)\,\phi_\theta(x)$ changes with $a$. Part of the fluctuation of the single-sample estimate therefore comes only from the overall offset of the reward and carries no information about the gradient. The next section exploits this.

### 1.2 Subtracting a baseline leaves the gradient unchanged

The parameter score has zero mean. Since $\int p_\theta(x)\,dx=1$ for every $\theta$, differentiating both sides and using the identity from the third step gives

$$
\mathbb E_{x\sim p_\theta}[\phi_\theta(x)]=\int\nabla_\theta p_\theta(x)\,dx=\nabla_\theta 1=0.\tag{6}
$$

Hence, for any constant $b$ that does not depend on the sample $x$ at which the parameter score is evaluated, $\mathbb E[b\,\phi_\theta(x)]=b\,\mathbb E[\phi_\theta(x)]=0$. Substituting into (5),

$$
\nabla_\theta R(\theta)=\mathbb E_{x\sim p_\theta}\big[(r(x)-b)\,\phi_\theta(x)\big].\tag{7}
$$

The constant $b$ is called a baseline. Dividing additionally by a positive number $c$ that does not depend on $x$ only rescales the gradient. We call the scalar that multiplies the parameter score the advantage:

$$
A=\frac{r(x)-b}{c},\qquad \mathbb E[A\,\phi_\theta(x)]=\frac1c\nabla_\theta R(\theta).\tag{8}
$$

A baseline does not change the gradient, but it does change the variance, and only a baseline close enough to the variance-minimizing one $b^\star$ reduces it; a badly chosen baseline increases it. When $r$ and $\|\phi_\theta\|^2$ are approximately uncorrelated, $b^\star\approx\mathbb E[r]$, which is why an estimate of the expected reward is the common choice. The sign of $A$ then compares a sample with the baseline: $A>0$ for samples better than the baseline and $A<0$ for samples worse than it.

<details>
<summary><b>The variance-minimizing constant baseline</b> (click to expand)</summary>

With $c=1$, the total variance (the trace of the covariance matrix) of the single-sample estimate is $\mathbb E[(r-b)^2\|\phi_\theta\|^2]-\|\nabla_\theta R\|^2$, and the second term does not depend on $b$. Assuming $\mathbb E[(1+r^2)\|\phi_\theta\|^2]<\infty$ and $\mathbb E[\|\phi_\theta\|^2]>0$, setting the derivative with respect to $b$ to zero gives $b^\star=\mathbb E[r\|\phi_\theta\|^2]/\mathbb E[\|\phi_\theta\|^2]$. Completing the square shows that the total variance equals its minimum plus $(b-b^\star)^2\,\mathbb E[\|\phi_\theta\|^2]$, so a baseline reduces the variance exactly when $|b-b^\star|<|b^\star|$.

</details>

**Remark (condition).** The derivation uses that $b$ and $c$ do not depend on the sample $x$ at which the parameter score is evaluated; this condition is sufficient, not necessary. They may depend on other samples that are independent of $x$: if $(b,c)$ is independent of $x$ (with enough integrability), taking the expectation over $x$ first gives $\mathbb E[(r(x)-b)\,\phi_\theta(x)/c]=\mathbb E[1/c]\,\nabla_\theta R$, which is still a positive multiple of $\nabla_\theta R$. If $b$ uses $x$ itself, (7) can fail; if $c$ uses $x$ itself, (8) can fail. Section 2.4 shows that within-group standardization violates exactly this condition.

Using (8), Chapter 2 replaces the expectation by a sample average, which gives a loss we can implement directly.

---

## 2. Sample-wise updates

This chapter turns (8) into an update in which each sample contributes its own term. That is why we call it sample-wise. Section 2.1 replaces the expectation by a sum over samples and writes down the computation graph of the resulting loss; this step does not depend on the model class. Section 2.2 discusses the two difficulties that this graph leaves open, the baseline and the parameter score, and resolves the second for diffusion models by working with the sampling trajectory. Sections 2.3 and 2.4 show how DPOK and Flow-GRPO set the baseline and write their parameter scores.

### 2.1 From expectation to sum: the sample-wise loss and its computation graph

Draw $K$ independent samples $x^{(1)},\dots,x^{(K)}$ from the current model and replace the expectation in (8) by a sample average. We write $\hat g$ for the resulting estimate of the gradient, the quantity one group of samples produces and the optimizer consumes:

$$
\hat g=\frac1K\sum_{i=1}^K A^{(i)}\,\phi_\theta(x^{(i)}),\tag{9}
$$

where $A^{(i)}$ is the advantage of sample $i$; for now $A^{(i)}=(r^{(i)}-b)/c$. By (8), $\mathbb E[\hat g]=\nabla_\theta R/c$, so $\hat g$ estimates the gradient up to the fixed scale $c$.

Automatic differentiation computes gradients of losses, so we construct a loss whose negative gradient is $\hat g$:

$$
L(\theta)=-\frac1K\sum_{i=1}^K\operatorname{sg}(A^{(i)})\,\log p_\theta(x^{(i)}),\qquad -\nabla_\theta L(\theta)=\hat g.\tag{10}
$$

The samples $x^{(i)}$ are data and are not part of the computation graph. $A^{(i)}$ is computed from rewards and is also a constant, hence $\operatorname{sg}(A^{(i)})$. The only branch of the graph that connects to $\theta$ is $\log p_\theta(x^{(i)})$.

**Algorithm 1.** The REINFORCE update (10) for one group, with `advantage` and `log_prob` left open.

```python
# Inputs: model (parameters θ), optimizer, group size K; sample and reward are given.
# advantage and log_prob are the two open steps discussed below.

# 1. Sampling: no graph; the samples are data from now on
with torch.no_grad():
    x = sample(model, K)          # x^(i) ~ p_θ
    r = reward(x)                 # only reward values are needed

# 2. Difficulty 1: a variance-reducing baseline b in A^(i) = (r^(i) - b) / c
A = advantage(r)

# 3. Difficulty 2: the parameter score, through a differentiable log p_θ(x^(i))
logp = log_prob(model, x)

# 4. Eq. (10): the negative gradient of the loss is ĝ
loss = -(A.detach() * logp).mean()
loss.backward()
optimizer.step()
```

### 2.2 The two difficulties of sample-wise updates for diffusion models

Algorithm 1 leaves two steps open, marked in its comments: the baseline $b$, together with the optional scale $c$, inside $A^{(i)}$; and the log-density $\log p_\theta(x^{(i)})$, the only branch of the graph that reaches $\theta$, whose gradient is the parameter score. We call them Difficulty 1 and Difficulty 2 and discuss them in turn.

#### Difficulty 1: the baseline and the scale

By Section 1.2, it suffices that $b$ and $c$ do not depend on the sample $x^{(i)}$ whose parameter score they multiply, and a constant $c$ only changes the step size. A baseline is optional, but a good one reduces the variance. The variance-minimizing constant baseline of Section 1.2 is close to the expected reward, which is unknown and must be estimated. The value-baseline version of DPOK learns a baseline with a value network (Section 2.3); Flow-GRPO computes one from the samples drawn for the same prompt (Section 2.4).

#### Difficulty 2: the parameter score

For a diffusion model, $\log p_\theta(x)$ is in general intractable. By (3), the density of a generated sample marginalizes out all other states visited during sampling. That integral runs over $T$ states, each in $\mathbb R^D$, and has no closed form for typical nonlinear networks.

An alternative that avoids this intractability is to run the derivation of (5) with the trajectory in place of $x$. The generated sample is the last state of the trajectory, so $R(\theta)=\int r(x_0)\,P_\theta(x_{t_0:t_T})\,dx_{t_0}\cdots dx_{t_T}$, and the product (3) turns the trajectory score into a sum over steps, its factor $p(x_{t_T})$ dropping out:

$$
\nabla_\theta R(\theta)=\mathbb E_{x_{t_0:t_T}\sim P_\theta}\big[r(x_0)\,\nabla_\theta\log P_\theta(x_{t_0:t_T})\big]=\mathbb E_{x_{t_0:t_T}\sim P_\theta}\Big[r(x_0)\sum_{k=1}^T\nabla_\theta\log p_\theta\big(x_{t_{k-1}}\mid x_{t_k}\big)\Big].\tag{11}
$$

We call $\nabla_\theta\log P_\theta(x_{t_0:t_T})$ the parameter score of the trajectory and write $\phi^{(i)}$ for that of sample $i$. It is a sum of one term per step; for a step from $t_k$ to $t_{k-1}$ we write $\phi_{t_k}=\nabla_\theta\log p_\theta(x_{t_{k-1}}\mid x_{t_k})$, and $\phi^{(i)}_{t_k}$ for that term along trajectory $i$. Equation (11) is (5) with the whole trajectory as the sample, so Sections 1.2 and 2.1 apply unchanged: a baseline can be subtracted because $\mathbb E[\nabla_\theta\log P_\theta]=0$ by (6), the estimate $\hat g$ of (9) keeps its meaning with the trajectory score in place of the sample score, $\hat g=\frac1K\sum_iA^{(i)}\phi^{(i)}$, and the loss whose negative gradient is $\hat g$ is

$$
-\frac1K\sum_{i=1}^K\operatorname{sg}(A^{(i)})\sum_{k=1}^T\log p_\theta\big(x^{(i)}_{t_{k-1}}\mid x^{(i)}_{t_k}\big).
$$

Difficulties 1 and 2 together determine the sample-wise update, through two observations.

1. The parameter score of sample $i$ involves only its own trajectory. It is a sum of the gradients of the transition log-densities $\nabla_\theta\log p_\theta(x^{(i)}_{t_{k-1}}\mid x^{(i)}_{t_k})$, each Gaussian by (2): $\log p_\theta(x_{t_{k-1}}\mid x_{t_k})=-\|x_{t_{k-1}}-\mu_{t_{k-1}}(x_{t_k},v_\theta)\|^2/(2\sigma_{t_k}^2)+\text{const}$, where $\text{const}$ denotes terms independent of $\theta$.
2. Computing $A^{(i)}$ may involve the whole group, for example through statistics of the rewards, but $A^{(i)}$ is fixed once the trajectory has been sampled. It then acts as a constant per-sample weight, whose sign decides whether the log-density of that trajectory is raised or lowered.

The computation graph is therefore per-sample: it stores $(x_{t_k},t_k,x_{t_{k-1}})$ for every step during sampling and recomputes $\mu_{t_{k-1}}(x_{t_k},v_\theta)$ during training. Its two open steps are `advantage` (Difficulty 1) and `log_prob_step` (Difficulty 2). The sampler's scheduler `sched` supplies the per-step constants, the step size $\Delta t$ and the noise level $\sigma_{t_k}$, which do not depend on $\theta$. Each method below rewrites these two functions.

**Algorithm 2.** The sample-wise update for a diffusion model: Algorithm 1 with the parameter score written as a sum over time steps.

```python
# Inputs: model (parameters θ), sched (the sampler's scheduler), group size K;
# sample_with_trajectory and reward are given.

def advantage(r, x_t, t):                        # Difficulty 1: A = (r - b) / c, a constant for autodiff;
    ...                                          # b may depend on (x_t, t) (Section 2.3)

def log_prob_step(model, sched, x_t, t, x_prev): # Difficulty 2: x_prev = x_{t-Δt}; autodiff gives φ_t above
    mu = model.mean(x_t, t)                      # μ_{t-Δt}(x_t, v_θ), connected to θ
    sigma = sched.sigma(t)                       # σ_t, set by the scheduler, independent of θ
    return -((x_prev - mu) ** 2).sum(-1) / (2 * sigma ** 2)

with torch.no_grad():
    traj = sample_with_trajectory(model, sched, K)   # stores (x_t, t, x_prev) for every step, x_prev = x_{t-Δt}
    r = reward(traj.x0)

loss = 0
for x_t, t, x_prev in traj.steps:
    A = advantage(r, x_t, t)
    loss = loss - (A.detach() * log_prob_step(model, sched, x_t, t, x_prev)).mean()
loss.backward()
```

**Remark (conditions of use).**

1. The next state $x_{t_{k-1}}$ must be held fixed during differentiation. Differentiating through $x_{t_{k-1}}=\mu_{t_{k-1}}(x_{t_k},v_\theta)+\sigma_{t_k}\varepsilon_{t_k}$ (reparameterization) makes the residual $x_{t_{k-1}}-\mu_{t_{k-1}}(x_{t_k},v_\theta)=\sigma_{t_k}\varepsilon_{t_k}$ independent of $\theta$, and the gradient of $\log p_\theta(x_{t_{k-1}}\mid x_{t_k})$ vanishes.
2. The sampler must be stochastic. A deterministic step with $\sigma_{t_k}=0$, such as a step of an ordinary differential equation (ODE) sampler, is a point mass with no transition density, so $\log p_\theta(x_{t_{k-1}}\mid x_{t_k})$ is undefined. Such a step cannot be scored, so if it depends on $\theta$, (11) does not account for its effect on $R$.
3. Each trained step needs its own evaluation of $\mu_{t_{k-1}}(x_{t_k},v_\theta)$ and adds its own term to the backward pass, so the cost grows linearly with the number of trained steps.

### 2.3 Example 1: DPOK

DPOK [[2]](https://arxiv.org/abs/2305.16381v3) fine-tunes a diffusion model with the stochastic DDIM sampler [[3]](https://arxiv.org/abs/2010.02502). It was introduced for a noise-prediction network; as everywhere in this post, we write the network output as a velocity, and Appendix A shows that this describes the same sampler. DPOK rewrites the two functions of Section 2.2 as follows; the two paragraphs after the code derive each function, and with them DPOK's loss.

**Algorithm 3.** DPOK: the two open steps of Algorithm 2.

```python
# Difficulty 1: the baseline comes from a value network V_ω with its own parameters ω
def advantage(r, x_t, t, value_net=None):         # value_net=None gives the basic version
    if value_net is None:
        return r                                  # b = 0, c = 1
    return r - value_net(x_t, t)                  # A_{t_k}^(i) = r^(i) - V_ω(x_t^(i))

def value_loss(value_net, r, x_t, t):             # trains ω by regression, separately from θ
    return ((value_net(x_t, t) - r) ** 2).mean()

# Difficulty 2: the DDIM mean is affine in v_θ, so autodiff gives φ_t of (13)
def ddim_coeffs(sched, t):
    # α_t, β_t, σ_t of Appendix A, read from the DDIM scheduler sched (uniform grid, s > 0):
    # sched.dt is the step size and sched.eta_ddim the noise multiplier η_DDIM ∈ [0, 1], here > 0
    s = t - sched.dt                         # s = t - Δt > 0 (Appendix A)
    sigma = sched.eta_ddim * (s / t) * (t ** 2 - ((1 - t) * s / (1 - s)) ** 2) ** 0.5   # > 0
    root = (s ** 2 - sigma ** 2) ** 0.5
    alpha = 1 - s + root
    beta = t * (1 - s) - (1 - t) * root
    return alpha, beta, sigma

def log_prob_step(model, sched, x_t, t, x_prev):
    alpha, beta, sigma = ddim_coeffs(sched, t)
    mu = alpha * x_t - beta * model.velocity(x_t, t)     # μ_{t-Δt}(x_t, v_θ) = α x_t - β v_θ(x_t)
    return -((x_prev - mu) ** 2).sum(-1) / (2 * sigma ** 2)
```

**Difficulty 1: rewriting `advantage`.** Working with the trajectory allows the baseline to depend on the current state and time (but not on later states $x_{t_{k-1}},\dots,x_0$). Repeating the derivation of (6) for the transition $p_\theta(\cdot\mid x_{t_k})$ gives $\mathbb E[\phi_{t_k}\mid x_{t_k}]=0$, so $\mathbb E[b(x_{t_k})\,\phi_{t_k}]=0$ for any integrable baseline $b(x_{t_k})$ (suppressing $t_k$), and it can be subtracted step by step:

$$
\nabla_\theta R(\theta)=\mathbb E_{x_{t_0:t_T}\sim P_\theta}\Big[\sum_{k=1}^T\big(r(x_0)-b(x_{t_k})\big)\,\phi_{t_k}\Big].\tag{12}
$$

The basic version uses $b=0$ and $c=1$: called without `value_net`, `advantage` returns $r$. The value-baseline version learns $b$ with a value network $V_\omega(x_{t_k},t_k)$, which returns shape `(K,)` and whose parameters $\omega$ are separate from $\theta$.

`value_loss` trains $\omega$ by regression onto the rewards, with population minimizer $\mathbb E[r(x_0)\mid x_{t_k}]$, and `advantage` returns $A^{(i)}_{t_k}=r^{(i)}-V_\omega(x^{(i)}_{t_k},t_k)$. By (12), the fitting error of $V_\omega$ does not bias the gradient and affects only the variance, provided the parameters $\omega$ used for a batch were fitted on earlier rollouts and frozen before that batch is sampled, with $A^{(i)}_{t_k}$ stored at sampling time. Fitting $\omega$ on the rewards of the same batch would make $V_\omega(x^{(i)}_{t_k},t_k)$ depend on $r^{(i)}$ and violate the condition of Section 1.2, exactly as the group statistics of Section 2.4 do.

**Difficulty 2: rewriting `log_prob_step`.** Take an unclipped clean-sample prediction and a noise multiplier $\eta_{\rm DDIM}\in[0,1]$, with $\eta_{\rm DDIM}>0$ so that the step can be scored. Each DDIM step with target time $s=t_{k-1}>0$ is then a Gaussian transition (2) whose mean is the map (4) of the introduction, $\mu_{t_{k-1}}(x_{t_k},v_\theta)=\alpha_{t_k,t_{k-1}}x_{t_k}-\beta_{t_k,t_{k-1}}v_\theta(x_{t_k})$. Its coefficients $\alpha_{t_k,t_{k-1}}$, $\beta_{t_k,t_{k-1}}>0$ and $\sigma_{t_k}>0$ depend only on $t_k$, $\Delta t$ and $\eta_{\rm DDIM}$, and `ddim_coeffs` computes them as derived in Appendix A. The last step to $x_0$ has $s=0$ and $\sigma_{t_k}=0$, so it is deterministic and cannot be scored (Section 2.2, Remark 2).

By (4), $\frac{\partial\mu_{t_{k-1}}(x_{t_k},v_\theta)}{\partial\theta}=-\beta_{t_k,t_{k-1}}\frac{\partial v_\theta(x_{t_k})}{\partial\theta}$, so the gradient of `log_prob_step`, which autodiff computes without ever forming that Jacobian, is

$$
\begin{aligned}
\phi_{t_k}&=\Big(\frac{\partial\mu_{t_{k-1}}(x_{t_k},v_\theta)}{\partial\theta}\Big)^{\!\top}\frac{x_{t_{k-1}}-\mu_{t_{k-1}}(x_{t_k},v_\theta)}{\sigma_{t_k}^2}\\
&=-\frac{\beta_{t_k,t_{k-1}}}{\sigma_{t_k}^2}\Big(\frac{\partial v_\theta(x_{t_k})}{\partial\theta}\Big)^{\!\top}\big(x_{t_{k-1}}-\mu_{t_{k-1}}(x_{t_k},v_\theta)\big).
\end{aligned}\tag{13}
$$

The factor $(x_{t_{k-1}}-\mu_{t_{k-1}}(x_{t_k},v_\theta))/\sigma_{t_k}^2$ is the gradient of the log-density with respect to the mean; it points from the predicted mean toward the sampled $x_{t_{k-1}}$, and $\Big(\frac{\partial\mu_{t_{k-1}}(x_{t_k},v_\theta)}{\partial\theta}\Big)^{\!\top}$ maps it from the space of model outputs (the output space) to parameter space. Every method in this post has this form, a transposed Jacobian times a direction in output space, with the target time $s$ of the introduction selecting which mean is predicted.

Here $s=t_{k-1}$. Trajectory $i$ has predicted state $\mu_s(x^{(i)}_{t_k},v_\theta)=\mu_{t_{k-1}}(x^{(i)}_{t_k},v_\theta)$ with Jacobian $\frac{\partial\mu_s(x^{(i)}_{t_k},v_\theta)}{\partial\theta}$, sampled state $x^{(i)}_{s}=x^{(i)}_{t_{k-1}}$, and unscaled sample-wise direction $d^{(i)}=A^{(i)}_{t_k}\big(x^{(i)}_{s}-\operatorname{sg}(\mu_s(x^{(i)}_{t_k},v_\theta))\big)$, so that $A^{(i)}_{t_k}\phi^{(i)}_{t_k}=\Big(\frac{\partial\mu_s(x^{(i)}_{t_k},v_\theta)}{\partial\theta}\Big)^{\!\top}d^{(i)}/\sigma_{t_k}^2$ at sampling time. The factor $1/\sigma_{t_k}^2$ is the same for all samples at a step.

With (12) and (13), DPOK's loss sums over the stochastic steps $k=2,\dots,T$ (skipping the deterministic last step $k=1$, so (12) holds up to the unscored final step):

$$
L_{\text{DPOK}}(\theta)=-\frac1K\sum_{i=1}^K\sum_{k=2}^T\operatorname{sg}\big(A^{(i)}_{t_k}\big)\log p_\theta\big(x^{(i)}_{t_{k-1}}\mid x^{(i)}_{t_k}\big),\qquad A^{(i)}_{t_k}=r^{(i)}-V_\omega(x^{(i)}_{t_k}),\tag{14}
$$

where $\log p_\theta(x_{t_{k-1}}\mid x_{t_k})=-\|x_{t_{k-1}}-\alpha_{t_k,t_{k-1}}x_{t_k}+\beta_{t_k,t_{k-1}}v_\theta(x_{t_k})\|^2/(2\sigma_{t_k}^2)+\text{const}$, and $A^{(i)}_{t_k}=r^{(i)}$ in the basic version. Training runs the loop of Section 2.2 with these two functions. (DPOK and Flow-GRPO also add a per-step Kullback–Leibler (KL) penalty toward the pretrained model; because our focus here is pure reward maximization, we defer KL regularization to Appendix C.)

![**DPOK · Algorithm 3.** At $t=0.5$, C’s reward of $0.40$ exceeds its value estimate of $0.28$. The advantage of $+0.12$ pulls the DDIM mean toward the sample at $s=0.25$. *Dynamics* updates the four means independently for 100 steps, rescoring the endpoints with fixed value estimates, noise and downstream offsets. B stops. A, C and D keep moving, and the group repeats every 10 steps.](materials/flow_dpok.mp4)

![**Training.** DPOK on the staircase reward, with the KL weight tuned to $\lambda=0.026$, so that the run settles at KL $0.98$, the same budget as the other three. The value baseline is fitted on earlier rollouts, and the two-sided clip is active throughout.](materials/toy_dpok_train.gif)

<details>
<summary><b>Tips for @fig:toy_dpok_train</b> (click to expand)</summary>

Left: the samples of the policy every ten iterations, over the reward landscape, with the data in grey. Right: the reward and the KL to the base model, drawn up to the iteration on the left.

</details>

![**Sampling.** One rollout of the model the run above produced: the $T=16$ Euler steps carrying Gaussian noise at $t_T=1$ down to samples at $t_0=0$. Compare it with the base model's rollout in the introduction: the mass that used to spread over both arcs now collects on the high bump.](materials/toy_dpok_sample.gif)

<details>
<summary><b>Remark (limitations)</b> (click to expand)</summary>

1. The value-baseline version must train an additional network. Its error introduces no bias as long as $\omega$ is frozen before the batch is sampled, but a poorly fitted $V_\omega$ may fail to reduce the variance, or even increase it (Section 1.2).
2. **Reuse makes (14) unstable.** A batch of trajectories is usually reused for several parameter updates, and (14) is no longer valid under reuse. Its gradient keeps the full weight $\operatorname{sg}(A^{(i)}_{t_k})\phi^{(i)}_{t_k}$ however far $\theta$ has drifted. Repeated updates on the same batch therefore drive each denoising mean onto the stored next state when $A^{(i)}_{t_k}>0$, and arbitrarily far from it when $A^{(i)}_{t_k}<0$, and the baseline of (12) stops being gradient-free. In practice one applies a simple transformation to the same term: exponentiating its change since sampling turns it into a density ratio, which is then clipped. The box below gives that loss and the properties the clipping provides.
3. Even then, the ratio is computed per step at the visited states. It ignores both how $\theta$ changes which states are visited and how it changes the trajectory that produced the reward: by (3), the exact weight of a reused trajectory is the product of its per-step ratios, not their sum.
4. Implementation detail: the [released scheduler](https://github.com/google-research/google-research/blob/b53e741d3a3c95db4c4346e893f1094a3d7ad599/dpok/scheduling_ddim_extended.py#L360-L365) averages the per-step $\log p$ over coordinates instead of summing, as if `.sum(-1)` in `log_prob_step` were replaced by `.mean(-1)`. This replaces $\phi_{t_k}$ by $\phi_{t_k}/D$ and the ratio of the box below by its $D$-th root, which changes the effective clipping interval (see also Appendix C for the released KL penalty).

</details>

<details>
<summary><b>Reusing a batch: clipping the change in log-density</b> (click to expand)</summary>

Only the change of each step's log-density since sampling can carry information about the drift, so write

$$
u^{(i)}_{t_k}=\log p_\theta\big(x^{(i)}_{t_{k-1}}\mid x^{(i)}_{t_k}\big)-\operatorname{sg}\Big(\log p_\theta\big(x^{(i)}_{t_{k-1}}\mid x^{(i)}_{t_k}\big)\Big),
$$

which is $0$ at sampling time and in which the Gaussian normalizing constant of (2) cancels. Replacing the log-density of (14) by $u^{(i)}_{t_k}$ changes the loss by a $\theta$-independent constant and nothing else. DPOK keeps this quantity but passes it through an exponential, which turns it into the per-step importance ratio

$$
\rho^{(i)}_{t_k}=\exp\big(u^{(i)}_{t_k}\big)=\frac{p_\theta\big(x^{(i)}_{t_{k-1}}\mid x^{(i)}_{t_k}\big)}{\operatorname{sg}\Big(p_\theta\big(x^{(i)}_{t_{k-1}}\mid x^{(i)}_{t_k}\big)\Big)},
\qquad\qquad \nabla_\theta\rho^{(i)}_{t_k}=\rho^{(i)}_{t_k}\,\phi^{(i)}_{t_k},
$$

and clips it to $[1-\delta,1+\delta]$ with $0<\delta<1$, where $\operatorname{clip}(z,a,b)$ clamps $z$ to $[a,b]$:

$$
-\frac1K\sum_{i=1}^K\sum_{k=2}^T\operatorname{sg}\big(A^{(i)}_{t_k}\big)\operatorname{clip}\big(\rho^{(i)}_{t_k},\,1-\delta,\,1+\delta\big).
$$

The exponential supplies three properties that the plain log-density lacks.

- **Agreement at sampling time.** There $\rho^{(i)}_{t_k}=1$, so the negative gradient reduces term by term to that of (14). Since $e^{u}=1+u+O(u^2)$, the two losses also agree to first order in the drift.
- **Validity under parameter drift.** $\rho^{(i)}_{t_k}$ is the density ratio, so each term estimates the advantage under the *current* transition with the visited states held at their sampling-time distribution. In particular $\mathbb E[\rho_{t_k}\mid x_{t_k}]=\int p_\theta(x_{t_{k-1}}\mid x_{t_k})\,dx_{t_{k-1}}=1$ for every $\theta$, so a state-dependent baseline still contributes no gradient. The log-density form has no such property.
- **Trust region.** The gradient is weighted by $\rho^{(i)}_{t_k}$ and switched off once the step's density has moved by more than $\pm\delta$, bounding the parameter change that one batch can produce.

The same loss can be written with the step's log-density as the only factor carrying $\theta$,

$$
-\frac1K\sum_{i=1}^K\sum_{k=2}^T\operatorname{sg}\big(A^{(i)}_{t_k}\big)\,\operatorname{sg}\big(\rho^{(i)}_{t_k}\big)\,\operatorname{clip}\big(u^{(i)}_{t_k},\,\log(1-\delta),\,\log(1+\delta)\big),
$$

which has the same gradient at every $\theta$: the two clipping regions agree because $\rho^{(i)}_{t_k}\in(1-\delta,1+\delta)$ exactly when $u^{(i)}_{t_k}\in(\log(1-\delta),\log(1+\delta))$, and inside them both give $\operatorname{sg}(A^{(i)}_{t_k})\rho^{(i)}_{t_k}\phi^{(i)}_{t_k}$. Here, and only here, $\operatorname{sg}(\rho^{(i)}_{t_k})$ means detached at the current parameters rather than kept at its sampling-time value. In code:

```python
# traj.steps stores (x_t, t, x_prev, logp_old, A_old) computed at sampling time:
# logp_old is log_prob_step at sampling time (its Gaussian normalizing constant cancels in u),
# A_old = sg(A_{t_k}^(i)) is fixed before reuse; delta is the clipping range δ.
loss = 0
for x_t, t, x_prev, logp_old, A_old in traj.steps:
    ratio = torch.exp(log_prob_step(model, sched, x_t, t, x_prev) - logp_old)   # ρ = exp(u)
    loss = loss - (A_old * ratio.clamp(1 - delta, 1 + delta)).mean()
loss.backward()
```

</details>

### 2.4 Example 2: Flow-GRPO

A value network has to predict the final reward from every noisy state, which is difficult to fit and adds computation. Flow-GRPO [[4]](https://arxiv.org/abs/2505.05470v5) instead uses reward statistics within a group of samples drawn for the same prompt. It fine-tunes flow-matching models, which are trained exactly like the velocity network of the introduction. Their standard sampler integrates the ODE $dx_t=v_\theta(x_t)\,dt$ from $t=1$ to $t=0$ and is deterministic, so Flow-GRPO replaces it with an SDE sampler. It rewrites the same two functions of Section 2.2 as follows; the two paragraphs after the code derive each function.

**Algorithm 4.** Flow-GRPO: the two open steps of Algorithm 2.

```python
# Difficulty 1: group statistics replace the value network; all steps of trajectory i get A^(i)
def advantage(r, x_t, t, eps=1e-6):               # r: rewards of the K samples of one prompt; x_t, t unused
    return (r - r.mean()) / (r.std(correction=0) + eps)    # A^(i) of (15); eps avoids division by zero

# Difficulty 2: the SDE mean is affine in v_θ as in (13); its coefficients give φ_t of (16)
def sde_coeffs(sched, t):
    # α_t, β_t, σ_t of (16) and Appendix B, read from the SDE scheduler sched (valid for 0 < t < 1):
    # sched.dt is the step size and sched.eta_F the noise-level hyperparameter η_F
    eta2, dt = sched.eta_F ** 2, sched.dt         # η_F², Δt
    alpha = 1 - eta2 * dt / (2 * (1 - t))
    beta = (1 + eta2 / 2) * dt
    sigma = (eta2 * t * dt / (1 - t)) ** 0.5
    return alpha, beta, sigma

def log_prob_step(model, sched, x_t, t, x_prev):
    alpha, beta, sigma = sde_coeffs(sched, t)
    mu = alpha * x_t - beta * model.velocity(x_t, t)     # μ_{t-Δt}(x_t, v_θ) = α x_t - β v_θ(x_t)
    return -((x_prev - mu) ** 2).sum(-1) / (2 * sigma ** 2)
```

**Difficulty 1: rewriting `advantage`.** Draw $K\ge2$ samples for the same prompt, and use their mean reward as the baseline and the standard deviation of their rewards as the scale:

$$
A^{(i)}=\frac{r^{(i)}-\bar r}{\operatorname{std}(r)},\qquad \bar r=\frac1K\sum_{j=1}^K r^{(j)},\qquad \operatorname{std}(r)=\sqrt{\frac1K\sum_{j=1}^K(r^{(j)}-\bar r)^2},\tag{15}
$$

with a small constant added to the denominator to avoid division by zero. This `advantage` ignores $x_{t_k}$ and $t_k$: all steps of trajectory $i$ share $A^{(i)}$, and no value network is needed.

**Difficulty 2: rewriting `log_prob_step`.** Flow-GRPO reuses (13): its trained steps are again Gaussian transitions (2) whose mean is affine in the velocity, $\mu_{t_{k-1}}(x_{t_k},v_\theta)=\alpha_{t_k,t_{k-1}}x_{t_k}-\beta_{t_k,t_{k-1}}v_\theta(x_{t_k})$. What differs is where the transitions come from. ODE steps have no transition density (Section 2.2, Remark 2), so Flow-GRPO samples with an SDE that, with the exact velocity and in continuous time, has the same marginal distribution as the ODE at every time, and discretizes it with the Euler–Maruyama method. The drift of this SDE contains the score, which the conversion of the introduction turns into the velocity (Appendix B). For $0<t_k<1$ and Flow-GRPO's noise-level hyperparameter $\eta_{\rm F}>0$, `sde_coeffs` returns the resulting coefficients, and (13) becomes the parameter score of one SDE step:

$$
\begin{aligned}
\mu_{t_{k-1}}(x_{t_k},v_\theta)&=\Big(1-\frac{\eta_{\rm F}^2\,\Delta t}{2(1-t_k)}\Big)x_{t_k}-\Big(1+\frac{\eta_{\rm F}^2}{2}\Big)\Delta t\;v_\theta(x_{t_k}),\qquad \sigma_{t_k}^2=\frac{\eta_{\rm F}^2\,t_k\,\Delta t}{1-t_k},\\
\phi_{t_k}&=-\frac{(2+\eta_{\rm F}^2)(1-t_k)}{2\,\eta_{\rm F}^2\,t_k}\,\Big(\frac{\partial v_\theta(x_{t_k})}{\partial\theta}\Big)^{\!\top}\big(x_{t_{k-1}}-\mu_{t_{k-1}}(x_{t_k},v_\theta)\big).
\end{aligned}\tag{16}
$$

(At $t_k=1$ this noise schedule is singular, so a discrete sampler uses a finite rule for its first step or starts at an interior time; Appendix B.) The trajectories must be sampled with these SDE steps, so that each stored $x_{t_{k-1}}$ is a draw from the transition that `log_prob_step` evaluates.

With (15) and (16), Flow-GRPO's loss has the same shape as DPOK's (14), with the group-standardized advantage in place of the value baseline and the SDE transition in place of the DDIM one; every step is stochastic, so the sum runs over all of them:

$$
L_{\text{Flow-GRPO}}(\theta)=-\frac1K\sum_{i=1}^K\sum_{k=1}^T\operatorname{sg}\big(A^{(i)}\big)\log p_\theta\big(x^{(i)}_{t_{k-1}}\mid x^{(i)}_{t_k}\big),\qquad A^{(i)}=\frac{r^{(i)}-\bar r}{\operatorname{std}(r)},\tag{17}
$$

where $\log p_\theta(x_{t_{k-1}}\mid x_{t_k})=-\|x_{t_{k-1}}-\alpha_{t_k,t_{k-1}}x_{t_k}+\beta_{t_k,t_{k-1}}v_\theta(x_{t_k})\|^2/(2\sigma_{t_k}^2)+\text{const}$ with the coefficients of (16), and the first step is handled by the finite rule noted above. Its negative gradient is the estimate $\hat g$ of Section 2.2 with the advantages (15), $\hat g=\frac1K\sum_{i=1}^K A^{(i)}\phi^{(i)}=\frac1K\sum_{i=1}^K\sum_{k=1}^T A^{(i)}\phi^{(i)}_{t_k}$, because the same $A^{(i)}$ multiplies every step of trajectory $i$.

![**Flow-GRPO · Algorithm 4.** C scores $0.40$, below the group mean of $0.55$. Dividing the difference by the population standard deviation plus $10^{-6}$ gives $-0.557$. At $t=0.5$, C’s mean moves away from its sample at $s=0.25$. *Dynamics* recomputes the advantages after each independent update with fixed noise and downstream offsets. At step 17 all four rewards reach zero. The points stay there through step 100.](materials/flow_flowgrpo.mp4)

![**Training.** Flow-GRPO on the staircase reward, with the KL weight tuned to $\lambda=0.086$, so that the run settles at KL $1.03$, the same budget as the other three. The advantage is standardized inside each group of $K=8$, so a group whose rewards all land on the same step of the staircase contributes nothing.](materials/toy_flowgrpo_train.gif)

<details>
<summary><b>Tips for @fig:toy_flowgrpo_train</b> (click to expand)</summary>

Left: the samples of the policy every ten iterations, over the reward landscape, with the data in grey. Right: the reward and the KL to the base model, drawn up to the iteration on the left.

</details>

![**Sampling.** One rollout of the model the run above produced: the $T=16$ Euler steps carrying Gaussian noise at $t_T=1$ down to samples at $t_0=0$. Compare it with the base model's rollout in the introduction: the mass that used to spread over both arcs now collects on the high bump.](materials/toy_flowgrpo_sample.gif)

Reusing a batch raises the same problem as in Section 2.3, Remark 2, and Flow-GRPO applies the same transformation to each step's log-density, with the one-sided clip of proximal policy optimization (PPO) [[5]](https://arxiv.org/abs/1707.06347) instead of a two-sided one; the box below gives the loss.

<details>
<summary><b>Remark (limitations)</b> (click to expand)</summary>

1. **The group statistics include the sample itself.** Both $\bar r$ and $\operatorname{std}(r)$ use $r^{(i)}$, so the sufficient condition of Section 1.2 does not hold, and the two violations have different effects.

   The mean only rescales the gradient: for $j\ne i$, $r^{(j)}$ is independent of $\phi^{(i)}$, so $\mathbb E[r^{(j)}\phi^{(i)}]=\mathbb E[r^{(j)}]\,\mathbb E[\phi^{(i)}]=0$ and $\mathbb E[(r^{(i)}-\bar r)\phi^{(i)}]=\big(1-\tfrac1K\big)\mathbb E[r^{(i)}\phi^{(i)}]=\tfrac{K-1}{K}\nabla_\theta R$. The standard deviation can change the direction: $\mathbb E[A^{(i)}\phi^{(i)}]$ does not factor as $\mathbb E[1/\operatorname{std}(r)]\cdot\mathbb E[(r^{(i)}-\bar r)\phi^{(i)}]$, and the extra covariance term need not be parallel to $\nabla_\theta R$.

   The box below gives an example of this change of direction. It also shows that leave-one-out (LOO) statistics [[6]](https://aclanthology.org/2024.acl-long.662/) remove the first effect exactly, and preserve the expected direction within each prompt for all $K\ge2$, with a nondegenerate scale for $K\ge3$. With several prompts they still reweight the prompts, so LOO mitigates the problem rather than solving it.
2. The trained steps must be sampled with the SDE. An ODE step cannot be handled by setting the noise to zero in (16).
3. The [released SDE scheduler](https://github.com/yifan123/flow_grpo/blob/main/flow_grpo/diffusers_patch/sd3_sde_with_logprob.py#L47-L89) also averages over coordinates, with the same effect as in Section 2.3, Remark 4.

</details>

<details>
<summary><b>Reusing a batch: PPO's one-sided clip</b> (click to expand)</summary>

With the ratio $\rho^{(i)}_{t_k}=\exp(u^{(i)}_{t_k})$ of Section 2.3, Flow-GRPO replaces DPOK's two-sided clip by PPO's clipped objective:

$$
-\frac1K\sum_{i=1}^K\sum_k\min\!\Big(\rho^{(i)}_{t_k}\operatorname{sg}(A^{(i)}),\ \operatorname{clip}\big(\rho^{(i)}_{t_k},\,1-\delta,\,1+\delta\big)\operatorname{sg}(A^{(i)})\Big).
$$

At sampling time $\rho^{(i)}_{t_k}=1$ and its negative gradient is that of (17). Away from it, the gradient of a term is removed in only two cases: $A^{(i)}>0$ with $\rho^{(i)}_{t_k}>1+\delta$, or $A^{(i)}<0$ with $\rho^{(i)}_{t_k}<1-\delta$. Taking the minimum therefore clips only the side that has already moved too far in the favorable direction and keeps the gradient that pulls $\rho^{(i)}_{t_k}$ back into the interval, which the two-sided clip of Section 2.3 removes as well. In code:

```python
# logp_old and delta as in Section 2.3; A = advantage(r, x_t, t) is fixed across steps
A_old = advantage(r, None, None).detach()
loss = 0
for x_t, t, x_prev, logp_old in traj.steps:
    ratio = torch.exp(log_prob_step(model, sched, x_t, t, x_prev) - logp_old)   # ρ = exp(u)
    loss = loss - torch.min(ratio * A_old, ratio.clamp(1 - delta, 1 + delta) * A_old).mean()
loss.backward()
```

</details>

<details>
<summary><b>Example and LOO statistics</b> (click to expand)</summary>

This box expands Remark 1 of Section 2.4.

**Example.** Three outcomes $j=1,2,3$ have probabilities $\operatorname{softmax}(\theta)$ with $\theta\in\mathbb R^3$, currently $\theta=0$, and rewards $r(1)=0$, $r(2)=1$ and $r(3)=3$. The parameter score of outcome $j$ is $e_j-\frac13\mathbf 1$, where $e_j$ is the $j$-th standard basis vector and $\mathbf 1$ the all-ones vector, so the true gradient is $\nabla_\theta R=\sum_j\frac13r(j)\big(e_j-\frac13\mathbf 1\big)=(-4,-1,5)/9$. Take $K=2$ and average the estimate (9), with the advantages (15), over the nine equally likely ordered pairs of outcomes.

With the group mean alone, the average is $(-4,-1,5)/18$, the true direction at half the length, which is the factor $\frac{K-1}{K}$ of Remark 1. With the full standardization, letting its small constant tend to zero (with $\operatorname{sign}(0)=0$), $A^{(1)}=\operatorname{sign}(r^{(1)}-r^{(2)})$ and $A^{(2)}=-A^{(1)}$, and the average is $(-2,0,2)/9$, which is not parallel to the true gradient. The outcome with reward 1 lies below the mean reward $4/3$, so the true gradient lowers its probability, whereas after standardization the expected update leaves its logit unchanged.

**Leave-one-out statistics.** For sample $i$, the baseline and the scale are computed from the other $K-1$ rewards only. The held-out mean is the leave-one-out baseline of [[6]](https://aclanthology.org/2024.acl-long.662/), and the held-out standard deviation is the analogous scale:

$$
b^{(-i)}=\frac{1}{K-1}\sum_{j\ne i}r^{(j)},\qquad c^{(-i)}=\sqrt{\frac{1}{K-1}\sum_{j\ne i}(r^{(j)}-b^{(-i)})^2},
$$

with a small positive constant added to $c^{(-i)}$ (which we keep implicit in the expectation below, so $1/c^{(-i)}$ is always finite). The $K$ trajectories are independent, so conditioning on the other $K-1$ trajectories fixes $b^{(-i)}$ and $c^{(-i)}$ and leaves the distribution of the trajectory $x^{(i)}_{t_0:t_T}$ unchanged. By (11), and by (6) applied to the trajectory density, $\mathbb E[r^{(i)}\phi^{(i)}\mid\text{others}]=\nabla_\theta R$ and $\mathbb E[\phi^{(i)}\mid\text{others}]=0$. Hence

$$
\mathbb E\big[(r^{(i)}-b^{(-i)})\,\phi^{(i)}\big]=\nabla_\theta R,\qquad \mathbb E\Big[\frac{r^{(i)}-b^{(-i)}}{c^{(-i)}}\,\phi^{(i)}\Big]=\mathbb E\Big[\frac{1}{c^{(-i)}}\Big]\nabla_\theta R.
$$

- **Baseline.** $b^{(-i)}$ is unbiased. Since $r^{(i)}-b^{(-i)}=\frac{K}{K-1}(r^{(i)}-\bar r)$, the LOO advantage differs from the centered advantage only by a constant factor, which is why the group mean only rescales the gradient.
- **Scale.** $c^{(-i)}$ preserves the direction within a prompt, but its factor $\mathbb E[1/c^{(-i)}]$ depends on the prompt. With several prompts, the average update weights the gradient of each prompt by this factor, so prompts whose held-out standard deviation is often small get larger weights. Keeping the full-group $\operatorname{std}(r)$ with the LOO baseline only rescales the update and keeps the covariance term.
- **The example with LOO.** With $K=2$, the LOO baseline gives $A^{(1)}=r^{(1)}-r^{(2)}$ and $A^{(2)}=r^{(2)}-r^{(1)}$, and the same average is $(-4,-1,5)/9$, exactly the true gradient. Dividing additionally by the LOO scale changes only the length of the update, because $c^{(-i)}$ is degenerate at $K=2$ (next item).
- **Limitation.** At $K=2$, $c^{(-i)}$ is computed from a single reward and is always zero, so only the small constant remains. Dividing by it keeps the expected direction and only multiplies the update by the reciprocal of that constant, an arbitrarily large factor; at $K=2$ the LOO scale carries no information about the rewards and should not be used.
</details>

---

## 3. Group-wise updates

This chapter estimates the gradient (7) without giving each sample its own parameter score. Section 3.1 keeps the expectation in (7) and expands the parameter score of an explicit Gaussian model, obtaining a two-step computation graph that matches Chapter 2's sample-wise update in that model. Section 3.2 explains the two difficulties of moving this procedure to a diffusion model, and Sections 3.3 and 3.4 show how ART and FDFO implement them. Both methods combine the samples of a prompt into one direction in the sense of the introduction, which is why they are group-wise.

### 3.1 Keeping the expectation: expanding the parameter score of an explicit Gaussian

Recall (7), the gradient before any sample is drawn:

$$
\nabla_\theta R(\theta)=\mathbb E_{x\sim p_\theta}\big[(r(x)-b)\,\phi_\theta(x)\big].
$$

Section 2.1 replaced this expectation by a sample average right away, so every sample kept its own parameter score. Here we keep the expectation and first expand the parameter score with an explicit model for $p_\theta$, chosen so that it separates into a matrix shared by all samples times a vector that depends on the sample. The simplest such model is a Gaussian location family: $x\sim\mathcal N(\mu_0(\theta),\Sigma)$ with $\Sigma\in\mathbb R^{D\times D}$ symmetric positive definite, known and independent of $\theta$, and $\mathbb E\big[|r(x)|(1+\|x\|)\big]<\infty$. Its mean is written $\mu_0(\theta)$ because it predicts the same thing as the clean-sample prediction of (1) with no state to condition on: the marginal mean $\mathbb E[x_0]$, which for a diffusion model is $\mu_0(x_1,v_\theta)$, since $x_1=\varepsilon$ is independent of $x_0$. Then

$$
\log p_\theta(x)=-\tfrac12(x-\mu_0(\theta))^\top\Sigma^{-1}(x-\mu_0(\theta))+\text{const},\qquad \phi_\theta(x)=\Big(\frac{\partial\mu_0(\theta)}{\partial\theta}\Big)^{\!\top}\Sigma^{-1}(x-\mu_0(\theta)),\tag{18}
$$

and the sample enters only through the residual $x-\mu_0(\theta)$.

Substituting (18) into (7), the shared matrix moves outside the expectation. Since $\mu_0(\theta)=\mathbb E[x]$, the residual has mean zero, $\mathbb E[x-\mu_0(\theta)]=0$, which both removes the $b$ term and makes centering $r$ free: for every constant $b$ the remaining expectation is the vector of covariances between each coordinate of $x$ and the reward, $\operatorname{Cov}(x,r)=\mathbb E\big[(x-\mu_0(\theta))(r-\mathbb E[r])\big]\in\mathbb R^D$. Hence

$$
\begin{aligned}
\nabla_\theta R&=\Big(\frac{\partial\mu_0(\theta)}{\partial\theta}\Big)^{\!\top}\Sigma^{-1}\,\mathbb E\big[(r-b)(x-\mu_0(\theta))\big]\\
&=\Big(\frac{\partial\mu_0(\theta)}{\partial\theta}\Big)^{\!\top}\Sigma^{-1}\operatorname{Cov}(x,r)=\Big(\frac{\partial\mu_0(\theta)}{\partial\theta}\Big)^{\!\top} d,
\end{aligned}\tag{19}
$$

where $d=\Sigma^{-1}\operatorname{Cov}(x,r)$. Equation (19) composes three maps, read from right to left. First, $\operatorname{Cov}(x,r)$ points in sample space from lower-reward samples toward higher-reward ones. Then $\Sigma^{-1}$ turns it into the **output-space direction** $d$, which by $\nabla_\mu\log\mathcal N(x;\mu,\Sigma)=\Sigma^{-1}(x-\mu)$ is exactly the gradient of the expected reward with respect to the mean. Finally the transposed Jacobian maps $d$ into parameter space. (Because the model output $\mu_0(\theta)$ lies in $\mathbb R^D$, sample space and output space coincide here.)

The computation graph follows the same order: estimate $\operatorname{Cov}(x,r)$ from a group of samples, multiply it by $\Sigma^{-1}$ to obtain an estimate $\hat d\in\mathbb R^D$ of $d$, and backpropagate it once through the output. Write $\langle z_1,z_2\rangle=z_1^\top z_2$ for the Euclidean inner product. Treating $\hat d$ as a constant for autodiff, the loss $-\langle\mu_0(\theta),\operatorname{sg}(\hat d)\rangle$ has negative gradient $\Big(\frac{\partial\mu_0(\theta)}{\partial\theta}\Big)^{\!\top}\hat d$, which is (19) with $d$ replaced by $\hat d$.

The update is group-wise because no per-sample parameter score remains. The samples are combined into one direction before any quantity depending on $\theta$ is evaluated, so the whole group costs a single backward pass instead of one log-density term per sample. In the notation of Section 2.3 with target time $s=0$, the sampled states are the endpoints $x^{(i)}_0=x^{(i)}$, all samples share the predicted state $\mu_0(\theta)$ and its Jacobian, and $\Sigma^{-1}$ takes the place of the factor $1/\sigma_{t_k}^2$.

**Algorithm 5.** The group-wise update (19) for the Gaussian location model, with `covariance` and `output` left open.

```python
# Inputs: model (its output μ_0(θ) for the fixed prompt), group size K, Sigma (Σ, symmetric positive definite);
# sample_gaussian(K, Sigma) draws K zero-mean N(0, Σ) vectors of shape (K, D), and reward is given.

def covariance(x, r):                      # open step 1: estimate Cov(x, r) from the group (Section 3.2)
    ...

def output(model):                         # open step 2: the output that receives the direction (Section 3.2)
    return model.mean()                    # μ_0(θ), with Jacobian ∂μ_0(θ)/∂θ

with torch.no_grad():
    x = output(model) + sample_gaussian(K, Sigma)            # x^(i) ~ N(sg(μ_0(θ)), Σ)
    r = reward(x)
    d_hat = torch.linalg.solve(Sigma, covariance(x, r))      # estimate d̂ of d = Σ^{-1} Cov(x, r)

loss = -(output(model) * d_hat).sum()      # -∇_θ loss = (∂μ_0(θ)/∂θ)^⊤ d̂, (19) with d replaced by d̂
loss.backward()
```

<details>
<summary><b>Tips for Algorithm 5</b> (click to expand)</summary>

Compared with Algorithm 1, $\log p$ is no longer needed, and the reward still enters only through its values. Each group needs one vector–Jacobian product through the shared output, and $\frac{\partial\mu_0(\theta)}{\partial\theta}$ is never formed explicitly, because backpropagation computes $\Big(\frac{\partial\mu_0(\theta)}{\partial\theta}\Big)^{\!\top}\hat d$ directly.

</details>

To run this graph on a finite group of $K\ge2$ independent samples $x^{(i)}\sim\mathcal N(\operatorname{sg}(\mu_0(\theta)),\Sigma)$, we need an estimate of $\operatorname{Cov}(x,r)$ for `covariance`. Since $b$ dropped out of (19), no separate baseline is needed. The standard unbiased sample covariance suffices, centering both samples and rewards by their group means $\bar x=\frac1K\sum_ix^{(i)}$ and $\bar r$:

$$
\hat C=\frac{1}{K-1}\sum_{i=1}^K(r^{(i)}-\bar r)(x^{(i)}-\bar x),\qquad \mathbb E[\hat C]=\operatorname{Cov}(x,r),\tag{20}
$$

giving the unbiased direction estimate $\hat d=\Sigma^{-1}\hat C$ (the divisor $K-1$ compensates exactly for centering by group means that include the sample itself). In code, `covariance` computes (20) directly.

**Algorithm 6.** The group covariance estimate $\hat C$ of (20), the first open step of Algorithm 5.

```python
def covariance(x, r):                      # Ĉ of (20), for K >= 2
    K = len(r)
    return ((r - r.mean())[:, None] * (x - x.mean(0))).sum(0) / (K - 1)
```

**Remark (equivalence and scaling).**

1. **Equivalence to Chapter 2.** Under the Gaussian location model (18), for any advantages that sum to zero, Chapter 2's sample-wise loss (10) equals the group-wise loss $-\big\langle\mu_0(\theta),\operatorname{sg}\big(\Sigma^{-1}\frac1K\sum_i A^{(i)}(x^{(i)}-\bar x)\big)\big\rangle$ up to a constant, for every $\theta$ and every realized group, even at $K=2$. In particular, for the centered advantages $A^{(i)}=r^{(i)}-\bar r$, this loss is $\frac{K-1}{K}$ times $-\langle\mu_0(\theta),\operatorname{sg}(\hat d)\rangle$, matching the factor of Section 2.4, Remark 1. See the box below for the derivation.
2. **Scaling by $\Sigma$.** If $\Sigma=\sigma^2I_D$ ($\sigma>0$), then $\Sigma^{-1}\hat C=\hat C/\sigma^2$ points in the same direction as $\hat C$. A diagonal $\Sigma$ rescales coordinates by different amounts, and a general $\Sigma$ also mixes them.
3. **Standardized advantages.** With the standardized advantages (15), the group-wise direction in Remark 1 becomes $\frac{K-1}{Kc}\Sigma^{-1}\hat C$, where $c$ is the group-dependent denominator of (15) including its small constant. Dividing by $c$ does not change the direction within a realized group, though because $c$ depends on the group it can still alter the expected direction across groups (Section 2.4, Remark 1).

<details>
<summary><b>Derivation: equivalence of the sample-wise and group-wise losses under (18)</b> (click to expand)</summary>

Take any advantages that sum to zero, $\sum_{i=1}^K A^{(i)}=0$ (for example the centered advantages $A^{(i)}=r^{(i)}-\bar r$). Expand the quadratic form in (18) and substitute into Chapter 2's sample-wise loss (10). The term $x^{(i)\top}\Sigma^{-1}x^{(i)}$ does not depend on $\theta$. The term $\mu_0(\theta)^\top\Sigma^{-1}\mu_0(\theta)$ has coefficient $\sum_iA^{(i)}=0$. In the remaining cross term the samples can be centered by $\bar x$ for the same reason. What remains is

$$
-\frac1K\sum_{i=1}^K\operatorname{sg}(A^{(i)})\log p_\theta(x^{(i)})=\text{const}-\Big\langle\mu_0(\theta),\,\operatorname{sg}\Big(\Sigma^{-1}\,\frac1K\sum_{i=1}^KA^{(i)}\big(x^{(i)}-\bar x\big)\Big)\Big\rangle,
$$

for every $\theta$, not only at sampling time; up to the constant, the right-hand side is the loss of the graph above. So the sample-wise update, which carries one log-density term per sample, equals averaging the individual directions $d^{(i)}$ of Section 2.3 in output space, multiplying by $\Sigma^{-1}$, and backpropagating once through $\mu_0(\theta)$. With centered advantages $A^{(i)}=r^{(i)}-\bar r$, the direction inside the inner product is $\frac{K-1}{K}\Sigma^{-1}\hat C=\frac{K-1}{K}\hat d$, so the sample-wise update is $\frac{K-1}{K}$ times $\Big(\frac{\partial\mu_0(\theta)}{\partial\theta}\Big)^{\!\top}\hat d$, matching Section 2.4, Remark 1. This is an exact identity for every realized group, not an approximation, and it holds even for $K=2$.

</details>

### 3.2 The two difficulties of group-wise updates for diffusion models

Section 3.1 gives a two-step procedure: compute one output-space direction $\hat d$ from a group of samples (`covariance`, together with $\Sigma^{-1}$ in the Gaussian model), then apply it to a model output (`output`). Moving this procedure from the Gaussian prototype to a diffusion model leaves two difficulties.

#### Difficulty 1: estimating and scaling the direction

Recall (19): the output-space direction is $d=\Sigma^{-1}\operatorname{Cov}(x,r)$. In a diffusion model we do not have $\Sigma^{-1}$, and we only observe a finite group of generated samples per prompt. The raw sample covariance $\hat C$ of (20) cannot be used as it stands, because it multiplies reward differences by sample differences. An open-ended prompt therefore produces a vector orders of magnitude larger than a narrow one, and rescaling the reward model rescales $\hat C$ with it. Practical methods must therefore decide how to construct the group and how to normalize $\hat C$ into a usable direction $\hat d$, omitting $\Sigma^{-1}$. That omission, together with the failure of the Gaussian location model, leaves theoretical gaps, summarized at the end of Section 3.4 and analyzed in Appendix F.

#### Difficulty 2: the output that receives the direction

In the Gaussian location model (19), $\nabla_\theta R=\big(\partial\mu_0(\theta)/\partial\theta\big)^\top d$, where $\mu_0(\theta)=\mathbb E[x_0]$ is the marginal mean of the generated sample (given the prompt). Once Difficulty 1 supplies an estimated output-space direction $\hat d\in\mathbb R^D$, it remains to find an output standing in for $\mu_0(\theta)=\mathbb E[x_0]$ and to backpropagate $\hat d$ through it. A diffusion model does not output $\mathbb E[x_0]$ in one forward pass. Its sample $x_0$ is the endpoint of $T$ chained steps, and differentiating through the sampler is the cost implicit-reward methods avoid (Section 1.1).

Sections 3.3 and 3.4 show how ART and FDFO resolve both difficulties by rewriting `covariance` (Difficulty 1) and `output` (Difficulty 2).

### 3.3 Example 3: DiffusionART

DiffusionART [[7]](https://arxiv.org/abs/2610.12572v1) estimates the output-space direction directly from all $K\ge 2$ independent samples of the prompt.

**Difficulty 1: rewriting `covariance`.** ART computes the covariance of the whole group and normalizes it by its [root mean square (RMS)](https://github.com/vanzll/DiffusionART/blob/3a04447ca36a5a5c2809f657c102776b6609abec/src/visual_rl/algorithms/covariance.py#L108):

$$
\bar C=\frac1K\sum_{j=1}^K(r^{(j)}-\bar r)(x^{(j)}-\bar x),\qquad G=\frac{\bar C}{\operatorname{RMS}(\bar C)},\qquad \operatorname{RMS}(z)=\frac{\|z\|}{\sqrt D},\tag{21}
$$

and sets $G=0$ when $\bar C=0$. The overbar marks a group average over the $K$ samples, as in $\bar r$ and $\bar x$, so $\bar C=\frac{K-1}{K}\hat C$ with the unbiased estimate (20); after normalization it no longer matters whether the covariance is divided by $K$ or by $K-1$. ART uses this direction without $\Sigma^{-1}$, which corresponds to $\Sigma=\sigma^2I_D$ (Section 3.1, Remark 2).

Using all $K$ independent samples estimates the full $\operatorname{Cov}(x,r)$ with lower variance than using two samples. Whenever $\bar C\ne 0$, the RMS normalization gives every prompt a direction of the same size, so the step size depends neither on the reward scale nor on the spread of the samples (analogous to how (15) removes the reward scale for Flow-GRPO).

**Difficulty 2: rewriting `output` and the loss.** To obtain $\mu_0(\theta)=\mathbb E[x_0]$ without differentiating through the sampler, rewrite it using the law of total expectation. The average runs over all grid times $t_k$ ($k=1,\dots,T$), so that every time is trained, rather than over $t_k=1$ alone, where $x_1$ is pure noise and the denoising steps at $t_k<1$ would stay untouched:

$$
\mu_0(\theta)=\mathbb E[x_0]=\frac1T\sum_{k=1}^T\mathbb E_{x_{t_k}}\!\big[\mathbb E[x_0\mid x_{t_k}]\big].
$$

Both layers are available:

- **Inner expectation $\mathbb E[x_0\mid x_{t_k}]$.** One network evaluation gives the clean-sample prediction $\mu_0(x_{t_k},v_\theta)=x_{t_k}-t_k\,v_\theta(x_{t_k})$ of (1), with Jacobian $\frac{\partial\mu_0(x_{t_k},v_\theta)}{\partial\theta}=-t_k\,\frac{\partial v_\theta(x_{t_k})}{\partial\theta}$ by (4).
- **Outer expectation over $x_{t_k}$.** Reuse the $K$ trajectories already sampled to generate $x^{(1)},\dots,x^{(K)}$ and score them, which gives the states $x^{(i)}_{t_k}$ at every step at no extra sampling cost. Since no transition density is needed, ART's trajectories can be deterministic ODE trajectories (relying on the ODE marginals approximating the noising marginals $p_{\theta,t_k}$).

Replacing the outer expectation by this sample average splits $\mu_0(\theta)$ and the linear loss $-\langle\mu_0(\theta),\operatorname{sg}(\hat d)\rangle$ of Section 3.1 into a double sum over time steps and trajectories,

$$
\mu_0(\theta)\approx\frac{1}{TK}\sum_{k=1}^T\sum_{i=1}^K\mu_0\big(x^{(i)}_{t_k},v_\theta\big),\qquad
-\big\langle\mu_0(\theta),\,\operatorname{sg}(\hat d)\big\rangle\approx-\frac{1}{TK}\sum_{k=1}^T\sum_{i=1}^K\Big\langle\mu_0\big(x^{(i)}_{t_k},v_\theta\big),\,\operatorname{sg}(\hat d)\Big\rangle,
$$

differentiated with the stored states $x^{(i)}_{t_k}$ held fixed. Setting $\hat d=G$ and scaling by $2/D$ (matching the coordinate-averaged mean-squared-error factor in Appendix D) gives ART's group-wise loss, a linear inner product averaged over samples and steps:

$$
L_{\text{ART}}(\theta)=-\frac1K\sum_{i=1}^K\frac1T\sum_{k=1}^T\frac{2}{D}\Big\langle\mu_0\big(x^{(i)}_{t_k},v_\theta\big),\,\operatorname{sg}(G)\Big\rangle,\qquad G=\frac{\bar C}{\operatorname{RMS}(\bar C)},\tag{22}
$$

which has the same shape as (14) and (17): one scalar per sample times a quantity carrying $\theta$, summed over samples and steps. The group direction $G$ of (21) takes the place of the advantage, and the clean-sample prediction takes the place of the log-density. Its negative gradient at one state is

$$
-\nabla_\theta\bigg(-\frac{2}{D}\Big\langle\mu_0\big(x^{(i)}_{t_k},v_\theta\big),\,\operatorname{sg}(G)\Big\rangle\bigg)=\frac{2}{D}\,\Big(\frac{\partial\mu_0(x^{(i)}_{t_k},v_\theta)}{\partial\theta}\Big)^{\!\top}G,
$$

costing one network evaluation per state as in Chapter 2.

**Remark (approximation).** Holding the stored states $x^{(i)}_{t_k}$ fixed omits how $\theta$ changes the distribution of the visited states, the same approximation as in Section 2.3, Remark 3; at $t_k=1$ that term vanishes because $x_1$ is pure noise. It also gives each state its own Jacobian, rather than one shared $\partial\mu_0(\theta)/\partial\theta$, so the exact equivalence with sample-wise updates of Section 3.1, Remark 1 no longer holds automatically (Section 4.2).

<details>
<summary><b>Details: exact derivative of the total-expectation mean</b> (click to expand)</summary>

Assuming $\mu_0(x_t,v_\theta)=\mathbb E_{p_\theta}[x_0\mid x_t]$ in a neighborhood of $\theta$, writing the outer expectation as an integral over the $\theta$-dependent marginal density $p_{\theta,t_k}$ of $x_{t_k}$ and applying the product rule gives

$$
\frac{\partial\mu_0(\theta)}{\partial\theta}=\frac1T\sum_{k=1}^T\mathbb E_{x_{t_k}}\!\left[\frac{\partial\mu_0(x_{t_k},v_\theta)}{\partial\theta}\right]+\frac1T\sum_{k=1}^T\mathbb E_{x_{t_k}}\!\left[\mu_0(x_{t_k},v_\theta)\big(\nabla_\theta\log p_{\theta,t_k}(x_{t_k})\big)^\top\right].
$$

Differentiating with $x^{(i)}_{t_k}$ held fixed keeps only the first term and drops the second. At $t_T=1$, $p_{\theta,1}=\mathcal N(0,I_D)$ does not depend on $\theta$, so $\nabla_\theta\log p_{\theta,1}=0$ and the second term vanishes identically; in the limit $t\to 0$, $\partial\mu_0(x_t,v_\theta)/\partial\theta=-t\,\partial v_\theta(x_t)/\partial\theta\to 0$, so the derivative moves into the second term.

</details>

**Algorithm 7.** ART's group-wise update, putting Difficulties 1 and 2 together.

```python
# Difficulty 1: the whole group (K >= 2), with RMS normalization
def covariance(x, r):                      # x, r: endpoints and rewards of the K samples of one prompt
    C = ((r - r.mean())[:, None] * (x - x.mean(0))).mean(0)   # C̄ of (21)
    rms = (C ** 2).mean() ** 0.5
    return C / rms if rms > 0 else torch.zeros_like(C)       # G of (21)

# Difficulty 2: clean-sample prediction at every stored state and batch-averaged loss (22)
def output(model, x_t, t):
    return x_t - t * model.velocity(x_t, t)                  # μ_0(x_t, v_θ) of (1)

def art_loss(model, x_t, t, G):            # batch mean of (22); regression form & mask in Appendix D
    D = x_t.shape[-1]
    return -(2 / D) * (output(model, x_t, t) * G.detach()).sum(-1).mean()
```

![**ART · Algorithm 7.** Center the four endpoints and rewards, then normalize their covariance by its RMS. At $t=0.5$, all four clean predictions ($s=0$) move along the same vector $G$. *Dynamics* recomputes $G$ at every step. The group keeps its shape and oscillates through step 100 because normalization keeps each step about $0.0283$ units long.](materials/flow_art.mp4)

![**Training.** ART on the staircase reward, with the KL weight tuned to $\lambda=0.25$, so that the run settles at KL $0.99$, the same budget as the other three. One group direction $G$ is computed per prompt and applied at every stored state of every trajectory, which is the $W=U$ row of Table 3.](materials/toy_art_train.gif)

<details>
<summary><b>Tips for @fig:toy_art_train</b> (click to expand)</summary>

Left: the samples of the policy every ten iterations, over the reward landscape, with the data in grey. Right: the reward and the KL to the base model, drawn up to the iteration on the left.

</details>

![**Sampling.** One rollout of the model the run above produced: the $T=16$ Euler steps carrying Gaussian noise at $t_T=1$ down to samples at $t_0=0$. Compare it with the base model's rollout in the introduction: the mass that used to spread over both arcs now collects on the high bump.](materials/toy_art_sample.gif)

<details>
<summary><b>Remark (limitations)</b> (click to expand)</summary>

1. RMS normalization discards the magnitude of $\bar C$: whenever the covariance is nonzero, every prompt receives an output-space direction with the same RMS. A prompt whose reward differences are small, and may consist only of reward noise, receives an update of the same magnitude as a prompt with large reward differences.
2. The same $G$ is applied at the states of all $K$ trajectories and all times, and the Jacobians at these states generally differ (Section 4.2).
3. After dividing by the random $\operatorname{RMS}(\bar C)$, unbiasedness $\mathbb E[\hat C]=\operatorname{Cov}(x,r)$ no longer carries over to $G$ (not even in direction).

</details>

### 3.4 Example 4: FDFO

Where ART uses all $K$ independent samples of a prompt, FDFO [[8]](https://arxiv.org/abs/2603.12893v2) uses a single correlated pair, $K=2$. Instead of rolling out two independent samples from initial noise $x_1$, it rolls out both from the [same intermediate state](https://github.com/NVlabs/finite-difference-flow-optimization/blob/740e22f5746c31a0897fbd0a0f160c072685f05c/fdfo/sampling.py#L41-L81) $x_{t_{\rm br}}$, obtained by running an ODE solver under the current model up to a branching time $t_{\rm br}\in(0,1)$. After that state, each branch receives independent noise. We call the two resulting trajectories branches, and write $\Delta x=x^{(+)}-x^{(-)}$ for the difference of their endpoints and $\Delta r=r^{(+)}-r^{(-)}$ for the difference of their rewards.

**Difficulty 1: rewriting `covariance`.** With $K=2$, the centered deviations are $\pm\frac12\Delta r$ and $\pm\frac12\Delta x$, so (20) reduces to $\hat C=\frac12\Delta r\,\Delta x$. Let $(x,r)$ denote an endpoint and reward drawn from this branched sampler (with finite mixed moments). Because the two branches start from the same $x_{t_{\rm br}}$ and are conditionally independent and identically distributed (i.i.d.) given $x_{t_{\rm br}}$, expanding the product gives $\frac12\mathbb E[\Delta r\,\Delta x\mid x_{t_{\rm br}}]=\operatorname{Cov}(x,r\mid x_{t_{\rm br}})$. By the law of total covariance,

$$
\operatorname{Cov}(x,r)=\mathbb E\big[\operatorname{Cov}(x,r\mid x_{t_{\rm br}})\big]+\operatorname{Cov}\big(\mathbb E[x\mid x_{t_{\rm br}}],\ \mathbb E[r\mid x_{t_{\rm br}}]\big),
$$

so averaging $\frac12\Delta r\,\Delta x$ across branching states estimates only the first term, the expected covariance conditional on $x_{t_{\rm br}}$. FDFO then divides by the mean squared coordinate difference, with a small constant that avoids division by zero:

$$
H=\frac{\Delta r\,\Delta x}{Z},\qquad Z=\frac{\|\Delta x\|^2}{D}+4\times10^{-6}.\tag{23}
$$

Since $\hat C=\frac12\Delta r\,\Delta x$, this is $H=2\hat C/Z$. As in ART, there is no $\Sigma^{-1}$ (Section 3.1, Remark 2).

**Remark (connection to finite-difference gradient estimation).** Suppose $r$ is locally smooth, the two branches stay close, and their difference is isotropic. The normalized pair product $H$ in (23) is then a finite-difference estimate of the reward gradient $\nabla_xr$ in sample space, computed from reward values alone. This relates FDFO's group-wise update to zeroth-order finite-difference optimization, which gives the method its name.

<details>
<summary><b>Derivation: finite-difference interpretation of H</b> (click to expand)</summary>

When $r$ is differentiable around the pair midpoint with nearly constant gradient $\nabla_xr$, the two branches end close to each other ($\Delta x\ne 0$), and $\|\Delta x\|^2/D\gg 4\times10^{-6}$ so the stabilizer in $Z$ is negligible, a first-order Taylor expansion gives $\Delta r\approx\nabla_xr\cdot\Delta x$. Writing the unit direction $u=\Delta x/\|\Delta x\|$,

$$
H\approx\frac{(\nabla_xr\cdot\Delta x)\,\Delta x}{\|\Delta x\|^2/D}=D\,(\nabla_xr\cdot u)\,u,
$$

which is $D$ times the directional derivative of the reward along $u$, pointing along $u$. If $u$ is isotropic and independent of $\nabla_xr$, then $\mathbb E[D\,uu^\top]=I_D$, so $\mathbb E[H]\approx\nabla_xr$. Starting both branches from the same $x_{t_{\rm br}}$ keeps $\Delta x$ small (so the linear approximation holds) and cancels the variation shared up to $x_{t_{\rm br}}$, while dividing by $Z$ makes $H$ independent of the scale of the branch noise to first order.

</details>

**Difficulty 2: rewriting `output` and the loss.** FDFO resolves Difficulty 2 as ART does in Section 3.3. It uses the clean-sample prediction $\mu_0(x_{t_k},v_\theta)$ of (1) as `output`, at the stored states $x_{t_k}$ with $t_k>0$ visited by each branch, under the same approximations. The only difference at sampling time is an extra $1/t_k$ time weight, so the loss is

$$
L_{\text{FDFO}}(\theta)=-\frac12\sum_{q\in\{+1,-1\}}\frac1T\sum_{k=1}^T\frac{2}{D\,t_k}\Big\langle\mu_0\big(x^{(q)}_{t_k},v_\theta\big),\,\operatorname{sg}(H)\Big\rangle,\qquad H=\frac{\Delta r\,\Delta x}{Z},\tag{24}
$$

the same shape as (22), with the pair direction $H$ of (23) in place of $G$ and the extra $1/t_k$. The two branches $q=\pm1$ take the place of the $K$ samples, and $x^{(q)}_{t_k}$ is the state of branch $q$ at step $k$ after the branching time. Its negative gradient at one state is

$$
-\nabla_\theta\bigg(-\frac{2}{D\,t_k}\Big\langle\mu_0\big(x^{(q)}_{t_k},v_\theta\big),\,\operatorname{sg}(H)\Big\rangle\bigg)=\frac{2}{D\,t_k}\,\Big(\frac{\partial\mu_0(x^{(q)}_{t_k},v_\theta)}{\partial\theta}\Big)^{\!\top} H.
$$

(For multi-step updates on a reused pair, FDFO's released code wraps the per-branch velocity target in a separate trust-region loss built from prediction-error ratios, whose negative gradient reduces to the one above at sampling time; see Appendix E.)

**Algorithm 8.** FDFO's group-wise update at sampling time, putting Difficulties 1 and 2 together.

```python
# Difficulty 1: one pair of branches (K = 2), with a normalized pair product
def covariance(x, r):                      # x, r: endpoints and rewards of the branches + and -
    dx, dr = x[0] - x[1], r[0] - r[1]
    return dr * dx / ((dx ** 2).mean() + 4e-6)            # H of (23)

# Difficulty 2: clean-sample prediction at stored branch states (t > 0; same as ART, with 1/t weight)
def output(model, x_t, t):
    return x_t - t * model.velocity(x_t, t)               # μ_0(x_t, v_θ) of (1)

def fdfo_step_loss(model, x_t, t, H):      # batch mean for (24), t > 0; trust-region loss in Appendix E
    D = x_t.shape[-1]
    return -((2 / (D * t)) * (output(model, x_t, t) * H.detach()).sum(-1)).mean()
```

![**FDFO · Algorithm 8.** Use A and D as the $+$ and $-$ branches. Their advantages are $+0.35$ and $-0.35$, and their position offsets also have opposite signs. Both clean predictions ($s=0$) move along $H/t$ at $t=0.5$. In *Dynamics*, the rewards meet at $0.60$ on step 6. The update vanishes, and the two points remain at distinct positions through step 100.](materials/flow_fdfo.mp4)

![**Training.** FDFO on the staircase reward, with the KL weight tuned to $\lambda=0.44$, so that the run settles at KL $1.00$, the same budget as the other three. The pair is branched at $t_{\rm br}=0.6$, and both branches receive the same direction $H$.](materials/toy_fdfo_train.gif)

<details>
<summary><b>Tips for @fig:toy_fdfo_train</b> (click to expand)</summary>

Left: the samples of the policy every ten iterations, over the reward landscape, with the data in grey. Right: the reward and the KL to the base model, drawn up to the iteration on the left.

</details>

![**Sampling.** One rollout of the model the run above produced: the $T=16$ Euler steps carrying Gaussian noise at $t_T=1$ down to samples at $t_0=0$. Compare it with the base model's rollout in the introduction: the mass that used to spread over both arcs now collects on the high bump.](materials/toy_fdfo_sample.gif)

<details>
<summary><b>Remark (limitations)</b> (click to expand)</summary>

1. The raw pair product estimates only the expected covariance conditional on the branching state $x_{t_{\rm br}}$ (missing the variation across different branching states), and dividing by the random $Z$ breaks even that conditional unbiasedness.
2. [Algorithm 2 in v2 of the paper](https://arxiv.org/pdf/2603.12893v2#page=20) disagrees with the [released code](https://github.com/NVlabs/finite-difference-flow-optimization/blob/740e22f5746c31a0897fbd0a0f160c072685f05c/fdfo/train_loop.py#L280-L301) (full vs. half differences, norms vs. coordinate means, and penalty sign); this post follows the code (Appendix E).
3. **Shared limitations of group-wise updates.** Both ART and FDFO omit the $\Sigma^{-1}$ whitening of (19). Both assume a Gaussian location model, which fails when endpoints are multimodal or when $\theta$ changes the spread as well as the mean. Both replace the single shared $\mu_0(\theta)$ by the state-dependent $\mu_0(x^{(i)}_{t_k},v_\theta)$, which breaks the exact equivalence of Section 3.1, Remark 1. Appendix F gives the detailed analysis and a pair-level comparison of the two methods; Section 4.2 gives the effect of distinct Jacobians.

</details>

All four methods optimize the staircase reward that stopped the differentiable-reward baseline of Section 1.1, and all four carry the same KL penalty, $\lambda\|v_\theta-v_{\rm ref}\|^2$ at the visited states, which is the per-step KL of Appendix C up to a factor fixed by the sampler. Nothing else is added: no mask, no regression form, and no trust region beyond the clip each method already carries. A method that travels further from the base model collects more reward, so the comparison below is made at a fixed distance: the KL weight of each run is tuned until that run settles at one nat.

![**The four methods at one nat of KL.** Top: the distribution each method produces, with the data in grey. Bottom left and middle: the reward and the KL of those four runs. Bottom right: the frontier each method traces as its KL weight is swept, with the calibrated run starred. At one nat the three methods that keep each trajectory paired with its own sample or its own pair reach about the same reward, and ART, which applies one group direction everywhere, reaches less.](materials/toy_methods.png)

<details>
<summary><b>Tips for @fig:toy_methods</b> (click to expand)</summary>

The KL weight of each run was bisected until the run settles at the common budget, so the four clouds are comparable; the weight that achieves it differs by two orders of magnitude between methods. In the two curve panels, raw evaluations are drawn in a light tone with their running mean on top, and the operating point quoted above each cloud is where that mean settles, not a single evaluation. In the frontier panel the weight is swept over $\lambda\in\{1,0.3,0.1,0.03,0.01\}$, each point labelled in grey with the weight that produced it; the dotted vertical line marks the one-nat budget, and the star on it is the calibrated run. The step sizes differ by method because the losses differ by the positive factor each one drops (the tips for Table 3); a common step size would compare those factors instead.

</details>

The methods of Chapters 2 and 3 therefore differ in one further respect: which samples contribute to the direction applied at trajectory $i$. Sample-wise methods use only the direction $d^{(i)}$ of sample $i$, even when, as in Flow-GRPO, the advantage uses the other rewards; group-wise methods use the whole group. Chapter 4 makes this precise.

---

## 4. Sample-dependent weights: connecting the two sides

This chapter writes both families as one loss indexed by a matrix of sample-dependent weights, with each family at one extreme of that matrix: the two sides of the same coin (Section 4.1). Section 4.2 then gives the condition under which the two extremes coincide, the exact difference when it fails, and the bias–variance comparison that follows. Section 4.3 considers weight matrices between $I_K$ and $U$, and weights that depend on the sampled states.

### 4.1 A single loss containing both families

Fix one time step $t_k$ and keep only the reward term at sampling time. Both families can be brought to the same linear form through two elementary algebraic steps.

**Step 1: From Chapter 2 to $L_{\text{sample}}$ (sampling-time linearization).** Take any fixed vector $X\in\mathbb R^D$ and any differentiable output $Y_\theta\in\mathbb R^D$ with Jacobian $\partial Y_\theta/\partial\theta$. By the chain rule, a squared error and a linear inner product against the frozen residual have the same gradient:

$$
\nabla_\theta\!\left(\frac12\|X-Y_\theta\|^2\right)=-\Big(\frac{\partial Y_\theta}{\partial\theta}\Big)^{\!\top}\big(X-Y_\theta\big)=\nabla_\theta\!\Big(-\big\langle Y_\theta,\,\operatorname{sg}(X-Y_\theta)\big\rangle\Big).
$$

Now take one step of Chapter 2's trajectory loss (14) (and Flow-GRPO's step loss, whose gradient at sampling time $\rho_{t_k}=1$ matches (14) with $A^{(i)}_{t_k}=A^{(i)}$; we drop the fixed time subscript on $A^{(i)}$ here). By (2), $-\log p_\theta\big(x^{(i)}_{t_{k-1}}\mid x^{(i)}_{t_k}\big)=\frac{1}{\sigma_{t_k}^2}\cdot\frac12\big\|x^{(i)}_{t_{k-1}}-\mu_{t_{k-1}}(x^{(i)}_{t_k},v_\theta)\big\|^2+\text{const}$. Substituting $X=x^{(i)}_{t_{k-1}}$ and $Y_\theta=\mu_{t_{k-1}}(x^{(i)}_{t_k},v_\theta)$ above, weighting each sample by $\operatorname{sg}(A^{(i)})$, and dropping the common positive factor $1/\sigma_{t_k}^2$ yields the direct linear loss

$$
L_{\text{sample}}=-\frac1K\sum_{i=1}^K\Big\langle \mu_{t_{k-1}}(x^{(i)}_{t_k},v_\theta),\ \operatorname{sg}\Big(A^{(i)}\big(x^{(i)}_{t_{k-1}}-\mu_{t_{k-1}}(x^{(i)}_{t_k},v_\theta)\big)\Big)\Big\rangle.
$$

**Step 2: From Chapter 3 to $L_{\text{group}}$ (replacing the subtracted vector).** Similarly, in Chapter 3, define the centered advantage of sample $j$ as $A^{(j)}=r^{(j)}-\bar r$, the case $b=\bar r$, $c=1$ of (8); by construction these advantages sum to zero, $\sum_{j=1}^K A^{(j)}=0$. All three forms of Chapter 3 are already linear at sampling time: each pairs its predicted state with the same group direction $\frac1K\sum_{j=1}^K A^{(j)}(x^{(j)}-\bar x)$, up to a nonnegative scalar factor listed row by row in the tips for Table 3. That factor is $K/\big((K-1)\sigma^2\big)$ for the isotropic Gaussian prototype and $2/(D\operatorname{RMS}(\bar C))$ for ART, with $G=0$ when $\bar C=0$. For FDFO, $K=2$ gives $A^{(1)}=\Delta r/2$ and $A^{(2)}=-\Delta r/2$, hence $H=\frac{4}{Z}\cdot\frac12\sum_{j=1}^2 A^{(j)}(x^{(j)}-\bar x)$ and a factor $8/(D\,t_k\,Z)$. The released regression and trust-region losses of Appendices D and E have the same gradients at sampling time.

Because $\sum_{j=1}^K A^{(j)}=0$, subtracting any vector independent of $j$ leaves the average unchanged. Replacing $\bar x$ by the sampling-time prediction $\operatorname{sg}(\mu_0(x^{(i)}_{t_k},v_\theta))$ gives

$$
\frac1K\sum_{j=1}^K A^{(j)}\big(x^{(j)}-\bar x\big)=\frac1K\sum_{j=1}^K A^{(j)}\Big(x^{(j)}-\operatorname{sg}\big(\mu_0(x^{(i)}_{t_k},v_\theta)\big)\Big).
$$

Substituting into the linear loss of ART and FDFO (and analogously with $\mu_0(\theta)$ for Section 3.1) yields the direct linear loss

$$
L_{\text{group}}=-\frac1K\sum_{i=1}^K\Big\langle \mu_0(x^{(i)}_{t_k},v_\theta),\ \operatorname{sg}\Big(\frac1K\sum_{j=1}^K A^{(j)}\big(x^{(j)}-\mu_0(x^{(i)}_{t_k},v_\theta)\big)\Big)\Big\rangle.
$$

**One coin, two sides: sample-dependent weights.** Compared side by side, $L_{\text{sample}}$ and $L_{\text{group}}$ have the same linear inner-product form: one predicted state per trajectory, paired against sampled states at a target time $s$, with $s=t_{k-1}$ in Chapter 2 and $s=0$ in Chapter 3.

Using the notation of Section 2.3, write $\mu_s(x^{(i)}_{t_k},v_\theta)$ for trajectory $i$'s predicted state at target time $s$, whose dependence on $\theta$ runs through $v_\theta$ with Jacobian $\partial\mu_s(x^{(i)}_{t_k},v_\theta)/\partial\theta$, and write $x^{(j)}_{s}$ for trajectory $j$'s sampled state at time $s$. The only remaining difference between $L_{\text{sample}}$ and $L_{\text{group}}$ is which sampled states enter the direction of trajectory $i$: its own state with weight $1$, or all $K$ states with weight $1/K$ each. Introducing a $K\times K$ matrix $W=(w_{ij})$ with $w_{ij}\ge0$ and $\sum_j w_{ij}=1$ writes both as one loss:

$$
\begin{aligned}
L_W&=-\frac1K\sum_{i=1}^K\Big\langle \mu_s(x^{(i)}_{t_k},v_\theta),\ \operatorname{sg}\Big(\sum_{j=1}^K w_{ij}\,A^{(j)}\big(x^{(j)}_{s}-\mu_s(x^{(i)}_{t_k},v_\theta)\big)\Big)\Big\rangle,\\
g(W)&=\frac1K\sum_{i=1}^K \Big(\frac{\partial\mu_s(x^{(i)}_{t_k},v_\theta)}{\partial\theta}\Big)^{\!\top}\sum_{j=1}^K w_{ij}\,A^{(j)}\big(x^{(j)}_{s}-\operatorname{sg}(\mu_s(x^{(i)}_{t_k},v_\theta))\big),
\end{aligned}\tag{25}
$$

with $-\nabla_\theta L_W=g(W)$ (where $\frac{\partial\mu_s(x^{(i)}_{t_k},v_\theta)}{\partial\theta}$ is evaluated at sampling time). Setting $W=I_K$, the identity matrix, with $(\mu_{t_{k-1}}(x^{(i)}_{t_k},v_\theta),\,s=t_{k-1})$ recovers $L_{\text{sample}}$. Setting $W=U=\mathbf 1\mathbf 1^\top/K$, the uniform matrix with all entries $1/K$ and $\mathbf 1\in\mathbb R^K$ the all-ones vector, with $(\mu_0(x^{(i)}_{t_k},v_\theta),\,s=0)$ recovers $L_{\text{group}}$. Both $I_K$ and $U$ lie in $\mathbb R^{K\times K}$, as does every weight matrix in this chapter.

We call the $w_{ij}$ sample-dependent weights: they decide how much each sample contributes to each trajectory's update, and in Section 4.3 they also depend on the sampled states. We call $\operatorname{sg}(\mu_s(x^{(i)}_{t_k},v_\theta))$, the vector subtracted from the sampled states, the reference point of trajectory $i$.

![**Sample-wise and group-wise updates · Equation (25).** Start with the same four endpoints ($s=0$), centered advantages and shared reference $\bar x$. Only $W$ changes. With $I_4$, all four scores reach $0.70$ at step 276 and the points stop. With $U$, the group still oscillates slightly at step 2,000.](materials/flow_compare.mp4)

<details>
<summary><b>Tips for @fig:flow_compare</b> (click to expand)</summary>

The arrows show directions before the outer $1/K$ factor. *One step* magnifies motion $80\times$. *Dynamics* restores the true scale and recomputes the rewards and center on each side.

</details>

Every method above is a special case of (25).

**Table 3.** The four methods and the Gaussian prototype as choices of predicted state, sampled state, weight matrix and advantage in (25), at one time step.

| Method | Predicted state $\mu_s(x^{(i)}_{t_k},v_\theta)$ | Sampled state $x^{(j)}_{s}$ | $W$ | $A^{(j)}$ |
|---|---|---|---|---|
| DPOK | $\mu_{t_{k-1}}(x^{(i)}_{t_k},v_\theta)$ | $x^{(j)}_{t_{k-1}}$ ($s=t_{k-1}$) | $I$ | $r^{(j)}-V_\omega(x^{(j)}_{t_k})$ (or $r^{(j)}$) |
| Flow-GRPO | $\mu_{t_{k-1}}(x^{(i)}_{t_k},v_\theta)$ | $x^{(j)}_{t_{k-1}}$ ($s=t_{k-1}$) | $I$ | $(r^{(j)}-\bar r)/\operatorname{std}(r)$ |
| ART | $\mu_0(x^{(i)}_{t_k},v_\theta)$ | $x^{(j)}_0=x^{(j)}$ ($s=0$) | $U$ | $r^{(j)}-\bar r$ |
| FDFO ($j=1,2$ for branches $+,-$) | $\mu_0(x^{(i)}_{t_k},v_\theta)$ | $x^{(j)}_0=x^{(j)}$ ($s=0$) | $U$, with $K=2$ | $r^{(j)}-\bar r=\pm\Delta r/2$ |

<details>
<summary><b>Tips for Table 3</b> (click to expand)</summary>

- **Dropped factors, by row.** It is $1/\sigma_{t_k}^2$ for DPOK and Flow-GRPO, $K/\big((K-1)\sigma^2\big)$ for the isotropic Gaussian model, $2/(D\operatorname{RMS}(\bar C))$ for ART (or $0$ if $\bar C=0$), and $8/(D\,t_k\,Z)$ for FDFO. Multiplying $g(W)$ by it reproduces the group-averaged sampling-time update (negative gradient) at one time step for DPOK (13)–(14), Flow-GRPO (16)–(17), the Gaussian model (19)–(20), ART (22) and FDFO (24).
- **Several time steps.** In every row except the Gaussian one, $\mu_s(x^{(i)}_{t_k},v_\theta)$ is computed at the state of trajectory $i$ at the fixed step. Over several steps, each step's loss is multiplied by its own factor and the losses are added (or averaged over $k$, as in ART), and each state keeps its own Jacobian.
- **Cancellation of the reference point.** In the last three rows each trajectory weights all samples equally and $\sum_j A^{(j)}=0$, so the reference point drops out of the direction. With $W=I$ it does not, even though Flow-GRPO's advantages also sum to zero.

</details>

### 4.2 Comparing the two extremes: $I$ vs. $U$

Table 3 shows that Chapters 2 and 3 differ in *two* things at once: the pair $(\mu_s(x^{(i)}_{t_k},v_\theta), x^{(j)}_{s})$ and the weight matrix $W$. To isolate the second, hold the first fixed, with the same predicted states, the same sampled states and the same advantages, and change only $W$, from $I$ to $U$; we call that replacement uniform pooling, or pooling for short. Two things then have to be settled, in order: the condition under which pooling leaves the update unchanged, and, when that condition fails, what it discards. Together they settle the comparison left open at the end of Chapter 3.

**Setting up the comparison.** Assume only that all trajectories subtract the same reference point, written $\operatorname{sg}(\bar\mu_s)$, while each keeps its own state $x^{(i)}_{t_k}$ and its own Jacobian. With centered advantages the group mean $\bar x_{s}=\frac1K\sum_j x^{(j)}_{s}$ serves as such a reference point, since subtracting any vector independent of $j$ then leaves the direction unchanged. This isolates the effect of $W$. With the reference point independent of $i$, the direction attached to sample $j$,

$$
d^{(j)}=A^{(j)}\big(x^{(j)}_{s}-\operatorname{sg}(\bar\mu_s)\big)
$$

(the construction of Section 2.3, with a shared reference point in place of each trajectory's own), is the same whichever trajectory receives it, so the double sum in (25) can be taken in either order:

$$
\begin{aligned}
g(W)&=\frac1K\sum_{i=1}^K \Big(\frac{\partial\mu_s(x^{(i)}_{t_k},v_\theta)}{\partial\theta}\Big)^{\!\top}\sum_{j=1}^K w_{ij}\,d^{(j)}\\
&=\frac1K\sum_{j=1}^K\Big(\sum_{i=1}^K w_{ij}\,\frac{\partial\mu_s(x^{(i)}_{t_k},v_\theta)}{\partial\theta}\Big)^{\!\top}d^{(j)}.
\end{aligned}\tag{26}
$$

The second line shows the effect of pooling: it leaves the directions $d^{(j)}$ untouched and changes only which Jacobian each direction is sent through, replacing trajectory $j$'s own Jacobian by the mixture $\sum_i w_{ij}\,\partial\mu_s(x^{(i)}_{t_k},v_\theta)/\partial\theta$. Pooling is therefore lossless exactly when that mixture equals the Jacobian it replaces.

**Proposition.** For a fixed weight matrix $W$ and fixed Jacobians $\partial\mu_s(x^{(1)}_{t_k},v_\theta)/\partial\theta,\dots,\partial\mu_s(x^{(K)}_{t_k},v_\theta)/\partial\theta$, $g(W)=g(I)$ for all $d^{(1)},\dots,d^{(K)}\in\mathbb R^D$ if and only if $\sum_{i=1}^K w_{ij}\,\partial\mu_s(x^{(i)}_{t_k},v_\theta)/\partial\theta=\partial\mu_s(x^{(j)}_{t_k},v_\theta)/\partial\theta$ for every $j$.

**Proof.** Sufficiency follows by substitution into (26). For necessity, set all directions except $d^{(j)}$ to zero. Equality for every $d^{(j)}\in\mathbb R^D$ forces the two matrices multiplying $d^{(j)}$ to be equal. Repeat for each $j$. $\square$

**Uniform pooling is lossless only if all $K$ Jacobians are equal.** For $W=U$ every column mixture is the group average, so uniform pooling leaves the update unchanged only if all $K$ Jacobians are equal. The Gaussian model of Section 3.1 is that case, since every sample shares the single output $\mu_0(\theta)$. That is why Chapter 3's group-wise form was exactly equivalent to the sample-wise one there. A diffusion model is not: ART and FDFO evaluate each trajectory at its own state $x^{(i)}_{t_k}$, so both the Jacobians and the reference points vary across the group. There the two updates differ by exactly

$$
g(I)-g(U)=\frac1K\sum_{i=1}^K\Big(\frac{\partial\mu_s(x^{(i)}_{t_k},v_\theta)}{\partial\theta}-\frac1K\sum_{l=1}^K\frac{\partial\mu_s(x^{(l)}_{t_k},v_\theta)}{\partial\theta}\Big)^{\!\top}\big(d^{(i)}-\bar d\big),\qquad \bar d=\frac1K\sum_{i=1}^K d^{(i)},\tag{27}
$$

an empirical covariance over the group: it pairs how each Jacobian deviates from the group average with how each direction deviates from its own average, so pooling keeps the product of the two averages and discards their covariance. In an extreme one-dimensional example ($K=2$, Jacobians $1$ and $-1$, directions $d^{(1)}=1$ and $d^{(2)}=-1$), $g(I)=1$ while $g(U)=0$: pooling cancels the update entirely. This is the difference on one realized group; the closed form below compares mean squared errors over groups, and on this example it still favors $U$.

**A bias–variance comparison settles the choice.** Pooling is the better of the two whenever the variance it removes exceeds the squared bias it adds. That happens at small group sizes, and whenever the Jacobians vary in a way uncorrelated with the directions; $W=I_K$ has the smaller error at large $K$ with correlated Jacobians.

The reason is that the expectation of (27) is minus the bias that pooling introduces: when $g(I)$ is unbiased, $\mathbb E[g(I)-g(U)]=\nabla_\theta R-\mathbb E[g(U)]$. The comparison is then a bias–variance trade-off between $\mathbb E\|g(I)-\nabla_\theta R\|^2=\operatorname{Var}(g(I))$ and $\mathbb E\|g(U)-\nabla_\theta R\|^2=\operatorname{Var}(g(U))+\|\text{bias}\|^2$. Two properties of this bias determine the outcome. It is a covariance between Jacobians and directions, so it vanishes when the two are uncorrelated across the group, however much the Jacobians themselves differ. And it does not shrink with $K$, whereas the variance advantage of averaging does.

The box below carries this out in closed form. There $U$ has the smaller mean squared error exactly when the correlation $\varrho$ between Jacobians and directions satisfies $\varrho^2<1/(K-2)$. That holds always at $K=2$ and $K=3$, but only for $|\varrho|<0.41$ at $K=8$ and $|\varrho|<0.27$ at $K=16$.

<details>
<summary><b>Closed form of the trade-off for i.i.d. Gaussian pairs</b> (click to expand)</summary>

Take $D=1$, and let the pair formed by a trajectory's Jacobian $\frac{\partial\mu_s(x^{(i)}_{t_k},v_\theta)}{\partial\theta}$ and its direction $d^{(i)}$ be i.i.d. across trajectories and jointly Gaussian. Index the two components of the pair by $1$ (the Jacobian) and $2$ (the direction): means $(m_1,m_2)$, variances $(v_1,v_2)$, covariance $c_{12}$, and correlation $\varrho=c_{12}/\sqrt{v_1v_2}$. The target is the mean of their product, $\tau=m_1m_2+c_{12}$, for which

$$
g(I)=\frac1K\sum_{i=1}^K\frac{\partial\mu_s(x^{(i)}_{t_k},v_\theta)}{\partial\theta}\,d^{(i)}
$$

is unbiased. Pooling gives $g(U)=\Big(\frac1K\sum_{i=1}^K\frac{\partial\mu_s(x^{(i)}_{t_k},v_\theta)}{\partial\theta}\Big)\bar d$ with $\mathbb E[g(U)]=m_1m_2+c_{12}/K$, so its bias is $-c_{12}(K-1)/K$, exactly minus the expectation of (27). Using $\mathbb E[z_1^2z_2^2]=v_1v_2+2c_{12}^2$ for a zero-mean jointly Gaussian pair $(z_1,z_2)$,

$$
\mathbb E\big\|g(I)-\tau\big\|^2=\frac{m_1^2v_2+m_2^2v_1+2m_1m_2c_{12}+v_1v_2+c_{12}^2}{K},
$$

$$
\mathbb E\big\|g(U)-\tau\big\|^2=\frac{m_1^2v_2+m_2^2v_1+2m_1m_2c_{12}}{K}+\frac{v_1v_2+c_{12}^2}{K^2}+\frac{c_{12}^2(K-1)^2}{K^2},
$$

and subtracting,

$$
\mathbb E\big\|g(I)-\tau\big\|^2-\mathbb E\big\|g(U)-\tau\big\|^2=\frac{K-1}{K^2}\Big(v_1v_2-c_{12}^2(K-2)\Big).
$$

So $U$ has the smaller mean squared error exactly when $c_{12}^2(K-2)<v_1v_2$, that is $\varrho^2(K-2)<1$: the threshold is $|\varrho|<1/\sqrt{K-2}$. No correlation can exceed it at $K\le3$, and it tightens to $1/\sqrt K$ for large $K$. The common factor $(K-1)/K^2$ shows both the shrinking size of the comparison and that it is a single trade-off between one term that grows with $K$ (the bias, through $c_{12}^2(K-2)$) and one that does not (the variance gain $v_1v_2$).

</details>

The toy model of the introduction shows the trade-off directly. Each method is run at four group sizes, drawing the same 64 samples per iteration at every size, and each run is placed at the same KL budget of one nat, so that only the weight matrix and the group size vary.

![**The prediction of (27), measured.** The reward each weighting reaches at one nat of KL, against the group size. Pooling is the better choice at $K=2$, the two cross between $K=2$ and $K=4$, and from there pooling degrades with every doubling of the group while the identity weighting holds its level. This is what the closed form says: the variance that pooling removes shrinks as the group grows, while the bias it adds does not.](materials/toy_groupsize.png)

<details>
<summary><b>Tips for @fig:toy_groupsize</b> (click to expand)</summary>

The step size of each method is held fixed across the sweep, the number of samples per iteration is held fixed by pairing each group size with $64/K$ groups, and the KL weight is swept to place every run at the budget.

</details>

The two group-wise methods of Chapter 3 sit at two points of the pooling curve. FDFO pools a branched pair, $K=2$, where the curve is at its highest; ART pools the whole group, and the reward it reaches falls with every doubling of that group. This is why the runs above give ART a group of four: the two methods share the weight matrix $U$, so what separates them is mostly how many samples it pools.

**The better choice of $W$ depends on the time $t_k$.** In a diffusion model the two factors in (27) vary with the time $t_k$, so the comparison above resolves differently at the two ends of the trajectory:

- **Uniform pooling ($U$) has lower variance, and is preferable when the states or the predictions are nearly shared.** Averaging all $K$ samples reduces the variance of the direction applied at each trajectory. By (27) the bias it costs is small whenever the Jacobians $\partial\mu_s(x^{(i)}_{t_k},v_\theta)/\partial\theta$ and reference points vary little across the group, or vary in a way uncorrelated with the directions. That is the situation right after branching, where trajectories share a nearby state, and at high noise ($t_k\to 1$), where $\mu_0(x^{(i)}_{t_k},v_\theta)\approx\mathbb E[x_0]$ is nearly shared across trajectories, provided the network Jacobian is also smooth across noise inputs.
- **The identity weighting ($I_K$) is unbiased, and is the better choice at low noise ($t_k\to 0$).** Pairing each trajectory only with its own sample keeps the exact correspondence between $\partial\mu_s(x^{(i)}_{t_k},v_\theta)/\partial\theta$ and $d^{(i)}$. The cost is that each trajectory's direction is estimated from a single sample. At low noise ($t_k\to 0$), trajectories have already concentrated near distinct endpoints $x^{(i)}$. Their reference points satisfy $\operatorname{sg}(\mu_0(x^{(i)}_{t_k},v_\theta))\approx x^{(i)}$, and their velocity Jacobians $\partial v_\theta(x^{(i)}_{t_k})/\partial\theta$ enter through $\partial\mu_s(x^{(i)}_{t_k},v_\theta)/\partial\theta=-t_k\,\partial v_\theta(x^{(i)}_{t_k})/\partial\theta$. Both therefore differ across the group, and differ in step with the directions they would receive, so replacing them by a single group average combines directions that belong to different states.

Since neither extreme dominates across the entire trajectory, the weight matrix $W$ admits two extensions between $I_K$ and $U$.

### 4.3 Extensions: partial pooling and kernel weights

#### 1. Partial pooling: interpolating $I$ and $U$

Because $I$ is unbiased but has higher variance, while $U$ reduces variance at the cost of a bias, the expectation of (27), the simplest extension is a fixed linear blend between them: $W_\gamma=(1-\gamma)I+\gamma U$ with $\gamma\in[0,1]$. Here $\gamma$ is a single scalar hyperparameter: the fraction of each trajectory's own direction that is replaced by the group average, with $\gamma=0$ giving $I_K$ and $\gamma=1$ giving $U$.

Measured against $\nabla_\theta R$, the error of the blend is a quadratic in $\gamma$ whose minimizer is interior whenever pooling removes more variance than the bias it adds. The box below carries out this computation and shows that evaluating the minimizer needs an unbiased reference the training loop does not already have.

<details>
<summary><b>An analysis for measuring $g(W)$</b> (click to expand)</summary>

To measure $g(W)$ on the scale of $\nabla_\theta R$, work at one time step with the positive step factor of Table 3 included in $g(W)$ (or sum the scaled per-step updates over all steps), and assume finite second moments. With reference points fixed, (25) is linear in $W$, so $g(W_\gamma)=g(I)+\gamma\,\Delta g$, where $\Delta g=g(U)-g(I)$. Its mean squared error against the true gradient $\nabla_\theta R$ is quadratic in $\gamma$:

$$
\mathbb E\big\|g(W_\gamma)-\nabla_\theta R\big\|^2=\mathbb E\big\|g(I)-\nabla_\theta R\big\|^2+2\gamma\,\mathbb E\big\langle g(I)-\nabla_\theta R,\,\Delta g\big\rangle+\gamma^2\,\mathbb E\|\Delta g\|^2.
$$

Reading the quadratic term by term:

- If $\mathbb E\|\Delta g\|^2=0$, then $\Delta g=0$ almost surely and every $\gamma$ gives the same error.
- If $\mathbb E\|\Delta g\|^2>0$, the minimizer is $\gamma^\star=\operatorname{clip}\!\big(-\mathbb E\langle g(I)-\nabla_\theta R,\,\Delta g\rangle/\mathbb E\|\Delta g\|^2,\,0,\,1\big)$, and increasing $\gamma$ from $0$ lowers the error to first order exactly when the cross term $\mathbb E\langle g(I)-\nabla_\theta R,\,\Delta g\rangle$ is negative.
- Writing $\Delta g=(g(U)-\nabla_\theta R)-(g(I)-\nabla_\theta R)$ splits that cross term into $\mathbb E\langle g(I)-\nabla_\theta R,\,g(U)-\nabla_\theta R\rangle-\mathbb E\|g(I)-\nabla_\theta R\|^2$: pooling reduces the error when the two errors are less aligned than the error of $g(I)$ is with itself.
- When $g(I)$ is unbiased, the bias $\mathbb E[g(U)]-\nabla_\theta R$ is orthogonal in expectation to $g(I)-\nabla_\theta R$, so it enters only at order $\gamma^2$ through $\mathbb E\|\Delta g\|^2$. A small $\gamma>0$ then helps whenever $\mathbb E\langle g(I)-\nabla_\theta R,\,g(U)-\mathbb E[g(U)]\rangle<\mathbb E\|g(I)-\nabla_\theta R\|^2$, while a large $\mathbb E\|\Delta g\|^2$ pushes $\gamma^\star$ back toward $0$.
- Estimating the cross term requires $\nabla_\theta R$ itself, or an estimate of it whose error is orthogonal to $\Delta g$ in expectation, for example an unbiased estimate computed from samples independent of those used for $\Delta g$.

</details>

A second option is to let $\gamma$ be a monotone increasing function of the time $t_k$ instead of a constant, pooling more at high noise and less at low noise. The reason is (27): the bias pooling introduces is the expected covariance between Jacobians and directions across the group. That covariance is small at $t_k\to1$, where all trajectories predict nearly the same clean sample, and large at $t_k\to0$, where they have concentrated near distinct endpoints.

Both extensions are run on top of Flow-GRPO: the same SDE rollouts and the same group-standardized advantages (15), with only the weight matrix of (25) replaced. Every setting of a sweep shares one step size and one KL weight, so the sweep compares weight matrices and nothing else.

![**Turning the knob.** Three settings of $W_\gamma$ as sample clouds, with the reward of all five growing beside them. The identity end travels far from the base model for little reward; every blend with $\gamma>0$ stays inside a KL of about one nat.](materials/toy_wgamma_sweep.gif)

![**Training.** The setting a practitioner would keep, the most reward among the settings that stay inside two nats. Left: the samples every ten iterations. Right: the reward and the KL to the base model, drawn up to the iteration on the left.](materials/toy_wgamma_train.gif)

![**Sampling.** One rollout of the model that run produced, with the reward of its current clean-sample prediction and its distance from the base model's rollout from the same noise.](materials/toy_wgamma_sample.gif)

**Algorithm 9.** The partially pooled update $W_\gamma=(1-\gamma)I+\gamma U$ at one time step, for one prompt with $\mu_0(x^{(i)}_{t_k},v_\theta)$ as the predicted state ($s=0$), centered advantages, and one stored state $x^{(i)}_{t_k}$ per trajectory at a fixed time $t_k$.

```python
# Inputs for one prompt: rewards r and endpoints x of the K samples, stored states x_t and sampling-time
# predictions mu0_old = sg(μ_0(x_t, v_θ)) at fixed time t, output(model, x_t, t) of Section 3.3, gamma, and
# a γ-independent positive scalar step weight factor.
with torch.no_grad():
    A = r - r.mean()                                 # centered advantages
    C = (A[:, None] * (x - x.mean(0))).mean(0)       # C̄ in Eq. (21), once per group
    dir_mix = (1 - gamma) * A[:, None] * (x - mu0_old) + gamma * C   # direction in (25) with W = W_γ
loss = -factor * (output(model, x_t, t) * dir_mix).sum(-1).mean()     # factor × L_{W_γ}
loss.backward()
```

<details>
<summary><b>Tips for Algorithm 9</b> (click to expand)</summary>

Row $i$ of the direction is $(1-\gamma)A^{(i)}\big(x^{(i)}-\operatorname{sg}(\mu_0(x^{(i)}_{t_k},v_\theta))\big)+\gamma \bar C$; the reference point of the uniform part cancels because $\sum_jA^{(j)}=0$.

</details>

#### 2. Kernel weights: state-dependent $w_{ij}$

To make the weights depend on the state $x^{(i)}_{t_k}$ and time $t_k\in(0,1)$, look at the forward noising process $x_{t_k}=(1-t_k)x_0+t_k\varepsilon$ of the introduction. Under this Gaussian kernel, the likelihood that endpoint $x^{(j)}$ generated the noisy state $x^{(i)}_{t_k}$ is proportional to $\exp\!\big(-\|x^{(i)}_{t_k}-(1-t_k)x^{(j)}\|^2/(2t_k^2)\big)$. Normalizing these likelihoods across the $K$ endpoints of the group, with a bandwidth hyperparameter $\kappa>0$, gives the state-dependent kernel weights of Xu et al. [[9]](https://arxiv.org/abs/2608.14430v3):

$$
w_{ij}=\frac{\exp\!\big(-\|x^{(i)}_{t_k}-(1-t_k)x^{(j)}\|^2/(2\kappa t_k^2)\big)}{\sum_{l=1}^K\exp\!\big(-\|x^{(i)}_{t_k}-(1-t_k)x^{(l)}\|^2/(2\kappa t_k^2)\big)},\tag{28}
$$

used in the linear loss (25) with $s=0$ (predicted state $\mu_0(x^{(i)}_{t_k},v_\theta)$, sampled states $x^{(j)}_0=x^{(j)}$) and multiplied by the factor $\frac{1-t_k}{t_k^2}$. That factor comes from the conditional-covariance identity for $\nabla_{x_{t_k}}\mathbb E[r(x_0)\mid x_{t_k}]$ derived in the box below, mapped back to $\theta$ through $\Big(\frac{\partial\mu_0(x^{(i)}_{t_k},v_\theta)}{\partial\theta}\Big)^{\!\top}$ as in Section 3.3:

$$
\frac{1-t_k}{t_k^2}\,L_W=-\frac{1-t_k}{t_k^2}\cdot\frac1K\sum_{i=1}^K\Big\langle\mu_0(x^{(i)}_{t_k},v_\theta),\ \operatorname{sg}\Big(\sum_{j=1}^K w_{ij}\,A^{(j)}\big(x^{(j)}-\mu_0(x^{(i)}_{t_k},v_\theta)\big)\Big)\Big\rangle.
$$

![**Turning the knob.** Three bandwidths as sample clouds, with the reward of all three growing beside them. Small $\kappa$ keeps each state with its own endpoint and behaves like the identity end of the sweep above; large $\kappa$ pools.](materials/toy_kernel_sweep.gif)

![**Training.** The bandwidth a practitioner would keep, chosen by the same rule as above. The axes are the same as in every training figure of this post.](materials/toy_kernel_train.gif)

![**Sampling.** One rollout of the model that run produced.](materials/toy_kernel_sample.gif)

This formula reproduces the behaviour described in Section 4.2 without a schedule: the weights tend to $U$ at high noise, tend to $I_K$ at low noise, and the bandwidth $\kappa$ interpolates between the same two extremes at a fixed time. At $\kappa=1$ the weighted direction is moreover a conditional expectation of the single-endpoint one, so it has the same mean and no larger variance [[9](https://arxiv.org/abs/2608.14430v3), Proposition 4].

<details>
<summary><b>Limits of the kernel weights, and where the variance reduction comes from</b> (click to expand)</summary>

- **Across time $t_k$ (fixed $\kappa>0$):** As $t_k\to 1^-$, $(1-t_k)x^{(j)}\to 0$, so all $K$ endpoints are equally compatible with $x^{(i)}_{t_k}$ and $w_{ij}\to 1/K$ (uniform pooling $U$; meanwhile the prefactor $\frac{1-t_k}{t_k^2}\to 0$ downweights the pure-noise endpoint). Now let $t_k\to 0^+$ along trajectories ending at distinct endpoints $x^{(1)},\dots,x^{(K)}$, so that $x^{(i)}_{t_k}-(1-t_k)x^{(i)}=O(t_k)$. The squared-distance ratio $\|x^{(i)}_{t_k}-(1-t_k)x^{(j)}\|^2/(2\kappa t_k^2)$ stays bounded for $j=i$ while diverging as $1/t_k^2$ for all $j\ne i$. The off-diagonal exponentials therefore vanish, giving $w_{ii}\to 1$ and $w_{ij}\to 0$ for $j\ne i$, which is $W\to I_K$ at low noise.
- **Across bandwidth $\kappa$ (fixed $0<t_k<1$):** As $\kappa\to\infty$, every row becomes uniform ($U$). As $\kappa\to 0^+$, every row concentrates on the endpoint whose scaled location $(1-t_k)x^{(j)}$ is nearest to $x^{(i)}_{t_k}$, equivalently on the $x^{(j)}$ nearest to $x^{(i)}_{t_k}/(1-t_k)$, splitting equally on ties. That recovers $W=I_K$ whenever each state's own endpoint is uniquely closest in this scaled distance. Neither limit includes ART's nonlinear normalization or the regression/trust-region modifications of Appendices D and E.
- **Variance reduction for the conditional-covariance direction ($\kappa=1$):** Assume the advantages come from a fixed endpoint function $r(x_0)-b$, and that the single-endpoint direction estimator $\frac{1-t_k}{t_k^2}(r(x_0)-b)(x_0-\mathbb E[x_0\mid x_{t_k}])$ has finite second moments. Assume further that the $K$ endpoints are i.i.d., that $x^{(i)}_{t_k}$ is drawn from one uniformly chosen endpoint by forward noising rather than by a deterministic ODE trajectory, that $\kappa=1$, and that the reference point equals $\mathbb E[x_0\mid x_{t_k}=x^{(i)}_{t_k}]$. Then $w_{ij}$ is the exact posterior probability that endpoint $j$ generated $x^{(i)}_{t_k}$. The weighted direction is the conditional expectation of the single-endpoint estimator, so it has the same mean, unbiased for the conditional-covariance direction below, and no larger variance [[9](https://arxiv.org/abs/2608.14430v3), Proposition 4].

</details>

Both extensions were run on the same staircase reward, on top of Flow-GRPO's rollouts and advantages, with one step size and one KL weight shared by every setting, so that only the weight matrix changes.

![Left and middle: the reward reached by each setting, raw evaluations in a light tone with their running mean on top. Right: where each setting settles, averaged over the last five evaluations. At $K=8$ more pooling is better at every point of the sweep, which is the regime the closed form of Section 4.2 predicts; the sample-wise end is also the one that destabilizes first when the KL weight is lowered further.](materials/toy_extensions.png)

<details>
<summary><b>Theoretical basis: conditional covariance and Bayes' rule</b> (click to expand)</summary>

Both the forward noising likelihood (28) and the factor $\frac{1-t}{t^2}$ come from one identity. Noise the model's samples as in the introduction, $x_t=(1-t)x_0+t\varepsilon$ with $x_0\sim p_\theta$ and independent $\varepsilon\sim\mathcal N(0,I_D)$, and write $p_{\theta,t}$ for the density of $x_t$. The conditional expectation of the reward given a noisy state satisfies, for $0<t<1$,

$$
\nabla_{x_t}\mathbb E\big[r(x_0)\mid x_t\big]=\frac{1-t}{t^2}\operatorname{Cov}\big(x_0,\,r(x_0)\mid x_t\big).
$$

**Derivation.** The forward noising kernel is $p(x_t\mid x_0)=\mathcal N\big((1-t)x_0,\,t^2I_D\big)$, so $\nabla_{x_t}\log p(x_t\mid x_0)=-\big(x_t-(1-t)x_0\big)/t^2$. By Bayes' rule, $p(x_0\mid x_t)=p(x_t\mid x_0)\,p_\theta(x_0)/p_{\theta,t}(x_t)$; subtracting $\nabla_{x_t}\log p_{\theta,t}(x_t)=\mathbb E\big[\nabla_{x_t}\log p(x_t\mid x_0)\mid x_t\big]=-\big(x_t-(1-t)\mathbb E[x_0\mid x_t]\big)/t^2$ cancels $x_t$ and gives $\nabla_{x_t}\log p(x_0\mid x_t)=\frac{1-t}{t^2}\big(x_0-\mathbb E[x_0\mid x_t]\big)$. Differentiating $\mathbb E[r(x_0)\mid x_t]=\int r(x_0)\,p(x_0\mid x_t)\,dx_0$ under the integral (assuming enough integrability of $r(x_0)$) gives $\mathbb E\big[r(x_0)\,\nabla_{x_t}\log p(x_0\mid x_t)\mid x_t\big]$, which yields the identity above.

This identity is the conditional counterpart of $\operatorname{Cov}(x,r)$ in (19), and holds equally with any constant baseline subtracted from $r(x_0)$. It needs no Gaussian assumption on the endpoints, only Gaussian forward noising. Replacing the posterior $p(x_0\mid x_t)$ over the $K$ sampled endpoints by the normalized forward-kernel likelihood yields (28). This is a derivative with respect to the state $x_t$; turning it into a parameter update still requires multiplying by the model's Jacobian.

</details>

---

## Appendix

### A. Mean and variance of a DDIM step

A DDIM step [[3]](https://arxiv.org/abs/2010.02502) from the grid time $t_k$ to the previous grid time $s=t_{k-1}$ uses the clean-sample and noise predictions of the introduction, $\mu_0(x_{t_k},v_\theta)=x_{t_k}-t_k\,v_\theta(x_{t_k})$ and $\mu_1(x_{t_k},v_\theta)=x_{t_k}+(1-t_k)\,v_\theta(x_{t_k})$, taken unclipped, and sets

$$
x_{s}=(1-s)\,\mu_0(x_{t_k},v_\theta)+\sqrt{s^2-\sigma_{t_k}^2}\;\mu_1(x_{t_k},v_\theta)+\sigma_{t_k}\varepsilon_{t_k},
\qquad\qquad \sigma_{t_k}^2=\eta_{\rm DDIM}^2\,\frac{s^2}{t_k^2}\Big(t_k^2-\frac{(1-t_k)^2s^2}{(1-s)^2}\Big),
$$

where $\eta_{\rm DDIM}\in[0,1]$ controls the noise. With $\eta_{\rm DDIM}=1$, $\sigma_{t_k}^2$ is the variance of $x_{s}$ given $x_{t_k}$ and $x_0$ under the Markov noising chain with the marginals of the introduction, and the step is the corresponding transition of denoising diffusion probabilistic models (DDPM) [[10]](https://arxiv.org/abs/2006.11239). Collecting terms gives $\mu_{t_{k-1}}(x_{t_k},v_\theta)=\alpha_{t_k,t_{k-1}}x_{t_k}-\beta_{t_k,t_{k-1}}v_\theta(x_{t_k})$ with

$$
\alpha_{t_k,t_{k-1}}=1-s+\sqrt{s^2-\sigma_{t_k}^2},\qquad \beta_{t_k,t_{k-1}}=t_k\,(1-s)-(1-t_k)\sqrt{s^2-\sigma_{t_k}^2}.
$$

These are the DDIM row of Table 2. Reading the step above, it keeps the full signal weight $1-s$ on $\mu_0(x_{t_k},v_\theta)$ and splits the target noise scale $s$ into a predicted part $\sqrt{s^2-\sigma_{t_k}^2}$ on $\mu_1(x_{t_k},v_\theta)$ and a fresh part $\sigma_{t_k}$, with $\big(\sqrt{s^2-\sigma_{t_k}^2}\big)^2+\sigma_{t_k}^2=s^2$. This split preserves the marginals of the noising process.

Writing $\Delta t=t_k-t_{k-1}$ for the step size, $\beta_{t_k,t_{k-1}}\ge\Delta t>0$ because $\sqrt{s^2-\sigma_{t_k}^2}\le s$. With $\eta_{\rm DDIM}=0$, $\sigma_{t_k}=0$, $\alpha_{t_k,t_{k-1}}=1$ and $\beta_{t_k,t_{k-1}}=\Delta t$: the step is the Euler step of the ODE $dx_t=v_\theta(x_t)\,dt$ and is deterministic. If the sampler clips $\mu_0(x_{t_k},v_\theta)$ to a range, the step is only piecewise linear in $v_\theta$. On clipped coordinates $\frac{\partial\mu_{t_{k-1}}(x_{t_k},v_\theta)}{\partial\theta}=-\beta_{t_k,t_{k-1}}\frac{\partial v_\theta(x_{t_k})}{\partial\theta}$ fails and (13) does not apply. At the last step $s=0$, so $\sigma_{t_k}=0$ for every $\eta_{\rm DDIM}$: that step is deterministic and cannot be scored (Section 2.2, Remark 2).

DPOK uses a noise-prediction network with the DDPM noising process $\sqrt{1-\nu^2}\,x_0+\nu\,\varepsilon$, whose noise level $\nu\in[0,1]$ is set by the DDPM schedule. Dividing this state by $\sqrt{1-\nu^2}+\nu$ and setting $t=\nu/\big(\sqrt{1-\nu^2}+\nu\big)$ maps it onto the noising process of the introduction. A DDIM step on the DDPM schedule, with its states divided in the same way, is exactly the step above between the corresponding times, with the same predictions. The formulas here therefore describe DPOK's sampler, with the network output converted to a velocity.

### B. The SDE of Flow-GRPO and its mean coefficients

Let $p_t$ denote the marginal density of $x_t$ for $t>0$; by the introduction, its score is $\nabla_x\log p_t(x)=-\big(x+(1-t)\,v(x)\big)/t$. Fix any $\zeta_t\ge0$ and consider the SDE $dx_t=\big(v(x_t)+\tfrac{\zeta_t^2}{2}\nabla_x\log p_t(x_t)\big)dt+\zeta_t\,d\mathcal B_t$, run in the direction of increasing $t$, with $\mathcal B_t$ a standard $D$-dimensional Brownian motion. It has the same marginals $p_t$ as the ODE $dx_t=v(x_t)\,dt$, provided both are started from the same marginal at some time and the dynamics are well posed. Substituting $p_t$ into the Fokker–Planck equation of the SDE, the extra drift term cancels the diffusion term, so $p_t$ solves the density equations of both.

By Anderson's reverse-time SDE formula, reversing time flips the sign of the score drift from $+\tfrac{\zeta_t^2}{2}\nabla_x\log p_t$ to $-\tfrac{\zeta_t^2}{2}\nabla_x\log p_t$. Discretizing that reverse-time SDE by Euler–Maruyama from the grid time $t_k$ to $t_{k-1}$, with step size $\Delta t=t_k-t_{k-1}$ and the learned velocity $v_\theta$ in place of $v$, gives

$$
x_{t_{k-1}}=x_{t_k}-\Delta t\Big(v_\theta(x_{t_k})-\frac{\zeta_{t_k}^2}{2}\nabla_x\log p_{t_k}(x_{t_k})\Big)+\zeta_{t_k}\sqrt{\Delta t}\,\varepsilon_{t_k},
$$

where the score at $x_{t_k}$ has been replaced by the velocity-converted estimate $-\big(x_{t_k}+(1-t_k)\,v_\theta(x_{t_k})\big)/t_k$ of (1). Collecting coefficients into $\mu_{t_{k-1}}(x_{t_k},v_\theta)=\alpha_{t_k,t_{k-1}}x_{t_k}-\beta_{t_k,t_{k-1}}v_\theta(x_{t_k})$ yields

$$
\alpha_{t_k,t_{k-1}}=1-\frac{\zeta_{t_k}^2\Delta t}{2t_k},\qquad \beta_{t_k,t_{k-1}}=\Delta t\Big(1+\frac{\zeta_{t_k}^2(1-t_k)}{2t_k}\Big),\qquad \sigma_{t_k}^2=\zeta_{t_k}^2\Delta t.
$$

These are the SDE row of Table 2. Rewriting them in the form of Appendix A, the step puts weight $1-s$ on $\mu_0(x_{t_k},v_\theta)$ and $s-\sigma_{t_k}^2/(2t_k)$ on $\mu_1(x_{t_k},v_\theta)$, so its noise split obeys $\big(s-\sigma_{t_k}^2/(2t_k)\big)^2+\sigma_{t_k}^2=s^2+O(\Delta t^2)$ instead of exactly: the discretization matches the marginals only to the order of its local error. Flow-GRPO uses $\zeta_t=\eta_{\rm F}\sqrt{t/(1-t)}$ for $0<t<1$, where $\eta_{\rm F}>0$ is a noise-level hyperparameter; substituting it gives the coefficients in (16). This schedule is singular at $t=1$, so a discrete sampler needs a finite rule for its first step or starts at an interior time. With the learned $v_\theta$ and a finite step $\Delta t$, the marginals match those of the ODE only approximately.

### C. KL regularization in DPOK and Flow-GRPO

To keep the model from drifting too far from the pretrained model while maximizing reward, both DPOK [[2]](https://arxiv.org/abs/2305.16381v3) and Flow-GRPO [[4]](https://arxiv.org/abs/2505.05470v5) add a per-step KL penalty to the transition $p_{\text{ref}}$ of the pretrained model. For two Gaussians with the same isotropic covariance $\sigma_{t_k}^2 I_D$ (at steps with $\sigma_{t_k}>0$),

$$
\mathrm{KL}\big(p_\theta(\cdot\mid x_{t_k})\,\|\,p_{\text{ref}}(\cdot\mid x_{t_k})\big)=\frac{\|\mu_{t_{k-1}}(x_{t_k},v_\theta)-\mu_{t_{k-1}}(x_{t_k},v_{\text{ref}})\|^2}{2\sigma_{t_k}^2},
$$

where $\mu_{t_{k-1}}(x_{t_k},v_{\text{ref}})$ and $v_{\text{ref}}$ are the denoising mean and velocity of the pretrained model. The penalty is evaluated at the visited states (ignoring how $\theta$ changes which states are visited, just as in Section 2.3, Remark 3), averaged over samples and summed over the trained steps, and added to the loss with a nonnegative weight.

**Implementation detail.** In DPOK's [released code](https://github.com/google-research/google-research/blob/b53e741d3a3c95db4c4346e893f1094a3d7ad599/dpok/pipeline_stable_diffusion_extended.py#L501-L523), the KL penalty is implemented as the mean squared error between the outputs of the current and pretrained networks (noise predictions in the released code). For a velocity network, $\mu_{t_{k-1}}(x_{t_k},v_\theta)-\mu_{t_{k-1}}(x_{t_k},v_{\text{ref}})=-\beta_{t_k,t_{k-1}}(v_\theta-v_{\text{ref}})$, so the exact per-step KL above equals $D\,\beta_{t_k,t_{k-1}}^2/(2\sigma_{t_k}^2)$ times the mean squared error between $v_\theta$ and $v_{\text{ref}}$; for noise predictions the factor is different but also depends on $t_k$. Dropping this factor weights the time steps differently from the exact KL divergence.

### D. ART's regression loss, mask and training schedule

In the [released implementation](https://github.com/vanzll/DiffusionART/blob/3a04447ca36a5a5c2809f657c102776b6609abec/src/visual_rl/algorithms/art.py#L62-L158), ART writes one term of the loss (22) (for $t_k>0$) as a regression onto the fixed target $\operatorname{sg}(\mu_0(x^{(i)}_{t_k},v_\theta))+t_kG$, equivalently, via (1), a velocity regression onto $\operatorname{sg}(v_\theta(x^{(i)}_{t_k}))-G$, multiplied by a detached mask $m^{(i)}\in\{0,1\}$:

$$
\begin{aligned}
\ell^{(i)}_{\rm reg}&=\frac{m^{(i)}\,t_k}{D}\big\|v_\theta(x^{(i)}_{t_k})-\operatorname{sg}(v_\theta(x^{(i)}_{t_k}))+G\big\|^2\\
&=\frac{m^{(i)}}{D\,t_k}\big\|\mu_0(x^{(i)}_{t_k},v_\theta)-\operatorname{sg}\big(\mu_0(x^{(i)}_{t_k},v_\theta)+t_kG\big)\big\|^2.
\end{aligned}
$$

Expanding the square gives $m^{(i)}\Big(-\frac{2}{D}\big\langle\mu_0(x^{(i)}_{t_k},v_\theta),\operatorname{sg}(G)\big\rangle+\frac{1}{Dt_k}\big\|\mu_0(x^{(i)}_{t_k},v_\theta)-\operatorname{sg}(\mu_0(x^{(i)}_{t_k},v_\theta))\big\|^2+\text{const}\Big)$: the added proximal term has zero gradient at sampling time (where $m^{(i)}=1$), so $-\nabla_\theta\ell^{(i)}_{\rm reg}$ equals the negative gradient in (22) there, while pulling $\mu_0(x^{(i)}_{t_k},v_\theta)$ back toward its sampling-time value after parameter updates.

Let $\Delta\mu_0^{(i)}=\mu_0(x^{(i)}_{t_k},v_\theta)-\operatorname{sg}(\mu_0(x^{(i)}_{t_k},v_\theta))$, and let $\mathrm{KL}^{(i)}$ be the coordinate average of the KL divergence between two auxiliary Gaussian transitions built at the same state from the current model and from the sampling-time model (construction in [[7](https://arxiv.org/abs/2610.12572v1), Appendix C.2]). The mask is $m^{(i)}=0$ if both $\mathrm{KL}^{(i)}\ge10^{-5}$ and $\langle\Delta\mu_0^{(i)},\,t_kG-\Delta\mu_0^{(i)}\rangle>0$, and $m^{(i)}=1$ otherwise. The second condition says that a small step of the output toward the target $\operatorname{sg}(\mu_0(x^{(i)}_{t_k},v_\theta))+t_kG$ would increase $\|\Delta\mu_0^{(i)}\|$. ART computes $G$ once, splits the samples into two disjoint minibatches, and takes one step per minibatch with the same direction $G$ and a recomputed mask.

**Algorithm 10.** One minibatch step of ART's full loss, with the trust-region mask.

```python
# Inputs: stored states x_t at t > 0, sampling-time predictions mu0_old = sg(μ_0(x_t, v_θ)),
# group direction G from Eq. (21), and aux_gaussian_kl(delta_mu0, t) returning the sum of KL
# divergences across the D coordinates of each sample.
with torch.no_grad():
    delta_mu0 = output(model, x_t, t) - mu0_old            # Δμ_0^(i) = μ_0(x_t^(i), v_θ) - sg(μ_0(x_t^(i), v_θ))
    kl = aux_gaussian_kl(delta_mu0, t) / x_t.shape[-1]      # coordinate-averaged KL^(i)
    points_outward = (delta_mu0 * (t * G - delta_mu0)).sum(-1) > 0
    m = torch.where((kl >= 1e-5) & points_outward, 0.0, 1.0) # detached trust-region mask
loss = (m / (x_t.shape[-1] * t) * ((output(model, x_t, t) - mu0_old - t * G) ** 2).sum(-1)).mean()
```

### E. The full FDFO loss (released code)

For branch $q\in\{+1,-1\}$ at a state $x_{t_k}$ with $t_k>0$, the [branch construction](https://github.com/NVlabs/finite-difference-flow-optimization/blob/740e22f5746c31a0897fbd0a0f160c072685f05c/fdfo/train_loop.py#L161-L174) uses $A^{(q)}=r^{(q)}-\bar r=q\Delta r/2$ and the target offset $\psi^{(q)}=\frac{q\Delta x/2}{\|\Delta x\|^2/(4D)+10^{-6}}$. The velocity target $\operatorname{sg}(v_\theta)-\psi^{(q)}$ corresponds to the clean-sample target $\operatorname{sg}(\mu_0(x_{t_k},v_\theta))+t_k\,\psi^{(q)}$.

Writing $\Delta\mu_0^{(q)}=\mu_0(x_{t_k},v_\theta)-\operatorname{sg}(\mu_0(x_{t_k},v_\theta))$ at a state of branch $q$, the [loss](https://github.com/NVlabs/finite-difference-flow-optimization/blob/740e22f5746c31a0897fbd0a0f160c072685f05c/fdfo/train_loop.py#L280-L301) introduces a prediction-error ratio $\rho^{(q)}$, analogous in role to the density ratio $\rho^{(i)}_{t_k}$ of Section 2.3 but distinct from it:

$$
\log\rho^{(q)}=\frac{\|t_k\,\psi^{(q)}\|^2-\|\Delta\mu_0^{(q)}-t_k\,\psi^{(q)}\|^2}{D\,t_k^2},\qquad \ell^{(q)}=-A^{(q)}\rho^{(q)}+\frac{|A^{(q)}|}{2\times0.03}(\rho^{(q)}-1)^2,
$$

where $0.03$ is the [default](https://github.com/NVlabs/finite-difference-flow-optimization/blob/740e22f5746c31a0897fbd0a0f160c072685f05c/fdfo/config.py#L19-L30) penalty coefficient. $\|t_k\,\psi^{(q)}\|^2$ is the squared error of the sampling-time prediction with respect to the target, and $\|\Delta\mu_0^{(q)}-t_k\,\psi^{(q)}\|^2$ is that of the current prediction, so $\rho^{(q)}>1$ when the current prediction is closer to the target. Differentiating,

$$
-\nabla_\theta\ell^{(q)}=\frac{2\rho^{(q)}}{D\,t_k^2}\Big(A^{(q)}-\frac{|A^{(q)}|}{0.03}(\rho^{(q)}-1)\Big)\Big(\frac{\partial\mu_0(x_{t_k},v_\theta)}{\partial\theta}\Big)^{\!\top}\big(t_k\,\psi^{(q)}-\Delta\mu_0^{(q)}\big).
$$

At sampling time $\Delta\mu_0^{(q)}=0$ and $\rho^{(q)}=1$, which gives $\frac{2}{Dt_k}\Big(\frac{\partial\mu_0(x_{t_k},v_\theta)}{\partial\theta}\Big)^{\!\top}A^{(q)}\psi^{(q)}$ with $A^{(q)}\psi^{(q)}=\frac{\Delta r\,\Delta x}{\|\Delta x\|^2/D+4\times10^{-6}}=H$ of (23); this is (24).

**Algorithm 11.** FDFO's full loss for one branch, as released.

```python
# Inputs: stored state(s) x_t of branch q in {+1, -1} at t > 0, sampling-time prediction
# mu0_old = sg(μ_0(x_t, v_θ)), endpoint difference dx = x^(+) - x^(-), and reward difference dr = r^(+) - r^(-).
def fdfo_loss(model, x_t, t, mu0_old, q, dx, dr, penalty=0.03):
    A_q = q * dr / 2                                      # branch advantage r^(q) - r̄
    psi_q = (q * dx / 2) / ((dx ** 2).mean() / 4 + 1e-6)  # target offset; A_q * psi_q equals H in Eq. (23)
    D = x_t.shape[-1]
    err_old = ((t * psi_q) ** 2).sum(-1)                  # sampling-time squared error to the target
    err_new = ((output(model, x_t, t) - mu0_old - t * psi_q) ** 2).sum(-1)
    rho = torch.exp((err_old - err_new) / (D * t ** 2))
    return (-A_q * rho + abs(A_q) / (2 * penalty) * (rho - 1) ** 2).mean()
```

### F. ART vs. FDFO on one pair and shared limitations of group-wise updates

**Comparison on one pair ($K=2$, $\Delta r\ne0$, $\Delta x\ne0$).** Evaluating (21) and (23) on the same pair gives $G=\operatorname{sign}(\Delta r)\sqrt D\,\Delta x/\|\Delta x\|$ and $H=\frac{|\Delta r|\,\operatorname{RMS}(\Delta x)}{Z}\,G$. The output-space directions of ART and FDFO are parallel, but their parameter updates still differ. Comparing the sampling-time negative gradient of (22) with (24), FDFO weights each state by an extra factor $1/t_k$, so after summing over time steps the two updates are generally not parallel. They also differ in magnitude and in how the samples are constructed, and they impose different off-policy trust-region constraints after sampling time (Appendices D and E).

**Variance of $\hat C$ in high dimension.** For $K\ge2$ i.i.d. samples, write $\tilde x^{(i)}=x^{(i)}-\mathbb E[x]$ and $\tilde r^{(i)}=r^{(i)}-\mathbb E[r]$. Centering (20) around the population means gives

$$
\begin{aligned}
\hat C&=\frac{1}{K-1}\Big(\sum_{i=1}^K\tilde r^{(i)}\tilde x^{(i)}-\frac1K\sum_{i=1}^K\tilde r^{(i)}\sum_{j=1}^K\tilde x^{(j)}\Big)\\
&=\frac1K\sum_{i=1}^K\tilde r^{(i)}\tilde x^{(i)}-\frac{1}{K(K-1)}\sum_{j\ne l}\tilde r^{(j)}\tilde x^{(l)}.
\end{aligned}
$$

For independent samples the centered first sum $\frac1K\sum_i(\tilde r^{(i)}\tilde x^{(i)}-\operatorname{Cov}(x,r))$ and the second sum are uncorrelated: in every cross term $\mathbb E\big[(\tilde r^{(i)}\tilde x^{(i)}-\operatorname{Cov}(x,r))^\top\tilde r^{(j)}\tilde x^{(l)}\big]$ with $j\ne l$, at least one of $j,l$ differs from $i$ and contributes an independent zero-mean factor. Adding the expected squared norms of the two sums (assuming finite fourth moments, and noting that in the double sum only the pairings $(j,l)$ with $(j,l)$ and with $(l,j)$ have nonzero expectation) gives the exact mean squared error

$$
\mathbb E\big[\|\hat C-\operatorname{Cov}(x,r)\|^2\big]=\frac{\mathbb E\big[\tilde r^2\|\tilde x\|^2\big]-\|\operatorname{Cov}(x,r)\|^2}{K}+\frac{\operatorname{Var}(r)\,\mathbb E\big[\|\tilde x\|^2\big]+\|\operatorname{Cov}(x,r)\|^2}{K(K-1)},
$$

where $\operatorname{Var}(r)=\mathbb E[\tilde r^2]$ is the variance of the reward. For $x\sim\mathcal N(\mu_0(\theta),\sigma^2I_D)$ ($\sigma>0$) and a linear reward along one coordinate, $r(x)=e_1^\top x$ (where $e_1$ is the first standard basis vector), $\operatorname{Cov}(x,r)=\sigma^2e_1$, $\operatorname{Var}(r)=\sigma^2$, $\mathbb E[\|\tilde x\|^2]=D\sigma^2$, and splitting $\|\tilde x\|^2=(e_1^\top\tilde x)^2+\|\tilde x-(e_1^\top\tilde x)e_1\|^2$ into independent parts yields $\mathbb E[\tilde r^2\|\tilde x\|^2]=3\sigma^4+(D-1)\sigma^4=(D+2)\sigma^4$, so

$$
\frac{\mathbb E\big[\|\hat C-\operatorname{Cov}(x,r)\|^2\big]}{\|\operatorname{Cov}(x,r)\|^2}=\frac{D+1}{K-1}.
$$

In general, the error is governed by $\mathbb E[\|\tilde x\|^2]$ (the sum of coordinate variances): when coordinates are correlated on a low-dimensional manifold, the effective dimension replaces $D$. In the isotropic linear-reward example above, shrinking the step size by $(K-1)/(D+K)$ minimizes the one-step mean squared error and prevents overshooting, but it leaves the multi-step signal-to-noise ratio unchanged because signal and noise both scale with the step size. (Moreover, $\hat C$ is a linear combination of the $K$ centered samples $x^{(i)}-\bar x$, which sum to zero and span a subspace of dimension at most $K-1$; this does not block multi-step optimization as long as fresh groups are drawn, since $\mathbb E[\hat C]=\operatorname{Cov}(x,r)$.)

**Scale across prompts.** Applying the triangle inequality and the Cauchy–Schwarz inequality to (20) bounds the length of $\hat C$ by the product of empirical reward spread and sample spread:

$$
\|\hat C\|\le\frac{1}{K-1}\sum_{i=1}^K\big|r^{(i)}-\bar r\big|\,\big\|x^{(i)}-\bar x\big\|\le\frac{K}{K-1}\,\operatorname{std}(r)\,\sqrt{\frac1K\sum_{i=1}^K\big\|x^{(i)}-\bar x\big\|^2},
$$

with exact equality at $K=2$. In the isotropic Gaussian example above, rescaling the linear reward to variance $\operatorname{Var}(r)$ gives $\mathbb E[\|\hat C\|^2]=\big(1+\frac{D+1}{K-1}\big)\operatorname{Var}(r)\,\sigma^2$. At fixed $\operatorname{Var}(r)$ in the Gaussian model with $\Sigma=\sigma^2I_D$, dividing by $\sigma^2$ in $d=\Sigma^{-1}\operatorname{Cov}(x,r)$ turns the sample-spread scaling from $\sigma$ into $1/\sigma$; without $\Sigma^{-1}$, raw $\hat C$ grows with both spreads.

**Missing $\Sigma^{-1}$ and singular $\hat\Sigma$.** Take $D=2$, $x\sim\mathcal N\big(\mu_0(\theta),\operatorname{diag}(1,100)\big)$ (a diagonal matrix with entries $1$ and $100$) and $r(x)=e_1^\top x+e_2^\top x$. The true gradient with respect to $\mu_0(\theta)$ is $d=\Sigma^{-1}\operatorname{Cov}(x,r)=(1,1)^\top$, whereas $\operatorname{Cov}(x,r)=(1,100)^\top$ tilts almost completely toward the high-variance coordinate. Nor can $\Sigma$ be estimated without regularization from the same $K$ samples: the unregularized sample covariance matrix $\hat\Sigma=\frac{1}{K-1}\sum_{i=1}^K(x^{(i)}-\bar x)(x^{(i)}-\bar x)^\top\in\mathbb R^{D\times D}$ is a sum of $K$ rank-one matrices whose vectors sum to zero, so

$$
\operatorname{rank}(\hat\Sigma)\le K-1,
$$

which is singular whenever $K\le D$. Even for a known full $D\times D$ covariance, applying $\Sigma^{-1}$ requires a linear solve (only a diagonal $\Sigma$ reduces to coordinate-wise division).

**Parameter-dependent covariance $\Sigma_\theta$.** Even if a diffusion endpoint were approximated by a Gaussian $\mathcal N(\mu_0(\theta),\Sigma_\theta)$ (with symmetric $\Sigma_\theta\succ0$), changing $\theta$ generally changes $\Sigma_\theta$ as well as $\mu_0(\theta)$. Differentiating $\log\mathcal N(x;\mu_0(\theta),\Sigma_\theta)=-\frac12(x-\mu_0(\theta))^\top\Sigma_\theta^{-1}(x-\mu_0(\theta))-\frac12\log\det\Sigma_\theta+\text{const}$ with respect to any component of $\theta$ (writing $\partial_\theta$ for that partial derivative, $\det$ for the determinant and $\operatorname{tr}$ for the trace) adds a second term to (18):

$$
\partial_\theta\log p_\theta(x)=(\partial_\theta\mu_0(\theta))^\top\Sigma_\theta^{-1}(x-\mu_0(\theta))+\frac12\operatorname{tr}\!\left(\Sigma_\theta^{-1}(\partial_\theta\Sigma_\theta)\Big(\Sigma_\theta^{-1}(x-\mu_0(\theta))(x-\mu_0(\theta))^\top-I_D\Big)\right).
$$

Assuming enough integrability to differentiate under the expectation, substituting into (7) adds $\frac12\operatorname{tr}\!\big(\Sigma_\theta^{-1}(\partial_\theta\Sigma_\theta)\Sigma_\theta^{-1}\operatorname{Cov}\big((x-\mu_0(\theta))(x-\mu_0(\theta))^\top,r\big)\big)$ to $\partial_\theta R$. For example, when $D=1$, $x\sim\mathcal N(0,\Sigma_\theta)$ (fixed mean, variable variance with $\partial_\theta\Sigma_\theta\ne0$) and $r(x)=x^2$, we have $R(\theta)=\Sigma_\theta$ and $\partial_\theta R=\partial_\theta\Sigma_\theta\ne0$, yet $\operatorname{Cov}(x,x^2)=\mathbb E[x^3]=0$: $\operatorname{Cov}(x,r)$ misses the entire gradient, which comes solely from the trace term.

---

## References

1. R. J. Williams (1992). [Simple statistical gradient-following algorithms for connectionist reinforcement learning](https://doi.org/10.1007/BF00992696). *Machine Learning* 8, 229–256.
2. Y. Fan et al. (2023). [DPOK: Reinforcement Learning for Fine-tuning Text-to-Image Diffusion Models](https://arxiv.org/abs/2305.16381v3). *NeurIPS*.
3. J. Song, C. Meng and S. Ermon (2021). [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502). *ICLR*.
4. J. Liu et al. (2025). [Flow-GRPO: Training Flow Matching Models via Online RL](https://arxiv.org/abs/2505.05470v5). arXiv:2505.05470.
5. J. Schulman et al. (2017). [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). arXiv:1707.06347.
6. A. Ahmadian et al. (2024). [Back to Basics: Revisiting REINFORCE-Style Optimization for Learning from Human Feedback in LLMs](https://aclanthology.org/2024.acl-long.662/). *ACL*.
7. Z. Wan et al. (2026). [DiffusionART: Efficient, Stable and Scalable Reinforcement of Diffusion Models](https://arxiv.org/abs/2610.12572v1). arXiv:2610.12572.
8. D. McAllister et al. (2026). [Finite Difference Flow Optimization for RL Post-Training of Text-to-Image Models](https://arxiv.org/abs/2603.12893v2). arXiv:2603.12893.
9. Y. Xu et al. (2026). [Designing Reinforcement Learning for Diffusion Models: A Unified Path-Space View](https://arxiv.org/abs/2608.14430v3). arXiv:2608.14430.
10. J. Ho, A. Jain and P. Abbeel (2020). [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239). *NeurIPS*.
