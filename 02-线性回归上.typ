#import "lib/lib.typ": *
#show: chapter-style.with(title: "线性回归（上）", info: info)

= 简单线性回归
<简单线性回归>

对线性方程

$ y_i = α + x_i β $

参数$β$是控制着线性关系的斜率，$α$称为截距，告诉我们当$x_i = 0$时的$y$。

有几种方法可找到线性模型的参数，其中一种为最小二乘估计（least squares estimation，LSE）。LSE 返回观察值和预测值之间最小的均方误差。这种表达中，估计$α$和$β$的问题是一个优化问题。最优化的另一种方法是生成一个完全概率的模型。以概率论的方式思考给我们带来了几个优势：

- 可获得$α$和$β$的最优值
- 可估计对参数值的不确定性

#tip[
  使用 LSE 得出的点估算值将与 Bayesian 线性回归的最大后验值（后验值的众数）一致。
]

而优化方法则需要额外的工作来提供这些信息。对更广义的形式，有

$ y ∼ 𝒩(α + x β, σ) $

即，数据向量被假设为 Gaussian 分布，均值为$α + x β$，标准差（噪声）为$σ$。由于不知道$α, β, σ$的值，我们必须为它们设置先验分布。

当为线性模型设置先验时，我们通常假设它们是独立的。这一假设极大地简化了先验的设置，因为我们需要设置三个先验而非一个联合先验。至少原则上，$α$和$β$可以取实线上的任意值，因此通常对它们使用正态先验。对于$α$的先验，我们可通过将该值设置为数据标度相对较高的值，使用一个非常扁平的 Gaussian。对许多问题，我们至少可先验地知道斜率的正负。由于$σ$是正数，通常对其使用 HalfNormal 或 Exponential 先验。我们可在变量$y$的标度上设置一个大的值$σ$。这些模糊的先验保证了先验对后验的影响非常小，这很容易被数据克服。HalfNormal 分布替代选择有均匀分布或 HalfCauchy 分布。

- HalfCauchy 分布通常可作为一个很好的正则先验
- 在参数的硬边界的限制已知时，可使用均匀分布
- 若想围绕标准差的某个特定值使用强先验，可使用 Gamma 分布

== 自行车租赁

现在我们从非常简单的想法开始；我们有一个城市的温度和租赁自行车数量的记录。我们想要对温度和租赁自行车数量之间的关系进行建模。

#figure(
  image("images/bbap/bap-04-bike.png", width: 45%),
  caption: "自行车租赁数据集",
)

```python
with pm.Model() as model_lb:
    α = pm.Normal("α", mu=0, sigma=100)
    β = pm.Normal("β", mu=0, sigma=10)
    σ = pm.HalfCauchy("σ", 10)
    μ = pm.Deterministic("μ", α + β * bikes.temperature)
    y_pred = pm.Normal("y_pred", mu=μ, sigma=σ, observed=bikes.rented)
    idata_lb = pm.sample(random_seed=123)
```

== 解释后验均值

为了探索我们的推理结果，我们将生成后验图，但省略确定性变量 $μ$，否则我们会得到很多图，每个图对应一个温度值。

```python
az.plot_posterior(idata_lb, var_names=['~μ'])
```

#figure(
  image("images/bbap/bap-04-bike-post.png", width: 60%),
  caption: "自行车租赁的后验分布",
) <bike-post>

从@bike-post 中，我们可以看到$α$、$β$和$σ$的边际后验分布。若我们只读取每个分布的均值，例如$μ = 69 + 7.9X$，根据这些信息，我们可以说温度为 0 时租赁自行车的期望值为 69，并且对于每个温度度，租赁自行车的数量增加了7.9。因此，在 28 度的温度下，我们预计租用 69 + 7.9 ∗ 28 ≈ 278 辆自行车。这是我们的预期，但后验也告诉我们这一估计的不确定性。如，$β$ 的 94% HDI 为 (6.1, 9.7)，因此对于每度温度，租赁自行车的数量可能会从 6 辆增加到大约 10 辆。此外，即使我们忽略后验不确定性，只关注意味着，我们对租赁自行车的数量仍然存在不确定性，因为我们的$σ$值为 170。

现在让我们创建一些图来帮助我们可视化这些参数的组合不确定性。让我们从两个均值图开始（@bike-lines）。两者都是租赁自行车平均数量与温度的关系图。不同之处在于我们如何表示不确定性。我们展示了两种流行的方法。在左子图中，我们从后验中获取 50 个样本，并将它们绘制为单独的线。在右子图中，我们取所有可用的后验样本作为$μ$并使用它们来计算 94% HDI。

```python
posterior = az.extract(idata_lb, num_samples=50)
x_plot = xr.DataArray(
    np.linspace(bikes.temperature.min(), bikes.temperature.max(), 50),
    dims="plot_id",
)
mean_line = posterior["α"].mean() + posterior["β"].mean() * x_plot
lines = posterior["α"] + posterior["β"] * x_plot
hdi_lines = az.hdi(idata_lb.posterior["μ"])

fig, axes0 = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
lines_ = axes0[0].plot(x_plot, lines.T, c="C1", alpha=0.2, label="lines")
plt.setp(lines_[1:], label="_")
axes0[0].set(ylabel="rented bikes")

idx_bike = np.argsort(bikes.temperature.values)
axes0[1].fill_between(
    bikes.temperature[idx_bike],
    hdi_lines["μ"][:, 0][idx_bike],
    hdi_lines["μ"][:, 1][idx_bike],
    color="C1",
    label="HDI",
    alpha=0.5,
)
for ax0 in axes0.flatten():
    ax0.plot(bikes.temperature, bikes.rented, "C2.", zorder=-3)
    ax0.plot(x_plot, mean_line, c="C0", label="mean line")
    ax0.set(xlabel="temperature")
    ax0.legend()
```

#figure(
  image("images/bbap/bap-04-bike-lines.png", width: 60%),
  caption: "自行车租赁的线性模型",
) <bike-lines>\

@bike-lines 传达了基本相同的信息，但一个将不确定性表示为一组线，另一个表示为阴影区域。请注意，若重复代码来生成绘图，您将得到不同的线，因为我们是从后验中采样的。然而，阴影区域将是相同的，因为我们正在使用所有可用的后验样本。

要强调的是，有不同的方法来表示不确定性。哪一个更好？像往常一样，这取决于上下文。阴影区域是一个不错的选择；它很常见，并且计算和解释都很简单。除非有特殊原因需要显示单个后部样本，否则阴影区域可能是首选。

== 解释后验预测

若我们不仅对预期均值感兴趣，而且想根据预测（即租赁自行车）来思考怎么办？好吧，为此，我们可以进行后验预测采样。

```python
pm.sample_posterior_predictive(idata_lb, model=model_lb, extend_inferencedata=True)
```

@bike-pred 中的黑线是租赁自行车数量的均值。这与@bike-lines 中的相同。新元素是代表租赁自行车中心 50%（分位数 0.25 和 0.75）的深灰色带和代表中心 94%（分位数 0.03 和 0.97）的浅灰色带。不过，我们的模型预测自行车数量为负，因为我们对 `model_lb`中的可能性使用正态分布。一个肮脏的修复可能是将预测值限制为低于 0。后续我们将改进这个模型以避免无意义的预测。

#figure(
  image("images/bbap/bap-04-bike-pred.png", width: 45%),
  caption: "自行车租赁的后验预测",
) <bike-pred>

```python
from scipy import interpolate

mean_line = idata_lb.posterior["μ"].mean(("chain", "draw"))
temperatures = np.random.normal(bikes.temperature.values, 0.01)
idx = np.argsort(temperatures)
x = np.linspace(temperatures.min(), temperatures.max(), 15)
y_pred_q = idata_lb.posterior_predictive["y_pred"].quantile(
    [0.03, 0.97, 0.25, 0.75], dim=["chain", "draw"]
)
y_hat_bounds = iter(
    [PchipInterpolator(temperatures[idx], y_pred_q[i][idx])(x) for i in range(4)]
)

_, ax = plt.subplots(figsize=(12, 5))
ax.plot(bikes.temperature, bikes.rented, "C2.", zorder=-3)
ax.plot(bikes.temperature[idx], mean_line[idx], c="C0")
for lb, ub in zip(y_hat_bounds, y_hat_bounds):
    ax.fill_between(x, lb, ub, color="C1", alpha=0.5)

ax.set(xlabel="temperature", ylabel="rented bikes")
```

