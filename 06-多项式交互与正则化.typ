#import "lib/lib.typ": *
#show: chapter-style.with(title: "多项式、交互与正则化", info: info)


上一讲我们从预测角度比较了模型；这一讲处理另一类问题——模型的复杂度。先看用多项式拟合曲线会发生什么，再引入交互项，最后用正则化给复杂度设上界。

= 多项式回归
<多项式回归>

使用线性回归模型拟合曲线的一种方法是建立一个多项式

$ μ = sum_(i = 0)^m β_i x^i $

如二次多项式回归

$ μ = β_0 + β_1 x + β_2 x^2 $

使用 Anscombe 四重奏的第二组构建模型

```python
x_2 = ans.query("group == 'II'")["x"].to_numpy().flatten()
y_2 = ans.query("group == 'II'")["y"].to_numpy().flatten()
x_2 -= x_2.mean()

with pm.Model() as ans_poly:
    α = pm.Normal("α", mu=y_2.mean(), sigma=1)
    β1 = pm.Normal("β1", mu=0, sigma=1)
    β2 = pm.Normal("β2", mu=0, sigma=1)
    ϵ = pm.HalfCauchy("ϵ", 5)
    μ = α + β1 * x_2 + β2 * x_2**2

    pm.Normal("y_pred", mu=μ, sigma=ϵ, observed=y_2)
    idata_poly = pm.sample(2000)
```

这里的系数$β$不再是斜率，交互作用取决于$x$的区间。原则上，我们可使用多项式回归来拟合一个任意的复杂模型。但在实践中，阶数高于$3$的多项式一般不是很有用的模型，任何真实的数据集都会包含噪声。一个任意的过于复杂的模型会拟合噪声，导致糟糕的预测。这就是所谓的过拟合（overfitting），是统计学和机器学习中普遍存在的现象。此时可另选其他模型，如 Gaussian 过程。

#figure(
  image("images/bbap/bap-04-ans-poly-fit.png", width: 40%),
  caption: "Anscombe 第二组",
)

= 交互作用

对多元模型，很多时候还需考虑变量间的交互作用，引入交叉项

$ μ = α + β_1 x_1 + β_2 x_2 + β_3 x_1 x_2 $

重写可得

$
  μ & = α + underbrace((β_1 + β_3 x_2), "slope of" x_1) x_1 + β_2 x_2 \
  μ & = α + β_1 x_1 + underbrace((β_2 + β_3 x_1), "slope of" x_2)
$

这向我们展示了以下视角

- 交互项可理解为一个线性模型。故均值$μ$是一个线性模型
- 交互作用是对称的
- 没有交互作用的多元回归模型中，得到的是一个超平面，而交互项在超平面中引入了曲率

= 正则化
<正则化>

使用有信息量和弱信息量的先验是在模型中引入偏差的一种方式，若操作得当，这可能非常好，因为偏差可防止过拟合，这种想法被称为正则化（regularization）。正则化通常采取的形式是对模型中的参数进行惩罚。这是一种减少模型所能表示的信息的方式，从而减少模型捕获噪声而非信号的机会。

在 Non-Bayesian 统计学中，正则化思想的形式是对最小二乘估计（LSE）的两种修改，称为岭回归和套索回归。岭和套索回归的经典版本对应的是单点估计，而 Bayes 版本则给出了一个完整的后验分布作为结果。

== Ridge & Lasso

从 Bayesian 的角度来看，岭回归可解释为对$β$系数使用 Gaussian 分布，并以很小标准差将系数推向$β$。从这个意义上说，Bayesian 线性模型都做了类似于岭回归的处理。

由

$ hat(θ) = arg min_θ L(θ)+λ θ^⊤ θ $

有$pdv(, θ) L(θ) + 2λ θ = 0$，即

$ 2𝑿^⊤ X hat(θ) - 2𝑿^⊤ Y +2λ hat(θ) = 0 $

得

$ hat(θ) =(𝑿^⊤ X + λ 𝑰)^(-1)𝑿^⊤ Y $

可以看到，这个正则化参数和 MAP 结果不谋而合。利用$ℓ_2$-范数进行正则化不仅可以使模型选择$θ$较小的参数，同时也可避免$𝑿^⊤ X$不可逆的问题。

套索回归可以解释为从一个对$β$系数具有 Laplace 先验的模型中计算出的后验的 MAP。$ℓ_1$正则化相当于

$
  arg min_θ L(θ) \
  s.t. norm(θ)_1 < C
$

另外，$ℓ_1$正则化对应的 Laplace 分布的 PDF 与正态分布的 PDF 在表达式以及图像上都十分相似，但 Laplace 导数在$0$处没有定义。与 Gaussian 分布相比，Laplace 分布的概率集中在更接近$0$的地方。由于有这个$0$的峰值，我们希望先验能够诱导稀疏性，即，创建一个有很多参数的模型，先验会自动使大部分参数为$0$，只保留对模型输出有贡献的相关变量。不幸的是，Bayesian 套索并非这样工作的，主要是因为要想有很多参数，Laplace 先验就会强迫非$0$参数变小。

综上，可得到 2 条结论

- LSE 误差 + $ℓ_2$ 正则项 ≡ Gaussian 噪声先验下的 MAP 解
- LSE 误差 + $ℓ_1$ 正则项 ≡ Laplacian 噪声先验下的 MAP 解

== Laplace 分布

#definition[
  Laplace 分布又称双指数分布，是指数分布完全相同的两个独立变量之间差值的分布。其 PDF 为
  $ f(x) = frac(1, 2b) exp(-frac(|x - μ|, b)) $
  其均值为$μ$，方差为$2b^2$。
]

#sgrid(
  figure(
    image("images/distrib/distrib_laplace_pdf.png", width: 90%),
    caption: "PDF",
  ),
  figure(
    image("images/distrib/distrib_laplace_cdf.png", width: 90%),
    caption: "CDF",
  ),
  columns: (200pt,) * 2,
  gutter: 2pt,
  caption: "Laplace分布",
)

*本讲小结：* ① 多项式用特征变换拟合曲线，阶数过高会过拟合；② 交互项 = 一个变量的斜率随另一个变量变化，在超平面上引入曲率；③ 正则化（Ridge / Lasso）等价于给系数加 Gaussian / Laplace 先验，Bayesian 版本给出完整后验。
