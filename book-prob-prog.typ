#import "lib/lib.typ": *

#cover(info)
#contents(depth: 1, info: info)

#let chapter(filename) = {
  include filename
  context counter(heading).update(0)
}

#chapter("01-概率编程导论.typ")
#chapter("02-线性回归上.typ")
#chapter("03-模型评估与选择.typ")
#chapter("04-线性回归下.typ")
#chapter("05-线性分类.typ")
#chapter("06-多项式交互与正则化.typ")
#chapter("07-分层模型.typ")
#chapter("08-混合模型.typ")
#chapter("09-高斯过程.typ")
#chapter("10-泊松过程与Cox过程.typ")
#chapter("11-近似推断.typ")
#chapter("12-MCMC与NUTS.typ")
#chapter("13-样本诊断.typ")
#chapter("14-因果推断专题.typ")
