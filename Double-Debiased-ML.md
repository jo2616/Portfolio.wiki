
### Table of Contents
1. [Double/Debiased ML](#1-double/debiased-ml)


------

## 1. Double/Debiased ML<sup name="a1">[[1]](#f1)</sup>



Double / debiased machine learning [Chernozhukov et al. (2018)](https://doi.org/10.1111/ectj.12097) for

* Partially linear regression models (PLR)
* Partially linear IV regression models (PLIV)
* Interactive regression models (IRM)
* Interactive IV regression models (IIVM)

The object-oriented implementation of DoubleML is very flexible. The model classes DoubleMLPLR, DoubleMLPLIV, DoubleMLIRM and DoubleIIVM implement the estimation of the nuisance functions via machine learning methods and the computation of the Neyman orthogonal score function. All other functionalities are implemented in the abstract base class DoubleML. In particular functionalities to estimate double machine learning models and to perform statistical inference via the methods fit, bootstrap, confint, p_adjust and tune.


### 1.1 Data Generating Process

We consider the following partially linear model

$$y_i = \theta_0d_i + g_0(x_i) + \zeta_i , \qquad \zeta_i \sim N(0,1),\\
d_i = m_0(x_i) + v_i , \qquad v_i \sim N(0,1),$$

![equation](https://latex.codecogs.com/gif.image?%5Cdpi%7B110%7D%5Cbegin%7B%7D$$y_i=%5Ctheta_0d_i&plus;g_0(x_i)&plus;%5Czeta_i,%5Cqquad&%5Czeta_i%5Csim%20N(0,1),%5C%5Cd_i=m_0(x_i)&plus;v_i,%5Cqquad&v_i%5Csim%20N(0,1),%5Cend%7B%7D)


with covariates $x_i \sim N(0,\Sigma)$, where $\Sigma$ is a matrix with entries $\Sigma_kj = 0.7^{|j-k|}$. We are interested in performing valid inference on the causal parameter $\theta_0$. The true parameter $\theta_0$ is set to 0.5 in our simulation experiment.

The nuisance functions are give by
$$m_0(x_i) = x_{i,1} + \dfrac{1}{4} \dfrac{exp(x_{i,3})}{1+exp(x_{i,3})},
g_0(x_i) = {exp(x_{i,1})/{1+exp(x_{i,1})}} + 1/4 x_{i,3}
$$






<br />
<br />

### Citation

<sub name="f1">[1]</sub> Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2017). Double/Debiased Machine Learning for Treatment and Causal Parameters. (https://doi.org/10.48550/arXiv.1608.00060). [↩](#a1)

[Back to top](#table-of-contents)

-----