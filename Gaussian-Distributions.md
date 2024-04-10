

### Table of Contents
1. [Multivariate Normal Distribution](#1-multivariate-normal-distribution)
   * 1.1 [Univariate normal distribution](#11-univariate-normal-distribution)
   * 1.2 [Multivariate normal distribution](#12-multivariate-normal-distribution)
   * 1.3 [Affine transformations of the multivariate normal](#13-affine-transformations-of-the-multivariate-normal)
2. [Sampling from a Multivariate Normal](#2-sampling-from-a-multivariate-normal)
3. [Marginal and Conditional Normal Distributions](#3-marginal-and-conditional-normal-distributions)
   * 3.1 [Marginal distribution](#31-marginal-distribution)
   * 3.2 [Conditional distribution](#32-conditional-distribution)


[References](#references)

------

### 1. Multivariate Normal Distribution

 This post will introduce the multivariate normal (multivariate Gaussian) distribution. It illustrates how to represent, visualize, sample, and compute conditionals and marginals from this distribution.

This post assumes a basic understanding of probability theory, probability distributions and linear algebra. 


#### 1.2 Univariate normal distribution

The normal distribution, also known as the Gaussian distribution, is so called because its based on the [Gaussian function](https://en.wikipedia.org/wiki/Gaussian_function). This distribution is defined by two parameters: the [mean](https://en.wikipedia.org/wiki/Mean), $\mu$, which is the expected value of the distribution, and the [standard deviation](https://en.wikipedia.org/wiki/Standard_deviation), $\sigma$, which corresponds to the expected deviation from the mean. The square of the standard deviation is typically referred to as the [variance](https://en.wikipedia.org/wiki/Variance), $\sigma^2$. We denote this distribution as:
$$N(\mu,\sigma^2)$$

Given this mean and variance, we can calculate the PDF of the normal distribution with the normalized Gaussian function. 



[Back to top](#table-of-contents)

-----
