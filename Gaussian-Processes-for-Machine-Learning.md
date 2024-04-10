
This post explores some concepts behind Gaussian processes, such as stochastic processes and the kernel function. We will build up deeper understanding of Gaussian process regression by implementing them from scratch using Python and NumPy. 

The second portion of this post [demonstrates how to fit a Gaussian process kernel]() with [Tensorflow probability](https://www.tensorflow.org/probability/).

In what follows I assume familiarity with basic probability and linear algebra especially in the context of multivariate Gaussian distributions. Have a look at [this post](https://github.com/jo2616/Portfolio/wiki/Gaussian-Distributions) if you need a refresher on the Gaussian distribution. 



------


### Table of Contents
1. [Stochastic Process](#1-stochastic-process)
   * 1.1 [Stochastic processes as distributions over functions](#11-stochastic-processes-as-distributions-over-functions)
2. [Gaussian Processes](#2-gaussian-processes)
   * 2.1 [Covariance function as prior](#21-covariance-function-as-prior)
   * 2.2 [Sampling from prior](#22-sampling-from-prior)
3. [Gaussian Processes for Regression](#3-gaussian-processes-for-regression)
   * 3.1 [Predictions from posterior](#31-predictions-from-posterior)
4. [Noisy Observations](#4-noisy-observations)
5. [Exploring Kernels](#5-exploring-kernels)

[References](#references)

------


## 1. Stochastic Process

[Stochastic processes](https://en.wikipedia.org/wiki/Stochastic_process) typically describe systems randomly changing over time. The processes are [stochastic](https://en.wikipedia.org/wiki/Stochastic)due to the uncertainty in the system. Even if the starting point is known, there are several directions in which the processes can evolve.

An example of a stochastic process that you might have come across is the model of [Brownian motion](https://en.wikipedia.org/wiki/Brownian_motion) (also known as [Wiener process](https://en.wikipedia.org/wiki/Wiener_process)). Brownian motion is the random motion of particles suspended in a fluid. It can be seen as a continuous [random walk](https://en.wikipedia.org/wiki/Random_walk)where a particle moves around in the fluid due to other particles randomly bumping into it. We can simulate this process over time $t$ in 1 dimension $d$ by starting out at position 0 and moving the particle over a certain amount of time $\Delta t$ with a random distance $\Delta d$ from the previous position. The random distance is sampled from a [normal distribution](https://en.wikipedia.org/wiki/Normal_distribution) with mean, $0$, and variance $\Delta t$. Sampling $\Delta d$ from this normal distribution is denoted as $\Delta d \sim N(0,\Delta t)$. The position $d(t)$ at time $t$ evolves as $d(t+ \Delta t) = d(t) + \Delta d$.

We simulate 5 different paths of Brownian motion in the following figure, each path is illustrated with a different color.

```
# 1D simulation of the Brownian motion process
total_time = 1
nb_steps = 75
delta_t = total_time / nb_steps
nb_processes = 5  # Simulate 5 different motions
mean = 0.  # Mean of each movement
stdev = np.sqrt(delta_t)  # Standard deviation of each movement

# Simulate the brownian motions in a 1D space by cumulatively
#  making a new movement delta_d
distances = np.cumsum(
    # Move randomly from current location to N(0, delta_t)
    np.random.normal(
        mean, stdev, (nb_processes, nb_steps)),
    axis=1)

plt.figure(figsize=(6, 4))
# Make the plots
t = np.arange(0, total_time, delta_t)
for i in range(nb_processes):
    plt.plot(t, distances[i,:])
plt.title((
    'Brownian motion process\n '
    'Position over time for 5 independent realizations'))
plt.xlabel('$t$ (time)', fontsize=13)
plt.ylabel('$d$ (position)', fontsize=13)
plt.xlim([-0, 1])
plt.tight_layout()
plt.show()
```

<p align="center"><img src="https://github.com/jo2616/Portfolio/blob/main/dependencies/brownian-motion-process.png"></p>



[Back to top](#table-of-contents)

-----


### 1.1 Stochastic processes as distributions over functions


Notice in the figure above that the stochastic process can lead to different paths, also known as realizations of the process. Each realization defines a position $d$ for every possible timestep $t$. Every realization thus corresponds to a function $f(t) = d$.

This means that a stochastic process can be interpreted as a random distribution over functions. We can sample a realization of a function from a stochastic process. However each realized function can be different due to the randomness of the stochastic process.

Like the model of Brownian motion, Gaussian processes are stochastic processes. In fact, the Brownian motion process can be reformulated as a Gaussian process<sup name="a1">[[1]](#f1)</sup>.


[Back to top](#table-of-contents)

-----

## 2. Gaussian Processes

Gaussian processes are distributions over functions $f(x)$ of which the distribution is defined by a mean function $m(x)$ and [positive definite](https://en.wikipedia.org/wiki/Definite_matrix) covariance function $k(x,x^ \prime)$, with $x$ the function values and $(x,x^ \prime)$ all possible pairs in the input [domain](https://en.wikipedia.org/wiki/Domain_of_a_function):

$$f(x) \sim GP(m(x),k(x,x^ \prime))$$

where for any finite subset $X = {x_1, \cdots x_n}$ of the domain of $x$, the [marginal distribution](https://en.wikipedia.org/wiki/Marginal_distribution) is a [multivariate Gaussian](https://github.com/jo2616/Portfolio/wiki/Gaussian-Distributions) distribution:

$$f(x) \sim N(m(X),k(X,X))$$

with mean vector $\mu = m(X)$ and covariance matrix $\Sigma = k(X,X)$.

While the multivariate Gaussian captures a finite number of jointly distributed Gaussians, the Gaussian process doesn't have this limitation. Its mean and covariance are defined by a function. Each input to this function is a variable correlated with the other variables in the input domain, as defined by the covariance function. Since functions can have an infinite input domain, the Gaussian process can be interpreted as an infinite dimensional Gaussian random variable.



[Back to top](#table-of-contents)

-----

### 2.1 Covariance function as prior

To sample functions from the Gaussian process we need to define the mean and covariance functions. The [covariance function](https://en.wikipedia.org/wiki/Covariance_function) $k(x_a,x_b)$ models the joint variability of the Gaussian process random variables. It returns the modeled [covariance](https://en.wikipedia.org/wiki/Covariance) between each pair in $x_a$ and $x_b$.

The specification of this covariance function, also known as the kernel function, implies a distribution over functions $f(x)$. By choosing a specific kernel function $k$ it is possible to set [prior](https://en.wikipedia.org/wiki/Prior_probability) information on this distribution. This kernel function needs to be [positive-definite](https://en.wikipedia.org/wiki/Positive-definite_function) in order to be a valid covariance function.

In this post we will model the covariance with the [exponentiated quadratic](https://en.wikipedia.org/wiki/Radial_basis_function_kernel) (also known as the RBF kernel):

$$k(x_a,x_b) = exp \begin{pmatrix} - \dfrac{1}{2\sigma^2} ||x_a - x_b||^2 \end{pmatrix}$$

Other kernel functions can be defined resulting in different priors on the Gaussian process distribution. Examples of different kernels are given in [section 5](#5-exploring-kernels).

```
# Define the exponentiated quadratic 
def exponentiated_quadratic(xa, xb):
    """Exponentiated quadratic  with σ=1"""
    # L2 distance (Squared Euclidian)
    sq_norm = -0.5 * scipy.spatial.distance.cdist(xa, xb, 'sqeuclidean')
    return np.exp(sq_norm)
```

An example covariance matrix from the exponentiated quadratic covariance function is plotted in the figure below on the left. The covariance vs input zero is plotted on the right. Note that the exponentiated quadratic covariance decreases exponentially the further away the function values $x$ are from each other. 

```
# Illustrate covariance matrix and function

# Show covariance matrix example from exponentiated quadratic
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 3))
xlim = (-3, 3)
X = np.expand_dims(np.linspace(*xlim, 25), 1)
Σ = exponentiated_quadratic(X, X)
# Plot covariance matrix
im = ax1.imshow(Σ, cmap=cm.YlGnBu)
cbar = plt.colorbar(
    im, ax=ax1, fraction=0.045, pad=0.05)
cbar.ax.set_ylabel('$k(x,x)$', fontsize=10)
ax1.set_title((
    'Exponentiated quadratic \n'
    'example of covariance matrix'))
ax1.set_xlabel('x', fontsize=13)
ax1.set_ylabel('x', fontsize=13)
ticks = list(range(xlim[0], xlim[1]+1))
ax1.set_xticks(np.linspace(0, len(X)-1, len(ticks)))
ax1.set_yticks(np.linspace(0, len(X)-1, len(ticks)))
ax1.set_xticklabels(ticks)
ax1.set_yticklabels(ticks)
ax1.grid(False)

# Show covariance with X=0
xlim = (-4, 4)
X = np.expand_dims(np.linspace(*xlim, num=50), 1)
zero = np.array([[0]])
Σ0 = exponentiated_quadratic(X, zero)
# Make the plots
ax2.plot(X[:,0], Σ0[:,0], label='$k(x,0)$')
ax2.set_xlabel('x', fontsize=13)
ax2.set_ylabel('covariance', fontsize=13)
ax2.set_title((
    'Exponentiated quadratic  covariance\n'
    'between $x$ and $0$'))
# ax2.set_ylim([0, 1.1])
ax2.set_xlim(*xlim)
ax2.legend(loc=1)

fig.tight_layout()
plt.show()
```

<p align="center"><img src="https://github.com/jo2616/Portfolio/blob/main/dependencies/exponentiated-quadratic-example-of-covariance-matrix.png"></p>


[Back to top](#table-of-contents)

-----

### 2.2 Sampling from prior

In practice we can't just sample a full function evaluation $f$ from a Gaussian process distribution since that would mean evaluating $m(x)$ and $k(x,x^ \prime)$ at an infinite number of points since $x$ can have an infinite [domain](https://en.wikipedia.org/wiki/Domain_of_a_function). We can however sample function evaluations $y$ of a function $f$ drawn from a Gaussian process at a finite, but arbitrary, set of points $X$:
$$y=f(X)$$

A finite dimensional subset of the Gaussian process distribution results in a [marginal distribution](https://en.wikipedia.org/wiki/Marginal_distribution) that is a Gaussian distribution $y \sim N(\mu, \Sigma)$ with mean vector $\mu = m(X)$, covariance matrix $\Sigma = k(X,X)$.

In the figure below we will sample 5 different function realizations from a Gaussian process with exponentiated quadratic prior<sup>[[Note 1]](#note-1)</sup> without any observed data. We do this by drawing correlated samples from a 41-dimensional Gaussian with $N(0,k(X,X))$ with $X=[X_1, \cdots, X_{41}]$.

#### `Note 1`
Observe in the plot of the 41D Gaussian marginal from the exponentiated quadratic prior that the functions drawn from the Gaussian process distribution can be non-linear. The non-linearity is because the kernel can be interpreted as implicitly computing the inner product in a different space than the original input space (e.g. a higher dimensional feature space). This is what is commonly known as the [kernel trick](https://en.wikipedia.org/wiki/Kernel_method#Mathematics:_the_kernel_trick). 

<br />

```
# Sample from the Gaussian process distribution
nb_of_samples = 41  # Number of points in each function
number_of_functions = 5  # Number of functions to sample
# Independent variable samples
X = np.expand_dims(np.linspace(-4, 4, nb_of_samples), 1)
Σ = exponentiated_quadratic(X, X)  # Kernel of data points

# Draw samples from the prior at our data points.
# Assume a mean of 0 for simplicity
ys = np.random.multivariate_normal(
    mean=np.zeros(nb_of_samples), cov=Σ, 
    size=number_of_functions)


# Plot the sampled functions
plt.figure(figsize=(6, 4))
for i in range(number_of_functions):
    plt.plot(X, ys[i], linestyle='-', marker='o', markersize=3)
plt.xlabel('$x$', fontsize=13)
plt.ylabel('$y = f(x)$', fontsize=13)
plt.title((
    '5 different function realizations at 41 points\n'
    'sampled from a Gaussian process with exponentiated quadratic kernel'))
plt.xlim([-4, 4])
plt.show()

```

<p align="center"><img src="https://github.com/jo2616/Portfolio/blob/main/dependencies/five-diff-function-realizations.png"></p>

Another way to visualize this is to take only 2 dimensions of this 41-dimensional Gaussian and plot some of it's 2D marginal distributions.

The next figure on the left visualizes the 2D distribution for $X=[0,0.2]$ where the covariance $k(0,0.2)=0.98$. The figure on the right visualizes the 2D distribution for $X=[0,2]$, where the covariance $k(0,2)=0.14$.

For each of the 2D Gaussian marginals the corresponding samples from the function realizations above have been plotted as colored dots on the figure.

Observe that points close together in the input domain of $x$ are strongly correlated ($y_1$ is close to $y_2$), while points further away from each other are almost independent. This is because these marginals come from a Gaussian process with as prior the exponentiated quadratic covariance, which adds prior information that points close to each other in the input space $X$ must be close to each other in the output space $y$. 


```
# Show marginal 2D Gaussians

def generate_surface(mean, covariance, surface_resolution):
    """Helper function to generate density surface."""
    x1s = np.linspace(-5, 5, num=surface_resolution)
    x2s = np.linspace(-5, 5, num=surface_resolution)
    x1, x2 = np.meshgrid(x1s, x2s) # Generate grid
    pdf = np.zeros((surface_resolution, surface_resolution))
    # Fill the cost matrix for each combination of weights
    for i in range(surface_resolution):
        for j in range(surface_resolution):
            pdf[i,j] = scipy.stats.multivariate_normal.pdf(
                np.array([x1[i,j], x2[i,j]]), 
                mean=mean, cov=covariance)
    return x1, x2, pdf  # x1, x2, pdf(x1,x2)

surface_resolution = 50  # Resolution of the surface to plot
fig = plt.figure(figsize=(6.2, 3.5)) 
gs = gridspec.GridSpec(1, 2)
ax_p1 = plt.subplot(gs[0,0])
ax_p2 = plt.subplot(gs[0,1], sharex=ax_p1, sharey=ax_p1)

# Plot of strong correlation
X_strong = np.array([[0], [0.2]])
μ = np.array([0., 0.])
Σ_strong = exponentiated_quadratic(X_strong, X_strong)
y1, y2, p = generate_surface(μ, Σ_strong, surface_resolution=surface_resolution)
# Plot bivariate distribution
con1 = ax_p1.contourf(y1, y2, p, 25, cmap=cm.magma_r)
ax_p1.set_xlabel(
    f'$y_1 = f(X={X_strong[0,0]})$', 
    fontsize=11, labelpad=0)
ax_p1.set_ylabel(
    f'$y_2 = f(X={X_strong[1,0]})$', 
    fontsize=11)
ax_p1.axis([-2.7, 2.7, -2.7, 2.7])
ax_p1.set_aspect('equal')
ax_p1.text(
    -2.3, 2.1, 
    (f'$k({X_strong[0,0]}, {X_strong[1,0]}) '
     f'= {Σ_strong[0,1]:.2f}$'), 
    fontsize=10)
ax_p1.set_title(
    f'$X = [{X_strong[0,0]}, {X_strong[1,0]}]$ ', 
    fontsize=12)
# Select samples
X_0_index = np.where(np.isclose(X, 0.))
X_02_index = np.where(np.isclose(X, 0.2))
y_strong = ys[:,[X_0_index[0][0], X_02_index[0][0]]]
# Show samples on surface
for i in range(y_strong.shape[0]):
    ax_p1.plot(y_strong[i,0], y_strong[i,1], marker='o')

# Plot weak correlation
X_weak = np.array([[0], [2]])
μ = np.array([0., 0.])
Σ_weak = exponentiated_quadratic(X_weak, X_weak)
y1, y2, p = generate_surface(μ, Σ_weak, surface_resolution=surface_resolution)
# Plot bivariate distribution
con2 = ax_p2.contourf(y1, y2, p, 25, cmap=cm.magma_r)
con2.set_cmap(con1.get_cmap())
con2.set_clim(con1.get_clim())
ax_p2.set_xlabel(
    f'$y_1 = f(X={X_weak[0,0]})$', 
    fontsize=11, labelpad=0)
ax_p2.set_ylabel(
    f'$y_2 = f(X={X_weak[1,0]})$', 
    fontsize=11)
ax_p2.set_aspect('equal')
ax_p2.text(
    -2.3, 2.1, 
    (f'$k({X_weak[0,0]}, {X_weak[1,0]}) '
     f'= {Σ_weak[0,1]:.2f}$'), 
    fontsize=10)
ax_p2.set_title(
    f'$X = [{X_weak[0,0]}, {X_weak[1,0]}]$', 
    fontsize=12)
# Add colorbar
divider = make_axes_locatable(ax_p2)
cax = divider.append_axes('right', size='5%', pad=0.02)
cbar = plt.colorbar(con1, ax=ax_p2, cax=cax)
cbar.ax.set_ylabel('density: $p(y_1, y_2)$', fontsize=11)
fig.suptitle('2D marginal: $y \sim \mathcal{N}(0, k(X, X))$')
# Select samples
X_0_index = np.where(np.isclose(X, 0.))
X_2_index = np.where(np.isclose(X, 2.))
y_weak = ys[:,[X_0_index[0][0], X_2_index[0][0]]]
# Show samples on surface
for i in range(y_weak.shape[0]):
    ax_p2.plot(y_weak[i,0], y_weak[i,1], marker='o')

plt.tight_layout()
plt.show()
```

<p align="center"><img src="https://github.com/jo2616/Portfolio/blob/main/dependencies/2d-marginal-gaussians.png"></p>



[Back to top](#table-of-contents)

-----

## 3. Gaussian Processes for Regression

Since Gaussian processes model distributions over functions we can use them to build regression models. We can treat the Gaussian process as a prior defined by the kernel function and create a [posterior distribution](https://en.wikipedia.org/wiki/Posterior_probability) given some data. This posterior distribution can then be used to predict the expected value and probability of the output variable $y$ given input variables $X$.


### 3.1 Predictions from posterior

We want to make predictions $\hat y_2 = f(X_2)$ for $n_2$ new samples, and we want to make these predictions based on our Gaussian process prior and $n_1$ previously observed data points $(X_1, \hat y_1)$. This can be done with the help of the posterior distribution $p(\hat y_2 | \hat y_1, X_1, X_2)$. Keep in mind that $\hat y_1$ and $\hat y_2$ are [jointly Gaussian](https://en.wikipedia.org/wiki/Multivariate_normal_distribution#Joint_normality) since they both come from the same multivariate distribution. Since they are jointly Gaussian and we have a finite number of samples we can write:


```math
\begin{bmatrix} \hat y_1 \\ \hat y_2 \end{bmatrix} \sim N \begin{pmatrix} \begin{bmatrix} \mu_1 \\ \mu_2 \end{bmatrix}, \begin{bmatrix} 
\Sigma_{11} & \Sigma_{12} \\
\Sigma_{21} & \Sigma_{22} \end{bmatrix} \end{pmatrix}
```

where

$$\mu_1 = m(X_1) \qquad (n_1 \times 1)$$

$$\mu_2 = m(X_2) \qquad (n_2 \times 1)$$

$$\Sigma_{11} = k(X_1, X_2) \qquad (n_1 \times n_1)$$

$$\Sigma_{22} = k(X_2, X_2) \qquad (n_2 \times n_2)$$

$$\Sigma_{12} = k(X_1, X_2) = k_{21}^\top$$


Note that $\Sigma_{11}$ is independent of $\Sigma{22} and vice versa.

We can then get the [conditional distribution](https://github.com/jo2616/Portfolio/wiki/Gaussian-Distributions#32-conditional-distribution):

$$p(\hat y_2 | \hat y_1, X_1, X_2) = N(\mu_{2|1}, \Sigma_{2|1})$$

$$\mu_{2|1} = \mu_2 + \Sigma_{21} \Sigma_{11}^{-1} (\hat y_1 - \mu)$$

$$= \Sigma_{21} \Sigma_{11}^{-1} \hat y_1 \qquad$$ 

<p align="center">(if assuming mean prior $\mu = 0$)</p>

$$\Sigma_{2|1} = \Sigma_{22} - \Sigma_{21} \Sigma_{11}^{-1} \Sigma_{12}$$


We can write these as follows (Note here that $\Sigma_{11} = \Sigma_{11}^\top$ since it's [symmetric](https://en.wikipedia.org/wiki/Symmetric_matrix):

$$\mu_{2|1} = \Sigma_{21} \Sigma_{11}^{-1} \hat y_1$$

$$\qquad \qquad = (\Sigma_{11}^{-1}\Sigma{12})^\top \hat y_1$$

and

$$\Sigma_{2|1} = \Sigma_{22} - \Sigma_{21}\Sigma_{11}^{-1}\Sigma_{12}$$

$$\qquad \qquad = \Sigma_{22} - (\Sigma_{11}^{-1}\Sigma_{12})^\top \Sigma_{12}$$

It is then possible to predict $\hat y_2$ corresponding to the input samples $X_2$ by using the mean of the resulting distribution as a prediction. Notice that the mean of the posterior predictions $\mu_{2|1}$ of a Gaussian process are weighted averages of the observed variables $\hat y_1$, where the weighting is based on the covariance function $k$. The variance $\sigma_2^2$ of these predictions is then the diagonal of the covariance matrix $\Sigma_{2|1}.

The Gaussian process posterior is implemented in the `GP` method below. We can compute the $\Sigma_{11}^{-1}\Sigma_{12}$ term with the help of Scipy's [solve](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.solve.html) function<sup>[[Note 2]](#note-2).


#### `Note 2`
$\Sigma_{11}^{-1}\Sigma_{12}$ can be computed with the help of Scipy's [solve](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.solve.html) function, which solves for the [linear system](https://en.wikipedia.org/wiki/System_of_linear_equations), $\Sigma_{11} \cdot x = \Sigma_{12}$. Using this method improves the speed and numerical accuracy compared to computing the inverse of $\Sigma_{11}$ directly. Especially since it can make use of the fact that $\Sigma_{11}$ is [symmetric and positive definite](https://en.wikipedia.org/wiki/Cholesky_decomposition#Applications).


```
# Gaussian process posterior
def GP(X1, y1, X2, kernel_func):
    """
    Calculate the posterior mean and covariance matrix for y2
    based on the corresponding input X2, the observations (y1, X1), 
    and the prior kernel function.
    """
    # Kernel of the observations
    Σ11 = kernel_func(X1, X1)
    # Kernel of observations vs to-predict
    Σ12 = kernel_func(X1, X2)
    # Solve
    solved = scipy.linalg.solve(Σ11, Σ12, assume_a='pos').T
    # Compute posterior mean
    μ2 = solved @ y1
    # Compute the posterior covariance
    Σ22 = kernel_func(X2, X2)
    Σ2 = Σ22 - (solved @ Σ12)
    return μ2, Σ2  # mean, covariance
```


[Back to top](#table-of-contents)

-----


## References

<sub name="f1">[1]</sub> Pavliotis, G.A., 2014. Stochastic Processes and Applications, Texts in Applied Mathematics. Springer New York. (https://doi.org/10.1007/978-1-4939-1323-7). [↩](#a1)


[Back to top](#table-of-contents)

-----

