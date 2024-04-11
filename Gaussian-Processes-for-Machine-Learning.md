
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
5. [Fitting a Gaussian Process Kernel](#5-fitting-a-gaussian-process-kernel)
   * 5.1 [Gaussian process model](#51-gaussian-process-model)
   * 5.2 [Kernel function](#52-kernel-function)
   * 5.3 [Tuning the hyperparameters](#53-tuning-the-hyperparameters)
   * 5.4 [Posterior predictions](#54-posterior-predictions)
6. [Exploring Kernels](#6-exploring-kernels)
   * 6.1 [Kernel function](#61-kernel-function)
   * 6.2 [White noise kernel](#62-white-noise-kernel)
   * 6.3 [Exponentiated quadratic kernel](#63-exponentiated-quadratic-kernel)
   * 6.4 [Rational quadratic kernel](#64-rational-quadratic-kernel)
   * 6.5 [Periodic kernel](#65-periodic-kernel)
   * 6.6 [Combining kernels by multiplication](#66-combining-kernels-by-multiplication)
   * 6.7 [Combining kernels by addition](#67-combining-kernels-by-addition)


[References](#references)

------


## 1. Stochastic Process

[Stochastic processes](https://en.wikipedia.org/wiki/Stochastic_process) typically describe systems randomly changing over time. The processes are [stochastic](https://en.wikipedia.org/wiki/Stochastic) due to the uncertainty in the system. Even if the starting point is known, there are several directions in which the processes can evolve.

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

------

#### `Note 1`
Observe in the plot of the 41D Gaussian marginal from the exponentiated quadratic prior that the functions drawn from the Gaussian process distribution can be non-linear. The non-linearity is because the kernel can be interpreted as implicitly computing the inner product in a different space than the original input space (e.g. a higher dimensional feature space). This is what is commonly known as the [kernel trick](https://en.wikipedia.org/wiki/Kernel_method#Mathematics:_the_kernel_trick). 

------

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


Note that $\Sigma_{11}$ is independent of $\Sigma{22}$ and vice versa.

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

It is then possible to predict $\hat y_2$ corresponding to the input samples $X_2$ by using the mean of the resulting distribution as a prediction. Notice that the mean of the posterior predictions $\mu_{2|1}$ of a Gaussian process are weighted averages of the observed variables $\hat y_1$, where the weighting is based on the covariance function $k$. The variance $\sigma_2^2$ of these predictions is then the diagonal of the covariance matrix $\Sigma_{2|1}$.

The Gaussian process posterior is implemented in the `GP` method below. We can compute the $\Sigma_{11}^{-1}\Sigma_{12}$ term with the help of Scipy's [solve](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.solve.html) function<sup>[[Note 2]](#note-2)</sup>.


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

The code below calculates the posterior distribution based on 8 observations from a sine function. The results are plotted below. The top figure shows the distribution where the red line is the posterior mean, the shaded area is the 95% prediction interval, the black dots are the observations $(X_1, \hat y_1)$. The prediction interval is computed from the standard deviation $\sigma_{2|1}$, which is the square root of the diagonal of the covariance matrix. The bottom figure shows 5 realizations (sampled functions) from this distribution.

Note that the distribution is quite confident of the points predicted around the observations $(X_1, \hat y_1)$, and that the prediction interval gets larger the further away it is from these points. 


```
# Compute the posterior mean and covariance

# Define the true function that we want to regress on
f_sin = lambda x: (np.sin(x)).flatten()

n1 = 8  # Number of points to condition on (training points)
n2 = 75  # Number of points in posterior (test points)
ny = 5  # Number of functions that will be sampled from the posterior
domain = (-6, 6)

# Sample observations (X1, y1) on the function
X1 = np.random.uniform(domain[0]+2, domain[1]-2, size=(n1, 1))
y1 = f_sin(X1)
# Predict points at uniform spacing to capture function
X2 = np.linspace(domain[0], domain[1], n2).reshape(-1, 1)
# Compute posterior mean and covariance
μ2, Σ2 = GP(X1, y1, X2, exponentiated_quadratic)
# Compute the standard deviation at the test points to be plotted
σ2 = np.sqrt(np.diag(Σ2))

# Draw some samples of the posterior
y2 = np.random.multivariate_normal(mean=μ2, cov=Σ2, size=ny)



# Plot the postior distribution and some samples
fig, (ax1, ax2) = plt.subplots(
    nrows=2, ncols=1, figsize=(6, 6))
# Plot the distribution of the function (mean, covariance)
ax1.plot(X2, f_sin(X2), 'b--', label='$sin(x)$')
ax1.fill_between(X2.flat, μ2-2*σ2, μ2+2*σ2, color='red', 
                 alpha=0.15, label='$2 \sigma_{2|1}$')
ax1.plot(X2, μ2, 'r-', lw=2, label='$\mu_{2|1}$')
ax1.plot(X1, y1, 'ko', linewidth=2, label='$(x_1, y_1)$')
ax1.set_xlabel('$x$', fontsize=13)
ax1.set_ylabel('$y$', fontsize=13)
ax1.set_title('Distribution of posterior and prior data.')
ax1.axis([domain[0], domain[1], -3, 3])
ax1.legend()
# Plot some samples from this function
ax2.plot(X2, y2.T, '-')
ax2.set_xlabel('$x$', fontsize=13)
ax2.set_ylabel('$y$', fontsize=13)
ax2.set_title('5 different function realizations from posterior')
ax1.axis([domain[0], domain[1], -3, 3])
ax2.set_xlim([-6, 6])
plt.tight_layout()
plt.show()
```

<p align="center"><img src="https://github.com/jo2616/Portfolio/blob/main/dependencies/distribution-of-posterior-and-prior-data.png"></p>


[Back to top](#table-of-contents)

-----

## 4. Noisy Observations

The predictions made above assume that the observations $f(X_1) = \hat y_1$ come from a noiseless distribution. We can notice this in the plot above because the posterior variance becomes zero at the observations $(X_1, \hat y_1)$. We can make predictions from noisy observations $f(X_1) = \hat y_1 + \epsilon$, by modelling the noise $\epsilon$ as Gaussian noise with variance $\sigma_{\epsilon}^2$.

This noise can be modeled by adding it to the covariance kernel of our observations:

$$\Sigma_{11} = k(X_1, X_2) + \sigma_{epsilon}^2 I$

Where $I$ is the identity matrix. Note that the noise only changes kernel values on the diagonal (white noise is independently distributed). The Gaussian process posterior with noisy observations is implemented in the `GP_noise` method below. 


```
# Gaussian process posterior with noisy obeservations
def GP_noise(X1, y1, X2, kernel_func, σ_noise):
    """
    Calculate the posterior mean and covariance matrix for y2
    based on the corresponding input X2, the noisy observations 
    (y1, X1), and the prior kernel function.
    """
    # Kernel of the noisy observations
    Σ11 = kernel_func(X1, X1) + ((σ_noise ** 2) * np.eye(n1))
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

The code below calculates the posterior distribution of the previous 8 samples with added noise. Note in the plots that the variance $\sigma{2|1}^2$ at the observations is no longer 0, and that the functions sampled don't necessarily have to go through these observational points anymore.


```
# Compute the posterior mean and covariance

σ_noise = 1.  # The standard deviation of the noise
# Add noise kernel to the samples we sampled previously
y1 = y1 + ((σ_noise ** 2) * np.random.randn(n1))

# Compute posterior mean and covariance
μ2, Σ2 = GP_noise(X1, y1, X2, exponentiated_quadratic, σ_noise)
# Compute the standard deviation at the test points to be plotted
σ2 = np.sqrt(np.diag(Σ2))

# Draw some samples of the posterior
y2 = np.random.multivariate_normal(mean=μ2, cov=Σ2, size=ny)



# Plot the postrior distribution and some samples
fig, (ax1, ax2) = plt.subplots(
    nrows=2, ncols=1, figsize=(6, 6))
# Plot the distribution of the function (mean, covariance)
ax1.plot(X2, f_sin(X2), 'b--', label='$sin(x)$')
ax1.fill_between(X2.flat, μ2-2*σ2, μ2+2*σ2, color='red', 
                 alpha=0.15, label='$2\sigma_{2|1}$')
ax1.plot(X2, μ2, 'r-', lw=2, label='$\mu_{2|1}$')
ax1.plot(X1, y1, 'ko', linewidth=2, label='$(x_1, y_1)$')
ax1.set_xlabel('$x$', fontsize=13)
ax1.set_ylabel('$y$', fontsize=13)
ax1.set_title('Distribution of posterior and prior data')
ax1.axis([domain[0], domain[1], -3, 3])
ax1.legend()
# Plot some samples from this function
ax2.plot(X2, y2.T, '-')
ax2.set_xlabel('$x$', fontsize=13)
ax2.set_ylabel('$y$', fontsize=13)
ax2.set_title('5 different function realizations from posterior')
ax1.axis([domain[0], domain[1], -3, 3])
ax2.set_xlim([-6, 6])
plt.tight_layout()
plt.show()
```  

<p align="center"><img src="https://github.com/jo2616/Portfolio/blob/main/dependencies/distribution-posterior-and-prior-with-noise.png"></p>


------


To conclude we've implemented a Gaussian process and illustrated how to make predictions using it's posterior distribution.

Key points to take away are:

   * A Gaussian process is a distribution over functions fully specified by a mean and covariance function.
   * Every finite set of the Gaussian process distribution is a multivariate Gaussian.
   * The posterior predictions of a Gaussian process are weighted averages of the observed data where the weighting is based on the covariance and mean functions.



[Back to top](#table-of-contents)

-----

## 5. Fitting a Gaussian Process Kernel


In the previous section, we introduced the Gaussian process model with the exponentiated quadratic covariance function. In this post we will introduce parametrized covariance functions (kernels), fit them to real world data, and use them to make posterior predictions. In this section, we will implement the Gaussian process model in [TensorFlow Probability](https://www.tensorflow.org/probability/) which will allow us to easily implement and tune our model without having to worry about the details. 

Importing libraries:
```
# Imports
import os
from itertools import islice
import warnings
warnings.simplefilter("ignore")

import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow_probability as tfp

from tqdm.notebook import tqdm
import bokeh
import bokeh.io
import bokeh.plotting
import bokeh.models
from IPython.display import display, HTML

bokeh.io.output_notebook(hide_banner=True)

tfb = tfp.bijectors
tfd = tfp.distributions
tfk = tfp.math.psd_kernels

np.random.seed(42)
tf.random.set_seed(42)
```


[Back to top](#table-of-contents)

-----

### 5.1 Gaussian process model

We're going to use a Gaussian process model to make posterior predictions based on the observed data.

A Gaussian process is uniquely defined by it's mean function $m(x)$ and covariance function $k(x,x^ \prime)$: 
$$f(x) \sim GP(m(x), k(x,x^ \prime))$$


#### Mean function

Since most interesting effects will be modeled by the kernel function we will keep the mean function simple. In this example the mean function is going to be modeled as a function that always returns the mean of the observations. 

```
# Define mean function which is the means of observations
observations_mean = tf.constant(
    [np.mean(df_observed.values)], dtype=tf.float64)
mean_fn = lambda _: observations_mean
```


[Back to top](#table-of-contents)

-----

### 5.3 Kernel function


To model the different characteristics of our dataset we will create a covariance (kernel) function by combining different kernels already available in [TensorFlow-Probability](https://www.tensorflow.org/probability/api_docs/python/tfp/math/psd_kernels/PositiveSemidefiniteKernel). The different data characteristics will be modeled as:

   * Long term smooth change in CO₂ levels over time modeled by an [exponentiated quadratic](https://www.tensorflow.org/probability/api_docs/python/tfp/math/psd_kernels/ExponentiatedQuadratic) kernel defined in the code below as `smooth_kernel`.
   * Seasonality based on a local periodic kernel, which consists of an [exponentiated sine squared kernel](https://www.tensorflow.org/probability/api_docs/python/tfp/math/psd_kernels/ExpSinSquared) multiplied with a exponentiated quadratic to make the seasonality degrade as further it gets from the observations. This seasonal periodic kernel is defined in the code below as `local_periodic_kernel`.
   * Short to medium term irregularities modeled by a rational quadratic kernel, which is defined in the code below as `irregular_kernel`.
   * Observational noise which will be modeled directly by the `observation_noise_variance` parameters of the [TensorFlow Gaussian process model](https://www.tensorflow.org/probability/api_docs/python/tfp/distributions/GaussianProcess).

These different kernels will be summed into one single kernel function $k_\theta (x_a, x_b)$ that will allow for all these effects to occur together. This kernel is defined as `kernel` in the code below. Each of the kernels has hyperparameters $\theta$ that can be tuned, they will be defined as a variable so they can be fitted on the observed data. [Section 6](#6-exploring-kernels) provides more insights on the kernels used here and the effect of their hyperparameters.


```
# Define the kernel with trainable parameters. 
# Note we transform some of the trainable variables to ensure
#  they stay positive.

# Use float64 because this means that the kernel matrix will have 
#  less numerical issues when computing the Cholesky decomposition

# Constrain to make sure certain parameters are strictly positive
constrain_positive = tfb.Shift(np.finfo(np.float64).tiny)(tfb.Exp())

# Smooth kernel hyperparameters
smooth_amplitude = tfp.util.TransformedVariable(
    initial_value=10., bijector=constrain_positive, dtype=np.float64,
    name='smooth_amplitude')
smooth_length_scale = tfp.util.TransformedVariable(
    initial_value=10., bijector=constrain_positive, dtype=np.float64,
    name='smooth_length_scale')
# Smooth kernel
smooth_kernel = tfk.ExponentiatedQuadratic(
    amplitude=smooth_amplitude, 
    length_scale=smooth_length_scale)

# Local periodic kernel hyperparameters
periodic_amplitude = tfp.util.TransformedVariable(
    initial_value=5.0, bijector=constrain_positive, dtype=np.float64,
    name='periodic_amplitude')
periodic_length_scale = tfp.util.TransformedVariable(
    initial_value=1.0, bijector=constrain_positive, dtype=np.float64,
    name='periodic_length_scale')
periodic_period = tfp.util.TransformedVariable(
    initial_value=1.0, bijector=constrain_positive, dtype=np.float64,
    name='periodic_period')
periodic_local_length_scale = tfp.util.TransformedVariable(
    initial_value=1.0, bijector=constrain_positive, dtype=np.float64,
    name='periodic_local_length_scale')
# Local periodic kernel
local_periodic_kernel = (
    tfk.ExpSinSquared(
        amplitude=periodic_amplitude, 
        length_scale=periodic_length_scale,
        period=periodic_period) * 
    tfk.ExponentiatedQuadratic(
        length_scale=periodic_local_length_scale))

# Short-medium term irregularities kernel hyperparameters
irregular_amplitude = tfp.util.TransformedVariable(
    initial_value=1., bijector=constrain_positive, dtype=np.float64,
    name='irregular_amplitude')
irregular_length_scale = tfp.util.TransformedVariable(
    initial_value=1., bijector=constrain_positive, dtype=np.float64,
    name='irregular_length_scale')
irregular_scale_mixture = tfp.util.TransformedVariable(
    initial_value=1., bijector=constrain_positive, dtype=np.float64,
    name='irregular_scale_mixture')
# Short-medium term irregularities kernel
irregular_kernel = tfk.RationalQuadratic(
    amplitude=irregular_amplitude,
    length_scale=irregular_length_scale,
    scale_mixture_rate=irregular_scale_mixture)

# Noise variance of observations
# Start out with a medium-to high noise
observation_noise_variance = tfp.util.TransformedVariable(
    initial_value=1, bijector=constrain_positive, dtype=np.float64,
    name='observation_noise_variance')

trainable_variables = [v.variables[0] for v in [
    smooth_amplitude,
    smooth_length_scale,
    periodic_amplitude,
    periodic_length_scale,
    periodic_period,
    periodic_local_length_scale,
    irregular_amplitude,
    irregular_length_scale,
    irregular_scale_mixture,
    observation_noise_variance
]]


# Sum all kernels to single kernel containing all characteristics
kernel = (smooth_kernel + local_periodic_kernel + irregular_kernel)
```


[Back to top](#table-of-contents)

-----


### 5.3 Tuning the hyperparameters


We can tune the hyperparameters $\theta$ of our Gaussian process model based on the data. This post leverages TensorFlow to fit the parameters by maximizing the marginal likelihood $p(\hat y | X, \theta)$ of the Gaussian process distribution based on the observed data $(X, \hat y)$. 

$$\hat \theta = \arg\underset{\theta}{\max}(p(\hat y | X,\theta))$$

The marginal likelihood of the Gaussian process is the likelihood of a Gaussian distribution which is defined as: 

$$p(\hat y | \mu,\Sigma) = \dfrac{1}{\sqrt{(2\pi)^d|\Sigma|}}exp \begin{pmatrix}- \dfrac{1}{2}(\hat y - \mu)^\top \Sigma^{-1}(\hat y - \mu) \end{pmatrix}$$


The mean and covariance are calculated from their parameterized functions using the observed data $X$ as input: $\mu_\theta = m_\theta(X)$ and $\Sigma_\theta = k_\theta(X,X)$, so we can write the marginal likelihood as: 

$$p(\hat y | X,\theta) = \dfrac{1}{\sqrt{(2\pi)^d|\Sigma_\theta|}}exp \begin{pmatrix}- \dfrac{1}{2}(\hat y - \mu_\theta)^\top \Sigma_\theta^{-1} (\hat y - \mu_\theta) \end{pmatrix}$$

With $d$ the dimensionality of the marginal and $|\Sigma_\theta|$ the determinant of the kernel matrix. We can get rid of the exponent by taking the log and maximizing the log marginal likelihood: 

$$\log{ \begin{pmatrix}p(\hat y|X,\theta)\end{pmatrix}} = \underbrace{- \dfrac{1}{2}(\hat y-\mu_\theta)^\top \Sigma_\theta^{-1}(\hat y-\mu_\theta)} \underbrace{- \dfrac{1}{2}\log{|\Sigma_\theta|} - \dfrac{d}{2} \log{(2\pi)}}$$


The first term $-0.5(\hat y - \mu_\theta)^\top\Sigma_\theta^{-1}(\hat y-\mu_\theta)$ is the data-fit while the rest $-0.5(\log{|\Sigma_\theta|} + d \log{2\pi})$ is a complexity penalty, also known as [differential entropy](https://en.wikipedia.org/wiki/Differential_entropy)<sup>[[Note 3]](#note-3)</sup>.

------
#### `Note 3`

Note that the determinant $|\Sigma|$ is equal to the product of it's [eigenvalues](https://en.wikipedia.org/wiki/Eigenvalues_and_eigenvectors), and that $|\Sigma|$ can be interpreted as the [volume spanned by](https://en.wikipedia.org/wiki/Determinant#Volume_and_Jacobian_determinant) the covariance matrix $\Sigma$. Reducing $|\Sigma|$ will thus decrease the dispersion of the points coming from the distribution with covariance matrix $\Sigma$ and reduce the complexity.

------

The optimal parameters $\hat \theta$ can then be found by minimizing the negative of the log marginal likelihood: 

$$\hat \theta = \arg\underset{\theta}{\max} (p(\hat y| X,\theta)) = \arg\underset{\theta}{\min} - \log{(p(\hat y|X,\theta))}$$

Since in this case the log marginal likelihood is derivable with respect to the kernel hyperparameters, we can use a [gradient based approach](https://github.com/jo2616/Portfolio/wiki/GANs,-CNNs,-RNNs) to minimize the negative log marginal likelihood (NLL). In this post we will be using a gradient descent based approach to train the hyperparameters on minibatches of the observed data. 


```
# Define mini-batch data iterator
batch_size = 128

batched_dataset = (
    tf.data.Dataset.from_tensor_slices(
        (df_observed.Date.values.reshape(-1, 1), df_observed.CO2.values))
    .shuffle(buffer_size=len(df_observed))
    .repeat(count=None)
    .batch(batch_size)
)
```

We will represent the Gaussian process marginal distribution by the [`GaussianProcess`](https://www.tensorflow.org/probability/api_docs/python/tfp/distributions/GaussianProcess) object which has a `log_prob` function to get the marginal log likelihood. The [`AdamOptimizer`](https://www.tensorflow.org/api_docs/python/tf/keras/optimizers/Adam) is used to minimize the negative marginal log likelihood.

```
# Use tf.function for more efficient function evaluation
@tf.function(autograph=False, experimental_compile=False)
def gp_loss_fn(index_points, observations):
    """Gaussian process negative-log-likelihood loss function."""
    gp = tfd.GaussianProcess(
        mean_fn=mean_fn,
        kernel=kernel,
        index_points=index_points,
        observation_noise_variance=observation_noise_variance
    )
    
    negative_log_likelihood = -gp.log_prob(observations)
    return negative_log_likelihood



# Fit hyperparameters
optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)

# Training loop
batch_nlls = []  # Batch NLL for plotting
full_ll = []  # Full data NLL for plotting
nb_iterations = 10001
for i, (index_points_batch, observations_batch) in tqdm(
        enumerate(islice(batched_dataset, nb_iterations)), total=nb_iterations):
    # Run optimization for single batch
    with tf.GradientTape() as tape:
        loss = gp_loss_fn(index_points_batch, observations_batch)
    grads = tape.gradient(loss, trainable_variables)
    optimizer.apply_gradients(zip(grads, trainable_variables))
    batch_nlls.append((i, loss.numpy()))
    # Evaluate on all observations
    if i % 100 == 0:
        # Evaluate on all observed data
        ll = gp_loss_fn(
            index_points=df_observed.Date.values.reshape(-1, 1),
            observations=df_observed.CO2.values)
        full_ll.append((i, ll.numpy()))



# Plot NLL over iterations
fig = bokeh.plotting.figure(
    width=600, height=350, 
    x_range=(0, nb_iterations), y_range=(50, 200))
fig.add_layout(bokeh.models.Title(
    text='Negative Log-Likelihood (NLL) during training', 
    text_font_size="14pt"), 'above')
fig.xaxis.axis_label = 'iteration'
fig.yaxis.axis_label = 'NLL batch'
# First plot
fig.line(
    *zip(*batch_nlls), legend_label='Batch data',
    line_width=2, line_color='midnightblue')
# Seoncd plot
# Setting the second y axis range name and range
fig.extra_y_ranges = {
    'fig1ax2': bokeh.models.Range1d(start=130, end=250)}
fig.line(
    *zip(*full_ll), legend_label='All observed data',
    line_width=2, line_color='red', y_range_name='fig1ax2')
# Adding the second axis to the plot.  
fig.add_layout(bokeh.models.LinearAxis(
    y_range_name='fig1ax2', axis_label='NLL all'), 'right')

fig.legend.location = 'top_right'
fig.toolbar.autohide = True
bokeh.plotting.show(fig)
```

<p align="center"><img src="https://github.com/jo2616/Portfolio/blob/main/dependencies/nll_plot.png"></p>


Despite the complexity term in the log marginal likelihood it is still possible to overfit to the data. While we didn't prevent further overfitting in this post, you could prevent overfitting by adding a regularization term on the hyperparameters<sup>[[Note 4]](#note-4)</sup>, or split the observations in training an validation sets and select the best fit on your validation data from models trained on the training data. 


------
#### `Note 4`


Using [TensorFlow Probability distributions](https://www.tensorflow.org/probability/api_docs/python/tfp/distributions) you can define a prior distribution for each hyperparameter and use the log-likelihood of this distribution as a regularization term on your parameter. 
------


```
# Show values of parameters found
variables = [
    smooth_amplitude,
    smooth_length_scale,
    periodic_amplitude,
    periodic_length_scale,
    periodic_period,
    periodic_local_length_scale,
    irregular_amplitude,
    irregular_length_scale,
    irregular_scale_mixture,
    observation_noise_variance
]

data = list([(var.variables[0].name[:-2], var.numpy()) for var in variables])
df_variables = pd.DataFrame(
    data, columns=['Hyperparameters', 'Value'])
display(HTML(df_variables.to_html(
    index=False, float_format=lambda x: f'{x:.4f}')))
```

<p align="center"><img src="https://github.com/jo2616/Portfolio/blob/main/dependencies/hyperparameters-nll.png"></p>


[Back to top](#table-of-contents)

-----

### 5.4 Posterior predictions

The TensorFlow `GaussianProcess` class can only represent an unconditional Gaussian process. To make predictions by posterior inference conditioned on observed data we will need to create a `GaussianProcessRegressionModel` with the fitted kernel, mean function and observed data.

The posterior predictions conditioned on the observed data before 2010 are plotted in the figure below together with their 95% prediction interval.

Notice that our model captures captures the different dataset characteristics such as the trend and seasonality quite well. The predictions start deviating the further away from the observed data the model was conditioned on, together with widening prediction interval. 


```
# Posterior GP using fitted kernel and observed data
gp_posterior_predict = tfd.GaussianProcessRegressionModel(
    mean_fn=mean_fn,
    kernel=kernel,
    index_points=df_predict.Date.values.reshape(-1, 1),
    observation_index_points=df_observed.Date.values.reshape(-1, 1),
    observations=df_observed.CO2.values,
    observation_noise_variance=observation_noise_variance)

# Posterior mean and standard deviation
posterior_mean_predict = gp_posterior_predict.mean()
posterior_std_predict = gp_posterior_predict.stddev()


# Plot posterior predictions

# Get posterior predictions
μ = posterior_mean_predict.numpy()
σ = posterior_std_predict.numpy()

# Plot
fig = bokeh.plotting.figure(
    width=600, height=400,
    x_range=(2010, 2021.3), y_range=(384, 418))
fig.xaxis.axis_label = 'Date'
fig.yaxis.axis_label = '(units)'
fig.add_layout(bokeh.models.Title(
    text='Posterior predictions conditioned on observations before 2010.',
    text_font_style="italic"), 'above')
fig.add_layout(bokeh.models.Title(
    text='Atmospheric CO₂ concentrations', 
    text_font_size="14pt"), 'above')
fig.circle(
    co2_df.Date, co2_df.CO2, legend_label='True data',
    size=2, line_color='midnightblue')
fig.line(
    df_predict.Date.values, μ, legend_label='μ (predictions)',
    line_width=2, line_color='firebrick')
# Prediction interval
band_x = np.append(
    df_predict.Date.values, df_predict.Date.values[::-1])
band_y = np.append(
    (μ + 2*σ), (μ - 2*σ)[::-1])
fig.patch(
    band_x, band_y, color='firebrick', alpha=0.4, 
    line_color='firebrick', legend_label='2σ')

fig.legend.location = 'top_left'
fig.toolbar.autohide = True
bokeh.plotting.show(fig)
```

<p align="center"><img src="https://github.com/jo2616/Portfolio/blob/main/dependencies/posterior-predictions.png"></p>


[Back to top](#table-of-contents)

-----

## 6. Exploring Kernels

This post will go more in-depth in the kernels that are fit to a Gaussian Process. We will describe and visually explore each part of the kernel used in our fitted model, which is a combination of the exponentiated quadratic kernel, exponentiated sine squared kernel, and rational quadratic kernel. 

Libraries to be imported:

```
# Imports
%matplotlib inline
%config InlineBackend.figure_format = 'svg'

import warnings
warnings.simplefilter("ignore")

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.gridspec as gridspec
import seaborn as sns

tfb = tfp.bijectors
tfd = tfp.distributions
tfk = tfp.math.psd_kernels

sns.set_style('darkgrid')
np.random.seed(42)
tf.random.set_seed(42)
```

### 6.1 Kernel function

A kernel (or covariance function) describes the [covariance](https://en.wikipedia.org/wiki/Covariance) of the Gaussian process random variables. Together with the mean function the kernel completely defines a Gaussian process.

In [Section 5](#5-fitting-a-gaussian-process-kernel) we introduced the concept of the kernel which defines a prior on the Gaussian process distribution. To summarize the kernel function $k(x,x^\prime)$ models the covariance between each pair in $x$. The kernel function together with the mean function $m(x)$ define the Gaussian process distribution:
$$y \sim GP(m(x), k(x,x\prime))$$

#### Valid kernels

In order to be a valid kernel function the resulting kernel matrix $\Sigma = k(X,X)$ should be [positive definite](https://en.wikipedia.org/wiki/Positive-definite_matrix). Which implies that the matrix should be [symmetric](https://en.wikipedia.org/wiki/Symmetric_matrix). Being positive definite also means that the kernel matrix is [invertible](https://en.wikipedia.org/wiki/Invertible_matrix).

The process of defining a new valid kernel from scratch it not always trivial. Typically pre-defined kernels are used to model a variety of processes. In what follows we will visually explore some of these pre-defined kernels that we used in our [fitting example](https://peterroelants.github.io/posts/gaussian-process-kernel-fitting/).


```
# Plotting function to be used below

def plot_kernel(X, y, Σ, description, fig, subplot_spec, xlim,
                scatter=False, rotate_x_labels=False):
    """Plot kernel matrix and samples."""
    grid_spec = gridspec.GridSpecFromSubplotSpec(
        1, 2, width_ratios=[2,1], height_ratios=[1],
        wspace=0.18, hspace=0.0,
        subplot_spec=subplot_spec)
    ax1 = fig.add_subplot(grid_spec[0])
    ax2 = fig.add_subplot(grid_spec[1])
    # Plot samples
    if scatter:
        for i in range(y.shape[1]):
            ax1.scatter(X, y[:,i], alpha=0.8, s=3)
    else:
        for i in range(y.shape[1]):
            ax1.plot(X, y[:,i], alpha=0.8)
    ax1.set_ylabel('$y$', fontsize=13, labelpad=0)
    ax1.set_xlabel('$x$', fontsize=13, labelpad=0)
    ax1.set_xlim(xlim)
    if rotate_x_labels:
        for l in ax1.get_xticklabels():
            l.set_rotation(30)
    ax1.set_title(f'Samples from {description}')
    # Plot covariance matrix
    im = ax2.imshow(Σ, cmap=cm.YlGnBu)
    divider = make_axes_locatable(ax2)
    cax = divider.append_axes('right', size='5%', pad=0.02)
    cbar = plt.colorbar(im, ax=ax2, cax=cax)
    cbar.ax.set_ylabel('$K(X,X)$', fontsize=8)
    ax2.set_title(f'Covariance matrix\n{description}')
    ax2.set_xlabel('X', fontsize=10, labelpad=0)
    ax2.set_ylabel('X', fontsize=10, labelpad=0)
    # Show 5 custom ticks on x an y axis of covariance plot
    nb_ticks = 5
    ticks = list(range(xlim[0], xlim[1]+1))
    ticks_idx = np.rint(np.linspace(
        1, len(ticks), num=min(nb_ticks,len(ticks)))-1).astype(int)
    ticks = list(np.array(ticks)[ticks_idx])
    ax2.set_xticks(np.linspace(0, len(X), len(ticks)))
    ax2.set_yticks(np.linspace(0, len(X), len(ticks)))
    ax2.set_xticklabels(ticks)
    ax2.set_yticklabels(ticks)
    if rotate_x_labels:
        for l in ax2.get_xticklabels():
            l.set_rotation(30)
    ax2.grid(False)
```

### 6.2 White noise kernel

The [white noise](https://en.wikipedia.org/wiki/White_noise) kernel represents independent and identically distributed noise added to the Gaussian process distribution. 

$$k(x,x) = \sigma_^2I_n$$

with:
   * $\sigma^2$ the variance of the noise
   * $I_n$ the identity matrix

This formula results in a covariance matrix with zeros everywhere except on the diagonal of the covariance matrix. This diagonal contains the variances of the individual random variables. All covariances between samples are zero because the noise is uncorrelated.

Samples from the white noise kernel together with a visual representation of the covariance matrix are plotted in the next figure. 

```
# Plot kernel matrix and samples of white noise kernel

nb_of_samples = 100  # Number of test points.
nb_of_realizations = 3  # Number of function realizations
# Generate independent samples that can be transformed
xlim = (-2, 2)
X = np.expand_dims(np.linspace(*xlim, nb_of_samples), 1)

# Start plotting
fig = plt.figure(figsize=(7, 2.7)) 
gs = gridspec.GridSpec(
    1, 1, figure=fig, wspace=0.0, hspace=0.0)

# Sample from the prior
Σ = np.eye(nb_of_samples)  # Identity matrix
y = np.random.multivariate_normal(
    mean=np.zeros(nb_of_samples), cov=Σ, 
    size=nb_of_realizations).T
# Plot
plot_kernel(
    X, y, Σ, 'white noise kernel', 
    fig, gs[0], xlim, scatter=True)
fig.tight_layout()
plt.show()
```

<p align="center"><img src="https://github.com/jo2616/Portfolio/blob/main/dependencies/covariance-matrix-white-noise-kernel.png"></p>


------


### 6.3 Exponentiated quadratic kernel


The [exponentiated quadratic](https://www.tensorflow.org/probability/api_docs/python/tfp/math/psd_kernels/ExponentiatedQuadratic) kernel (also known as squared exponential kernel, Gaussian kernel or radial basis function kernel) is one of the most popular kernels used in Gaussian process modelling. It can be computed as: 

$$k(x_a,x_b) = \sigma^2 exp \begin{pmatrix} - \dfrac{||x_a - x_b||^2}{2l^2} \end{pmatrix}$$

with:
   * $\sigma^2$ the overall variance ($\sigma$ is also known as amplitude)
   * $l$ the lengthscale

Using the exponentiated quadratic kernel will result in a [smooth](https://en.wikipedia.org/wiki/Smoothness) prior on functions sampled from the Gaussian process.

The exponentiated quadratic is visualized in the next figures. The first figure shows the distance plot with respect to $0: k(0,x)$. Note that the similarity outputted by the kernel decreases exponentially towards $0$ the farther we move move away from the center, and that the similarity is maximum at the center $x_a = x_b$. 


```
# Plot exponentiated quadratic distance

xlim = (-4, 4)
X = np.expand_dims(np.linspace(*xlim, num=75), 1)
zero = np.array([[0.]])
# Make the plots
fig, ax = plt.subplots(figsize=(5.4, 3))

Σ = tfk.ExponentiatedQuadratic(amplitude=1., length_scale=1.).matrix(zero, X).numpy()
ax.plot(X[:,0], Σ[0,:], label='$\\ell = 1$, $\\sigma = 1$')
Σ = tfk.ExponentiatedQuadratic(amplitude=1., length_scale=0.5).matrix(zero, X).numpy()
ax.plot(X[:,0], Σ[0,:], label='$\\ell = 0.5$, $\\sigma = 1$')
Σ =  tfk.ExponentiatedQuadratic(amplitude=0.5, length_scale=1.).matrix(zero, X).numpy()

ax.plot(X[:,0], Σ[0,:], label='$\\ell = 1$, $\\sigma = 0.5$')
ax.set_xlabel('$x_a - x_b$', fontsize=11)
ax.set_ylabel('$K(x_a,x_b)$', fontsize=11)
ax.set_title('Exponentiated quadratic distance plot')
ax.set_ylim([0, 1.1])
ax.set_xlim(*xlim)
ax.legend(loc=1)
plt.tight_layout()
plt.show()
```

<p align="center"><img src="https://github.com/jo2616/Portfolio/blob/main/dependencies/exponentiated-quadratic-distance-plot.png"></p>


The following figure shows samples from the exponentiated quadratic kernel together with a visual representation of its covariance matrix.

Observe in the previous and following figure that increasing the lengthscale parameter $l$ increases the spread of the covariance. Increasing the amplitude parameter $\sigma$ increases the maximum value of the covariance. 

```
# Plot kernel matrix and samples of exponentiated quadratic

nb_of_samples = 150  # Number of test points.
nb_of_realizations = 3  # Number of function realizations
# Generate input points
xlim = (-4, 4)
X = np.expand_dims(np.linspace(*xlim, nb_of_samples), 1)

# Start plotting
fig = plt.figure(figsize=(7, 10)) 
gs = gridspec.GridSpec(
    4, 1, figure=fig, wspace=0.2, hspace=0.4)

# Plot first
Σ = tfk.ExponentiatedQuadratic(amplitude=1., length_scale=1.).matrix(X, X).numpy()
y = np.random.multivariate_normal(
    mean=np.zeros(nb_of_samples), cov=Σ, 
    size=nb_of_realizations).T
plot_kernel(
    X, y, Σ, '$\\ell = 1$, $\\sigma = 1$', 
    fig, gs[0], xlim)

# Plot second
Σ = tfk.ExponentiatedQuadratic(amplitude=1., length_scale=0.3).matrix(X, X).numpy()
y = np.random.multivariate_normal(
    mean=np.zeros(nb_of_samples), cov=Σ, 
    size=nb_of_realizations).T
plot_kernel(
    X, y, Σ, '$\\ell = 0.3$, $\\sigma = 1$', 
    fig, gs[1], xlim)

# Plot second
Σ = tfk.ExponentiatedQuadratic(amplitude=1., length_scale=2.).matrix(X, X).numpy()
y = np.random.multivariate_normal(
    mean=np.zeros(nb_of_samples), cov=Σ, 
    size=nb_of_realizations).T
plot_kernel(
    X, y, Σ, '$\\ell = 2$, $\\sigma = 1$', 
    fig, gs[2], xlim)

# Plot third
Σ = tfk.ExponentiatedQuadratic(amplitude=10., length_scale=1.).matrix(X, X).numpy()
y = np.random.multivariate_normal(
    mean=np.zeros(nb_of_samples), cov=Σ, 
    size=nb_of_realizations).T
plot_kernel(
    X, y, Σ, '$\\ell = 1$, $\\sigma = 10$',  
    fig, gs[3], xlim)

plt.suptitle('Exponentiated quadratic', y=0.99)
fig.subplots_adjust(
    left=0.07, bottom=0.04, right=0.93, top=0.94)
plt.show()
```

<p align="center"><img src="https://github.com/jo2616/Portfolio/blob/main/dependencies/exponentiated-quadratic.png"></p>


[Back to top](#table-of-contents)

-----

### 6.4 Rational quadratic kernel

$$ k(x_a, x_b) = \sigma^2 \begin{pmatrix} 1 + \dfrac{||x_a - x_b||^2}{2\alphal^2} \end{pmatrix}^{-\alpha}

with:
   * $\sigma^2$ the overall variance ($\sigma$ is also known as amplitude)
   * $l$ the lengthscale
   * $\alpha$ the scale-mixture ($\alpha$ > 0)


Similar to the exponentiated quadratic the rational quadratic kernel will result in a somewhat smooth prior on functions sampled from the Gaussian process. The rational quadratic can be interpreted as an infinite sum of different exponentiated quadratic kernels with different lengthscales with determining the weighting between different lengthscales. When $\alpha \to \infty$ the rational quadratic kernel converges into the exponentiated quadratic kernel.

The rational quadratic is visualized in the next figures. The first figure shows the distance plot with respect to $0:k(0,x)$ with the amplitude $\sigma$ fixed to $1$.

Note that just like the exponentiated quadratic the similarity outputted by the kernel decreases towards $0$ the farther we move move away from the center, and that the similarity is maximum at the center $x_a = x_b$.


```
# Plot rational quadratic distance

xlim = (-7, 7)
X = np.expand_dims(np.linspace(*xlim, num=151), 1)
zero = np.array([[0.]])
# Make the plots
fig, ax = plt.subplots(figsize=(5.4, 3))

Σ = tfk.RationalQuadratic(amplitude=1., length_scale=1., scale_mixture_rate=1.).matrix(zero, X).numpy()
ax.plot(X[:,0], Σ[0,:], label='$\\ell=1$, $\\alpha=1$')
Σ = tfk.RationalQuadratic(amplitude=1., length_scale=5., scale_mixture_rate=1.).matrix(zero, X).numpy()
ax.plot(X[:,0], Σ[0,:], label='$\\ell=5$, $\\alpha=1$')
Σ = tfk.RationalQuadratic(amplitude=1., length_scale=0.2, scale_mixture_rate=1.).matrix(zero, X).numpy()
ax.plot(X[:,0], Σ[0,:], label='$\\ell=0.2$, $\\alpha=1$')
Σ = tfk.RationalQuadratic(amplitude=1., length_scale=1., scale_mixture_rate=0.1).matrix(zero, X).numpy()
ax.plot(X[:,0], Σ[0,:], label='$\\ell=1$, $\\alpha=0.1$')
Σ = tfk.RationalQuadratic(amplitude=1., length_scale=1., scale_mixture_rate=1000.).matrix(zero, X).numpy()
ax.plot(X[:,0], Σ[0,:], label='$\\ell=1$, $\\alpha=1000$')

ax.set_xlabel('$x_a - x_b$', fontsize=11)
ax.set_ylabel('$k(x_a,x_b)$', fontsize=11)
ax.set_title('Rational quadratic distance plot ($\\sigma=1$)')
ax.set_ylim((0, 1.1))
ax.set_xlim(*xlim)
ax.legend(loc=1)
plt.tight_layout()
plt.show()
``` 

<p align="center"><img src="https://github.com/jo2616/Portfolio/blob/main/dependencies/rational-quadratic-distance-plot.png"></p>


The following figure shows samples from the rational quadratic kernel together with a visual representation of its covariance matrix. The amplitude $\sigma$ is fixed to $1$ in all figures, changing the amplitude will have the same effect as changing the amplitude in the exponentiated quadratic.

Observe that in the previous and following figures, increasing the lengthscale parameter $l$ increases the overall spread of the covariance. Decreasing the scale-mixture $\alpha$ will allow for more minor local variations while still keeping the longer scale trends defined by the lengthscale parameter. Increasing the scale-mixture to a large value reduces the minor local variations. 


```
# Plot kernel matrix and samples of exponentiated quadratic

nb_of_samples = 150  # Number of test points.
nb_of_realizations = 3  # Number of function realizations
# Generate input points
xlim = (-5, 5)
X = np.expand_dims(np.linspace(*xlim, nb_of_samples), 1)

# Start plotting
fig = plt.figure(figsize=(7, 12))
gs = gridspec.GridSpec(
    5, 1, figure=fig, wspace=0.2, hspace=0.5)

# Plot first
Σ = tfk.RationalQuadratic(amplitude=1., length_scale=1., scale_mixture_rate=1.).matrix(X, X).numpy()
y = np.random.multivariate_normal(
    mean=np.zeros(nb_of_samples), cov=Σ, 
    size=nb_of_realizations).T
plot_kernel(
    X, y, Σ, '$\\ell=1$, $\\alpha=1$', 
    fig, gs[0], xlim)

# Plot second
Σ = tfk.RationalQuadratic(amplitude=1., length_scale=5., scale_mixture_rate=1.).matrix(X, X).numpy()
y = np.random.multivariate_normal(
    mean=np.zeros(nb_of_samples), cov=Σ, 
    size=nb_of_realizations).T
plot_kernel(
    X, y, Σ, '$\\ell=5$, $\\alpha=1$', 
    fig, gs[1], xlim)

# Plot third
Σ = tfk.RationalQuadratic(amplitude=1., length_scale=0.2, scale_mixture_rate=1.).matrix(X, X).numpy()
y = np.random.multivariate_normal(
    mean=np.zeros(nb_of_samples), cov=Σ, 
    size=nb_of_realizations).T
plot_kernel(
    X, y, Σ, '$\\ell=0.2$, $\\alpha=1$', 
    fig, gs[2], xlim)

# Plot fourth
Σ = tfk.RationalQuadratic(amplitude=1., length_scale=1., scale_mixture_rate=0.1).matrix(X, X).numpy()
y = np.random.multivariate_normal(
    mean=np.zeros(nb_of_samples), cov=Σ, 
    size=nb_of_realizations).T
plot_kernel(
    X, y, Σ, '$\\ell=1$, $\\alpha=0.1$', 
    fig, gs[3], xlim)

# Plot fifth
Σ = tfk.RationalQuadratic(amplitude=1., length_scale=1., scale_mixture_rate=1000.).matrix(X, X).numpy()
y = np.random.multivariate_normal(
    mean=np.zeros(nb_of_samples), cov=Σ, 
    size=nb_of_realizations).T
plot_kernel(
    X, y, Σ, '$\\ell=1$, $\\alpha=1000$', 
    fig, gs[4], xlim)

fig.suptitle('Rational quadratic ($\\sigma=1$)', y=0.99)
fig.subplots_adjust(
    left=0.06, bottom=0.04, right=0.94, top=0.95)
plt.show()
```

<p align="center"><img src="https://github.com/jo2616/Portfolio/blob/main/dependencies/rational-quadratic.png"></p>


[Back to top](#table-of-contents)

-----

### 6.5 Periodic kernel

$$k(x_a, x_b) = \sigma^2exp \begin{pmatrix} - \dfrac{2}{l^2} sin^2 \begin{pmatrix} \pi \dfrac{|x_a - x_b|}{p} \end{pmatrix} \end{pmatrix}$$


with:
   * $\sigma^2$ the overall variance (\sigma is also known as amplitude)
   * $l$ the lengthscale
   * $p$ the period, which is the distance between repetitions


The [periodic kernel](https://www.tensorflow.org/probability/api_docs/python/tfp/math/psd_kernels/ExpSinSquared) allows us to model [periodic functions](https://en.wikipedia.org/wiki/Periodic_function).

The periodic kernel is visualized in the next figures. The first two figures show the distance plot with respect to $0:k(0,x)$ with the amplitude $\sigma$ fixed to $1$ and different variations of the other parameters.

```
def periodic_tf(length_scale, period):
    """Periodic kernel TensorFlow operation."""
    amplitude_tf = tf.constant(1, dtype=tf.float64)
    length_scale_tf = tf.constant(length_scale, dtype=tf.float64)
    period_tf = tf.constant(period, dtype=tf.float64)
    kernel = tfk.ExpSinSquared(
        amplitude=amplitude_tf, 
        length_scale=length_scale_tf,
        period=period_tf)
    return kernel

def periodic(xa, xb, length_scale, period):
    """Evaluate periodic kernel."""
    kernel = periodic_tf(length_scale, period)
    kernel_matrix = kernel.matrix(xa, xb)
    with tf.Session() as sess:
        return sess.run(kernel_matrix)




# Plot periodic distance

xlim = (-2, 2)
X = np.expand_dims(np.linspace(*xlim, num=150), 1)
zero = np.array([[0.]])

# Make the plots
fig, ax = plt.subplots(figsize=(5.4, 3))

Σ = tfk.ExpSinSquared(amplitude=1., length_scale=1., period=1.).matrix(zero, X).numpy()
ax.plot(X[:,0], Σ[0,:], label='$\\ell=1$, $p=1$')
Σ = tfk.ExpSinSquared(amplitude=1., length_scale=2., period=1.).matrix(zero, X).numpy()
ax.plot(X[:,0], Σ[0,:], label='$\\ell=2$, $p=1$')
Σ = tfk.ExpSinSquared(amplitude=1., length_scale=0.5, period=1.).matrix(zero, X).numpy()
ax.plot(X[:,0], Σ[0,:], label='$\\ell=0.5$, $p=1$')

ax.set_xlabel('$x_a - x_b$', fontsize=11)
ax.set_ylabel('$K(x_a,x_b)$', fontsize=11)
ax.set_title('Periodic distance plot ($\\sigma=1$)')
ax.set_ylim((0, 1.1))
ax.set_xlim(*xlim)
ax.legend(loc=1)
fig.tight_layout()
fig.show()


# Second plot
fig, ax = plt.subplots(figsize=(5.4,3))

Σ = tfk.ExpSinSquared(amplitude=1., length_scale=1., period=1.).matrix(zero, X).numpy()
ax.plot(X[:,0], Σ[0,:], label='$\\ell=1$, $p=1$')
Σ = tfk.ExpSinSquared(amplitude=1., length_scale=1., period=0.5).matrix(zero, X).numpy()
ax.plot(X[:,0], Σ[0,:], label='$\\ell=1$, $p=0.5$')
Σ = tfk.ExpSinSquared(amplitude=1., length_scale=1., period=2.).matrix(zero, X).numpy()
ax.plot(X[:,0], Σ[0,:], label='$\\ell=1$, $p=2$')

ax.set_xlabel('$x_a - x_b$', fontsize=11)
ax.set_ylabel('$K(x_a,x_b)$', fontsize=11)
ax.set_title('Periodic distance plot ($\\sigma=1$)')
ax.set_ylim((0, 1.1))
ax.set_xlim(*xlim)
ax.legend(loc=1)
fig.tight_layout()
plt.show()
```

<p align="center"><img src="https://github.com/jo2616/Portfolio/blob/main/dependencies/periodic-distance-plot.png"></p>


The following figure shows samples from the periodic kernel together with a visual representation of its covariance matrix. The amplitude $\sigma$ is fixed to $1$ in all figures.

Observe that in the previous and following figures, increasing the period $p$ increases the distance between the repetitions (increasing the wavelength). Increasing the lengthscale parameter $l$ decreases the local variations within a repetition in the same way that increasing the lengthscale in the exponentiated quadratic kernel decreases the variations over a longer range. 


```
# Plot kernel matrix and samples of periodic

nb_of_samples = 150  # Number of test points.
nb_of_realizations = 3  # Number of function realizations
# Generate input points
xlim = (-2, 2)
X = np.expand_dims(np.linspace(*xlim, nb_of_samples), 1)

# Start plotting
fig = plt.figure(figsize=(7, 12))
gs = gridspec.GridSpec(
    5, 1, figure=fig, wspace=0.2, hspace=0.5)

# Plot first
Σ = tfk.ExpSinSquared(amplitude=1., length_scale=1., period=1.).matrix(X, X).numpy()
y = np.random.multivariate_normal(
    mean=np.zeros(nb_of_samples), cov=Σ, 
    size=nb_of_realizations).T
plot_kernel(
    X, y, Σ, '$\\ell=1$, $p=1$', 
    fig, gs[0], xlim)

# Plot second
Σ = tfk.ExpSinSquared(amplitude=1., length_scale=2., period=1.).matrix(X, X).numpy()
y = np.random.multivariate_normal(
    mean=np.zeros(nb_of_samples), cov=Σ, 
    size=nb_of_realizations).T
plot_kernel(
    X, y, Σ, '$\\ell=2$, $p=1$', 
    fig, gs[1], xlim)

# Plot third
Σ = tfk.ExpSinSquared(amplitude=1., length_scale=0.5, period=1.).matrix(X, X).numpy()
y = np.random.multivariate_normal(
    mean=np.zeros(nb_of_samples), cov=Σ, 
    size=nb_of_realizations).T
plot_kernel(
    X, y, Σ, '$\\ell=0.5$, $p=1$', 
    fig, gs[2], xlim)

# Plot fourth
Σ = tfk.ExpSinSquared(amplitude=1., length_scale=1., period=0.5).matrix(X, X).numpy()
y = np.random.multivariate_normal(
    mean=np.zeros(nb_of_samples), cov=Σ, 
    size=nb_of_realizations).T
plot_kernel(
    X, y, Σ, '$\\ell=1$, $p=0.5$', 
    fig, gs[3], xlim)

# Plot fifth
Σ = tfk.ExpSinSquared(amplitude=1., length_scale=1., period=2.).matrix(X, X).numpy()
y = np.random.multivariate_normal(
    mean=np.zeros(nb_of_samples), cov=Σ, 
    size=nb_of_realizations).T
plot_kernel(
    X, y, Σ, '$\\ell=1$, $p=2$',
    fig, gs[4], xlim)

fig.suptitle('Periodic ($\\sigma=1$)', y=0.99)
fig.subplots_adjust(
    left=0.06, bottom=0.04, right=0.94, top=0.95)
plt.show()
```


<p align="center"><img src="https://github.com/jo2616/Portfolio/blob/main/dependencies/periodic.png"></p>


[Back to top](#table-of-contents)

-----

### 6.6 Combining kernels by multiplication


Kernels can be combined by multiplying them together. Multiplying kernels is an elementwise multiplication of their corresponding covariance matrices. This means that the covariances of the two multiplied kernels will only have a high value if both covariances have a high value. The multiply operation can thus be interpreted as an AND operation. 


#### Local periodic kernel


The local periodic kernel is a multiplication of the periodic kernel with the exponentiated quadratic kernel to allow the periods to vary over longer distances. Note that the variance parameters $=\sigma^2$ are combined into one. 

$$k(x_a, x_b) = \sigma^2 exp \begin{pmatrix} - \dfrac{2}{l_p^2} sin^2 \begin{pmatrix} \pi \dfrac{|x_a - x_b|}{p} \end{pmatrix}\end{pmatrix} exp \begin{pmatrix} - \dfrac{||x_a - x_b||^2}{2l_{eq}^2} \end{pmatrix}$$

with:
   * $\sigma^2$ the overall variance ($\sigma$ is also known as amplitude)
   * $l_p$ lengthscale of the periodic function
   * $p$ the period
   * $l_eq$ the lengthscale of the exponentiated quadratic


```
def get_local_periodic_kernel(periodic_length_scale, period, amplitude, local_length_scale):
    periodic = tfk.ExpSinSquared(amplitude=amplitude, length_scale=periodic_length_scale, period=period)
    local = tfk.ExponentiatedQuadratic(length_scale=local_length_scale)
    return periodic * local
```

The local periodic kernel is visualized in the next figures. The first figure shows the distance plot with respect to $0:k(0,x)$ with only variations of the lengthscale of the exponentiated quadratic. 

```
# Plot locally periodic distance
xlim = (-2, 2)
X = np.expand_dims(np.linspace(*xlim, num=150), 1)
zero = np.array([[0.]])

# Make the plots
fig, ax = plt.subplots(figsize=(5.4, 3))
Σ = get_local_periodic_kernel(periodic_length_scale=1., period=1., amplitude=1., local_length_scale=1.).matrix(zero, X).numpy()
ax.plot(X[:,0], Σ[0,:], label='$\\ell_{eq}=1$')
Σ = get_local_periodic_kernel(periodic_length_scale=1, period=1, amplitude=1, local_length_scale=0.5).matrix(zero, X).numpy()
ax.plot(X[:,0], Σ[0,:], label='$\\ell_{eq}=0.5$')
Σ = get_local_periodic_kernel(periodic_length_scale=1., period=1., amplitude=1., local_length_scale=2.).matrix(zero, X).numpy()
ax.plot(X[:,0], Σ[0,:], label='$\\ell_{eq}=2$')
ax.set_xlabel('$x_a - x_b$', fontsize=11)
ax.set_ylabel('$K(x_a,x_b)$', fontsize=11)
ax.set_title('Local periodic distance plot ($\\sigma=1$, $\\ell_p=1$, $p=1$)')
ax.set_ylim((0, 1.1))
ax.set_xlim(*xlim)
ax.legend(loc=1)
fig.tight_layout()
plt.show()
```

<p align="center"><img src="https://github.com/jo2616/Portfolio/blob/main/dependencies/local-periodic-distance-plot.png"></p>


The following figure shows samples from the local periodic kernel together with a visual representation of its covariance matrix. Only variations of the lengthscale of the exponentiated quadratic $l_eq$ are shown, the rest of the parameters are fixed to $1$.

Observe that increasing the lengthscale parameter $l_eq$ increases the periodic covariance over a longer lengthscale and keeps the repetitions close to each other more consistent. 

```
# Plot kernel matrix and samples of local periodic

nb_of_samples = 150  # Number of test points.
nb_of_realizations = 3  # Number of function realizations
# Generate input points
xlim = (-3, 3)
X = np.expand_dims(np.linspace(*xlim, nb_of_samples), 1)

# Start plotting
fig = plt.figure(figsize=(7, 8))
gs = gridspec.GridSpec(
    3, 1, figure=fig, wspace=0.2, hspace=0.4)

# Plot first
Σ = get_local_periodic_kernel(periodic_length_scale=1., period=1., amplitude=1., local_length_scale=1.).matrix(X, X).numpy()
y = np.random.multivariate_normal(
    mean=np.zeros(nb_of_samples), cov=Σ, 
    size=nb_of_realizations).T
plot_kernel(
    X, y, Σ, '$\\ell_{eq}=1$', 
    fig, gs[0], xlim)

# Plot second
Σ = get_local_periodic_kernel(periodic_length_scale=1., period=1., amplitude=1., local_length_scale=0.5).matrix(X, X).numpy()
y = np.random.multivariate_normal(
    mean=np.zeros(nb_of_samples), cov=Σ, 
    size=nb_of_realizations).T
plot_kernel(
    X, y, Σ, '$\\ell_{eq}=0.5$', 
    fig, gs[1], xlim)

# Plot third
Σ = get_local_periodic_kernel(periodic_length_scale=1., period=1., amplitude=1., local_length_scale=3.).matrix(X, X).numpy()
y = np.random.multivariate_normal(
    mean=np.zeros(nb_of_samples), cov=Σ, 
    size=nb_of_realizations).T
plot_kernel(
    X, y, Σ, '$\\ell_{eq}=3$', 
    fig, gs[2], xlim)

fig.suptitle('Local periodic ($\\sigma=1$, $\\ell_p=1$, $p=1$)', y=0.99)
fig.subplots_adjust(left=0.07, bottom=0.05, right=0.93, top=0.91)
plt.show()
```

<p align="center"><img src="https://github.com/jo2616/Portfolio/blob/main/dependencies/local-periodic.png"></p>


[Back to top](#table-of-contents)

-----

### 6.7 Combining kernels by addition


Kernels can be combined by adding them together. Adding kernels is an elementwise addition of their corresponding covariance matrices. This means that the covariances of the two added kernels will only have a low value if both of the covariances have a low value. The addition operation can thus be interpreted as an OR operation. 


An example of a kernel combined by addition is the kernel we fitted in our previous example of fitting a Gaussian process. This kernel needed to combine different characteristics of the data such as: long term smooth change in unit levels, seasonality, and short to medium term irregularities.

The final kernel was defined as a sum of the exponentiated quadratic kernel, local periodic, and rational quadratic kernel plus observational white noise. The hyperparameters were fitted on the data using a maximum likelihood method.

The prior defined by this kernel with fitted hyperparameters is illustrated in the following figures. These figures will show some samples of the kernel and a visual representation of its covariance over different ranges of input. 


```
def get_combined_kernel():
    smooth_kernel = tfk.ExponentiatedQuadratic(
        amplitude=107.26,
        length_scale=90.044)
    local_periodic_kernel = get_local_periodic_kernel(
        periodic_length_scale=1.65,
        period=1.,
        amplitude=3.07,
        local_length_scale=131.)
    irregular_kernel = tfk.RationalQuadratic(
        amplitude=1.,
        length_scale=1.38,
        scale_mixture_rate=0.111)
    return smooth_kernel + local_periodic_kernel + irregular_kernel



# Plot kernel matrix and samples of combined kernel

nb_of_samples = 150  # Number of test points.

# Start plotting
fig = plt.figure(figsize=(7, 8)) 
gs = gridspec.GridSpec(
    3, 1, figure=fig, wspace=0.2, hspace=0.5)

# Plot first
nb_of_realizations = 1
xlim = (0, 5)
X = np.expand_dims(np.linspace(*xlim, nb_of_samples), 1)
Σ = get_combined_kernel().matrix(X, X).numpy()
y = np.random.multivariate_normal(
    mean=np.zeros(nb_of_samples), cov=Σ, 
    size=nb_of_realizations).T
plot_kernel(
    X, y, Σ, 'fitted kernel', fig, gs[0], xlim)

# Plot second
nb_of_realizations = 1
xlim = (0, 10)
X = np.expand_dims(np.linspace(*xlim, nb_of_samples), 1)
Σ = get_combined_kernel().matrix(X, X).numpy()
y = np.random.multivariate_normal(
    mean=np.zeros(nb_of_samples), cov=Σ, 
    size=nb_of_realizations).T
plot_kernel(
    X, y, Σ, 'fitted kernel', fig, gs[1], xlim)

# Plot third
nb_of_realizations = 5
xlim = (0, 50)
X = np.expand_dims(np.linspace(*xlim, nb_of_samples), 1)
Σ = get_combined_kernel().matrix(X, X).numpy()
y = np.random.multivariate_normal(
    mean=np.zeros(nb_of_samples), cov=Σ, 
    size=nb_of_realizations).T
plot_kernel(
    X, y, Σ, 'fitted kernel', fig, gs[2], xlim)

fig.suptitle('Combined kernel', y=0.97)
plt.show()
```

<p align="center"><img src="https://github.com/jo2616/Portfolio/blob/main/dependencies/combined-kernel.png"></p>


[Back to top](#table-of-contents)

-----



## References

<sub name="f1">[1]</sub> Pavliotis, G.A., 2014. Stochastic Processes and Applications, Texts in Applied Mathematics. Springer New York. (https://doi.org/10.1007/978-1-4939-1323-7). [↩](#a1)

<sub name="f2">[2]</sub> Rasmussen, CE, & Williams, CKI 2005, Gaussian Processes for Machine Learning, MIT Press, Cambridge. (https://ebookcentral.proquest.com/lib/columbia/detail.action?docID=3338604). [↩](#a2)




[Back to top](#table-of-contents)

-----

