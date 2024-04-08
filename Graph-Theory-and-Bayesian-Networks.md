
### Table of Contents
1. [Causal Inference with Bayesian Networks](#1-causal-inference-with-bayesian-networks)
2. [Bayesian Networks (BNs)](#2-bayesian-networks-bns)
3. 


[References](#references)

------


## 1. Causal Inference with Bayesian Networks

### 1.1 Causality

Experts with engineers and developers in various domains are commonly interested in discovering causal relationships to answer questions like
```
“What drives economical prosperity?”, “What fraction of patients can a given drug save?”, 
“How much would a power failure cost to a given manufacturing plant?”.
```
The ability to identify truly causal relationships is fundamental to developing impactful interventions in medicine, policy, business, and other domains.

Often, in the absence of randomised control trials, there is a need for causal inference purely from observational data. However, in this case the commonly known fact that
```
correlation does not imply causation
```
comes to life. Therefore, it is crucial to distinguish between events that cause specific outcomes and those that merely correlate. One possible explanation for correlation between variables where neither causes the other is the presence of confounding variables that influence both the target and a driver of that target. Unobserved confounding variables are severe threats when doing causal inference on observational data. The research community has made significant contributions to develop methods and techniques for this type of analysis. [Potential outcomes framework (Rubin causal model)](https://5harad.com/mse331/papers/rubin_causal_inference.pdf), [propensity score matching](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3144483/) and [structural causal models](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC2836213/) are, arguably, the most popular frameworks for observational causal inference.

Here, we focus on the structural causal models and one particular type, Bayesian Networks.

Interested users can find more details in the [references section](#references).


[Back to top](#table-of-contents)

-----


### 1.2 Structural Causal Models (SCMs)

**Structural causal models** represent causal dependencies using graphical models that provide an intuitive visualization by representing variables as nodes and relationships between variables as edges in a graph.

SCMs serve as a comprehensive framework unifying graphical models, structural equations, and counterfactual and interventional logic.

Graphical models serve as a language for structuring and visualizing knowledge about the world and can incorporate both data-driven and human inputs.

Counterfactuals enable the articulation of something there is a desire to know, and structural equations serve to tie the two together.

SCMs had a transformative impact on multiple data-intensive disciplines (e.g. epidemiology, economics, etc.), enabling the codification of the existing knowledge in diagrammatic and algebraic forms and consequently leveraging data to estimate the answers to interventional and counterfactual questions.

Bayesian Networks are one of the most widely used SCMs.


[Back to top](#table-of-contents)

-----

## 2. Bayesian Networks (BNs)

### 2.1 Directed Acyclic Graph (DAG)

A `graph` is a collection of `nodes` and `edges`, where the nodes are some objects, and edges between them represent some connection between these objects. A `directed graph`, is a graph in which each edge is orientated from one node to another node. In a directed graph, an edge goes from a `parent` node to a `child` node. A path in a directed graph is a sequence of edges such that the ending node of each edge is the starting node of the next edge in the sequence. A `cycle` is a path in which the starting node of its first edge equals the ending node of its last edge. A directed acyclic graph is a directed graph that has no cycles.
<p align="center"><img src="https://causalnex.readthedocs.io/en/stable/04_user_guide/graph.png" width='250' height='250'></p>
<p align="center">Figure 1. A simple directed acyclic graph</p>
<p align="center"><img src="https://causalnex.readthedocs.io/en/stable/04_user_guide/graph_definitions.png" width='350' height='250'></p>

<p align="center">Figure 2. A more complex graph with a cycle and an isolated node. <br />
This graph can be turned into a DAG by removing one of the edges forming a cycle (F,G), (E,F), or (G,E)</p>

### 2.2 What Bayesian Networks are and are not

**Bayesian Networks** are probabilistic graphical models that represent the dependency structure of a set of variables and their joint distribution efficiently in a factorised way.

Bayesian Network consists of a DAG, a causal graph where nodes represents random variables and edges represent the the relationship between them, and a conditional probability distribution (CPDs) associated with each of the random variables.

If a random variable has parents in the BN then the CPD represents $P(\text{variable|parents})$ i.e. the probability of that variable given its parents. In the case, when the random variable has no parents it simply represents $P(\text{variable})$ i.e. the probability of that variable.

Even though we are interested in the joint distribution of the variables in the graph, Bayes’ rule requires us to only specify the conditional distributions of each variable given its parents.

The links between variables in Bayesian Networks encode dependency but not necessarily causality. In this package we are mostly interested in the case where Bayesian Networks are causal. Hence, the edge between nodes should be seen as a cause -> effect relationship.

------

#### Steps for working with a Bayesian Network

BN models are built in a multi-step process before they can be used for analysis.

   1. Structure Learning. The structure of a network describing the relationships between variables can be learned from data, or built from expert knowledge.
   2. Structure Review. Each relationship should be validated, so that it can be asserted to be causal. This may involve flipping / removing / adding learned edges, or confirming expert knowledge from trusted literature or empirical beliefs.
   3. Likelihood Estimation. The conditional probability distribution of each variable given its parents can be learned from data.
   4. Prediction & Inference. The given structure and likelihoods can be used to make predictions, or perform observational and counterfactual inference. 

Important consideration to keep in mind: <br />
`Since BNs themselves are not inherently causal models, the structure learning algorithms on their own merely learn that there are dependencies between variables. A useful approach to the problem is to first group the features into themes and constrain the search space to inspect how themes of variables relate. If there is further domain knowledge available, it can be used as additional constraints before learning a graph algorithmically.`


#### What can we use Bayesian Networks for?

The probabilities of variables in Bayesian Networks update as observations are added to the model. This is useful for inference or counterfactuals, and for predictive analytics. Metrics can help us understand the strength of relationships between variables.
   1. The sensitivity of nodes to changes in observations of other events can be used to assess what changes could lead to what effects;
   2. The active trail of a target node identifies which other variables have any effect on the target.


### 2.3 Advantages and Drawbacks of Bayesian Networks

#### Advantages
   * Bayesian Networks offer a graphical representation that is reasonably interpretable and easily explainable;
   * Relationships captured between variables in a Bayesian Network are more complex yet hopefully more informative than a conventional model;
   * Models can reflect both statistically significant information (learned from the data) and domain expertise simultaneously;
   * Multiple metrics can used to measure the significance of relationships and help identify the effect of specific actions;
   * Offer a mechanism of suggesting counterfactual actions and combine actions without aggressive independence assumptions.

#### Drawbacks
   * Granularity of modelling may have to be lower. However, this may either not be necessary, or can be run in tangent to other techniques that provide accuracy but are less interpretable;
   * Computational complexity is higher. However, this can be offset with careful feature selection and a less granular discretisation policy, but at the expense of predictive power;
   * This is (unfortunately) not a way of fully automating Causal Inference.




[Back to top](#table-of-contents)

-----


## References

<sub name="f1">[1]</sub> Rubin, Donald B. “Causal Inference Using Potential Outcomes: Design, Modeling, Decisions.” Journal of the American Statistical Association, vol. 100, no. 469, 2005, pp. 322–31. JSTOR. (http://www.jstor.org/stable/27590541). [↩](#a1)

<sub name="f2">[2]</sub> Dieng, A.B., 2020. Deep Probabilistic Graphical Modeling. Columbia University. (https://doi.org/10.7916/d8-gt4e-6m45). [↩](#a2)

<sub name="f3">[3]</sub> ~~Sant’Anna, P. H. C., & Zhao, J. (2020). Doubly robust difference-in-differences estimators. Journal of Econometrics, 219(1), 101–122. (https://doi.org/https://doi.org/10.1016/j.jeconom.2020.06.003).~~ [↩](#a3)

<sub name="f4">[4]</sub> ~~Roth, J., Sant’Anna, P. H. C., Bilinski, A., & Poe, J. (2023). What’s Trending in Difference-in-Differences? A Synthesis of the Recent Econometrics Literature. (https://doi.org/10.48550/arXiv.2201.01194).~~ [↩](#a4)

[Back to top](#table-of-contents)

-----