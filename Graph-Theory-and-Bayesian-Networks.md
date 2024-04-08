
### Table of Contents
1. [Causal Inference with Bayesian Networks](#1-causal-inference-with-bayesian-networks)
   * 1.1 [Causality](#11-causality)
   * 1.2 [Structural Causal Models (SCMs)](#12-structural-causal-models-scms)
2. [Bayesian Networks (BNs)](#2-bayesian-networks-bns)
   * 2.1 [Directed Acyclic Graph (DAG)](#21-directed-acyclic-graph-dag)
   * 2.2 [What Bayesian Networks are and are not](#22-what-bayesian-networks-are-and-are-not)
   * 2.3 [Advantages and Drawbacks of Bayesian Networks](#23-advantages-and-drawbacks-of-bayesian-networks)
3. [The BayesianNetwork Class](#3-the-bayesiannetwork-class)
   * 3.1 [Defining the DAG with `StructureModel`](#31-defining-the-dag-with-structuremodel)
   * 3.2 [Likelihood Estimation and Predictions with `BayesianNetwork`](#32-likelihood-estimation-and-predictions-with-bayesiannetwork)
4. [Querying model and making interventions with `InferenceEngine`](#4-querying-model-and-making-interventions-with-inferenceengine)
   * 4.1 [Querying marginals with `InferenceEngine.query`](#41-querying-marginals-with-inferenceenginequery)
   * 4.2 [Making interventions (Do-calculus) with `InferenceEngine.do_intervention`](#42-making-interventions-docalculus-with-inferenceenginedointervention)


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
comes to life. Therefore, it is crucial to distinguish between events that cause specific outcomes and those that merely correlate. One possible explanation for correlation between variables where neither causes the other is the presence of confounding variables that influence both the target and a driver of that target. Unobserved confounding variables are severe threats when doing causal inference on observational data. The research community has made significant contributions to develop methods and techniques for this type of analysis. [Potential outcomes framework (Rubin causal model)](http://www.jstor.org/stable/27590541)<sup name="a1">[[1]](#f1)</sup>, [propensity score matching](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3144483/)<sup name="a3">[[3]](#f3)</sup> and [structural causal models](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC2836213/)<sup name="a4">[[4]](#f4)</sup> are, arguably, the most popular frameworks for observational causal inference.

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

## 3. The BayesianNetwork Class

The `BayesianNetwork` class is the central class for the causal inference analysis. It is built on top of the `StructureModel` class, which is an extension of `networkx.DiGraph`

`StructureModel` represents a causal graph, a DAG of the respective BN and holds directed edges, describing a *cause -> effect* relationship. In order to define the `BayesianNetwork`, users should provide a relevant `StructureModel`.

Cycles are permitted within a `StructureModel` object. However, only acyclic connected `StructureModel` objects are allowed in the construction of `BayesianNetwork`; isolated nodes are not allowed.

### 3.1 Defining the DAG with `StructureModel`

There are two ways we can define a causal model: 
1. fully manually (using domain expertise); or,
2. learn the network structure automatically from the data using the `NOTEARS`<sup name="a5">[[5]](#f5)</sup> algorithm. 

------

#### Manual Method

```
    from causalnex.structure import StructureModel
    # Encoding the causal graph suggested by an expert
    #        d
    #     ↙  ↓  ↘
    #    a ← b → c
    #        ↑  ↗
    #        e
    sm_manual = StructureModel()
    sm_manual.add_edges_from(
        [
            ("b", "a"),
            ("b", "c"),
            ("d", "a"),
            ("d", "c"),
            ("d", "b"),
            ("e", "c"),
            ("e", "b"),
        ],
        origin="expert",
    )
```

------

#### DAGs with NOTEARS algorithm

```
    from causalnex.structure.notears import from_pandas
    from causalnex.network import BayesianNetwork

    # Unconstrained learning of the structure from data
    sm = from_pandas(data)
    # Imposing edges that are not allowed in the causal model
    sm_with_tabu_edges = from_pandas(data, tabu_edges=[("e", "a")])
    # Imposing parent nodes that are not allowed in the causal model
    sm_with_tabu_parents = from_pandas(data, tabu_parent_nodes=["a", "c"])
    # Imposing child nodes that are not allowed in the causal model
    sm_with_tabu_parents = from_pandas(data, tabu_child_nodes=["d", "e"])
```

The output of the algorithm should be inspected, and adjusted if required, by a domain expert. This is a targeted effort to encode important domain knowledge in models, and avoid spurious relationships.

```
    # Removing the learned edge from the model
    sm.remove_edge("a", "c")
    # Changing the direction of the learned edge
    sm.remove_edge("c", "d")
    sm.add_edge("d", "c", origin="learned")
    # Adding the edge that was not learned by the algorithm
    sm.add_edge("a", "e", origin="expert")
```

------

### 3.2 Likelihood Estimation and Predictions with `BayesianNetwork`

Once the graph has been determined, the `BayesianNetwork` can be initialized and the conditional probability distributions of the variables can be learned from the data.

Maximum likelihood or Bayesian parameter estimation can be used for learning the CPDs.

When learning CPDs of the BN:
   * The dicscretised data should be used (either high or low granularity of features and target variables can be used);
   * Overfitting and underfitting of CPDs can be avoided with an appropriate train/test split of the data.

```
    from causalnex.network import BayesianNetwork
    from causalnex.discretiser import Discretiser

    # Inititalise BN with defined structure model
    bn = BayesianNetwork(sm)
    # First, learn all the possible states of the nodes using the whole dataset
    bn.fit_node_states(data_discrete)
    # Fit CPDs using the training dataset with the discretised continuous variable "c"
    train_data_discrete = train_data.copy()
    train_data_discrete["c"] = Discretiser(method="uniform").transform(discretised_data["c"].values)
    bn.fit_cpds(train_data_discrete, method="BayesianEstimator", bayes_prior="K2")
```

Once the CPDs are learned, they can be used to predict the state of a node as well as probability of each possible state of a node, based on some input data (e.g., previously unseen test data) and learned CPDs:

```
    predictions = bn.predict(test_data_discrete, "c")
    predicted_probabilities = bn.predict_probability(test_data_discrete, "c")
```

Last thing to note:
<br />
`When all parents of a given node exist within input data, the method inspects the CPDs directly and avoids traversing the full network. When some parents do not exist within input data, the most likely state for every node that is not contained within data is computed, and the predictions are made accordingly.`


[Back to top](#table-of-contents)

-----

## 4. Querying model and making interventions with `InferenceEngine`

After iterating over the model structure, CPDs, and validating the model quality, we can undertake inference on a BN to examine expected behaviour and gain insights.

`InferenceEngine` class provides methods to query marginals based on observations and to make interventions (a.k.a. DO-calculus) on a Bayesian Network.

### 4.1 Querying marginals with `InferenceEngine.query`

Inference and observation of evidence are done on the fly, following a deterministic [Junction Tree Algorithm (JTA)](https://ermongroup.github.io/cs228-notes/inference/jt/).

To query the model for baseline marginals that reflect the population as a whole, a `query` method can be used.

```
    from causalnex.inference import InferenceEngine

    # Updating the model on the whole dataset
    bn.fit_cpds(data_discrete, method="BayesianEstimator", bayes_prior="K2")
    ie = InferenceEngine(bn)
    # Querying all the marginal probabilities of the model's distribution
    marginals = ie.query({})
```

Users can also query the marginals of states in a BN given some observations. These observations can be made anywhere in the network; the marginal distributions of nodes (including the target variable) will be updated and their impact will be propagated through to the node of interest:

```
    # Querying the marginal probabilities of the model's distribution
    # after an observed state of the node "b"
    marginals_after_observations = ie.query({"b": True})
```

Important things to note:
   * For complex networks, the JTA may take an hour to update the probabilities throughout the network;
   * This process can not be parallelised, but multiple queries can be run in parallel;


### 4.2 Making interventions (Do-calculus) with `InferenceEngine.do_intervention`

Users can use the insights from the inference and observation of evidence to encode taking actions and observe the effect of these actions on the target variable.

Simple Do-Calculus is supported, allowing us to Make an intervention on the Bayesian Network.

Users can apply an intervention to any node in the data, updating its distribution using a do operator, examining the effect of that intervention by querying marginals and resetting any interventions:

```
    # Doing an intervention to the node "d"
    ie.do_intervention("d", True)
    # Querying all the updated marginal probabilities of the model's distribution
    marginals_after_interventions = ie.query({})
    # Re-introducing the original conditional dependencies
    ie.reset_do("d")
```


[Back to top](#table-of-contents)

-----


## References

<sub name="f1">[1]</sub> Rubin, Donald B. “Causal Inference Using Potential Outcomes: Design, Modeling, Decisions.” Journal of the American Statistical Association, vol. 100, no. 469, 2005, pp. 322–31. JSTOR. (http://www.jstor.org/stable/27590541). [↩](#a1)

<sub name="f2">[2]</sub> Dieng, A.B., 2020. Deep Probabilistic Graphical Modeling. Columbia University. (https://doi.org/10.7916/d8-gt4e-6m45). [↩](#a2)

<sub name="f3">[3]</sub> Austin PC. An Introduction to Propensity Score Methods for Reducing the Effects of Confounding in Observational Studies. Multivariate Behav Res. 2011;46(3):399-424. (https://doi.org/10.1080/00273171.2011.568786). [↩](#a3)

<sub name="f4">[4]</sub> Pearl J. An introduction to causal inference. Int J Biostat. 2010;6(2):7. Published 2010 Feb 26. (https://doi.org/10.2202%2F1557-4679.1203). [↩](#a4)

<sub name="f5">[5]</sub> Zheng, X., Aragam, B., Ravikumar, P., & Xing, E. P. (2018). DAGs with NO TEARS: Continuous Optimization for Structure Learning. (https://doi.org/10.48550/arXiv.1803.01422). [↩](#a5)

[Back to top](#table-of-contents)

-----