# Topological Validation of Parameter Inference in Gene Regulatory Networks

Companion code for the study by Wael El-Khateeb, William Kalies, and Bernardo Rivas.

Can a model fit the observed trajectories and still predict the wrong stable states? We infer parameters from simulated Hill trajectories and use DSGRN to compare the labeled Conley–Morse graphs of the corresponding switching systems. We then check selected Hill equilibria and EMT phenotypes separately.

For a concrete example, open [Mixed-2](07_mixed_2.ipynb). A fit recovers the generating region and graph, yet the number of attracting Hill equilibria drops from four to two. Restoring one threshold at a time shows how the count changes.

## Run the notebooks

Each notebook runs independently and includes its outputs for reading on GitHub. Use Python 3.12 and run these commands from the directory containing this README.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab
```

Choose the Python kernel from this environment. Run all cells to analyze the [saved fits](data/README.md), regenerate the introductory trajectories, and repeat the numerical checks. The default cells need only the Python packages above. [Refitting](REPRODUCING.md) uses additional software and can take substantially longer.

## Methods

The three introductions use the same four toggle trajectories at 5% noise with seed 7.

Graph computations use the level-3 cubical blowup with the default transition rules in [faster-dsgrn at 0dd438c](https://github.com/bernardorivas/DSGRN/tree/0dd438c5aa97c2a5dd7767bac271c5c086a54c0f). The version number alone does not identify these transition rules. Use the [pinned dependency](requirements-fit.txt) when recomputing graphs. We retain all Morse vertices, including those with zero Conley ranks in every degree.

| Notebook | Calculation |
| --- | --- |
| [01. Nonlinear least squares](01_least_squares.ipynb) | Integrate from fitted initial states and recompute the log residual sum of squares. |
| [02. JointWENDy](02_joint_wendy.ipynb) | Evaluate a weak residual and reconstruct the weak likelihood. |
| [03. Physics-informed neural networks](03_pinn.ipynb) | Inspect the two losses and integrate the inferred Hill equations. |
| [04. DSGRN](04_dsgrn.ipynb) | Locate a parameter region and compare Conley-index-labeled graphs. |

## Experiments

| Notebook | Question |
| --- | --- |
| [05. Toggle switch](05_toggle.ipynb) | How often do the fits recover the graph of the symmetric switch? |
| [06. Repressilator](06_repressilator.ipynb) | Does graph recovery preserve equilibrium stability? |
| [07. Mixed-2](07_mixed_2.ipynb) | How many Hill sinks remain when the switching graph is correct? |
| [08. Mixed-3](08_mixed_3.ipynb) | Does starting LS at the JointWENDy estimate help on the same data? |
| [09. Epithelial–mesenchymal transition](09_emt.ipynb) | What changes when Snail1 is hidden or sampled more frequently? |
| [10. One or two toggle starts](10_toggle_ambiguity.ipynb) | Can a second trajectory distinguish two competing predictions? |
| [11. Nine toggle regions](11_toggle_sweep.ipynb) | How often does graph recovery identify the generating region? |
| [12. Neighboring regions](12_neighbors.ipynb) | What happens when data come from across a graph-changing wall? |
| [13. Sampling designs](13_sampling_designs.ipynb) | How do initial states, noise and wall distance affect acceptance? |
| [14. EMT wall profiles](14_emt_profiles.ipynb) | What does it cost to reach a wall in a constrained refit? |
| [15. EMT restarts](15_emt_restarts.ipynb) | What changes when a constrained fit improves the baseline? |
| [16. Estimator pilot](16_estimator_pilot.ipynb) | How do the weak-form implementations compare on the pilot data? |
| [17. PINN pilot](17_pinn_pilot.ipynb) | How sensitive are the results to training and residual resampling? |
| [18. Generating parameters](18_generating_parameters.ipynb) | Which cells do the trajectories reach, and which thresholds do the data support? |
| [19. JointWENDy bias correction](19_emt_bias_correction.ipynb) | Does correcting the weak residual improve the Snail1 threshold estimate and recovery of the graph and phenotype counts? |

## Reading the results

**Recovery** compares a point estimate with the generating model. **Acceptance** requires three further checks. The fit must pass the residual and convergence gate. Every fitted threshold must lie strictly between the 1st and 99th percentiles of its regulator, using fitted concentrations for hidden species. Finally, the walk must finish within 60 regions with a single labeled graph up to isomorphism. At each region it follows mapped single reversals with signed Wald statistic below 3, evaluated at the original estimate. This is a numerical diagnostic with no general confidence guarantee.

The synthetic study counts 9,805 planned outcomes, including three failed Mixed-3 jobs and 240 PINN fits scored for point recovery only. The EMT study separates 122 main LS fits, 54 fits initialized at the generating parameter and 48 JointWENDy fits. All expression values are simulated. Only the ten observation times of one schedule come from [GSE194019](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194019).

In the [EMT experiment](09_emt.ipynb), 15 of 24 LS fits recover both the graph and phenotype counts under dense early sampling with Snail1 measured. Three more recover the graph while predicting an epithelial state absent from the generating system.

Run `python -m companion.verify` to check the cohorts and screen outcomes. Add `--notebooks` to execute every notebook in a fresh kernel without changing the saved outputs.
