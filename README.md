# Topological Validation of Parameter Inference in Gene Regulatory Networks

Companion code for the study by Wael El-Khateeb, William Kalies, and Bernardo Rivas.

Can a model fit the observed trajectories and still predict the wrong stable states? We fit Hill models to simulated trajectories by nonlinear least squares (LS), JointWENDy and physics-informed neural networks (PINNs). We compare the labeled Conley–Morse graphs of the corresponding switching systems with DSGRN and count attracting equilibria of the smooth Hill systems independently.

Start with [the v3 notebook](20_v3.ipynb). A toggle switch fit changes a basal production level by a factor of more than three and keeps both sinks. An activator–repressor (AR) fit has smaller parameter and trajectory errors and recovers the switching graph, yet loses one of four Hill sinks. Figure 3 follows the fitted trajectories beyond the observation window.

## Reproduce v3

Use Python 3.12 from the repository root. The quick command prints Tables 2, 3, 4 and 6 and writes them as CSV files in `runs/v3/tables/`.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m v3 --quick
```

Run **`python -m v3`** for the full verification from saved estimates. It checks 1,360 synthetic fits on 560 data sets, compares the full and reduced graphs, verifies the EMT equilibrium counts and experimental design, and regenerates all eight figures and the EMT network diagram in `runs/v3/figures/`. The [reproduction guide](REPRODUCING.md) maps individual commands to the paper and explains how to rebuild the graphs or refit the models.

Each notebook includes its outputs for reading on GitHub. Run `python -m jupyter lab` to explore the [saved data](data/README.md). Notebooks 01 through 19 introduce the methods and cover the broader experiments. Notebook 20 uses the matched samples and error definitions in v3.

## Methods

The three introductions use the same four toggle trajectories at 5% noise with seed 7.

Graph computations use the level-3 cubical blowup with the default transition rules in [faster-dsgrn at 0dd438c](https://github.com/bernardorivas/DSGRN/tree/0dd438c5aa97c2a5dd7767bac271c5c086a54c0f). The version number alone does not identify these transition rules. Use the [pinned dependency](requirements-fit.txt) when recomputing graphs. The full graph retains every Morse vertex. The second comparison in v3 restricts the reachability order to vertices with at least one nonzero Conley rank.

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
| [07. Activator–repressor (AR) circuit](07_mixed_2.ipynb) | How many Hill sinks remain when the switching graph is correct? |
| [08. Coupled toggle–repressilator circuit](08_mixed_3.ipynb) | Does starting LS at the JointWENDy estimate help on the same data? |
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
| [20. Matched comparisons in v3](20_v3.ipynb) | How often does the smaller error identify the fit that recovers the graph or the Hill sink count? |

## Reading the broader screening study

The v3 comparisons include all fits in the specified groups, regardless of screening outcome. The earlier experiments also ask when to accept a fit.

**Recovery** compares a point estimate with the generating model. **Acceptance** requires three further checks. The fit must pass the residual and convergence gate. Every fitted threshold must lie strictly between the 1st and 99th percentiles of its regulator, using fitted concentrations for hidden species. Finally, the walk must finish within 60 regions with a single labeled graph up to isomorphism. At each region it follows mapped single reversals with signed Wald statistic below 3, evaluated at the original estimate. This is a numerical diagnostic with no general confidence guarantee.

The synthetic study counts 9,805 planned outcomes, including three failed jobs for the coupled circuit and 240 PINN fits scored for point recovery only. The EMT study separates 122 main LS fits, 54 fits initialized at the generating parameter and 48 JointWENDy fits. All expression values are simulated. Only the ten observation times of one schedule come from [GSE194019](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194019).

In the [EMT experiment](09_emt.ipynb), 15 of 24 LS fits recover both the graph and phenotype counts under dense early sampling with Snail1 measured. Three more recover the graph while predicting an epithelial state absent from the generating system.

Run `python -m companion.verify` to check the cohorts and screen outcomes. Add `--notebooks` to execute every notebook in a fresh kernel without changing the saved outputs.
