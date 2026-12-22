# Topological Validation of Parameter Inference in Gene Regulatory Networks

Companion code for the study by Wael El-Khateeb, William Kalies, and Bernardo Rivas.

[**Read the matched comparison**](20_v3.ipynb) · [Figure gallery](article/FIGURES.md#gallery) · [Reproduce the article](REPRODUCING.md) · [Refit the models](fair/README.md) · [Reference data](data/comparison/README.md)

How much of the dynamics of a gene regulatory network can we recover from a collection of noisy trajectories? We fit Hill systems to simulated data. For each estimate we locate its DSGRN region, compare the full labeled Conley–Morse graph of the corresponding switching system with that of the generator, and independently count the sinks of the Hill system at the prescribed exponents.

## The four-method comparison

[Notebook 20](20_v3.ipynb) opens with the article's Tables 2 and 6. All 168 data sets are fully observed. Each estimator receives the same observations, times and eight kinetic guesses on each data set. The [protocol](data/comparison/protocol.md) specifies the different optimization budgets and stopping rules. The comparison measures recovery on these designs. All notebooks include their results for reading on GitHub.

Each entry counts estimates that recover the indicated feature. The first three columns of counts pool 40 data sets each for the toggle, repressilator and activator–repressor (AR) circuit. The last three pool the two EMT sampling schedules.

| Method | Small circuits (120) · region | Graph | Sink count | EMT (48) · region | Graph | Sink count |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LS | 119 | 119 | 117 | 5 | 31 | 48 |
| WENDy | 106 | 106 | 120 | 0 | 17 | 47 |
| Integral PINN | 119 | 119 | 114 | 0 | 22 | 40 |
| Regularized integral PINN | 120 | 120 | 120 | 0 | 21 | 40 |

In the AR circuit, eight of the 144 fits that recover the region lose one of the four Hill sinks. In EMT, 91 estimates recover the graph and all 91 recover the sink count. Of these, 23 predict an epithelial state absent from the generator when each system uses its own marker thresholds.

## Reproduce the article

With Python 3.12, run these commands from the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m article --quick
```

The quick command verifies the [six article tables](data/comparison/tables/) against the model definitions and archived estimates, then writes the tables and the Appendix C sensitivity check to `runs/article/tables/`. Run **`python -m article`** for the interval, graph and trajectory checks and the five numerical PDFs. The [figure guide](article/FIGURES.md) includes the separate TikZ build for the other five figures and the network diagram in Table 5. These calculations use the saved estimates and require no GPU, Julia or DSGRN installation.

To explore the calculations interactively, run `python -m jupyter lab`. To repeat the optimizations, follow the [one-case and full-study instructions](fair/README.md). The runner stores new fits separately. Small numerical differences can change the selected starts.

## Methods and experiments

The first four notebooks use one AR data set at log noise 0.1, seed 86000207. The ordinary and regularized PINNs recover the same graph. The ordinary fit has three Hill sinks and the regularized fit has four.

| Notebook | Calculation |
| --- | --- |
| [01. Nonlinear least squares](01_least_squares.ipynb) | Check the objective and compare the trajectories at common initial states. |
| [02. WENDy](02_joint_wendy.ipynb) | Compare the weak estimate with LS on the same observations. |
| [03. Integral PINNs](03_pinn.ipynb) | Compare the terminal penalty and two rules for choosing a refinement. |
| [04. DSGRN](04_dsgrn.ipynb) | Check directed graph isomorphism with all Conley rank labels. |
| [05. Toggle switch](05_toggle.ipynb) | Locate a Hill sink in each of the predicted boxes. |
| [06. Repressilator](06_repressilator.ipynb) | Bound the product of the slopes at the Hill equilibrium. |
| [07. Activator–repressor](07_mixed_2.ipynb) | Compare parameter error, trajectory error and sink loss in Figure 3. |
| [09. Epithelial–mesenchymal transition](09_emt.ipynb) | Check the order, marker cutoffs and simulated Zeb1 readings in Figures 8–10. |
| [18. Generating parameters](18_generating_parameters.ipynb) | Reconstruct Tables 1 and 5, the two EMT contrasts and their shared initial states. |
| [20. Matched comparison](20_v3.ipynb) | Reproduce Tables 2 and 6, the Appendix C sensitivity check, and the earlier examples and pairs of Tables 3 and 4. |

## Method sources

The [Julia implementation](julia/src/JointWENDy.jl) shares kinetics across trajectories and uses the nonlinear weak likelihood of [Rummel et al.](https://arxiv.org/abs/2502.08881), following [Bortz, Messenger and Dukic](https://doi.org/10.1007/s11538-023-01208-6). The [integral fits](topological_validation/inference/integral.py) use physics-informed neural networks ([Raissi, Perdikaris and Karniadakis](https://doi.org/10.1016/j.jcp.2018.10.045), [Yazdani et al.](https://doi.org/10.1371/journal.pcbi.1007575)). The cubical graph construction follows [Gameiro et al.](https://arxiv.org/abs/2412.11078) and uses the level-3 blowup with the default transition rules of [the pinned DSGRN fork](https://github.com/bernardorivas/DSGRN/tree/0dd438c5aa97c2a5dd7767bac271c5c086a54c0f).

## Earlier experiments

Tables 3 and 4, the single-start repressilator example and the hidden-Snail1 comparison use earlier fits. Their seeds and selection rules are separate from the 168-data-set study. The historical `v3` workflow, including its old table numbering, remains available in the [reproduction guide](REPRODUCING.md#reproduce-the-v3-results). The file name `20_v3.ipynb` is retained for existing links.

| Additional notebook | Question |
| --- | --- |
| [08. Coupled toggle–repressilator circuit](08_mixed_3.ipynb) | Does starting LS at the JointWENDy estimate help on the same data? |
| [10. One or two toggle starts](10_toggle_ambiguity.ipynb) | Can a second trajectory distinguish two competing predictions? |
| [11. Nine toggle regions](11_toggle_sweep.ipynb) | How often does graph recovery identify the generating region? |
| [12. Neighboring regions](12_neighbors.ipynb) | What happens when data come from across a graph-changing wall? |
| [13. Sampling designs](13_sampling_designs.ipynb) | How do initial states, noise and wall distance affect acceptance? |
| [14. EMT wall profiles](14_emt_profiles.ipynb) | What does it cost to reach a wall in a constrained refit? |
| [15. EMT restarts](15_emt_restarts.ipynb) | What changes when a constrained fit improves the baseline? |
| [16. Estimator pilot](16_estimator_pilot.ipynb) | How do the weak-form implementations compare on the pilot data? |
| [17. PINN pilot](17_pinn_pilot.ipynb) | How sensitive are the results to training and residual resampling? |
| [19. JointWENDy bias correction](19_emt_bias_correction.ipynb) | Does correcting the weak residual improve the Snail1 threshold estimate and recovery of the graph and phenotype counts? |

## Reading the broader screening study

The v3 comparisons include all fits in the specified groups, regardless of screening outcome. The earlier experiments also ask when to accept a fit.

**Recovery** compares a point estimate with the generating model. **Acceptance** requires three further checks. The fit must pass the residual and convergence gate. Every fitted threshold must lie strictly between the 1st and 99th percentiles of its regulator, using fitted concentrations for hidden species. Finally, the walk must finish within 60 regions with a single labeled graph up to isomorphism. At each region it follows mapped single reversals with signed Wald statistic below 3, evaluated at the original estimate. This is a numerical diagnostic with no general confidence guarantee.

The synthetic study counts 9,805 planned outcomes, including three failed jobs for the coupled circuit and 240 PINN fits scored for point recovery only. The EMT study separates 122 main LS fits, 54 fits initialized at the generating parameter and 48 JointWENDy fits. All expression values are simulated. Only the ten observation times of one schedule come from [GSE194019](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194019).

In the [earlier EMT experiment](09_emt.ipynb), 15 of 24 LS fits recover both the graph and phenotype counts under dense early sampling with Snail1 measured. Three more recover the graph while predicting an epithelial state absent from the generating system.

Run `python -m companion.verify` to check the cohorts and screen outcomes. Add `--notebooks` to execute every notebook in a fresh kernel without changing the saved outputs.
