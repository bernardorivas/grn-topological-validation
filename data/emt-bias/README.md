# Paired JointWENDy fits for the EMT model

[Notebook 19](../../19_emt_bias_correction.ipynb) compares two fits of each of the 48 EMT datasets with Snail1 measured on the three-hour and dense early schedules. The original rows reproduce [the EMT study](../../09_emt.ipynb). The corrected rows use the same observations and starts, with a correction to the weak residual and the corresponding change in its linearized covariance. The simulation, Hill exponents and DSGRN comparisons are unchanged.

## Reproduce the comparison

Run the commands from the repository root after [installing the solvers](../../REPRODUCING.md#install-the-optional-solvers). The Julia test compares the corrected field with direct two-dimensional quadrature, checks the derivatives by automatic differentiation and checks the full weak likelihood gradient by finite differences.

```sh
julia --project=julia julia/test/bias_correction.jl
python -m companion.emt_bias verify --workers 2
```

The second command recomputes regions, labeled graphs, phenotype counts and parameter errors from the saved estimates using the level-3 blowup and default rules in [the pinned DSGRN revision](https://github.com/bernardorivas/DSGRN/tree/0dd438c5aa97c2a5dd7767bac271c5c086a54c0f). It requires no optimization.

To regenerate one dataset and fit both models, run

```sh
python -m companion.emt_bias run --point grounded --design 3h --seed 0
```

Omit the three filters for the full study. Use `prepare` in place of `run` to regenerate just the inputs, or `score` to reuse completed fits. Each invocation reuses existing bundles and fits in `runs/emt-bias/` and writes the selected comparison to `runs/emt-bias/pairs.csv.gz`. Use `--output` to keep separate tables for different subsets.

The Julia driver uses `--solver=weak_nll` for both fits and adds `--bias-correction` for the second fit. With this flag, the driver keeps the measured noise scales fixed during optimization. Each incoming regulator occurs once at a given target, so the Gaussian average of the production term factors into one-dimensional averages. The algorithm subtracts the averaged production term from twice the shifted production term. It uses a 64-node Gauss–Hermite rule for each average, with quintic Hermite interpolation on the logit interval [−64, 64] at spacing 1/32. Values beyond the interval use direct quadrature. The rule was checked at the noise scales of this study. Larger products of Hill exponent and noise scale can require more nodes.

## Saved columns

The key in [pairs.csv.gz](pairs.csv.gz) is `point, design, arm, seed, candidate`. The candidates are `original` and `corrected`. The table includes all 48 pairs, including any fits for which no start converged.

* `noise_seed` identifies the simulated noise. `observations_sha256` and `starts_sha256` hash the ordered observations and the eight starting vectors as little-endian 64-bit floats. `reference_match` checks the observation hash against the original EMT archive. Solver and library versions can affect reproducibility.
* `q` contains the selected log parameters in the order of the lower rates, rate gaps and rescaled thresholds. `best_start` uses zero-based indexing. We minimize `objective` over converged starts, or over finite starts if none converged. `converged` and `converged_starts` distinguish the status of the estimate from the number of converged starts.
* `invariant_log_error` is the maximum absolute log error over thresholds and floored production values, as defined in [identifiability.py](../../topological_validation/identifiability.py). `snail1_self_threshold_ratio` is the fitted Snail1 self-repression threshold divided by its generating value.
* `truth_region` and `estimate_region` are DSGRN parameter indices. `truth_EIM` and `EIM` list the epithelial, intermediate and mesenchymal switching sink counts. `signature_match`, `phenotype_match`, `joint_match` and `region_match` indicate recovery of the labeled graph, the count triple, both, and the exact region. These are point comparisons before any acceptance checks.
