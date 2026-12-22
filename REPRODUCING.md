# Reproducing the computations

Run commands from the repository root. The [notebooks](README.md) are independent. Each reads the saved data, so changing a fit in `runs/` does not change a reference table. The checks use Python assertions. Keep them enabled.

## Current article

Use the [Python 3.12 setup](README.md#reproduce-the-article). The [main notebook](20_v3.ipynb) and the commands below read the same 1,008 records. There are 672 primary estimates and 336 additional choices of PINN start. The [data dictionary](data/comparison/README.md) defines the fields.

```sh
python -m article --quick
python -m article
```

The first command validates the frozen design, the six records per data set, shared input hashes, selection statuses, cohort sizes and recovery totals. It calculates the six tables and compares every displayed value with the [article tables](data/comparison/tables/) at the precision used in the manuscript. The second command includes these checks and repeats the numerical work below. Logs are in `runs/article/logs/`, tables in `runs/article/tables/` and numerical PDFs in `runs/article/figures/`.

| Article | Computation from the saved estimates |
| --- | --- |
| Tables 1 and 5 | [Network definitions](topological_validation/examples.py), scaled thresholds and strict region radii. |
| Tables 2 and 6 | [The four-method comparison](article/tables.py) on 120 small-circuit and 48 EMT data sets. Each success count uses the entire corresponding row of fits. |
| Tables 3 and 4 | Three [earlier fits and 400 paired AR data sets](v3/tables.py). Both members of each pair share the same observation hash. |
| Sections 5 and 6 | [Region and graph checks](article/graphs.py) for all 1,008 records. Check all 87 EMT inequalities with interval arithmetic. Test directed graph isomorphism preserving every rank tuple, including zeros. |
| Hill equilibria | [Recount equilibria and sinks](article/comparison.py) for the 672 primary estimates. Check the two toggle boxes, the repressilator slope product and all 192 EMT phenotype triples. Repeat the classification with the generating Snail1 cutoff for the 48 LS estimates. |
| Appendix C | [Independently integrate](article/trajectories.py) every fitted system in concentrations at tighter tolerances. Verify the change in trajectory error is below 1e-9 for each of the 1,008 records. Compare both choices of PINN start. |
| Figures 1–10 and Table 5 | [Plot sources, graph checks and the TikZ build](article/FIGURES.md). The standalone driver compiles six diagrams, including the signed EMT network. |

Run `python -m companion.verify --notebooks` to execute all 20 notebooks in separate kernels without changing their saved outputs. Select the same Python environment for Jupyter and the command line. A CPU is sufficient.

### Rebuilding or refitting

Install the [optional solvers](#install-the-optional-solvers) to recompute the graph archive or to generate new fits. Only refitting uses Julia and PyTorch.

- `python -m article.graphs --rebuild` reconstructs the 89 distinct labeled graphs from the pinned DSGRN fork, checks each region index and compares the new graphs to the saved graphs up to isomorphism.
- `python -m article --rebuild` runs the standard article checks and also recomputes the region, graph, root and sink counts and both errors directly from the fitted kinetic vectors. This option can take several minutes.
- The [matched runner](fair/README.md) prepares identical data and eight proposals for the four methods, fits all four and scores the resulting estimates. Refitting uses its own output directory. It does not overwrite the data used by the notebooks.

## Reproduce the v3 results

**Earlier experiment.** Table and figure numbers from here through the end of this section belong to the earlier study. For the current manuscript use `python -m article`. In particular, the historical EMT cohort has no integral PINN fits.

Install [requirements.txt](requirements.txt) with Python 3.12 as described in the [README](README.md). The following commands use the archived estimates. They require no Julia installation, GPU, or DSGRN build.

```sh
python -m v3 --quick
python -m v3
```

The quick command joins the saved scores and estimates by circuit, method, noise and seed. It computes the four fit tables, including both graph comparisons, and checks the historical EMT fitting times. The full command includes the quick calculation and runs each verification below. It compares newly computed scores with the reference files and writes the results, logs and figures under `runs/v3/`. To see a calculation directly, run its command on its own.

| Command | Calculation |
| --- | --- |
| `python -m v3 --quick` | [Tables 2, 3, 4 and 6](v3/report.py) in `runs/v3/tables/`. Table 4 uses one row per noise level and method. |
| `python -m v3.matched` | [Table 1 and synthetic scores](v3/matched.py). Check the seed grid and shared observation hashes, enclose switching comparisons and the strict radius test, and recount Hill equilibria and sinks for all 1,360 estimates. |
| `python -m v3.trajectories` | [Trajectory errors](v3/trajectories.py) from the same generating starts at two solver tolerances. The integration uses each fitted Hill vector field, including those inferred by PINNs. |
| `python -m v3.graphs` | [Labeled graph comparisons](v3/graphs.py) for the small circuits and the 170 EMT fits, including the order induced on vertices with nonzero ranks. |
| `python -m v3.tables` | [Additional comparisons](v3/tables.py) by noise, the factor-of-two cases, AR threshold substitutions without refitting, and slope bounds for the repressilator. |
| `python -m v3.emt.equilibria` | [Interval verification](v3/emt/equilibria.py) of 481 EMT parameter boxes, including the generating systems, plus the cell and marker checks. The generators for Table 5 are defined in [verify.py](v3/emt/verify.py). |
| `python -m v3.emt.design` | [EMT analysis](v3/emt/design.py) for Tables 6 through 8. Check the 170 estimates, 71 Snail1 cutoff comparisons, two reading allocations, eight parameter families and error bounds. |
| `python -m v3.figures` | Regenerate the nine vector PDFs with [Matplotlib](v3/figures.py). |

The [data dictionary](data/README.md) explains the selection and error definitions. The full workflow checks the archived inputs and results. It leaves the reference data unchanged. To fit the models again, see [Repeat a study](#repeat-a-study).

### Figures

| File in `runs/v3/figures/` | Source |
| --- | --- |
| `toggle.pdf` | Figure 1. Two initial states and two switching thresholds. |
| `radii.pdf` | Figure 2. The log comparison gap and the nine toggle regions. |
| `persistence.pdf` | Figure 3. The ninth AR start at seed 0. DOP853 and Radau integrations extend through time 110. Only times through 20 enter the error. |
| `errors.pdf` | Figure 4. Parameter and trajectory errors for the 240 main AR fits with graph and count recovery. |
| `orders.pdf` | Figure 5. Full graphs of AR regions 712 and 1492. |
| `nullclines.pdf` | Figure 6. The AR generator, seed 3 LS fit at noise 0.2 and four threshold substitutions. |
| `emt-network.pdf` | Table 5. Signed EMT network with the two contrast edges. |
| `markers.pdf` | Figure 7. Fitted and generating Snail1 cutoffs for 71 fully observed LS fits. |
| `readings.pdf` | Figure 8. Nominal Zeb1 trajectories from the third and fourth preparations. The interval bounds are checked separately in `v3.emt.design`. |

## Check the broader study

After installing [the notebook requirements](requirements.txt), run any of the following.

```sh
python -m companion.verify
python -m companion.verify --notebooks
python -m companion.equilibria --all
python -m companion.emt_restart_report
```

The first command checks run counts, repeated observations and screening outcomes. The second also executes all notebooks without saving changes. The third uses integer interval arithmetic to check the Hill equilibria of the toggle, the repressilator and the activator–repressor (AR) circuit. The fourth checks the saved restart and wall records.

## Install the optional solvers

Use the same Python environment as the notebooks. Install Julia on the command path. The [solver requirements](requirements-fit.txt) install PyTorch and build DSGRN from [commit 0dd438c](https://github.com/bernardorivas/DSGRN/tree/0dd438c5aa97c2a5dd7767bac271c5c086a54c0f). Install Git and a C++ compiler before building. The companion calls `DSGRN.Blowup.ConleyMorseGraph` with `level=3` and the default transition rules. The PyPI release with the same version number uses different rules. The Julia [project](julia/Project.toml) and [manifest](julia/Manifest.toml) specify the FastLS and JointWENDy environment.

```sh
python -m pip install -r requirements-fit.txt
julia --project=julia -e 'using Pkg; Pkg.instantiate()'
python -m companion.verify --regions
```

To rebuild the v3 graphs with the pinned fork, run `python -m v3.graphs --rebuild` for the three small circuits and all nine toggle regions. Run `python -m v3.graphs --rebuild-emt --jobs 4` for the 120 distinct EMT regions. The second command uses four worker processes. Adjust `--jobs` for the available memory. Both commands check the regenerated graphs against the archived labeled graphs.

The command `python -m companion.verify --regions` maps each saved kinetic estimate back to a DSGRN region. It also recomputes synthetic graph recovery and the earlier screening errors. For EMT it checks all region indices in the full parameter graph and recomputes the generating and fitted graphs for a contrast 1 example. To check the 19 numerical Hill equilibria at the three EMT generating points and the grounded wall inventory, run `python -c 'from companion.emt_checks import check_model; check_model()'`. The optional `python -m companion.anchors` repeats the longer trajectory checks from notebook 18.

The toggle refit was tested with Python 3.12, NumPy 2.5.5, SciPy 1.18.1 and PyTorch 2.15.0. The Julia manifest records Julia 1.13.4. The toggle refit used Julia 1.13.5. Solver paths, time limits, floating-point arithmetic and library versions can change individual optima. Pinning the random seed alone does not guarantee identical results.

## Fit one dataset

For the four-method comparison, use [the matched runner](fair/README.md) or the last cell of [notebook 20](20_v3.ipynb). For the earlier single-method toggle example, set `REFIT = True` in the last cell of notebook 01, 02 or 03. The cell regenerates the bundle, fits the model and scores the estimate. To work with another dataset, select a row from the archive. For example, the AR fit with two Hill sinks is

```python
from companion import results, refit

fits = results.synthetic("core", "mixed-2")
row = fits.query("method == 'LS' and design == 'box' and epsilon == 0.2 and seed == 3").iloc[0]
score = refit.synthetic_fit(row)
print(score["estimate_region"], score["outcome"])
```

The [synthetic driver](companion/synthetic.py) constructs the initial conditions and observations. FastLS estimates the trajectory-specific starts. JointWENDy tests log-state dynamics against compactly supported functions. The PINN initializes at the first noisy measurement. See [FastLS](julia/src/FastLS.jl), [JointWENDy](julia/src/JointWENDy.jl) and the [PINN implementation](topological_validation/inference/pinn.py).

The first run can spend considerable time compiling Julia code. A subsequent invocation reuses existing results under `runs/`. For an independent run after changing the code, use a fresh copy of the repository or move the previous `runs/` directory aside. Raw outputs may contain absolute paths to their own input bundles. Only the portable records in `data/` are part of the companion.

## Repeat a study

This section concerns earlier studies. Use [the matched runner](fair/README.md) for Tables 2 and 6 of the current article. The [earlier refit driver](companion/refit.py) uses the saved row keys as its run plan. It regenerates trajectories and optimizer starts, including prerequisite box fits for the two-stage design. The following example selects the toggle core runs for one seed across noise levels and designs.

```sh
python -m companion.refit core --network toggle --seed 7
```

Omitting these filters requests a complete study. Full sweeps involve thousands of optimizations and several GB of intermediate data. The driver runs serially and reuses completed jobs. If a solver fails, inspect the reported path before resuming. New solver results remain separate from the three historical failed jobs. For the synthetic studies, each new fit has a score file beside the bundle in `runs/synthetic/`.

| Study argument | Scope |
| --- | --- |
| `core` | Toggle, repressilator and AR circuit, including PINN box fits |
| `mixed3` | Box and oracle experiments for the coupled toggle–repressilator circuit, including JointWENDy starts for LS |
| `ambiguity` | Toggle observations from one or two starts |
| `toggle9` | Nine toggle regions and extra replicates for three neighbors |
| `neighbors` | Repressilator and AR circuit neighbors |
| `emt` | Measured and hidden Snail1, all schedules, including reference starts |

For EMT, `python -m companion.refit emt --profiles` runs the main sweep and selects wall refits from the new scores. Scoring reads all completed fits under `runs/emt/`. A partial run or changed optimum can alter the selected set. The outputs are `runs/emt/rows.json` and `runs/emt/profiles.json`. The [restart experiment](15_emt_restarts.ipynb) keeps the six original inputs fixed.

For the [paired JointWENDy experiment](data/emt-bias/README.md), run `python -m companion.emt_bias verify` to check all 48 pairs from their saved parameter vectors or `python -m companion.emt_bias run` to refit both versions.

## Repeat the six EMT restarts

These commands reproduce the sequence of releases, refinements and tighter integrations. The first step regenerates and checks the observation arrays against their saved hashes. The next steps use the saved wall requests, including initial states and the original minimizing paths. If array hashes differ, check the numerical environment before comparing endpoints.

```sh
python -m companion.emt_restart run
python -m companion.emt_restart_report --score
python -m companion.emt_restart verify
python -m companion.emt_restart continue
python -m companion.emt_restart_report --score
python -m companion.emt_restart verify
```

Results go to `runs/emt-restart/`. The report can reuse the saved graph records. Add `--fresh-graphs` to the two scoring commands to recompute them.

## Scope

The two pilot notebooks analyze historical estimator, training and resampling outputs. The refit driver covers the main synthetic and EMT studies. It does not recreate the historical WENDy.jl environment, pilot training grid or bootstrap retraining runs. Fitting times are historical measurements. A new fit may differ numerically from a saved estimate. The v3 checks and figures always use the saved estimates.
