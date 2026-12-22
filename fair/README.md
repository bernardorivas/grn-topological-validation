# Refitting the four estimators

The [protocol](../data/comparison/protocol.md) specifies 120 small-circuit data sets and 48 fully observed EMT data sets. The [case list](../data/comparison/protocol.json) fixes the generators, schedules, log noise levels and seeds. To reproduce the article's numerical tables from the archived estimates, use the [reproduction guide](../REPRODUCING.md). The commands below run new optimizations in a separate directory.

## One complete fit

Run from the repository root with Python 3.12 and Julia 1.13. The optional fit dependencies include PyTorch and the pinned DSGRN fork. Building the fork requires Git and a C++ compiler.

```sh
python -m pip install -r requirements-fit.txt
julia --project=julia -e 'using Pkg; Pkg.instantiate()'
python -m fair.run runs/refit --case toggle_reference_box_0.01_86001000 --device cpu --workers 1
```

In [design.py](design.py), one simulation produces the measurements and eight kinetic proposals used by all four estimators. For each data set, the manifest records the starts and the hashes of the time and observation files. It excludes the generating parameters, clean states, noise level and seed.

- [fit.jl](fit.jl) runs LS and WENDy independently from all eight proposals. The Julia module [JointWENDy](../julia/src/JointWENDy.jl) implements the multi-trajectory weak likelihood called WENDy in the article.
- [pinn.py](pinn.py) runs the [integral PINNs](../topological_validation/inference/integral.py). Both variants share an eight-start screen and refine the first three proposals in rank order. The primary estimates use the first-ranked start. The two rows marked `(3)` use the lowest final objective among the refinements.
- [score.py](score.py) checks the shared input hashes and the choice of estimate before comparing each system with its generator. It scores region membership, labeled graph isomorphism and the number of Hill sinks separately. It also checks the LS objective by independent integration.

The four methods have different stopping rules and computational budgets. A completed PINN schedule provides no stationarity guarantee. New fits can differ from the archived estimates because of floating-point arithmetic, solver versions and time limits. The input hash checks agreement **within** a run. The public Julia module name in the manifest also differs from the one in the original study.

## Full study and individual stages

```sh
python -m fair.run runs/refit --device cpu
```

The full study can take hours. The runner saves the case list and source hashes in `runs/refit/comparison/protocol.json` and reuses completed fits there. Use a fresh output directory after changing sources or precision. CUDA and CPU use float64. With `--device auto`, the order of preference is CUDA, Apple MPS and CPU. MPS uses float32 for network evaluation and float64 on the CPU for the normal equations.

Use `--part small` or `--part emt` to restrict the study. The option `--replicate 0` selects the first draw at each noise level and design. Use `--stage prepare`, `--stage julia`, `--stage pinn` or `--stage score` to run stages separately. Preparation needs only [requirements.txt](../requirements.txt). Scoring requires both sets of solver outputs. The `--development` option uses earlier seeds in a separate directory.

The directory of each case contains the input files, all solver attempts and the scores. A full run writes `cases.csv`, `summary.csv`, `paired.csv` and `cost.csv`. Subsets add a suffix to these filenames. The first two files retain individual results and aggregate recovery counts, the third counts discordant pairs and the fourth records execution times. Julia times include compilation on a worker's first case. The two PINNs share the screening cost.

To check the model derivatives, shared starts, score selection and generator recovery, install `pytest` in the fit environment and run `python -m pytest -q fair/tests`.
