# Reproducing the computations

Run commands from the repository root. The [notebooks](README.md) are independent. Each reads the saved data, so changing a fit in `runs/` does not change a reference table. The checks use Python assertions. Keep them enabled.

## Check the saved results

After installing [the notebook requirements](requirements.txt), run any of the following.

```sh
python -m companion.verify
python -m companion.verify --notebooks
python -m companion.equilibria --all
python -m companion.emt_restart_report
```

The first command checks run counts, repeated observations and screening outcomes. The second also executes all notebooks without saving changes. The third uses integer interval arithmetic to check the toggle, repressilator and Mixed-2 Hill equilibria. The fourth checks the saved restart and wall records.

## Install the optional solvers

Use the same Python environment as the notebooks. Install Julia on the command path. The [solver requirements](requirements-fit.txt) install PyTorch and build DSGRN from [commit 0dd438c](https://github.com/bernardorivas/DSGRN/tree/0dd438c5aa97c2a5dd7767bac271c5c086a54c0f). Install Git and a C++ compiler before building. The companion calls `DSGRN.Blowup.ConleyMorseGraph` with `level=3` and the default transition rules. The PyPI release with the same version number uses different rules. The Julia [project](julia/Project.toml) and [manifest](julia/Manifest.toml) specify the FastLS and JointWENDy environment.

```sh
python -m pip install -r requirements-fit.txt
julia --project=julia -e 'using Pkg; Pkg.instantiate()'
python -m companion.verify --regions
```

The last command maps each saved kinetic estimate back to a DSGRN region. It also recomputes synthetic graph recovery and log errors. For EMT it checks all region indices in the full parameter graph and recomputes the generating and fitted graphs for a contrast 1 example. To check the 19 numerical Hill equilibria at the three EMT generating points and the grounded wall inventory, run `python -c 'from companion.emt_checks import check_model; check_model()'`. The optional `python -m companion.anchors` repeats the longer trajectory checks from notebook 18.

The toggle refit was tested with Python 3.12, NumPy 2.5.5, SciPy 1.18.1 and PyTorch 2.15.0. The Julia manifest records Julia 1.13.4. The toggle refit used Julia 1.13.5. Solver paths, time limits, floating-point arithmetic and library versions can change individual optima. Pinning the random seed alone does not guarantee identical results.

## Fit one dataset

Set `REFIT = True` in the last cell of a method notebook. The cell regenerates the bundle, fits the model and scores the estimate. To work with another dataset, select a row from the archive. For example, the Mixed-2 fit with two Hill sinks is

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

The [refit driver](companion/refit.py) uses the saved row keys as its run plan. It regenerates trajectories and optimizer starts, including prerequisite box fits for the two-stage design. The following example selects the toggle core runs for one seed across noise levels and designs.

```sh
python -m companion.refit core --network toggle --seed 7
```

Omitting these filters requests a complete study. Full sweeps involve thousands of optimizations and several GB of intermediate data. The driver runs serially and reuses completed jobs. If a solver fails, inspect the reported path before resuming. New solver results remain separate from the three historical failed jobs. For the synthetic studies, each new fit has a score file beside the bundle in `runs/synthetic/`.

| Study argument | Scope |
| --- | --- |
| `core` | Toggle, repressilator, Mixed-2, including PINN box fits |
| `mixed3` | Mixed-3 box, JointWENDy starts for LS, and oracle experiments |
| `ambiguity` | Toggle observations from one or two starts |
| `toggle9` | Nine toggle regions and extra replicates for three neighbors |
| `neighbors` | Repressilator and Mixed-2 neighbors |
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

The two pilot notebooks analyze historical estimator, training and resampling outputs. The refit driver covers the main synthetic and EMT studies. It does not recreate the historical WENDy.jl environment, pilot training grid or bootstrap retraining runs. The notebooks reproduce the scientific comparisons with their own figures. The paper's typesetting and publication figure scripts are outside this companion.
