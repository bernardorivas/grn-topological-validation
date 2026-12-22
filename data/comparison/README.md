# The matched comparison

[Notebook 20](../../20_v3.ipynb) · [Protocol](protocol.md) · [Refitting instructions](../../fair/README.md) · [Article tables](tables/)

The [parameter and score archive](comparison.csv.gz) contains 1,008 records for 168 fully observed, simulated data sets. Each group has four primary estimates in the order LS, WENDy, PINN and Regularized PINN. The two additional records labeled `(3)` select the smallest final objective among three PINN refinements. They enter the Appendix C sensitivity calculation only. The two PINNs in this archive use an integral residual.

The small circuits each have ten draws at each of four log noise levels. The EMT panel has eight draws for each of three generators and two schedules. Each schedule includes all 29 initial states. The [earlier experiments](../README.md#matched-fits-in-v3) provide the examples in Table 3, the 400 pairs in Table 4, the single-start repressilator fits and the hidden-Snail1 example. Their data sets are separate from this comparison.

## Record fields

| Fields | Meaning |
| --- | --- |
| `case`, `key`, `point`, `grid`, `sigma`, `seed` | Unique data set, circuit, generating parameter, schedule, log noise standard deviation and noise seed. The AR circuit has key `mixed-2`. The reference EMT system is `grounded`. |
| `sha256` | Digest of the original shared input manifest. It includes the eight proposed kinetic vectors and hashes of the observations and times. All six records for the same case agree. |
| `method`, `start`, `status`, `issues` | Method, zero-based proposal index, solver status and unresolved issues. A PINN completes a fixed schedule. The selected LS and WENDy fits met their convergence tests. |
| `q` | Log lower levels, log increments and log scaled thresholds in [edge order](../../topological_validation/examples.py). Each block has one entry per edge. |
| `E`, `trajectory` | Maximum absolute log change among positive switching productions and thresholds, and root mean square log discrepancy of the fitted and generating trajectories starting from the same noiseless initial states. |
| `region_id`, `truth_region`, `region` | Fitted index, generating index and agreement on all switching comparisons. EMT uses the nonessential parameter graph. |
| `graph` | Directed graph isomorphism preserving the full rank tuple at each vertex. The computation retains vertices whose ranks are all zero. |
| `roots`, `count`, `truth_count`, `sinks` | Number of fitted equilibria, number of fitted sinks, generating sink count and agreement of sink counts. |
| `independent_loss`, `scaled_discrepancy` | LS objective at the fitted initial states from an independent DOP853 calculation and the discrepancy scaled by the larger of one and that objective. |
| `terminal` | Number of trajectories meeting the variance condition for the regularized PINN on the shared data set. Recorded on all six rows for that case. |

## Supporting files

- [protocol.json](protocol.json) contains the unchanged case list and source hashes recorded for the original experiment. The hash keys identify the original source tree. The [public implementation](../../fair/) records its own hashes on each new run. Floating-point arithmetic and the Julia module name in the public export can change new manifest digests. The identity check applies across the estimators within a run.
- [graphs.json](graphs.json) contains the 89 graphs of the generating and fitted regions. Keys are circuit and region index. Each entry gives the rank list at each vertex and the arrows. The [graph check](../../article/graphs.py) compares labels and arrows up to directed isomorphism.
- [tables/](tables/) contains the six reference tables at the precision displayed in the article. Repeated table labels are filled in to make each CSV row self-contained. [The table code](../../article/tables.py) derives values independently before checking them against these files.
- [cost.csv](cost.csv) records elapsed seconds for each case and solver. The PINN row combines the shared screen and the two refinements. The original run used Julia 1.13.4 on CPU and float64 PINN fits on an RTX 3080. Concurrent jobs, Julia compilation and unequal solver budgets limit comparisons of elapsed time.
