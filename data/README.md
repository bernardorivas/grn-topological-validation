# Reference data

All observations were simulated. [Network definitions](../topological_validation/examples.py) fix edge order, signed interactions, logic, degradation rates and Hill exponents. For a model with $E$ edges the saved `q` is a JSON array of length $3E$ in the order $(\log L,\log(U-L),\log T)$, with $T_e=\gamma_{s(e)}\theta_e$. The public files contain kinetic estimates and scores. The refit code regenerates trajectory arrays, initial guesses and covariance estimates.

## Synthetic outcomes

[synthetic.csv.gz](synthetic.csv.gz) has one row per planned outcome. The key is `section, key, design, variant, epsilon, seed, front`. Here `key` names the network and `front` names the solver or starting policy.

| Section | Rows | Contents |
| --- | ---: | --- |
| `core` | 7,680 | Toggle, repressilator and Mixed-2 |
| `mixed3` | 125 | Standard and weak-form starts for LS, weak-form fits and the LS oracle probe |
| `ambiguity` | 320 | One and two toggle starts in regions 1 and 4 |
| `toggle9` | 960 | The nine-region sweep and extra replicates for regions 1, 3 and 5 |
| `neighbors` | 720 | Selected repressilator and Mixed-2 neighbors |

The balanced toggle sweep selects the 720 rows with `seed < 20`. The neighbor comparison includes all 480 toggle rows from regions 1, 3 and 5, so 240 of its 1,200 outcomes also appear in the balanced sweep. A separate overlap occurs when region 4 reuses 40 core box datasets at 5% and 10% noise. Across the synthetic experiments, 6,500 dataset keys identify 6,460 distinct arrays.

- `epsilon` is the additive Gaussian standard deviation in log concentrations. `noise_seed` and `extra_seed` identify the random draws for the initial and additional trajectories. `observations_sha256` hashes the observations in trajectory, time, species order as little-endian binary64 values. `pilot_reuse` marks 60 PINN fits reused from the pilot.
- `truth_region` is the data-generating region. `target_region` is the network's original reference region. They differ in some experiments. `signature_match` compares the fitted graph with the generating graph, and `signature_is_target` compares it with the original graph where recorded.
- `gate` and `thresholds_supported` are the fit and support checks. The original score labels `certified-right` and `certified-wrong` mean accepted with the correct or incorrect graph. They refer to the numerical screen described in the [README](../README.md). `recovery-only` identifies point estimates outside the screen.
- `rss` is the LS residual sum of squares. `truth_rss` uses the generating kinetic parameters with initial conditions refitted. For the three failed Mixed-3 jobs, only the reference RSS was recovered separately. The paired LS start policies use the same reference value. For the weak objective, `mahalanobis` is the full quadratic term and `logdet_term` already includes the factor of one half.
- `invariant_log_error` uses the maximum absolute log difference of switching production values and rescaled thresholds. Each production vector has a floor of 5% of its node maximum. `truth_z_min_signature` is the minimum standardized distance to a graph-changing wall computed at the generating parameter using LS Fisher information. `z_min_signature` uses the fitted parameter. Empty fields denote unavailable or inapplicable quantities.

The three [finite Hill tables](finite_hill/) preserve the recorded decimal strings for 1,144 accepted Mixed-2 fits with the correct graph, all 2,200 repressilator fits and 78 accepted two-start toggle fits with the correct region-4 graph. Here `G` means $U-L$ and all decay rates are one. The [toggle initial states](toggle-starts.json) are the four fitted LS starts used in notebook 01.

## EMT

[emt-fits.csv](emt-fits.csv) and [emt-parameters.csv.gz](emt-parameters.csv.gz) join one-to-one on `point, design, arm, seed, front`. The underlying observations come from 29 initial states. In a hidden arm the Snail1 column is replaced by a constant placeholder and excluded from the likelihood. `EIM` records the numbers of epithelial, intermediate and mesenchymal sinks. Region indices refer to the full parameter graph. The grounded point has full index 3,667,096,541,341 and essential index 7,314,075,446.

[emt-profiles.csv](emt-profiles.csv) records 190 constrained fits from 20 main LS fits. An improvement on any wall excludes that entire baseline from the profile-root comparison. The 61 comparisons for the six affected fits are analyzed in [emt-restart](emt-restart/). The directory contains the original requests, trial and round histories, retained endpoints, graph records, and tighter integration checks. Replacements are kept separate from the main table.

[Paired JointWENDy fits](emt-bias/README.md) compare the 48 original estimates with 48 refits of the same observations using the Gaussian bias correction. The paired table stores the fitted parameters, input hashes and recovery outcomes for both versions.

## Other records

- [toggle-graphs.json](toggle-graphs.json) gives the nine threshold pairs, vertex labels and directed edges computed with DSGRN. [signature-walls.json](signature-walls.json) tabulates the level-3 wall survey. Combine it with [emt-extra-neighbors.json](emt-extra-neighbors.json) for the two additional EMT reversals, as in `companion.emt.signature_wall_labels`.
- [trajectory-checks.json](trajectory-checks.json) records the sampled generating trajectories by attracting cell set. The synthetic exponent rule is rounded for display. [emt-support.csv](emt-support.csv) records support over ten seeds for each generating threshold and schedule.
- [pilot.csv.gz](pilot.csv.gz) contains the fixed-exponent pilot comparisons and PINN resampling outcomes. `wall_errors` stores standardized errors on eligible graph-changing comparisons. [pinn-settings.csv](pinn-settings.csv) contains 300 training trials across ten configurations.
