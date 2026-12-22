# Reference data

All observations were simulated. [Network definitions](../topological_validation/examples.py) fix edge order, signed interactions, logic, degradation rates and Hill exponents. For a model with $E$ edges the saved `q` is a JSON array of length $3E$ in the order $(\log L,\log(U-L),\log T)$, with $T_e=\gamma_{s(e)}\theta_e$. The public files contain kinetic estimates and scores. The refit code regenerates trajectory arrays, initial guesses and covariance estimates.

## Four-method comparison in the current article

[Comparison data and definitions](comparison/README.md) cover all 168 data sets shared by LS, WENDy, the integral PINN and the regularized integral PINN. The [compressed parameter and score table](comparison/comparison.csv.gz) supplies Tables 2 and 6 and Figures 3 and 9. The remainder of this file describes the earlier experiments, including those retained in Tables 3 and 4.

## Matched fits in v3

[The selection code](../v3/matched.py) reads [synthetic.csv.gz](synthetic.csv.gz) directly. It selects `section=core` and `design=box`. The main comparison uses seeds 0 through 19 at log noise 0.01, 0.05, 0.1 and 0.2 for each of three circuits and three methods. This gives 720 fits on 240 data sets. The extended AR comparison uses seeds 0 through 99 for LS and JointWENDy. Its 400 pairs include the original 80 AR data sets and add 640 fits. Together the comparisons use 1,360 fits on 560 distinct data sets.

Join [scores.csv](v3/scores.csv) and [trajectory.csv](v3/trajectory.csv) by `key, method, sigma, seed`. The corresponding archive fields are `key, front, epsilon, seed`. Row order differs between the files. Within each matched group, the recorded observation hashes must agree. Regenerating the observations with another numerical environment can change the last bits of an array and its hash.

| Field | Interpretation |
| --- | --- |
| `error` | Maximum absolute log change in switching production values and outgoing thresholds. The v3 definition uses the positive values directly. The earlier `invariant_log_error` field uses a floor. |
| `inside`, `region` | Strict comparison with half the smallest absolute generating log gap, and agreement of all defining signs, respectively. |
| `graph` | Agreement of the full Conley–Morse graph up to directed isomorphism preserving rank labels. |
| `roots`, `sinks`, `correct` | Number of Hill equilibria, number of attracting equilibria and agreement with the generating sink count. |
| `rms` | Root mean square log difference between the fitted and generating Hill solutions over all initial states, species and 101 times from 0 to 20. Both integrations use the generating noiseless starts. |

[graphs.json](v3/graphs.json) stores 38 level-3 graphs for the small circuits. [regions.json](v3/regions.json) stores 120 level-3 EMT graphs. For the reduced comparison the code takes the transitive closure before removing vertices whose labels vanish in every degree. This preserves comparisons between retained vertices even when all paths connecting them pass through a removed vertex.

### EMT verification in v3

The comparison uses the 122 main LS and 48 JointWENDy estimates from [emt-fits.csv](emt-fits.csv). The archived `EIM` counts labels of minimal graph vertices. The switching triple in v3 counts open cells containing their own focal point. These two triples differ for four estimates. [open.csv](v3/emt/audit/open.csv) records both triples, the independently checked Hill triple and the generating triple. Each triple is ordered epithelial, intermediate, mesenchymal.

- [counts.csv](v3/emt/counts.csv) records the interval calculations for 481 parameter boxes. The [verification code](../v3/emt/equilibria.py) constructs 90 systems at exponents 1 through 15 and reads 224 original estimates, including the 54 fits initialized at the generating parameter, from [emt-parameters.csv.gz](emt-parameters.csv.gz). [coordinates.json.gz](v3/emt/coordinates.json.gz) supplies 167 further vectors for the checks. A vector `q` has 39 log coordinates. A reduced vector `u` has six log basal products, 13 log ratios of gains to basal values, and 13 log thresholds.
- [cells.csv](v3/emt/cells.csv) records cells and marker signs for the generating systems and selected fits. [timings.csv](v3/emt/timings.csv) gives the 96 measured fitting durations for the two paired schedules with Snail1 observed. The LS times exclude the preceding JointWENDy run.

## Synthetic outcomes in the broader study

[synthetic.csv.gz](synthetic.csv.gz) has one row per planned outcome. The key is `section, key, design, variant, epsilon, seed, front`. Here `key` names the network and `front` names the solver or starting policy. The activator–repressor (AR) and coupled toggle–repressilator circuits have keys `mixed-2` and `mixed-3`, respectively.

| Section | Rows | Contents |
| --- | ---: | --- |
| `core` | 7,680 | Toggle, repressilator and AR circuit |
| `mixed3` | 125 | Coupled toggle–repressilator circuit with standard and weak-form starts for LS, weak-form fits and the LS oracle probe |
| `ambiguity` | 320 | One and two toggle starts in regions 1 and 4 |
| `toggle9` | 960 | The nine-region sweep and extra replicates for regions 1, 3 and 5 |
| `neighbors` | 720 | Selected repressilator and AR circuit neighbors |

The balanced toggle sweep selects the 720 rows with `seed < 20`. The neighbor comparison includes all 480 toggle rows from regions 1, 3 and 5, so 240 of its 1,200 outcomes also appear in the balanced sweep. A separate overlap occurs when region 4 reuses 40 core box datasets at 5% and 10% noise. Across the synthetic experiments, 6,500 dataset keys identify 6,460 distinct arrays.

- `epsilon` is the additive Gaussian standard deviation in log concentrations. `noise_seed` and `extra_seed` identify the random draws for the initial and additional trajectories. `observations_sha256` hashes the observations in trajectory, time, species order as little-endian binary64 values. `pilot_reuse` marks 60 PINN fits reused from the pilot.
- `truth_region` is the data-generating region. `target_region` is the network's original reference region. They differ in some experiments. `signature_match` compares the fitted graph with the generating graph, and `signature_is_target` compares it with the original graph where recorded.
- `gate` and `thresholds_supported` are the fit and support checks. The original score labels `certified-right` and `certified-wrong` mean accepted with the correct or incorrect graph. They refer to the numerical screen described in the [README](../README.md). `recovery-only` identifies point estimates outside the screen.
- `rss` is the LS residual sum of squares. `truth_rss` uses the generating kinetic parameters with initial conditions refitted. For the three failed jobs for the coupled circuit, only the reference RSS was recovered separately. The paired LS start policies use the same reference value. For the weak objective, `mahalanobis` is the full quadratic term and `logdet_term` already includes the factor of one half.
- `invariant_log_error` uses the maximum absolute log difference of switching production values and rescaled thresholds. Each production vector has a floor of 5% of its node maximum. `truth_z_min_signature` is the minimum standardized distance to a graph-changing wall computed at the generating parameter using LS Fisher information. `z_min_signature` uses the fitted parameter. Empty fields denote unavailable or inapplicable quantities.

The three [finite Hill tables](finite_hill/) preserve the recorded decimal strings for 1,144 accepted AR fits with the correct graph, all 2,200 repressilator fits and 78 accepted two-start toggle fits with the correct region-4 graph. Here `G` means $U-L$ and all decay rates are one. The [toggle initial states](toggle-starts.json) are the four fitted LS starts used in notebook 01.

## EMT

[emt-fits.csv](emt-fits.csv) and [emt-parameters.csv.gz](emt-parameters.csv.gz) join one-to-one on `point, design, arm, seed, front`. The underlying observations come from 29 initial states. In a hidden arm the Snail1 column is replaced by a constant placeholder and excluded from the likelihood. `EIM` records the numbers of epithelial, intermediate and mesenchymal sinks. Region indices refer to the full parameter graph. The grounded point has full index 3,667,096,541,341 and essential index 7,314,075,446.

[emt-profiles.csv](emt-profiles.csv) records 190 constrained fits from 20 main LS fits. An improvement on any wall excludes that entire baseline from the profile-root comparison. The 61 comparisons for the six affected fits are analyzed in [emt-restart](emt-restart/). The directory contains the original requests, trial and round histories, retained endpoints, graph records, and tighter integration checks. Replacements are kept separate from the main table.

[Paired JointWENDy fits](emt-bias/README.md) compare the 48 original estimates with 48 refits of the same observations using the Gaussian bias correction. The paired table stores the fitted parameters, input hashes and recovery outcomes for both versions.

## Other records

- [toggle-graphs.json](toggle-graphs.json) gives the nine threshold pairs, vertex labels and directed edges computed with DSGRN. [signature-walls.json](signature-walls.json) tabulates the level-3 wall survey. Combine it with [emt-extra-neighbors.json](emt-extra-neighbors.json) for the two additional EMT reversals, as in `companion.emt.signature_wall_labels`.
- [trajectory-checks.json](trajectory-checks.json) records the sampled generating trajectories by attracting cell set. The synthetic exponent rule is rounded for display. [emt-support.csv](emt-support.csv) records support over ten seeds for each generating threshold and schedule.
- [pilot.csv.gz](pilot.csv.gz) contains the fixed-exponent pilot comparisons and PINN resampling outcomes. `wall_errors` stores standardized errors on eligible graph-changing comparisons. [pinn-settings.csv](pinn-settings.csv) contains 300 training trials across ten configurations.
