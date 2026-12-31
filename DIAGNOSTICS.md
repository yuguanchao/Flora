# Neighbor diagnostics on NTU60 48/12

Run from the repository root in the Flora environment with the SynSE features and CLIP weights already in place.

```bash
python run_diagnostics.py --splits 43
python run_diagnostics.py --seeds 1 2 3
```

The first command runs three experiments. The second covers splits 42, 43 and 44 and reuses completed runs. Use --dry-run to inspect commands. Each condition retrains both phases. D0 keeps the original nearest-neighbor update, D1 sets its coefficient to zero and D2 flips its sign. D2 tests subtraction, which does not guarantee reduced cosine similarity.

Each split withholds 8 of the 48 training classes and fits on 40. The original 12 test classes are excluded from the candidate and neighborhood pools. The frozen feature extractor may have seen the proxy classes. These scores support method selection, not benchmark claims.

Results are under output/diagnostics48. A folder with diagnostics.npz is reused. Set a fresh --out after changing code, configuration or data. If interrupted, rerun the same command. Incomplete training restarts from scratch. Summary tables and reports.zip cover requested runs only. The archive contains CSV and plots, without NPZ or weights. Use --no-plots for tables only. If matplotlib is unavailable, install it and rerun for figures without retraining.

- summary.csv contains step 1200 accuracy, mean accuracy over 1150–1200 at steps of 10, class-balanced mean, mean margin, largest directed confusion and overpredicted class. Positive margin means the correct candidate has lower MSE than its closest competitor.
- paired.csv uses D1 or D2 minus D0 in percentage points, matching split and training seed. pair_changes.csv reports changes to individual directed error rates and cosine similarities. Negative change_pp means fewer errors in that direction.
- Per-run class_accuracy.csv, prediction_bias.csv and pairs.csv pool the last six evaluations. Counts labelled samples refer to unique examples. Each evaluation uses the original candidate MSE argmin. No prediction ensembling. IDs are zero-based. excess_pp compares predicted frequency with true frequency.
- neighbors.csv includes neighbors outside the 8 validation classes. A neighbor can be a training class. coefficient is the signed multiplier on its raw text embedding.
- Raw and adjusted text similarity use token means. Skeleton similarity uses original feature centroids grouped by validation label after inference. The gap is the absolute difference between cosine similarities. The rho columns are descriptive Spearman correlations between each quantity and mean bidirectional confusion across 28 unordered pairs. Constant inputs give an empty cell. Pairs share classes and are not independent observations.
- diagnostics.npz stores errors [evaluation, example, candidate], labels in sequential validation order, candidate class IDs, steps, centroids, pooled text vectors and neighbor metadata. Keep this local for regenerating reports.

## Top-1 graph controls

Run `python run_graph.py --splits 43` to start, then `python run_graph.py --seeds 1 2 3` for all three proxy splits. No plots or matplotlib required. Use `--plots` with matplotlib installed. Outputs go to `output/graph48`. Use a fresh `--out` after changing settings or data.

Each split and seed trains twice. The shared run fits the original D0 and evaluates four additional text graphs at steps 1150–1200. The same skeleton latent and text noise are used within each batch. Only changed candidate columns are rescored. D5 changes the training graph too, so it is trained separately.

| Run | Intervention |
|---|---|
| D0 | Original top-1 fusion |
| D3 | Zero candidate-to-candidate edges without replacement |
| D4 | Replace those edges with the closest training-class neighbor |
| D5 | Suppress reciprocal nearest-neighbor edges across all active classes |
| D6 | Suppress all outgoing candidate edges at inference |
| D7 | Start at D0 and reduce gates on both endpoints of violating pairs by 0.05 per round until each candidate pair retains at least 80% of its original cosine distance (token-averaged text, before VAE) |

No validation skeleton or label is used to choose edges or gates. D3 and D4 must match D0 exactly when candidates have no edges to one another. D5 includes training effects. D6 differs from D1, which also disables fusion during training.

The terminal prints paired accuracy changes in percentage points and, where present, class 0 and 1 recalls and both directed error rates. See comparison.csv, class_changes.csv and pair_changes.csv for details. In neighbors.csv an edge with gate zero is inactive even if its original ID is shown.

Each training folder contains final.pt with the two encoder state dicts, velocity predictor, raw text, configuration and class IDs. This is a final inference snapshot, not an optimizer checkpoint. Earlier evaluation outputs are stored in per-mode diagnostics.npz. Completed groups are reused, incomplete groups are preserved under a partial suffix and restarted. Old D0-only archives cannot substitute for the shared run.

## Candidate bias controls on shared graph snapshots

Run `python run_bias.py` after `python run_graph.py --seeds 1 2 3`. This reads only the shared D0 caches and their final snapshots. No training, CLIP weights, D5 snapshots, or true 12-class test examples are needed. Use `--splits 43 --seeds 1` for a quick check. Use `--cache-only` for NumPy-only B0–B2 when weights or training features are unavailable.

Let E be the saved D0 error matrix with one column per candidate. All corrections have unit strength. Lower scores win.

| Run | Candidate scores | Statistics source |
|---|---|---|
| B0 | E | None |
| B1 | E minus each column mean | Unlabeled proxy queries, transductive |
| B2 | B1 divided by each column's population standard deviation, floored at 1e-12 | Unlabeled proxy queries, transductive |
| B3 | E minus mean fused error on reference examples | Training classes only |
| B4 | E minus mean paired (fused minus raw) error on reference examples | Training classes only |

B1 and B2 use the full query set separately at each step, including the row being classified. B3 and B4 restore the D0 encoders and velocity predictor, then score the same 32 examples per training class without replacement (1,280 rows). The split fixes the reference indices across training seeds. Fused and raw scores share the skeleton latent and text noise in each reference batch. B4 retains the original fused query scores and removes only the estimated shift. The query labels enter metrics only. B3 and B4 do not use query statistics to calibrate predictions.

Use the **final** table for all five methods, paired with B0 at step 1200. Only the final weights were saved. The **last6** table includes B0–B2 only and averages six separate evaluations. Positive vsB0 means higher accuracy in percentage points. sd is the sample standard deviation of paired changes across training seeds. macro averages class recalls. zeroCls averages the count of classes with zero recall per seed over the given evaluation window.

Outputs under `output/bias48` (or `output/bias48_cache` for cache-only) include comparison.csv, summary.csv by seed, classes.csv with recalls and prediction shares, and full-mode reference NPZs with indices and paired errors. Use a new `--out` to preserve earlier tables when changing the selection or `--per-class`. Use `--features` if the original training NPZ moved and `--device cpu` to override GPU inference. Run `python -m unittest discover -s tests` to check the calibration arithmetic and sampling.

## SRFC and CAAC

Run `python run_caac.py` for the development splits 42–44. It reads the final shared D0 errors and the B3 reference banks under output/bias48. The training feature NPZ supplies train_label to recover reference actions by index. Use --features for a moved NPZ. Missing or outdated banks are rebuilt from final.pt. Reports go to output/caac48/development.

Run `python run_caac.py --holdout` for splits 45–47, with no change to the method or its strength. Each missing split/seed requires a shared graph training run (up to nine runs for seeds 1, 2, 3). Original SynSE training requirements apply. No D5 training is launched. Rerunning reuses completed groups and restarts interrupted training groups. Reports go to output/caac48/holdout. These are additional proxy splits sampled from the same 48 classes. Their action sets may overlap earlier splits. Keep results separate from the official 48/12 benchmark.

The fixed protocol evaluates final-step predictions using 32 training references per seen action. Use the same feature file and class order as the graph run. No proxy query enters the offsets. For each seen action k, average reference errors for each candidate c, then subtract the row mean to obtain b[k,c]. Average over k to get b[c].

- Flora uses the cached D0 argmin.
- SRFC subtracts 0.25 times b[c]. Balanced banks reproduce the previous B3 sweep at strength 0.25.
- CAAC uses SRFC multiplied by r[c] = abs(b[c]) / (mean_k abs(b[k,c]) + 1e-12). This measures weighted sign agreement across actions. Same-sign values can vary in magnitude and still get r near one.
- Matched rescales the entire SRFC vector to the L2 norm of the centered CAAC correction. Centering removes a common offset without changing predictions. This control tests whether per-candidate weights help beyond reducing the overall correction.

comparison.csv reports means and paired differences in percentage points. sd is the sample standard deviation of changes versus Flora across seeds within each split. The all row is descriptive. summary.csv contains each seed and classes.csv records class recalls, prediction shares, biases, agreement and offsets. Compare CAAC to both SRFC and Matched. For different banks or per-class counts use distinct --refs and --out directories.

## Official SynSE paired test

Run each protocol from the repository root with the matching feature NPZ and CLIP checkpoint in place.

```bash
python run_srfc.py --protocol 48_12
python run_srfc.py --protocol 55_5
python run_srfc.py --protocol 110_10
python run_srfc.py --protocol 96_24
```

The default seeds are 1, 2 and 3. Use --dry-run to list the expected feature path and cache status. Each missing seed trains a single Flora model using the corresponding cross-subject config. This retains the standard evaluation schedule and random draws. Accuracy is reported only at iteration 1200. Both methods use the exact same candidate errors. SRFC subtracts 0.25 times the centered reference mean, estimated from 32 examples per seen class sampled without replacement with bank seed 42. All three model seeds use the same reference indices. Test labels are used for metrics only.

Each output/srfc_synse/<protocol>/seedN/scores.npz stores the final candidate and reference errors, reference indices, labels and split metadata. A repeat run reuses completed scores. An interrupted seed starts training again. Use a fresh --out when changing features, settings or code. Each invocation writes summary.csv and classes.csv for the requested seeds. The terminal shows accuracy, macro recall, and paired differences in percentage points. Compare against the paired final-step Flora score, not a maximum over test iterations.

## Semantic-guided reference selection (S0–S6)

Run `python run_sgrs.py` for development splits 42–44, seeds 1–3. Use `python run_sgrs.py --holdout` for the previously evaluated proxy splits 45–47 after fixing the configuration. The two sets may overlap in action classes. Neither run accesses the official test scores. No new training or GPU inference is launched.

The input files are the shared final.pt and d0/diagnostics.npz under output/graph48, plus the corresponding reference NPZ in output/bias48 or output/caac48/<phase>. Use --refs to override the search path. The original training NPZ supplies train_label for mapping the saved sample indices to seen actions. Use --features if it moved. The script verifies reference sampling order and the candidate text and class IDs against the saved split.

For each of the 40 seen actions k, average its 32 cached fused flow errors against candidate c to get E[k,c]. Rank the seen actions by cosine similarity between token means of their raw CLIP text and the candidate text. After weighting E separately for each candidate, center the resulting vector across the eight candidates and subtract 0.25 times this vector from each query's cached D0 scores. Score only the final step.

| Method | Weights over seen actions for each candidate |
|---|---|
| S0 | No correction (Flora) |
| S1 | Uniform (original SRFC) |
| S2 / S3 | Softmax of positive / negated cosine divided by temperature 0.1 |
| S4 / S5 | Uniform over five nearest / farthest actions |
| S6 | Uniform over five random actions without replacement, independently per candidate |

S6 uses 100 trials per split/seed and shares the sampled subsets across model seeds within a split. Each trial is classified separately, then the metrics are averaged. The random control matches the number of references for S4 and S5. S2 and S3 use all actions. Ties in cosine ranking use ascending seen IDs.

The output directory is output/sgrs48/development or output/sgrs48/holdout. comparison.csv contains paired changes in percentage points and wins against S1. The terminal columns vs1_42 etc. show changes against S1 per split. summary.csv gives seed-level results, including the standard deviation across random trials for S6. classes.csv lists recalls, prediction frequencies and average offsets. weights.csv gives the cosine, mean error and selection weights for each seen-candidate pair, averaged over trials for S6. Use a fresh --out to keep results from different --k, --temperature, --draws or --seeds settings.

## Timestep diagnostics on saved 40/8 proxy models

Run `python run_timesteps.py` on development splits 42–44. Use `--seeds 1` for a smaller check or `--holdout` for previously used proxy splits 45–47. The command reads the shared final.pt and D0 diagnostics from output/graph48, and train_data and train_label from the original features. Use --features if the feature NPZ moved. It never trains or scores the official 12 test classes.

The five times 0.1, 0.3, 0.5, 0.7 and 0.9 sample the prescribed text-to-skeleton interpolation without solving an ODE. Each batch uses one skeleton draw and one set of candidate draws shared across all times. The original training snapshot has no saved evaluation RNG state. The paired T0 baseline uses fresh queries seeded with 100000 plus the training seed. Reference inference uses the training seed. Original D0 accuracy is logged only for context. The runner verifies that the midpoint matches a separate single-time call under the same RNG stream.

| Row | Decision rule |
|---|---|
| T0 and T0+S | Single time 0.5, without and with fixed SRFC |
| T1 | Single-time controls at each other time |
| T2 | Lowest mean candidate MSE across five times |
| T3 | Most first-place votes, breaking ties by lowest mean MSE among tied leaders |
| T4 | T2 with SRFC estimated on five-time mean reference MSE |
| MC5 and MC5+S | Five independent latent draws at time 0.5, averaged before argmin, without and with SRFC. The first draw reproduces T0 |

The +S and T4 corrections use strength 0.25 and 32 examples per seen class. Query labels enter only dataset checks, split selection and metrics. The comparisons T2 versus MC5 and T4 versus MC5+S match velocity-network evaluation counts. MC5 performs more encoder calls. Timings cover warmed forward passes on resident features with device synchronization, excluding model loading, transfers to CPU and metric calculation.

Outputs go to output/time48/development or output/time48/holdout. summary.csv stores per-seed results. comparison.csv stores per-split and overall means and descriptive paired standard deviations. timesteps.csv reports accuracy, mean errors, true-class margin and top-1 agreement with the midpoint. timing.csv records unanimity, device, old D0, fresh T0 and timings in seconds. NPZ files include all five-time and repeated-midpoint scores. Completed runs reuse their original scores and timings. Use --refresh or a fresh --out if changing the model, feature file, code, or hardware. Random draws can differ across devices.

## Paired timing and SRFC on the official SynSE splits

Run `python run_srfc.py --time-pair --protocol all` for the four protocols or replace all with a single protocol such as 55_5. The default covers three seeds per protocol. A dry run with --dry-run lists the pending jobs. Training and earlier evaluations are unchanged. At the fixed final iteration 1200, each model scores times 0.5 and 0.1 on the same latent draws. Each time uses its own training reference errors for SRFC (32 samples per seen class, bank seed 42, strength 0.25).

The four columns .5, .5+S, .1, .1+S give accuracies. Differences are in percentage points. vsFlora compares .1+S with .5, Sgain compares .1+S with .1, and Tgain compares .1+S with .5+S. The interaction is Sgain minus the SRFC gain at 0.5. An interaction below zero indicates overlapping gains on the accuracy scale. The wins lines give the three paired counts separately.

The paired run uses output/time_pair_synse/<protocol>/, separate from the original output/srfc_synse. A single-time scores.npz lacks the early-time errors and weights, so the first paired run trains one model per seed and protocol. Each seed keeps time_pair.npz with both sets of query and reference errors, and an inference-only final.pt with text embeddings, configuration and model weights. Repeat invocations reuse completed time_pair.npz files. Interrupted seeds restart from training. Each protocol writes summary.csv and classes.csv for the requested seeds. In summary.csv Flora, SRFC and delta_pp retain their t=0.5 meanings, and early and early_SRFC are the t=0.1 results. Use a fresh --out after changing the dataset or model.
