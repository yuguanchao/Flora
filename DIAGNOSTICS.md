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
