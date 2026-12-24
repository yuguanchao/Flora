# Random-neighbor control for Flora

Purpose: test whether Flora's neighbor-aware semantic attunement helps because
the selected neighbours are semantically related, or whether most of the gain
comes from class-agnostic feature mixing / anchor regularisation.

This is a **control**, not a proposed new method. Everything else (raw Shift-GCN
features, CLIP texts, VAE, flow, hyperparameters, training schedule) is
unchanged from the text-neighbor Flora path.

## What `--neighbor-mode shuffle` does

For each class, the original text-cosine top-k weights are kept exactly as in
the baseline. Only the neighbour identities change:

1. sample `k` classes without replacement from classes outside that class's
   original top-k (and outside the class itself), using
   `--shuffle-neighbor-seed` (default 0, independent of training seed);
2. replace each original neighbour feature with the sampled class's token
   feature;
3. rescale each sampled feature so its global L2 norm equals the norm of the
   neighbour feature it replaces. This keeps the contribution magnitude the
   same and changes only the direction/identity.

So the control tests "same amount of mixing, wrong semantic identity". If it
matches the original 65.48% baseline, semantic identity is not the main cause;
if it drops substantially, semantic neighbour identity matters. The first run
is seed 1; a claim either way needs multiple training seeds and a rank-matched
(e.g. rank-2 decoy) control.

## Run (NTU-60 48/12, raw, seed 1)

```bash
python main.py --config configs/robust/ntu60_xsub_unseen12_raw.yaml \
  --mask-mode none --seed 1 \
  --neighbor-mode shuffle --shuffle-neighbor-seed 0 \
  --out-dir output/neighbor_control/ntu60_unseen12_shuffle_seed1
```

Look at `Best ZSL Results`; compare with original text-neighbor full baseline
**65.48%** and raw-anchor-only **62.93%** (seed 1).

Useful smoke test (not a real result):

```bash
python main.py --config configs/robust/ntu60_xsub_unseen12_raw.yaml \
  --use-features --data-path skeleton_features/synse_features/ntu60_seen48_unseen12.npz \
  --mask-mode none --neighbor-mode shuffle --shuffle-neighbor-seed 0 \
  --out-dir output/smoke_shuffle_neighbor --align-iter 2 --total-iter 4 \
  --eval-iter 4 --print-iter 1 --train-batch-size 16 --test-batch-size 64 --num-worker 0
```

Default `--neighbor-mode text` is untouched.
