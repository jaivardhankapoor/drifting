# Drifting Models vs Flow Matching on CIFAR-10

Implementation of "Drifting Models" (arXiv 2602.04770, Deng/Geng/He 2025) -- a new
generative paradigm where the pushforward distribution evolves at training time,
enabling native 1-step generation. Compared against conditional OT flow matching.

## Environment

```bash
conda activate neurospeech
```

## File Map

- `config.py` -- all hyperparameters, CLI-overridable via tyro
- `data.py` -- CIFAR-10 loading with per-class indexing for positive sampling
- `model.py` -- shared DiT-Small architecture (both methods use identical generator)
- `feature_encoder.py` -- ResNet-MAE: encoder for drifting loss features, decoder for MAE pretraining
- `drifting.py` -- drifting field V computation (Alg 2 from paper), multi-scale loss
- `flow_matching.py` -- conditional OT flow matching loss + Euler ODE sampler
- `train_mae.py` -- pre-train the ResNet-MAE feature encoder on CIFAR-10
- `train_drifting.py` -- train drifting model
- `train_flow.py` -- train flow matching baseline
- `sample.py` -- generate sample grids from either model
- `eval_fid.py` -- compute FID between generated images and CIFAR-10 test set

## Training Commands (run in order)

```bash
# 1. Pre-train feature encoder (~30 min on H100)
python train_mae.py

# 2. Train drifting model (~2-4 hours)
python train_drifting.py

# 3. Train flow matching baseline (~2-4 hours)
python train_flow.py

# 4. Generate samples
python sample.py --model drifting --ckpt checkpoints/drifting/latest.pt
python sample.py --model flow --ckpt checkpoints/flow/latest.pt --nfe 50

# 5. Evaluate FID
python eval_fid.py --gen-dir samples/drifting --split test
python eval_fid.py --gen-dir samples/flow_nfe50 --split test
```

All scripts accept `--help` for config overrides via tyro.

## Key Equations

**Drifting loss** (Eq 6): `L = E[||x - stopgrad(x + V(x))||^2]`

**Drifting field** (Eq 11): `V(x) = E_{p,q}[ k~(x,y+) * k~(x,y-) * (y+ - y-) ]`

**Kernel** (Eq 12): `k(x,y) = exp(-||x-y|| / tau)`

Implemented as double-softmax (row + col) over concatenated pos/neg logits,
then geometric mean `A = sqrt(A_row * A_col)`, per Algorithm 2 in the paper.

## Design Decisions

- **Architecture**: DiT-Small (12 layers, dim 384, 6 heads, ~25M params) with patch_size=4
  on 32x32 -> 64 tokens. Both drifting and flow share the exact same arch.
- **Feature encoder**: ResNet-34 style with GroupNorm, pre-trained as MAE on CIFAR-10.
  Multi-scale features from 4 stages. Critical for drifting -- paper shows it fails without.
- **Temperatures**: tau in {0.02, 0.05, 0.2} summed (paper Appendix A.6).
- **Normalization**: feature normalization (Eq 18-21) + drift normalization (Eq 23-25)
  so kernel/loss is insensitive to feature magnitude.
- **Flow matching**: conditional OT path x_t = (1-t)*noise + t*data, predict v = data - noise.
- **Comparison**: drifting at 1 NFE vs flow at {1, 10, 50} NFE.

## Gotchas from the Paper

- Anti-symmetry of V is essential. Breaking it causes catastrophic failure (Table 1).
- More positive and negative samples = better V estimation = better quality (Table 2).
- Feature encoder quality matters a lot (Table 3). Raw pixel drifting fails on ImageNet.
- The generated batch itself serves as negative samples (y_neg = x).
- Stop-gradient on the drift target is critical (prevents backprop through V).
- Diagonal self-masking in negatives: a sample shouldn't repel itself.

## Code Style

nanogpt-style: minimal, flat, readable. Every file has a `__main__` that either
runs tests or executes the file's main purpose. No abstract base classes, no
factory patterns, no deep nesting. Edit `config.py` or pass CLI args to change things.
