# 2026Blind

AES blind side-channel analysis workspace for comparing POI selectors before the same joint-distribution key-ranking stage.

## Goal

The project separates two steps:

1. Select candidate POIs without directly using the key-ranking result.
2. Test the selected POIs with the AES joint distribution `P(HW(m), HW(S(m xor k)) | k)` for all 16 key bytes.

## Dataset

The AES files are copied into `data/`:

- `textin.npy`
- `textout.npy`
- `trace.npy`

## Environment

The conda prefix is:

```bash
conda activate /data/sangyoon/2026Blind/conda_env
```

Run scripts directly with:

```bash
/data/sangyoon/2026Blind/conda_env/bin/python scripts/run_experiment.py --experiment variance --domain crop
```

## Planned Experiments

- `variance`: blind standard-deviation POI baseline.
- `cpa`: CPA-based POI baseline.
- `ae_mlp`: MLP autoencoder POI selector.
- `ae_conv`: convolutional autoencoder POI selector.
- `ae_attention`: Transformer-style attention autoencoder POI selector.
- `vae_mlp`: MLP VAE POI selector.
- `vae_conv`: convolutional VAE POI selector.
- `vae_attention`: Transformer-style attention VAE POI selector.

Each model selector emits encoder-gradient, decoder-gradient, and reconstruction-error maps. Attention models also emit an attention-energy map.

## Outputs

Each run creates its own folder under `experiments/` and writes:

- `report.md`
- `summary.json`
- rank CSVs
- global sign summary CSVs
- `fig/importance_and_pois.png`
- POI-on-waveform figures
- 3D joint-distribution figures under `fig/joint_distribution_3d/`

After running experiments:

```bash
/data/sangyoon/2026Blind/conda_env/bin/python scripts/summarize_results.py
```

This updates `EXPERIMENTS.md`.

## Literature Basis

The baseline follows the blind SCA line that uses variance/CPA-like POI diagnostics and a final likelihood test against joint leakage distributions. The AES experiment here uses the two-variable model over `HW(m)` and `HW(S(m xor k))`; Ascon/Kyber-style extensions can swap only this theoretical distribution.

