# Wan2.1 latent R-D importance and DiT token allocation

This directory contains the 81-frame, 832 × 480 Wan2.1-T2V-1.3B research implementation. A lightweight 3D predictor estimates x264 delivery importance on a 21 × 30 × 52 grid. Its inputs are the current clean latent, the change from a preceding observation divided by the signed change in scheduler sigma, and continuous noise/progress features. The same network supports 20, 30 and 50 UniPC steps.

## Generate a video

Use a Linux CUDA environment with the original Wan2.1 Python source (the `wan.text2video.WanT2V` API), its dependencies, PyTorch supporting `weights_only=True`, NumPy and FFmpeg. Install Wan's requirements and put its checkout on `PYTHONPATH`. Supply the Wan model directory and a trained predictor fold. Commands below run from this directory.

```bash
python infer.py --wan-checkpoint /path/to/Wan2.1-T2V-1.3B \
  --predictor /path/to/cpu_models/v2/sample_0000/joint.pt \
  --prompt "A ceramic cup on a sunlit wooden table." --steps 20 \
  --active 0.30 --seed 0 --output ./cup.mp4
```

The entry point runs the symmetric fixed-budget experiment with 25% full warm-up, refresh period 3 and a full final step. On sparse calls both CFG branches update the top-ranked token rows, always protecting the first latent time plane. Each block computes queries and FFNs on active rows and attends over a full-grid K/V cache. Skipped rows use the cached clean estimate at the current sigma. A refresh scores the next sparse calls. The MP4 is a viewing export. Formal delivery R-D comparisons use the encoder parameters in `config/experiment.json`. Use one trajectory per process because inference temporarily patches the UniPC scheduler.

## Reproduce labels and train a held-out fold

`WAN_RD_DATA` points to a new experiment output root. Supply the frozen development input manifest there at `results/inputs.json` and either the precomputed map files or the raw assets required to generate them. No model weights, video, latent or machine-local manifest is bundled. For held-out evaluation choose the checkpoint whose training set excludes the target clip and its other schedules.

```bash
export WAN_RD_DATA=/path/to/new/experiment
python map_inventory.py
CUDA_VISIBLE_DEVICES='' python cpu_fit.py v1
CUDA_VISIBLE_DEVICES='' python cpu_fit.py v2
```

Each input row specifies `sample`, `total`, `step`, `progress`, `sigma`, `previous_sigma`, `latent` and `previous_latent`. Supply absolute latent paths, with saved tensors of shape (16,21,60,104). For each non-endpoint row, place its `maps.npz` containing the signed `oracle` field at `results/maps/<sample>/s<total>_k<two-digit-step>/maps.npz`. The matrix uses IDs sample_0000 to sample_0028 in increments of four, with 50%, 80% and 90% anchors per schedule. Training fits normalization on the seven training videos per fold. V2 refines each corresponding v1 fold using full-map ranking loss. Checkpoints and evaluation files are written under `results/latent_rd_training/cpu_models/{v1,v2}/<sample>/`.

To regenerate maps, provide an independent x264 source checkout (revision 31e19f9) in `$WAN_RD_DATA/codec/x264-0.164.3108+git31e19f9`, a compatible FFmpeg/libx264 ABI, NASM, make, LPIPS AlexNet weights and the baseline JM decoder kit at `WAN_RD_JM_KIT`. Copy `config/experiment.json` into `$WAN_RD_DATA/config/`. Supply the original 81-frame raw, bitstream and decoded endpoint/probe manifest with `raw`, `decoded`, `bit`, `category`, `verified.bit_sha256`, `verified.decoded_sha256`, `delivery_lpips` and `delivery_y_mse`. Run `python build_trace.py` in that independent source setup, then `python rd_maps.py` before indexing the resulting maps. The Oracle adds the local decoded LPIPS contribution to 0.05 times the local CABAC bit difference divided by the dense endpoint Annex B bit count.

## Source layout

| Component | Files |
| --- | --- |
| Oracle labels, decoder checks and local bit accounting | `rd_maps.py`, `media81.py`, `build_trace.py` |
| Features, network and grouped v1/v2 training | `predictor81.py`, `cpu_fit.py`, `cpu_v1_source.py`, `cpu_refine.py` |
| Online prediction with per-token sigma history | `refresh.py` |
| Ranking, sparse block forward and per-branch K/V reuse | `rank_policy.py`, `stage_policy.py`, `post_trajectory.py`, `allocation.py` |

The sparse policy is approximate. Compare speed and decoded quality at a matched budget on the target device.
