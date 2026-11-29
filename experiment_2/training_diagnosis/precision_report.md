# Frozen-weight finite precision controls

All new source neural tensors identical to P3_D42_1000;zero training updates. Steps0.075/0.05/0.025,canonical integer range+/-255. Plain and reference-normalized priors have exactly the same q and decoded latent within each step. Reference units are recorded in checkpoint config;updated decoder supplied. Not a claim of old decoder support for new normalized configs.

| Configuration | Mean Bytes | Mean PSNR-Y | Uniform matched-rate delta/dB | Support videos |
|---|---:|---:|---:|---:|
| Q025_norm_P3 | 506858.2 | 46.4057 | NOT COMPARABLE | 0 |
| Q025_plain_P3 | 1159023.2 | 46.4057 | NOT COMPARABLE | 0 |
| Q050_norm_P3 | 401168.7 | 43.1936 | 0.29995414117927555 | 17 |
| Q050_plain_P3 | 573923.9 | 43.1936 | NOT COMPARABLE | 0 |
| Q075_norm_P3 | 335330.9 | 40.8612 | 1.3702723279757167 | 18 |
| Q075_plain_P3 | 345677.0 | 40.8612 | 0.906127697759232 | 18 |

All108 new configurations-video pairs actually encoded/decoded and frozen nativeVAE evaluated on all18 historical development videos. Normalized variants change probability/hyper units,not neural weights or within-step reconstruction. Complete main/hyper/header bytes included. Plain controls deliberately expose mismatched prior units;their poor rates do not establish superiority over a separately trained fine-precision prior. No extrapolation beyond measured Uniform/H264 support. Normalized operating points have1warmup+5formal GPU-start timings on2 representative videos;plain-control formal timing NOT RUN. Prior918 rows preserved,combined1026 rows. Independent validation/sealed test NOT RUN;figure/text review PENDING.
