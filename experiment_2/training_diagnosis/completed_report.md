# Experiment 2.1 completed results /1026 evaluations

2026-11-29 新增：[中文最终总结与科研图表](scientific_summary/REPORT_zh.md)，含 PSNR–实际码率关系、训练对比、逐视频收益、机制对照及 PNG/PDF/SVG 导出。

本轮中断任务现已全部完成：57配置、18条历史开发视频，共1026组真实码流评价。低码率与中码率2000步相对Uniform等质量平均节省21.20%和17.35%；进一步训练到3000步的收益有限。所有结论仍属于历史开发集，独立泛化尚未验证。

Reviewed2026-11-29 Asia/Shanghai.57 configurations x18 historical development videos. All planned queues completed; no queued results counted as measured. Source DiT/VAE frozen,sealed test not opened,independent generalization NOT VERIFIED.

| Configuration | Mean complete Bytes | Mean PSNR-Y | Uniform same-rate delta/dB | Support videos | Uniform same-quality byte saving |
|---|---:|---:|---:|---:|---:|
| P3_D42_low1000_P3 | 246037.8 | 38.380 | 3.648 | 18 | 21.20% |
| P3_D42_1000_P3 | 271028.4 | 39.084 | 3.092 | 18 | 16.84% |
| P3_D42_3000_step2000 | 271770.9 | 39.229 | 3.188 | 18 | 17.35% |
| P3_D42_3000_P3 | 272363.1 | 39.244 | 3.165 | 18 | 17.23% |
| P3_D42_high1000_P3 | 290607.7 | 39.176 | 2.069 | 18 | 11.32% |
| Q075_norm_P3 | 335330.9 | 40.861 | 1.370 | 18 | 6.85% |
| Q050_norm_P3 | 401168.7 | 43.194 | 0.300 | 17 | 1.00% |
| Q025_norm_P3 | 506858.2 | 46.406 | NOT COMPARABLE | 0 | -17.35% |

Low VAE-aware1000 gives21.20% mean same-quality saving versus Uniform over18 supported videos. Middle2000 gives17.35%;3000 gives17.23%. Extending2000 to3000 increases meanPSNR by only0.0146dB with592 additional Bytes;there is no claim that more steps always improve equal-rate efficiency. High-lambda results are retained despite inferior mean tradeoffs.

Finite-step probes have zero new training updates and exactly identical neural tensors to P3_D42_1000. Canonical symbols bounded+/-255;observed max197 and zero clipping. Plain/normalized variants have exactly identical canonical q,decoded latent,PSNR andSSIM within each step. Only probability/hyper reference units differ. New normalized configs require the supplied updated decoder. Plain025 uses1159023 meanBytes versus normalized506858;this exposes prior-unit mismatch,not superiority over a separately trained fine-step prior.

Q050 same-rate comparison has17 supported videos. Q025 has0 supported same-rate videos and must not be extrapolated. Its same-quality comparison is supported on18 but costs17.35% more Bytes than Uniform. Higher absolutePSNR alone is not a compression advantage.

## H264 comparison

| Configuration | Median Codec/H264 same-quality byte ratio | Mean ratio | Smaller-codec videos | Supported videos |
|---|---:|---:|---:|---:|
| P3_D42_low1000_P3 | 1.089 | 2.428 | 6 | 18 |
| P3_D42_1000_P3 | 1.031 | 2.314 | 8 | 18 |
| P3_D42_3000_step2000 | 0.986 | 2.243 | 9 | 18 |
| P3_D42_3000_P3 | 0.990 | 2.254 | 9 | 18 |
| P3_D42_high1000_P3 | 1.086 | 2.445 | 7 | 18 |
| Q075_norm_P3 | 0.929 | 1.949 | 10 | 18 |
| Q050_norm_P3 | 0.667 | 1.407 | 10 | 15 |
| Q025_norm_P3 | 0.466 | 0.489 | 7 | 7 |

Interpolation is per-video log(Bytes) only within measured Pareto support. Effective comparison sets can differ. H264 adverse cases retained;no universal H264 win or independent validation claim.

## Deployment evidence

Actual GPU-start profiles:one warmup+five formal repeats on two representative videos,after training,under exclusive experiment lock. H264 includes sender nativeVAE;custom encoder does not invokeVAE. Both receivers end at rawYUV420. Encoder acceleration does not imply two-end acceleration. Raw timings and selectedQP/quality tolerance are in results/performance/. Plain precision-control formal timings NOT RUN.

Optional bucketize index lookup passed18 byte-identical CPU streams with standard independent decoding and2 byte-identical GPU streams. Full encoder latency savings3.02%/1.88%;two-end changes0.53%/-0.0054%. Default historical lookup retained;single-operation2.81x microbenchmark is not full encoder speedup.

## Verification and artifacts

1026 unique real-decoded finite metric rows;57 complete configurations each18 videos. Main+Hyper+Metadata accounting passes where explicitly decomposed.54 plain/normalized video pairs have exact latent and quality equality. Nine core regressions pass. FrozenVAE before/after hash and absent-gradient checks retained for pixel training stages. Original2587 artifact hash recheck had zero mismatches. Exact recorded evaluation sources archived under source_snapshots/.

Complete rows and supported comparisons:results/precision_comparison/. Training budgets and raw reports:strengthen_report.md,precision_report.md,reviewed_extension_report.md. Large checkpoints,canonical tensors andreal bitstreams remain113Server;GitHub contains code,metrics,logs andfigures.

No independent validation,sealed test,LPIPS/DISTS,GAN,DiT joint training,P4 complete conditioned transform,validated BD-rate,full-operator FLOPs orPrompt-to-bitstream timing. These remain explicit NOT RUN items,not completed claims.
