# Stronger frozen-VAE-aware codec training

[
  {
    "method": "P3_D42_1000_P3",
    "videos": 18,
    "mean_actual_bytes": 271028.44444444444,
    "mean_psnr_y": 39.08368160027125,
    "mean_psnr_rgb": 37.985681059835244,
    "mean_SSIM_RGB": 0.972106913725535,
    "mean_last4_psnr_y": 39.722278367986206,
    "worst_psnr_y": 31.198573009206058
  },
  {
    "method": "P3_D42_3000_P3",
    "videos": 18,
    "mean_actual_bytes": 272363.1111111111,
    "mean_psnr_y": 39.2439577801227,
    "mean_psnr_rgb": 38.160308750954194,
    "mean_SSIM_RGB": 0.9725264145268334,
    "mean_last4_psnr_y": 39.84504001897247,
    "worst_psnr_y": 31.363488131124516
  },
  {
    "method": "P3_D42_3000_step2000",
    "videos": 18,
    "mean_actual_bytes": 271770.8888888889,
    "mean_psnr_y": 39.22936069107022,
    "mean_psnr_rgb": 38.13700047800758,
    "mean_SSIM_RGB": 0.9723486800988516,
    "mean_last4_psnr_y": 39.866186728225536,
    "worst_psnr_y": 31.2621162847192
  },
  {
    "method": "P3_D42_high1000_P3",
    "videos": 18,
    "mean_actual_bytes": 290607.6666666667,
    "mean_psnr_y": 39.176441655885874,
    "mean_psnr_rgb": 38.073238346454765,
    "mean_SSIM_RGB": 0.9725294378068712,
    "mean_last4_psnr_y": 39.813505396201634,
    "worst_psnr_y": 31.232216064451876
  },
  {
    "method": "P3_D42_low1000_P3",
    "videos": 18,
    "mean_actual_bytes": 246037.83333333334,
    "mean_psnr_y": 38.37998810554704,
    "mean_psnr_rgb": 37.25514951637623,
    "mean_SSIM_RGB": 0.9685329993565878,
    "mean_last4_psnr_y": 38.975123030623806,
    "worst_psnr_y": 30.491779024201605
  }
]

918 method-video evaluations across18 historical development videos. New endpoints low/high each1000 steps from corresponding matched-budget P2 models;compare to existing middle1000. Middle2000/3000 are separate exact-state continuation checkpoints, not equal-budget endpoint points. Full actual-stream, source/input hashes, SSIM and measured-support Uniform/H264 comparisons retained at results/strengthen_comparison. Source DiT/VAE weights frozen;sealed test and independent validation NOT RUN. Formal timing1warmup+5formal follows all training under exclusive experiment lock. Figure/text review PENDING.
