# E2.15 P0.5 Colab 验证

压缩包保存 18 条开发视频的浮点参考 latent 和两档编码后重建 latent，尺寸为 16×5×60×104。实验先用 Wan VAE 解码参考，再对同一条视频的 35 KB 与 80 KB 重建数据做通道、时间、频带的理想替换及误差缩放对照。输出逐组 PSNR-Y、LPIPS、RGB MSE、latent MSE。参考和变体都在同一设备解码。理想替换使用浮点参考，仅用于诊断。

把压缩包或六个分卷放在 Google Drive 的 My Drive 根目录。Notebook 会自动拼接分卷并验证 SHA-256。打开 E215.ipynb，选择 GPU 运行时并依次执行单元。第一轮两档各跑未修复和高频恢复。正式结果每个变体写回 Drive，重新启动时跳过已有记录。同一结果目录请使用同种设备和精度。运行时需要 ffmpeg 和网络，以安装 LPIPS 并加载其标准 AlexNet 权重。

源数据、VAE 实现和权重来自 113Server。Wan VAE 源码许可见压缩包内的 Wan-LICENSE.txt。包内 SHA256SUMS 可在解压目录运行 sha256sum -c SHA256SUMS 验证。
