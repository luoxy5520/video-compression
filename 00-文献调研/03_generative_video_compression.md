# 生成先验解决什么问题

超低码率量化去除了纹理信息；MSE 优化倾向条件均值，容易模糊。GAN、tokenizer decoder 或 diffusion prior 可生成合理高频细节，以更多接收端计算换取感知质量。重建细节可能与原视频不同，因此 LPIPS/DISTS 与 PSNR 必须同时报告。语义相似不保证文字、物体身份、运动轨迹或安全关键信息准确。

GNVC-VD：像素 V→冻结 Wan VAE Encoder→l→anchor/predictive codec→真实符号码流→解码 latent→VideoDiT+adapter 的 sequence refinement→冻结 VAE Decoder→重建。训练 codec、adapter；DiT 骨干冻结。不是从纯噪声重新生成，接收端从压缩 latent 的部分加噪状态开始；编码端输入像素，不是直接生成的视频 latent。

GLVC：V→连续 tokenizer→l→统一 I/P codec+循环 memory→码流→codec reconstruction head→tokenizer decoder。没有必要在接收端再跑多步 DiT。GLC-Video 使用离散生成空间与训练期 code-prediction 约束；其接口不能与 GLVC 连续空间互换。

新工作改变研究边界：GVC-RT 用训练期 LFQ 对齐和轻量 detokenizer 去掉推理期重型映射；ADE-GVC 根据压缩误差学习去噪入口；GenVC 用面向压缩训练的 diffusion 并蒸馏到一步。这些说明“生成式=慢”不是永久结论，但都不能自动提供生成端 final-latent 复用证据。

定量与版本均见 metrics_long.csv。GNVC v2 表3 与正文部分相对收益叙述不完全一致，本报告优先记录原表、基线与指标，不从共享 VVC 锚点擅自换算 GLC 与 GNVC 的 BD-rate。时间一致性方面，GNVC 的 Ewarp 66.6 优于 GLC 86.5，但不优于 HEVC 23.3；不能写成“所有方法最佳时间一致性”。

GVC-RT内部平台表述需要注意：表1/Complexity Analysis写RTX4090，结论段写RTX3090，本报告只采用表格/实验段口径；不默默消除矛盾。
