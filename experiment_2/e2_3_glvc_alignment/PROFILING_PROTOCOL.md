# 性能测量数值协议

概率网络及真实熵编解码采用 FP32，禁止 cuDNN/矩阵乘 TF32，并用两张A100的独立进程验证整数符号、CDF、Memory和浮点重建精确一致。

原生 Wan VAE 使用 float32 参数和其默认 cuDNN TF32 设置（开启），矩阵乘 TF32 仍关闭。只在 VAE 调用范围临时恢复 cuDNN 默认，退出后立刻关闭，避免影响概率网络。VAE并非BF16评测。主报告速度采用这一协议；完整连续生成到码流测量也采用相同协议。

早先对整个进程禁止TF32的部分测量另存 profiling/strict_tf32_off/pipeline_timings.json 与 logs/resume/profile_strict_tf32_off_partial.log。它们有效地记录严格配置的耗时，但不应代替原生VAE默认性能，不能混入主表或宣称其加速倍数具有通用性。

现实现保留编码时的似然估计统计及相应同步；audit=False只移除符号/CDF/状态hash等审计。速度反映当前实现，不是已优化到极限的部署速度。源端H264含RGB转换、GPU→CPU传输、CLI进程启动及MP4容器；源端latent codec包含闭环特征、Memory更新、真实rANS及实际文件写入。接收端codec解码和VAE分别测量。

输出阶段采用3条开发视频、每条5次；QP36不作等质量速度比较。完整生成路径另用3条独立视频，以冻结QP网格中最接近Final q1质量的H264点比较，并如实列出质量差。完整生成路径不能等同于生成完成后的输出阶段。
