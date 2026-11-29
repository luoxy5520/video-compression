# 模块延时与关键路径

|方法/配置|编码|解码|模块明细与边界|
|---|---:|---:|---|
|GNVC v2 A800 1920×1080|153 ms/帧|1557 ms/帧|表7；模块细分 NR；batch/precision/传输边界 NR|
|GLVC A100 1920×1080|194 ms/帧|306 ms/帧|附录表3；各模块 NR|
|DCVC-RT A100 1080p FP16|125.2 fps|112.8 fps|含真实熵编码且与推理重叠；无 VAE；见 Appendix B.3/C.3|

DCVC-RT 表5：Encoder 1.4 ms/30.1 kMAC/pixel；Decoder 1.4/34.0；Feature extractor 2.4/53.0；Entropy model 2.4/31.5；Reconstruction 2.2/56.4。此处 Encoder/Decoder 指网络子模块，不是完整发送/接收端。B.3 另报告网络推理约7.8 ms、熵编码最高2.6 ms；存在重叠，不将其相加推算 fps。并行编码平均加速12%，解码9%。

分类：DiT GEMM/attention、VAE/codec convolution 常有较高计算强度，但小尺寸 depthwise、norm、concat 更受访存和调度影响；具体 roofline 需测。rANS 符号序列、hyper→main、空间第二组和跨时域参考引入依赖。多个熵子流可以并行，但增加 header、CDF/初始化成本，必须计入码率。

项目历史 JSON 已提供 analysis、hyper、D2H、context、index、rANS、synthesis、接收端 VAE 与颜色转换计时。绘图直接读取副本求5次均值，不把这些细项强行堆叠到完整 wall-clock：未观测的 Python/序列化开销保留为未分解部分。采样少且服务器有其他服务，不能推泛化性能。

Text Encoder、DiT、DRAM bytes、能耗：指定 codec 文献没有对应完整生成系统分解，NR。建议 CUDA events 量内核，perf_counter+同步量阶段与墙钟；分别报告 cold/warm、p50/p95、CPU 线程和拷贝；只在生产边界同步，避免人为破坏流水线。
