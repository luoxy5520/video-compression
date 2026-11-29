# 成熟机制与迁移优先级

|机制|作用|迁移成本|关键限制|
|---|---|---|---|
|CompressAI entropy bottleneck|学习 hyper 分布与整数 CDF|低|辅助优化参数不能漏；update 后测真实码流|
|GaussianConditional|条件 μ/σ 分布|低|符号、均值、量化 step 必须同单位|
|HEM latent temporal prior|用历史 ŷ 降低条件熵|中|历史必须为解码重建；码率收益不保证延时收益|
|HEM dual spatial prior|两轮空间分组替代逐位置串行|中|第二组依赖第一组；不能全帧任意并行|
|RT implicit temporal model|删显式运动估计与运动补偿|中|latent 上需重新训练，不能直接用 RGB 权重|
|RT single low resolution|减少高分辨率物化和调用|中|Wan 输入本已降采样，不能再次无条件套用 1/8|
|GLVC recurrent memory|多历史上下文|中高|增加状态流量、重置和误差传播|
|GLVC out-loop head|固定码流后改善感知|低至中|不可把微调后输出偷偷反馈为不同 loop 状态|

CompressAI 教程不是一篇视频压缩论文，没有自带视频吞吐率。其训练脚本 v1.2.8 使用 net_aux_optimizer，主优化器处理率失真，辅助优化器处理 EntropyBottleneck quantiles 对应辅助目标。训练加噪/STE 等近似与测试硬量化不同；训练完成 update CDF，再 compress/decompress 验证。辅助 loss 不等于另一个失真 λ。

在 [train.py](papers/compressai_train.py) 的 configure_optimizers、train_one_epoch 中核查了优化器和反传；[entropy_models.py](papers/compressai_entropy.py) 核查 update、compress、decompress。DCVC-RT 官方快照核查 FeatureExtractor.forward_part1/part2、DMC.compress/decompress、compress_prior_2x/decompress_prior_2x、GaussianEncoder.build_indexes_encoder/decoder、EntropyCoder.flush/get_encoded_stream。HEM DMC 包含 motion_compensation，不能把 HEM 的运动流水线错误归为 RT 已删除运动后的实现。

快照来自官方 main，不能当固定提交；由 SHA256 清单固定本轮读取的内容。未编译这些代码，未产生新的 L2 性能数据。
