# 公平比较与 H.264 的实际证据

指定论文以 VTM/HM 为主要标准基线，其超低码率 perceptual BD-rate 不能换算成 H.264 等 PSNR 节省。GNVC v2 的 RGB、96 帧、低延时设置，与本项目17帧 BT.709 limited-range PSNR-Y 不同，不做跨论文统一曲线。

项目历史数据：18条开发视频，832×480、17帧、16fps，码流含 main+hyper+metadata，模型权重预共享；参考为完整生成输出。P3 中码率2000步，相对 Uniform 等质量平均节省17.35%；相对 H.264 字节比平均2.243、中位数0.986、9/18更小。均值对应平均节省 **−124.3%**（L4，由1−2.243），不是“节省1.4%”；中位数与均值不能互换。极端内容拖累均值，需要单列最差视频。

已有配置中 step=.025 相对 H.264 的0.489平均比只支持7/18，另11条超出重叠质量区间，不能当总体收益。P3 低码率平均比2.428、中位1.089、6/18更小；不能只展示有利点。原始 CSV 已复制到 papers/local_e2/。

等质量：逐视频取同指标 Pareto 支持段，质量方向统一，对 log(R) 插值，禁止外推；Saving_i=1−Rcodec_i/Rbase_i；给 n_support/n_total、均值、中位、方差、最差、胜率。BD-rate 需要完整重叠区间积分，不能把单点 Savings 命名 BD-rate。等码率同理对质量插值。

等质量延时：实际计时基线 QP 允许±0.5 dB，它是相近质量计时，不是严格等 PSNR 测量。生产协议应自适应补 QP，再给容差和残差。H.264 preset、threads、GOP、B帧、颜色转换、NVENC/x264 必须固定；补 H.265/VVC/AV1 需分别声明软件与硬件模式，不能把 VTM reference 慢编码当所有商业编码性能。

发送端 Tbase=Ttext+TDiT+TVAEdec+Tstdenc+Ttransfer；Tnew=Ttext+TDiT+Tcodec+Tent+Ttransfer。接收端另计；重叠用墙钟，不直接求和。传输时延 B/bandwidth 仅用于情景模型；若加入网络、排队和权重下载需实测。

本轮由原始逐视频CSV重新汇总，中码率2000步字节比样本方差5.325909，最差7.469701倍，优势9/18，无法匹配0/18；完整各方法统计见h264_distribution_summary.csv。此项为L4，不是新模型实测。
