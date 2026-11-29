# 逐篇阅读卡与 Q1–Q8

阅读层级：A=指定材料方法/训练/附录/代码针对性精读；B=原文机制及实验针对性筛读；C=基础/方法背景。不是每篇均完成全部原始表格的穷尽提取。所有性能未本轮复现。NR 为本轮未获取；所有版本和作者以 literature_matrix.csv 和源快照为准。

## A1 CompressAI 官方教程与 v1.2.8

这是一组软件资料，作者机构 InterDigital，不冒充论文。流水线：float x→analysis y→hyper z→ẑ bytes→hyper synthesis μ/σ→ŷ bytes→synthesis xhat。主变换和概率模型需训练；量化/CDF/rANS 本身不按神经参数训练。输入图片接口 [B,3,H,W] 仅是示例，E2应替换为 [B,Cz,Tz,Hz,Wz] 或逐时间片接口。

Q1：可微训练目标与真实离散码流存在实现鸿沟，软件提供标准路径而非视频加速结论。
Q2：教程没有可迁移的视频RD/fps；NR。不要将教程示例 batch16、lr1e-4当E2最优训练配置。
Q3：教程无模块测时；源码主循环/aux反传不等于运行时间数据。
Q4：开源基础库；不据此认定用户产品部署。
Q5：训练 R+λD，失真依赖定义；默认图像MSE常含255²缩放，latent训练需重新定单位。
Q6：train()/eval()量化分支与数值精度分开；FP16不能自动改变entropy CDF。
Q7：没有公平H264对照，NR。
Q8：可复用熵模型和编码接口；不自动优化DiT。E2.1a–c的最低要求是参数集合核对、CDF update、真实bitstream roundtrip。代码定位：compressai_train.py:74–107；compressai_entropy.py内 EntropyBottleneck/GaussianConditional 的 forward/update/compress/decompress。

## A2 GNVC-VD

Qi Mao, Hao Cheng, Tinghan Yang, Libiao Jin, Siwei Ma；2025预印本，CVPR2026发表。采用 arXiv 2512.05016v2 的 §3.2/3.4/4.1、Appendix B/C；会议supp的 B/C/D 与之不同。主文版本变化必须保持来源一致。

完整数据流：RGB V[B,3,1+T,H,W]→Wan 3D VAE encoder→l[B,Cz,1+T/4,H/8,W/8]→首latent ELIC式独立编码/其余latent DCVC-RT式条件编码→浮点y→主/超量化符号→entropy bytes；接收端bytes→ẑ→hyper+历史context μσ→ŷ→codec合成latent和feature f→部分加噪→冻结VideoDiT+训练adapter的5步refinement→冻结VAE decoder→RGB。具体hidden通道宽度不从示意图猜测。

训练：Stage I 同训codec与adapter，R+λr latent MSE+CFM；Vimeo90k 5帧、256²、batch8、lr1e-4、40k；扩展9/13帧分别30k，lr1e-4。Stage II加pixel MSE/LPIPS和latent约束，100k、batch2、lr5e-5→1e-5、λr∈{.05,.1,.25,.5}；tN=.7、L=5、2×A800。冻结骨干不代表禁止输入梯度。依据v2 §4.1；不是E2建议原样照搬的预算。

Q1：framewise image-prior感知codec有闪烁；引入视频先验做联合时空重建，重点是解码感知质量。
Q2：v2表3相对VVC的LPIPS BD-rate：HEVC-B −89.4%、MCL-JCV −90.8%、UVG −86.5%；不能写成H264节省。表内DISTS与正文对GLC收益存在不同锚点/口径，保留表值不混合。
Q3：表7 A800 1080p153/1557ms每帧；模块时间NR。表6 VAE126.9M、codec53.1M、DiT2154.5M，参数不能推导时间占比；编码/解码边界传输和precision NR。
Q4：学术codec，未核实商业部署。
Q5：LPIPS/DISTS更好并不说明像素PSNR最好；表2 Ewarp GNVC66.6比GLC86.5低，但传统HEVC23.3更低，需防止模糊导致低warp误差。
Q6：可变化λ与refinement，但本轮没有统一精度损失→实际加速曲线，NR。
Q7：H264公平等质量对照NR。
Q8：可迁移上下文codec和分阶段损失；直接从DiT final latent可删原始VAE encoder，但原论文没有验证生成端少算。视频refinement会增加接收端成本，不应默认加入当前E2。未检索到可核验作者完整源码，不能宣称代码复现；Appendix B架构由RT/ELIC/HEM对应官方实现辅助检查。

## A3 GLVC

Zongyu Guo, Zhaoyang Jia, Jiahao Li, Xiaoyi Zhang, Bin Li, Yan Lu；2510.09987v1，2025-10-11，源PDF页眉Preprint。OpenReview受挑战页拦截，arXiv18页PDF成功提取。

数据流：V→冻结Wan continuous tokenizer encoder→l→共享I/P变换（首latent切换intra conv，后续concat历史）→y/超prior→符号与码流；解码y→in-loop feature→memory adaptor循环更新+out-loop reconstruction head→latent→tokenizer decoder→RGB。memory从已解码feature更新；第一次L2直接用首latent feature，L3起融合旧memory。float输入与离散symbols要区分。

训练§3.3 p6：先 λrate R+latent MSE；第二阶段只解冻codec内Recon Head，其他包括tokenizer冻结，使用L1/perceptual/adversarial目标。其式(6)表述混有像素X和latent L参数，严格保持原符号，不臆造作者实现。作者明确不微调tokenizer decoder。§5.1：Vimeo训练codec，自收集1M clips微调head，QP[0,31]，从1→129帧对应1→33latent，RGB评价前96帧；详细优化器设置引用RT，不能把引用等同已核对逐项配置。

Q1：逐帧感知训练易闪烁，将RD放在连续latent，感知恢复留给生成tokenizer及out-loop head。
Q2：附录表4 DISTS相对VTM为UVG −92.4%、MCL −91.1%、HEVC-B −91.0%；LPIPS分别−88.8/−90.2/−89.3%。不是H264指标。
Q3：附录A.5表3，A100 1080p194/306ms、1080×720为70/112ms、640×480为29/45ms。模块breakdown NR；不能与A800 GNVC直接算加速。
Q4：工业研究，不是已部署产品证据。
Q5：附录图11/12 PSNR/MS-SSIM曲线；本轮未数字化，不编造单点。主观接近“半码率”不能替代每视频等PSNR插值。
Q6：QP调节与depth tradeoff，没有统一数值精度实验提取，NR。
Q7：主要HM/VTM/ECM，对H264真实节省NR。
Q8：非常适合E2新增“固定in-loop与码流，仅调head”对照；memory可迁移但需重新训练。作者完整源码未获得，不用RT官方代码冒称GLVC实现核对完成。

## A4 DCVC-RT

Zhaoyang Jia, Bin Li, Jiahao Li, Wenxuan Xie, Linfeng Qi, Houqiang Li, Yan Lu；CVPR2025，arXiv2502.20762v2，2025-03-18。

数据流：像素x与DPB已解码feature→feature adaptor→FeatureExtractor→context；x/context→Encoder→y；y→hyper encoder→z整数；hyper decoder+temporal prior→common params；两轮masked量化/概率估计→ŷ；rANS输出z/y码流；局部Decoder更新DPB feature，发送端可跳RGB ReconGeneration。接收端先z熵解码与FeatureExtractor part1并行，得到params解y第一组，FeatureExtractor part2与后一组解码重叠→Decoder→ReconGeneration→RGB。DPB以及QP是因果状态，bytes不是网络forward的浮点输出。

Q1：核心瓶颈为operational overhead：小算子、调用、tensor I/O，而非单看MAC；移除显式motion并使用单低分辨率路径。
Q2：A100 FP16 1080p125.2/112.8fps，YUV420六集平均相对VTM −21% BD-rate；RGB同设置平均−14%。不能混色域。
Q3：Appendix C.3表5完整五模块见06；B.3并行编码+12%、解码+9%。网络推理7.8ms与熵编码最高2.6ms重叠，不相加推fps。
Q4：官方开源研究codec；代码支持不等同规模客户部署。
Q5：MSE质量路线，不能用其PSNR优势保证感知质量超越GNVC。
Q6：INT16确保跨设备一致，YUV420平均相对VTM −18.3%；GPU上慢于FP16，§5.4指出A100 FP16四倍以上快。不是INT8加速证据。
Q7：主要VTM/ECM/x265而非本任务x264完整生成链路，不能转写H264节省。
Q8：最值得迁移的是删发送端reconstruction、拆分context和熵编码并发、模块bank与确定性路径。RGB pixel_unshuffle与Wan latent输入分辨率不同，需要新head和训练。

代码：官方本轮快照 DMC.compress/decompress 确认torch.cuda.Event与独立stream，compress结尾add_ref_frame(feature,None)；decompress调用get_recon_and_feature并add_ref_frame(feature,xhat)。两阶段prior在common_model.py；rANS入口在entropy_models.py。没有编译或实测。

## A5 DCVC-HEM

Jiahao Li, Bin Li, Yan Lu；Hybrid Spatial-Temporal Entropy Modelling for Neural Video Compression；ACM MM2022，2207.05894v1。

流程：像素和历史参考→motion estimation/运动latent编码→运动重建补偿→多尺度context→conditional analysis→主y+hyper z→历史latent prior+hyper+dual spatial prior→自适应QS/μσ→符号码流；接收端依次还原运动/context、z、第一空间组、第二组，再合成像素并缓存历史。此处保留运动模块，与RT不同。训练所有codec分支；测试硬量化和真实entropy coding，历史必须使用重建值。

Q1：图像现成熵模型未充分利用视频latent相关性；目标主要减少bits。
Q2：摘要UVG对最高压缩配置VTM节省18.2%；不移作RGB/H264/完整生成系统收益。
Q3：本轮没有可靠完整模块毫秒表，NR；dual prior减少串行轮数仅为机制，不是本机测时。
Q4：工业开源研究。
Q5：RD和adaptive quantization设计；未提取统一LPIPS/DISTS对照，NR。
Q6：QS矩阵支持单模型码率调节，不能从较少bits推出更少计算。
Q7：H264公平对照NR。
Q8：可先只移latent prior到E2固定符号实验，再移dual spatial prior；不必同时引入motion。官方dcvc_hem_video.py核查motion_compensation、compress、decompress；完整概率公共实现未逐行审计，明确不宣称全仓复现。

## B 机制筛读记录

|工作|Q1–Q2动机/收益重点|Q3–Q4时间/部署|Q5–Q7质量与比较边界|Q8与E2关系|
|---|---|---|---|---|
|GLC-Video 2505.16177|生成空间编码与code-prediction训练监督|编码解码部分需进一步固定统一版本；无商业部署证据|对PLVC的DISTS收益不等同H264PSNR|离散空间与Wan连续latent需适配|
|GVC-RT 2608.04891|训练期LFQ对齐，推理跳重型tokenizer|表1/正文RTX4090 123.1/55.1fps；结论写RTX3090有不一致|表2深head LPIPS BD-rate−13.4%、PSNR−18%，解码55→44.1fps|支持重建端简化，但不是现成Wan codec|
|ADE-GVC 2611.13620|误差相关的adaptive denoising entry|接收端diffusion；完整生成链路NR；无部署|大幅感知收益以GLC为基线，不是H264|与后续少步预算存在邻近工作，需区分发送/接收端|
|GenRA 2611.08099|最新表示适配，标题随版本变化|精读深度有限，未提取硬件数值|不能沿用旧标题摘要中的比率|作为更新跟踪，不能据检索空白认定首创|
|TeaCache 2411.19108|用timestep embedding代理变化决定缓存|只代表生成加速，压缩/接收端NR|VBench非压缩RD；不转写PSNR损失|缓存阈值可作rate-aware自变量|
|FasterCache 2410.19355|attention动态复用与CFG冗余|原文单A100配置；没有真实压缩码流|生成质量指标不可与codec指标混合|需以完整生成输出为共同参考测码流|
|MobileNVC 2310.01258|移动NPU/GPU/warp协同|真机解码与编码能力区分；不是客户部署证据|大比例收益对特定神经基线|GPU多流熵编码与硬件原生warp选择有价值|
|NVCA 2312.10716|稀疏CNN-Transformer与layer chaining|28nm综合/cycle模拟，非量产芯片实测|异平台最大倍数不能直接推本系统|状态复用和反卷积映射可参考|
|ORBIS 2605.22015|前步输出引导token matching，DATM流水|硬件评估结果需保持评估范围；无codec计时|A100对照不含真实bits质量|重要性估计与调度开销必须计入|
|DSTAR 2607.15846|时空稀疏/混合精度的协同硬件|图像/DiT工作负载，非Wan完整压缩|不给跨论文加速排行|可参考稀疏delta执行，不等同码率目标|
|DiSC 2605.25798|hash分发、cached token、sparse attention|DiT/PixArt评估，不等同视频生产吞吐|不同分辨率区间不能压缩为单点|动态索引及稀疏负载均衡可迁移|

这些B级工作未报告或本轮未提取的bitrate/PSNR/能耗/传输一律NR，不以一段摘要代替完整八问题精读。各自完整作者、年份、原文、访问结果见数据库。

## C 基础文献

Scale hyperprior 1802.01436：侧信息改善主符号分布，增加hyper bits；联合自回归1809.02736：更准确概率与串行代价；ELIC2203.10886：空间通道分组与快慢折衷；DCVC2109.15047：conditional coding替代简单残差；DiT2212.09748：latent patch transformer；Wan2503.20314：因果视频VAE与生成接口。它们用于定义机制，不提供“已有final latent→完整传输系统”的直接性能证据。科学技能2609.00065仅说明工具方法来源，不是codec文献计数。
