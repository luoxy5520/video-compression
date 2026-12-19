# 论文机制核对（E2.3）

来源为已有全文与官方代码快照，非根据示意图猜测配置。路径相对本地工作目录的 literature_survey/papers。GLVC 2510.09987_fulltext.txt；GNVC-VD 2512.05016_html.txt；DCVC 官方代码 dcvc_rt_video.py、dcvc_hem_video.py。

|论文|章节/公式/图|原文机制|当前实现|差距|本轮实现方案|
|---|---|---|---|---|---|
|GLVC|Fig.3，§3.2|Encoder/Decoder DC Blocks；全文文本没有足够的具体通道与完整算子参数|G1/G2 普通卷积与 GELU|不是 DC Block 复现|基础门禁后再引入深度卷积残差块；具体宽度标记“本文适配设计”|
|GLVC|Fig.3，§3.2|首 latent 独立卷积，后续拼接历史特征的 inter 卷积；主要网络共享|G1/G2 intra/inter 入口与合成入口切换，ga_shared/gs_shared 共享|简化结构，缺 DC Blocks|先隔离量化和分支影响，不将当前 G1 称完整 GLVC|
|GLVC|§3.2 Memory|缓存最终重建头之前的已解码特征；第二 latent 使用第一片特征初始化，从第三片开始拼接旧 memory 与已解码特征更新|G2 只有上一重建 latent，detach|无循环特征 memory|通过 Gate A 后实现带初始化 switch 的 adaptor，状态维度为本文适配设计|
|GLVC|§3.2 Memory|memory 参与熵编码与解码|G2 ctx_prior 同时用于概率参数和 synthesis|来源与递归形式不同|保留变换/熵模型分开的控制开关|
|GLVC|§3.2|L 为源语义 latent，y 为 codec 编码空间；hyperprior 提供辅助信息|源 [5,16,60,104]；y [1,32,30,52]；z [1,32,8,13]|当前框架是5片/17RGB帧协议|始终分别记录 L/y/z 的码量和重建误差|
|GLVC|§3.2 Advanced Designs|以参数 Gaussian 取代 factorized hyperprior，减轻低码率辅助成本；可学量化矩阵|当前 EB hyperprior 与固定量化|未复现|先报告真实 hyper 开销；门禁后再消融|
|GLVC|§3.3 Eq.5/6|latent MSE RD 训练，再仅微调 codec 的重建头；不把 tokenizer decoder 纳入其微调|E2.2 仅 latent RD|用户 Stage3 VAE-aware 与原文不同|明确标记 Stage3 为本文适配设计，不写成原文训练|
|GLVC|§5.1，Appendix A.1|Vimeo；重建头用自收集1M视频；QP0–31随机训练；单片逐步扩展至33 latent/129帧|D42，5 latent，固定lambda|数据量/序列/码率控制均不同|本轮是 Wan 生成 latent 机制适配；不宣称绝对性能复现；文中未独立列出的步数/LR不伪造|
|GNVC-VD|v2 §3.2，Appendix B|首片 ELIC 风格，后片 DCVC-RT 风格条件 codec，历史已重建特征|G2 简化 concat|无完整条件网络|条件变换与概率模型分别训练；不引入 DiT refinement|
|GNVC-VD|v2 §4.1|逐步扩展序列训练与后续像素/感知优化|当前仅5片 latent MSE|未完成 staged pixel 训练|Gate A 和时序收益成立后，再对冻结 Wan decoder 保留输入梯度|
|DCVC-RT|官方 Encoder/FeatureExtractor|DepthConvBlock，ctx 特征，量化参数控制|G1 普通卷积|不能直接移植 RGB pixel_unshuffle 接口|仅迁移算子思想；16通道 Wan latent 的配置为本文适配设计|
|DCVC-HEM|官方 DMC compress/decompress|hyper/temporal 融合后 dual spatial prior，分组因果解码|G2 只有 hyper+temporal|没有 spatial prior|只有时序模型收益成立才加入分组模型，严格统计所有超码流|

GNVC 会议 supplement 的本地文本为空，不能把该空文件当作证据；这里采用已经存在的 arXiv v2 全文附录，版本不混用。GLVC 文中提及 Wan tokenizer，但不因此假定其 checkpoint、归一化或统计分布与本项目一致。
