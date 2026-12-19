# 续跑机制对齐与适配定义

来源沿用 reports/paper_sources 中的 GLVC 2510.09987 全文、GNVC-VD v2 §3.2/3.4/4.1/Appendix B，以及 DCVC 官方代码快照；不将本文通道数或训练预算写成论文配置。

|机制|原文依据|本轮实现|明确差异|
|---|---|---|---|
|统一 Intra/Inter|GLVC §3.2/Fig.3，主要权重共享、少量切换卷积|共享 I3 ga/gs 及新增 DC；第一片/后续片选择独立的零初始化残差1×1入口|Switch在编码y和合成特征入口，属于本文适配位置，不宣称逐层复刻|
|DC Block|GLVC图及DCVC-RT深度卷积模块|3×3 depthwise → 1×1扩展32→64 → GELU → 1×1回32，加残差；最后层零初始化保证迁移初始函数不变|宽度、非线性及零初始化为本文适配设计|
|语义latent与编码latent|GLVC源L和编码y不同|Wan L为16×60×104；y为32×30×52；完整5片对应17帧RGB|不是将latent时间长度当视频帧数|
|真正的Recurrent Memory|GLVC缓存重建头前已解码特征；第二片由第一片初始化、第三片起拼接旧Memory与新特征|f_t为DC合成后、ReconHead=I3 gs之前的32通道特征；M_1=A_first(f_1)，M_t=f_t+A([M_(t-1),f_t])；Context_t=DC(M_(t-1))|A为64→32 PW/GELU/DC/PW卷积适配器；残差公式及32通道为本文适配，不虚构论文未公布公式|
|因果性|Memory与Temporal Prior只依赖已解码历史|R3用上一片已解码f；M2用两片f；M4用递归M；每视频重置|旧EMA不是神经Memory；当前整数y是编码空间，不是原始Wan L|
|整数概率接口|真实CDF与熵编解码|均值使用整数化STE，CDF索引由已解码历史与传输hyper确定；固定变换阶段y整数及重建完全不变|整数均值用于隔离概率收益，是本文适配；不冒充GLVC原版量化矩阵|
|Hyperprior|GLVC强调低率下辅助成本，DCVC融合hyper/temporal|R4保留32通道EB hyper；R5采用8通道hyper；报告main+hyper+metadata|参数化Gaussian hyper替代EB尚未声称复刻|
|Spatial Prior|DCVC-HEM分组因果解码|棋盘anchor先解码；3×3网络只读取已解码anchor预测non-anchor，两组真实rANS|两组棋盘适配，不是逐像素串行，也不宣称与HEM全部通道分组完全一致|
|条件变换|GNVC-VD/RT在编码、解码及概率模型注入历史|U4/M5在编码y和解码feature中分别加入Context投影|采用加法投影；位置与通道属本文适配；与纯概率U3分开训练|
|分阶段训练|GLVC latent RD→重建头；GNVC latent→pixel/perceptual|A冻结ga/gs仅训练概率；B联合RD；后续F保留冻结原生VAE输入梯度|VAE-aware像素训练为用户要求的适配，不写成GLVC原文冻结策略|
|RD操作点|论文可变率控制|补充显式量化步长q，符号round(y/q)，解码先乘q，概率均值/尺度按q换算|不是论文学习量化矩阵，所有点必须实测码流，不外推|

Memory更新后逐片detach会截断适配器到后续概率loss的梯度；这是受控训练消融，不将该短训结果当作神经Memory无效的证据。BPTT2与完整5片采用相同初始R3权重及预算，再依真实开发码量选择长训练候选。补充相同继续训练预算的R3控制，避免将预算收益归因于Memory。

编码端和独立解码端审计主/超整数符号、CDF索引/表及Memory；仅对IEEE正负零做规范化，不给非零状态差异额外容差。编码路径不调用Wan VAE Decoder。
