# 与现有 E2 对接

已读 experiment_2/literature_mapping.md、training_diagnosis/scientific_summary/REPORT_zh.md、真实部署 JSON 与原始比较 CSV。现有报告存在未提交修改，本轮未改动或提交它；只读复制相关证据。

E2当前不是完整GNVC/GLVC复现：没有VideoDiT adapter，也没有GLVC完整recurrent memory和统一I/P结构。此前GLVC“Training Strategy未核实”的限制已由本轮PDF阅读补齐，但不能追认既有实现已按其复现。

E2.1a：对账 Rmain/Rhyper 与实际bit数、有限 likelihood、loss单位与梯度。E2.1b：主/aux参数集合互斥且并集完整，恢复optimizer/scheduler/RNG。E2.1c：update整数CDF、独立进程解码、含头部字节。E2.1d：先latent RD再像素目标，但当前冻结VAE可传输入梯度，不能用no_grad包住整段。E2.1e：新增GLVC对照，仅微调out-loop reconstruction head，保持编码器、量化符号和in-loop feature固定，检验完全同码流下感知变化。

E2.2优先：固定符号对照TP0/TP2/同容量零历史TP2Z；再做两阶段空间先验。固定符号能隔离概率建模收益，不把重建改善混入。当前历史结果时间先验约4.27%/4.56%的收益只适用于对应D42对照，不能与D16的5.00%混用。

应先分析H.264明显不利视频的main/hyper/header占比、内容复杂度、latent边界及颜色空间。不要只扩大训练步数。冻结模型和评价协议后用未参与选择的数据，再讨论是否继续扩大训练预算。
