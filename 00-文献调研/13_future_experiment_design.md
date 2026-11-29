# 可执行实验设计（不运行训练）

在当前 experiment_2 的 Markdown 内未检出 E3.1–E3.5；仍在新目录使用 proposal_E3 前缀，避免影响原实验。所有比较保存prompt/seed、源latent哈希、模型哈希、环境、码流和逐视频结果，按prompt/seed族隔离训练/验证/封存测试。先冻结检查点和判据，再开测试集。

## 优先一：proposal_E3.5 全链路与访存

A=DiT+VAE+x264（另加NVENC部署基线）；B=DiT+uniform；C=DiT+learned；D=预算优化DiT+learned，D待独立验证后引入。相同源、尺寸、fps、帧数、GOP和颜色范围；扫描QP及量化步，不对不重叠区间外推。至少独立多轮运行，预热后记录wall-clock p50/p95与方差，正式方案建议每配置30次并披露实际次数。训练/其他负载互斥，CPU线程固定。

发送端从GPU final latent至完整bytes；另量Prompt至bytes。接收端从bytes至同一种raw YUV输出；单列模型加载/网络。CUDA events记录kernel，CPU时钟记录rANS/封装，Nsight Systems看重叠，Nsight Compute看DRAM bytes；能耗积分用NVML功率采样并记录采样周期、CPU计量范围。峰值显存reset后量，RSS与预加载权重分开。接受条件：严格同质量支持集上两端和发送端分别画Pareto，不以发送端收益替代总体收益。

## 优先二：proposal_E3.3 可解码时间上下文

固定codec与符号，比较无历史、已解码历史、同容量零历史、轻量历史预测器；DiT特征仅发送端analysis或经蒸馏预测，若传side信息完整计费。消融context宽度、历史长度、重置周期；长视频与切镜头保留。记录main/hyper/side/header、context和rANS实际时间、状态bytes、内存流量、漂移。先固定符号排除失真变化，再训练条件变换检验完整RD。

停止准则：码率节省小于side开销，或context新增时间抵消收益，或接收端不可恢复同一CDF，均不进入系统排名。低熵与高重要性通过相关性和扰动实验分别验证。

## 优先三：E2扩展，固定码流out-loop head

从同一检查点出发，冻结encoder、hyper、概率网络与in-loop状态，只训练重建head；对照现有全codec像素微调，训练视频/步数/seed预算配平。采用MSE、L1+LPIPS两组，GAN作为后续，先不增加不稳定性。逐视频验证码流SHA256完全一致，报告PSNR-Y、RGB、LPIPS/DISTS、Ewarp、文字/运动失败例与decoder时间。该实验验证“率固定感知可调”，不宣称生成过程加速。

## proposal_E3.1 步数与压缩质量

5/10/15/20步两种处理：重设scheduler步数；沿20步轨迹截断（先将当前状态转换到可解码的clean prediction并记录方法）。固定完整20步RGB参考，分别量生成误差D(gen_k,gen20)、压缩误差D(decoded_k,gen_k)、总误差D(decoded_k,gen20)，不得混加PSNR。记录实际bits/codec/DiT/wall-clock，保留不支持的质量匹配情况。未执行，因此不绘制假定关系曲线。

## proposal_E3.2 latent敏感度

通道、时间片、空间block、Token、频带分别量化/替换；扰动量按latent方差归一化；固定噪声seed。测Δbits、ΔPSNR/LPIPS/Ewarp、可能删减的算子与真正kernel时间；剪latent不自动减少已经完成的DiT计算。将重要性与条件熵、运动和梯度做相关及反例分析。

## proposal_E3.4 码率感知预算

目标码率×缓存阈值×步数先离线网格，建立实测Pareto；在独立验证集选择策略，封存测试只运行一次最终策略。与相同平均预算的统一策略比较，不只与满预算比较。仅当预测器成本与不规则调度后仍获益，才研究硬件重要性估计与片上缓存。

统一记录字段：run/video/config/model/seed/scheduler/steps/precision；input哈希；main/hyper/side/header/weight bytes；all quality；encoder/decoder/Prompt时间；拷贝与峰值显存；DRAM/energy；support/exclusion_reason。
