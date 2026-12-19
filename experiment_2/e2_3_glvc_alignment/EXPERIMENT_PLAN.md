# E2.3：GLVC-aligned Unified Recurrent Latent Video Codec

## 1. 实验背景与总体目标

在现有 video-compression 项目的 Experiment 2 和 E2.2 基础上，继续完成 E2.3，不重新创建一套脱离已有实验的独立工程。

当前核心研究任务：

利用 Wan DiT 最终生成的 latent，直接生成自定义压缩码流，避免编码端将完整 latent 解码成 RGB/YUV 后再进行传统视频编码。

本轮以 GLVC 为核心参考，结合 GNVC-VD、DCVC-RT、DCVC-HEM，完成一个具有统一 Intra/Inter 编码、循环时序记忆、条件变换、混合熵模型及真实码流编解码能力的 Latent Video Codec。

本轮不以增加模型复杂度为目的，而是首先实现以下可验证收益：

- 恢复或超过原始 I3 的率失真性能。
- 验证共享 Intra/Inter Codec 的有效性。
- 验证 Recurrent Memory 相对于单切片历史参考的收益。
- 验证时序上下文是否能够在相同质量下减少真实码流大小。
- 建立稳定、具有足够覆盖范围的 RD 曲线。
- 提高重建视频的像素质量、感知质量和时间一致性。
- 为后续体系结构加速提供算子延时、访存和状态张量统计。

所有实验必须执行真实熵编码、码流落盘以及独立进程解码，不接受仅使用 likelihood 估计码率作为最终实验结果。

## 2. 实验前准备：历史代码与文献核对

首先检查 113Server 上现有实验代码、文档、训练权重、原始数据及实验记录。

重点读取：

- Experiment 2 原始 I0/I1/I2/I3 实验。
- E2.1a–E2.1e 训练诊断。
- TP2 时序先验的具体实现。
- E2.2 Unified Intra/Inter + Closed-loop Temporal Prior。
- G0/G1/G2 网络结构、Loss、训练代码及熵编码实现。
- 历史 H.264 多 QP 基线。
- GLVC 原文 2510.09987_fulltext.txt。
- GNVC-VD 原文及 Appendix B。
- DCVC-RT 官方实现。
- DCVC-HEM 论文及官方实现。

核对 GLVC 的以下内容：

1. DC Block 的具体算子、输入输出通道和残差连接。
2. Intra-Inter Switch 的位置及具体实现。
3. Encoder/Decoder 中哪些权重在 Intra/Inter 之间共享。
4. Recurrent Memory 的初始化、更新公式和状态维度。
5. Memory Adaptor 的输入输出。
6. Temporal Context 在条件变换和概率估计中的作用。
7. Main latent、Hyper latent 与重建 latent 的区别。
8. Latent Codec 和视频重建模块的分阶段训练策略。
9. 训练数据集、序列长度、训练步数、学习率、Loss 权重和冻结策略。

输出 `paper_alignment.md`，逐项记录：

| 论文 | 章节/公式/图 | 原文机制 | 当前实现 | 差距 | 本轮实现方案 |
|---|---|---|---|---|---|

如果论文没有公开具体实现细节，必须标注为“本文适配设计”，不得伪造论文配置。

注意：GLVC 的原始 tokenizer 与当前 Wan 3D VAE 不一定具有相同 latent 分布和时间结构，因此不能机械复制通道数、lambda 和训练配置。

## 3. E2.3a：基础 Codec 退化与 RD 失控诊断

### 3.1 实验目的

解释以下现象：

- G0_lambda16：21,960 Bytes，21.013 dB。
- G1_lambda16：59,268 Bytes，19.924 dB。
- G2_lambda16：63,603 Bytes，20.759 dB。
- G2_lambda128：63,431 Bytes，20.930 dB。

其中，G1 在不具有有效时序信息时已经明显退化，G2 在不同 lambda 下也没有产生正常的码率变化。

不能直接通过增加 Memory 模块解决这些问题。

### 3.2 基础结构与量化方式消融

| 配置 | 结构 | 量化训练 |
|---|---|---|
| A0 | 原始 I3 | 原始 additive noise |
| A1 | 原始 I3 | STE |
| A2 | 原始 I3 | Noise 预训练 + STE 微调 |
| A3 | G1 | additive noise |
| A4 | G1 | STE |
| A5 | G1 | Noise 预训练 + STE 微调 |
| A6 | G1，移除无效上下文支路 | 最优量化策略 |

所有配置采用一致的数据集、训练 batch、采样策略及评价方法，推理统一采用真实硬量化。

分别进行随机初始化的公平对照，以及从 I3 权重迁移的实用训练对照。不能混合解释两类实验结果。

### 3.3 Loss 与梯度诊断

当前目标函数：

`Loss = R_main + R_hyper + lambda_z * D_latent`

重点检查：

- Rate 是否统一为 bits per source latent element。
- Main、hyper 的分母是否相同。
- Loss 是否在时间切片上重复求和或重复平均。
- Latent MSE 是否在相同归一化空间计算。
- Latent 尺度、标准差和异常值。
- STE 梯度是否正常传递。
- Entropy bottleneck quantiles 是否更新。
- Main optimizer 与 auxiliary optimizer 是否互斥。
- Gaussian scale 是否出现塌缩或大范围饱和。
- 训练估计 bits 与实际编码 bits 的差距。
- Rate Loss 和 Distortion Loss 对共享参数产生的梯度大小。

记录每个模块的参数更新幅度、梯度范数及每项 Loss 的有效贡献。

### 3.4 码率控制诊断

先进行短训练筛选，建议 lambda 候选：

`1, 4, 16, 64, 128, 256, 512`

根据实际 Loss 尺度允许调整范围，不要求机械执行全部配置。

建议训练预算：

- Smoke test：100 steps。
- 初步筛选：2,000 steps。
- 中期训练：10,000 steps。
- 收敛验证：50,000 steps，必要时增加至 100,000 steps。
- 保存 2k、5k、10k、20k、50k 等 checkpoint。

Adam 学习率对照：

`1e-3, 3e-4, 1e-4`

优先进行小规模学习率筛选，再进行长训练，禁止对所有变量做无意义的笛卡尔积搜索。

### 3.5 Gate A

进入正式时序模型训练前，应满足：

- 至少获得四个具有有效区分度的 RD 操作点。
- lambda 变化能够产生合理的整体率失真变化趋势。
- 真实码流可以稳定独立解码。
- 基础共享 Codec 的 RD 性能接近或超过 I3。
- 明确判断 G1 退化主要来自量化、模型结构、概率模型还是训练预算。

如果基础 Codec 仍然严重退化，优先继续诊断，不盲目进入复杂 Memory 设计。

## 4. E2.3b：GLVC Unified Intra/Inter Codec

### 4.1 模型设计

以 GLVC 原文为参考，实现：

- Shared Encoder DC Blocks。
- Shared Decoder DC Blocks。
- Intra-Inter Switch。
- 统一中间编码潜空间。
- 统一量化与熵编码接口。
- 可扩展的 Memory Adaptor。

第一切片 L1 使用 Intra Switch。

后续切片 Lt 使用 Inter Switch。

除论文明确要求区分的模块外，Intra 和 Inter 应共享主要编码和解码网络参数。

共享 Encoder 输出的编码 latent y_t 必须与 Wan 原始 latent L_t 明确区分。

### 4.2 结构消融

| 配置 | Intra/Inter 设计 |
|---|---|
| B0 | 原始 I3，逐切片独立编码 |
| B1 | Intra/Inter 两套独立网络 |
| B2 | 共享 DC Blocks + 不区分入口 |
| B3 | 共享 DC Blocks + Intra-Inter Switch |

B1 与 B3 需要同时报告同宽度比较和尽可能匹配总参数量的比较。

本阶段固定历史信息使用方式，不将 Recurrent Memory 的收益混入共享结构收益。

报告：

- 参数量与模型大小。
- 实际码流大小。
- Latent MSE。
- PSNR-Y、PSNR-RGB。
- 编解码延时。
- 每个切片的比特数与重建误差。

分析共享权重是否导致 Intra/Inter 梯度冲突及首片质量退化。

## 5. E2.3c：GLVC Recurrent Memory

### 5.1 实现时序状态

当前模型只能使用有限历史信息。新增一个可循环更新的时序状态 M_t。

第 t 个切片处理流程：

```text
Context_t = ContextExtractor(M_{t-1})

y_t = SharedEncoder(L_t, Context_t)

y_hat_t = Quantize(y_t)

L_hat_t = SharedDecoder(y_hat_t, Context_t)

M_t = MemoryAdaptor(M_{t-1}, L_hat_t)
```

上述为机制示意，具体更新方式优先参考 GLVC 原文。如果原文使用额外的已解码特征，则按照其机制实现并记录适配差异。

Memory 必须由编码端和解码端均可获得的已重建信息生成。

不得使用当前未解码的真实 latent 或未来切片构造历史状态。

每条新视频开始时必须重置 Memory，禁止跨独立视频泄漏状态。

### 5.2 消融实验

| 配置 | 时序状态 |
|---|---|
| C0 | 无历史信息 |
| C1 | 仅上一重建 latent |
| C2 | 最近两个重建 latent |
| C3 | GLVC-style Recurrent Memory |
| C4 | Recurrent Memory + 门控更新，扩展设计 |

C4 为可选实验，不属于必须复刻的 GLVC 模块。

尽可能匹配各配置的通道宽度与参数预算。

### 5.3 时序梯度训练

对 C3 比较：

- 每个切片更新后 detach。
- Truncated BPTT，窗口为 2 或 3 个切片。
- 完整 5 切片 BPTT。

注意 BPTT 是训练策略的变化，不改变独立码流解码时的因果约束。

检查后续切片的 Loss 能否有效指导 Memory 学习提取长期历史信息。

显存不足时使用 gradient accumulation、checkpointing 或缩短训练序列，不得静默改变比较协议。

### 5.4 Memory 有效性验证

训练完成后，固定同一个模型，执行以下诊断：

- 正常历史 Memory。
- Memory 清零。
- 历史状态打乱。
- 使用过期 Memory。
- 缩短历史长度。
- 周期性 Memory Reset。

不合法的历史状态应仅用于受控消融，编码端和解码端必须采用一致的干预方式。

分别报告各切片的 main bits、hyper bits、Latent MSE、像素质量。

额外检查：

- 第一个切片与后续切片的码量差异。
- 误差是否随时间累积。
- 快速运动、遮挡、场景切换对 Memory 的影响。
- Memory 更新前后的特征相似性。
- Memory 的状态大小和访问量。

## 6. E2.3d：Temporal Context 与条件变换编码

参考 GNVC-VD Section 3.2、Appendix B，以及 DCVC-RT 的上下文建模实现。

不要只把历史 latent concat 到编码器输入，而应分别验证时序信息作用于哪些模块最有效。

### 6.1 消融配置

| 配置 | Temporal Context 使用位置 |
|---|---|
| D0 | 不使用时序上下文 |
| D1 | 仅熵概率模型 |
| D2 | 仅 Encoder/Decoder 条件变换 |
| D3 | 条件变换 + 熵概率模型 |
| D4 | D3 + Recurrent Memory |

D1 与 D2 必须分别训练，尽可能匹配网络容量和训练预算。

D1 额外增加固定符号实验，用于隔离纯概率建模收益。

### 6.2 固定符号概率建模实验

固定同一编码器、同一组量化符号 y_hat，不改变其重建结果。

对相同符号分别训练或拟合：

- 无历史概率模型。
- 上一切片 Temporal Prior。
- Recurrent Memory Prior。
- Hyperprior + Temporal Prior。

使用每个模型真实生成的整数 CDF 对相同符号实施熵编码。

比较：

- Cross Entropy。
- Estimated bits。
- Actual main bytes。
- Actual hyper bytes。
- Total bytes。
- 解码后的量化符号一致性。

本实验用于回答：

历史状态是否真的让当前符号的概率分布更容易预测，从而减少编码比特数？

若固定符号下没有收益，需要优先检查概率模型及上下文质量，而不是继续增加变换编码模块。

## 7. E2.3e：DCVC-HEM 时空混合熵模型

在 E2.3c/d 获得有效时序收益后，进一步实现 Hybrid Entropy Model。

对当前量化符号的概率估计，融合三个来源：

```text
Hyperprior: 当前切片的辅助概率信息
Temporal Prior: 历史重建切片或 Memory
Spatial Prior: 当前切片中已经解码的符号

EntropyParameters = Fusion(
    HyperContext,
    TemporalContext,
    SpatialContext
)
```

通过预测概率分布的 mean、scale 等参数生成可用于真实熵编码的 CDF。

### 7.1 消融配置

| 配置 | 概率模型 |
|---|---|
| H0 | Factorized Prior |
| H1 | Hyperprior |
| H2 | Temporal Prior |
| H3 | Hyperprior + Temporal Prior |
| H4 | Hyperprior + Spatial Prior |
| H5 | Hyperprior + Temporal + Spatial Prior |

Spatial Prior 优先采用可并行解码的分组方式，参考 DCVC-HEM 原文。暂不采用完全逐像素串行自回归。

重点优化 Hyperprior：

- Hyper latent 通道数量。
- Hyper latent 空间分辨率。
- Main/Hyper 总码率权衡。
- 时序上下文能否替代部分 Hyperprior 信息。

当前 G2 的 hyper bytes 远高于 G0，因此必须判断 hyper 传输成本是否物有所值。

报告每种模型的真实总码流，不允许仅通过 main bytes 减少宣称优化成功。

## 8. E2.3f：对齐 GLVC/GNVC-VD 分阶段训练

在基础 Codec 与时序模型通过机制验证后，执行完整分阶段训练。

### Stage 1：Latent Codec 预训练

冻结 Wan VAE 和 Wan DiT。

只训练：

- Shared Encoder。
- Shared Decoder。
- Intra-Inter Switch。
- Hyperprior。
- 基础熵概率模型。

Loss：

`Loss = R + lambda_z * MSE(L, L_hat)`

优先确定有效量化训练策略与稳定 RD 区间。

### Stage 2：时序 Codec 训练

加载 Stage 1 最优 checkpoint，增加：

- Temporal Context。
- Memory Adaptor。
- Recurrent Memory。
- Temporal Entropy Prior。

比较冻结基础 Codec 与联合训练两种策略。随后允许全部 Codec 模块以较低学习率联合微调。

确保训练历史状态始终来自重建 latent。

比较从 Stage 1 迁移训练和随机初始化完整训练的效果。

### Stage 3：VAE-aware 像素域优化

保留冻结的 Wan VAE Decoder，但允许梯度通过其计算图传回 Codec。

编码端推理不调用 Wan VAE Decoder。

训练时：

```text
Original latent -> Frozen VAE Decoder -> Reference RGB

Compressed latent -> Frozen VAE Decoder -> Reconstructed RGB
```

Loss：

`Loss = R + lambda_z * D_latent + lambda_p * D_pixel`

对照：

- F0：仅 Latent MSE。
- F1：Latent MSE + Pixel MSE。
- F2：Latent MSE + Pixel MSE + LPIPS。
- F3：F2 + Temporal Consistency Loss。

Temporal Loss 应比较原始视频与重建视频的时间变化，不能简单压制运动而导致画面静止或模糊。

各项 Loss 权重必须结合实际数值尺度和梯度贡献进行校准。

Wan VAE 参数冻结不等于使用 `torch.no_grad()` 执行重建分支。必须保证 Codec 能收到像素域梯度。

### Stage 4：视频重建模块优化

作为单独的可选分支，参考 GLVC Training Strategy：

- 冻结已训练的 Latent Codec。
- 比较原生 Wan VAE Decoder 与轻量重建适配模块。
- 必要时研究对 Wan VAE Decoder 的局部微调。
- 分开报告 Codec 固定、重建模块改进带来的收益。

本阶段不能覆盖或替换原始冻结 VAE 的实验基线。

暂不直接加入完整 GNVC-VD DiT refinement，因为它可能显著增加解码端成本，并混淆 Latent Codec 本身的压缩收益。

## 9. 数据集与训练协议

### 9.1 数据集

第一阶段使用已有 D42 训练数据，便于与 E2.2 直接比较。

历史 18 条开发视频仅用于：

- 模型选择。
- 超参数调整。
- 消融实验。
- 历史结果复现。

新增独立 Held-out Test Set：

- 建议至少 32 条独立视频。
- 包含未见过的 prompt 和 seed。
- 覆盖低运动、高运动、纹理丰富、遮挡和场景变化等情况。
- 与训练集、开发集不得存在相同视频或高度重复片段。

最终模型及评价协议固定之后才使用独立测试集。

D42 的目的主要是机制验证。如果训练集和开发集之间的差距较大，则逐步扩大训练数据量，例如 128、256、512 条视频，并报告数据规模带来的收益。

固定 prompt、seed、生成参数、Wan 模型版本及 latent 预处理协议。

不得把原始视频帧数与 Wan VAE 压缩后的 latent 时间切片数量混为一谈。

### 9.2 时间长度

对原始 5 个 latent 切片完成训练与机制验证后，增加更长序列测试。

建议测试：

`T = 5, 9, 17`

如果数据无法支持上述长度，按照真实 Wan latent 序列长度调整。

重点分析：

- Memory 是否能够稳定累积历史。
- 长序列中是否产生质量漂移。
- 时间长度增大后压缩收益是否提高。
- Memory 空间开销是否随序列长度增长。

### 9.3 可复现性

记录：

- Python、PyTorch、CUDA 版本。
- GPU 型号和显存。
- Git commit。
- 训练 seed。
- Batch size、gradient accumulation。
- 实际训练样本及切片数量。
- Optimizer、LR schedule。
- 所有 lambda 和 Loss 权重。
- 训练时间、GPU-hours。
- 模型 checkpoint。

最终候选模型建议至少使用三个训练 seed 验证稳定性。

## 10. 统一评价指标与对照基线

### 10.1 压缩指标

- Total Bytes。
- Main Bytes。
- Hyper Bytes。
- Metadata Bytes。
- Bits per latent element。
- Pixel bpp。
- Bitrate kbps。

所有实际码率必须包含完整解码所需的码流信息。

如果模型权重作为预共享模型不计入每视频码率，单独报告模型大小以及共享模型假设。

### 10.2 重建质量

- Latent MSE。
- PSNR-Y。
- PSNR-RGB。
- SSIM。
- LPIPS。
- DISTS。
- 时间一致性误差。
- 长视频质量漂移。

其中 PSNR、SSIM 越高越好；LPIPS、DISTS 越低越好。

同时使用原始 Wan VAE 解码结果作为无额外 latent 压缩的参考视频。

### 10.3 对照基线

- 原始 Uniform Quantization。
- I3。
- TP2。
- E2.2 G0/G1/G2。
- E2.3 各阶段模型。
- H.264 medium。
- 可选 H.265、DCVC-RT。

H.264 应从相同的原始 Wan VAE 重建视频出发，使用一致的分辨率、帧率、色彩空间和评价方法。

重新生成足够宽的多 QP 曲线，避免因为质量区间无重叠而无法比较。

对于端到端延时：

H.264 路径必须包含源端完整 VAE 解码和 H.264 编码。

Latent Codec 路径必须包含所有 latent 编码、闭环重建、Memory 更新及真实熵编码。

另外独立报告接收端解码和 VAE 重建延时。

如果能够获得 GLVC 官方可运行模型，则额外进行同数据集对照。否则明确标记为机制对齐，不声称复现了论文的绝对性能。

### 10.4 RD 评价

所有最终候选至少生成 4–6 个有效 RD 点。

报告：

- PSNR–Bitrate 曲线。
- LPIPS–Bitrate 曲线。
- DISTS–Bitrate 曲线。
- 等质量真实字节节省比例。
- 等码率质量提升。
- BD-rate，仅在有效 RD 重叠和点数充分时计算。
- 逐视频配对结果、均值、中位数及 Bootstrap 95% CI。
- 同质量比较的有效覆盖率。

不能对无重叠区间外推，不能只报告具有正收益的视频。

## 11. E2.3g：体系结构 Profiling

在确定算法性能有效后，对最优模型进行详细的 GPU Profiling。

分别统计：

| 模块 | 需要记录 |
|---|---|
| Intra-Inter Switch | 延时、输入输出大小 |
| Encoder DC Blocks | FLOPs、延时、kernel 数量 |
| Decoder DC Blocks | FLOPs、延时、kernel 数量 |
| Memory Adaptor | 状态大小、读写量、延时 |
| Temporal Context | concat、卷积、访存 |
| Hyper Encoder/Decoder | 延时、辅助状态大小 |
| Spatial Prior | 分组次数、串行依赖 |
| Entropy Model | CDF 生成延时 |
| Entropy Coding | CPU/GPU 时间、同步与数据传输 |
| Wan VAE Decoder | 接收端延时 |

重点记录：

- Tensor shape、dtype。
- Memory state 大小。
- 单切片状态读写字节数。
- DRAM/HBM 实测吞吐量。
- Cache 命中率（若硬件计数器支持）。
- GPU kernel launch 次数。
- CPU/GPU synchronization。
- 算术强度。
- 峰值显存。
- Intra/Inter 单切片耗时。
- 完整视频编码和解码时间。

通过 CUDA Events、PyTorch Profiler、Nsight Systems/Compute 等可用工具测量。

不得把理论 tensor 大小直接当作实测 HBM 流量。

额外分析以下体系结构优化机会，但本轮不强制实现硬件：

- Memory On-chip Residency。
- Context 与 Memory Adaptor 的算子融合。
- Concat 消除或虚拟拼接。
- Depthwise Conv 与 Pointwise Conv 融合。
- 低精度 Memory 存储。
- 概率模型及熵编码流水线。
- Wan VAE 时间缓存与 Latent Codec Memory 的共性。

输出统一的 operator breakdown 和 memory traffic breakdown。

## 12. 实验验收门禁

以下数值为本项目建议工程门槛，并非论文官方指标。

### Gate 1：编解码正确性

- 所有测试码流能够独立进程解码。
- Main/Hyper 整数量化符号完全一致。
- 编码端和解码端使用的 CDF index、概率表一致。
- 浮点重建误差满足预先确定的数值容差。
- 多切片状态没有不可接受的累积漂移。
- 实际文件大小与码流组成统计一致。

### Gate 2：基础 Codec

- 获得至少四个有效 RD 点。
- 基础 Codec 相对原始 I3 不发生明显率失真退化。
- 目标为达到或超过 I3。

### Gate 3：纯时序收益

比较具有相同结构容量和训练协议的 No-context 与 Temporal-context 模型：

- 同质量比较覆盖率至少 80%。
- 建议目标：真实总字节平均减少至少 5%。
- 报告 95% CI，判断收益是否稳定。
- 进一步挑战 10%–20% 等质量省码率。

如果未达到目标，应保留负结果并诊断原因。

### Gate 4：Recurrent Memory

相对于仅使用上一重建切片：

- 具有可重复的 RD 收益，或者在长序列上获得可验证的时间一致性收益。
- 不出现明显长期漂移。
- 状态开销和运行延时可被量化。

### Gate 5：完整 Codec

最终模型在独立测试集上与 I3、H.264 进行公平 RD 比较。

分别得出：

- 是否超过 I3。
- 是否存在纯时序省码率。
- 是否改善感知质量。
- 是否接近或超过 H.264。
- 是否缩短完整文生视频输出流水线。
- 是否存在值得进一步进行体系结构加速的瓶颈。

不得保证所有指标必须超过论文。未达到目标时，应报告证据和失败原因。

## 13. 实验执行顺序

按照以下依赖关系执行：

```text
文献及历史代码核对
    |
    v
E2.3a 基础 Codec 诊断
    |
    v
E2.3b 统一 Intra/Inter 结构
    |
    v
E2.3c Recurrent Memory
    |
    v
E2.3d 条件变换与时序概率建模
    |
    v
E2.3e Hybrid Entropy Model
    |
    v
E2.3f 分阶段与 VAE-aware 训练
    |
    v
E2.3g 独立测试与体系结构 Profiling
```

固定符号概率建模实验允许提前执行，用于快速判断历史信息是否具有熵编码价值。

每阶段先 smoke test，再短训练，再对有效候选扩展训练预算。

如果阶段门禁失败，先定位并修复问题。不得通过跳过失败配置、修改评价口径或仅汇报成功视频来制造正收益。

## 14. 实验文件组织

在现有 Experiment 2 下新增独立目录，建议：

```text
experiment_2/
  e2_3_glvc_alignment/
    README.md
    EXPERIMENT_PLAN.md
    paper_alignment.md
    configs/
    models/
    scripts/
    tests/
    logs/
    checkpoints/
    artifacts/
    metrics/
    profiling/
    figures/
    reports/
    ACTION_LOG.md
    DECISIONS.md
    FAILURE_LOG.md
    completed_report.md
    REPORT_zh.md
```

优先复用现有公共模块，不重复实现已经验证正确的熵编码器、数据读取器和评价脚本。

不得覆盖 E2.2 的历史权重、结果和码流。

## 15. 实验记录与最终交付

每次实验记录：

- 执行了什么命令。
- 新增或修改了哪些文件。
- 为什么进行修改。
- 使用的模型结构。
- 输入输出 tensor shape。
- 训练配置及 checkpoint。
- 正常结果、负结果及异常情况。
- 训练和测试耗时。
- 是否通过当前 Gate。
- 尚未解决的问题。

最终输出中文报告 `REPORT_zh.md`。

至少包含以下图表：

1. I3/G1/G2/E2.3 完整 RD 曲线。
2. 不同量化训练策略对比。
3. Lambda 与真实码流大小关系。
4. Intra/Inter 共享机制消融。
5. Recurrent Memory 消融。
6. 逐时间切片码流大小。
7. Main/Hyper/Metadata 堆叠图。
8. 固定符号时序概率建模实验。
9. 不同训练阶段的质量变化。
10. PSNR、LPIPS、DISTS 与 H.264 对比。
11. 逐视频 RD 收益分布。
12. 长序列误差传播。
13. Encoder/Decoder operator breakdown。
14. Memory traffic breakdown。
15. 完整文生视频流水线延时对比。

所有图表保存 PNG、SVG 及对应原始 CSV/JSON。

最终报告开头必须明确回答：

- 当前模型是否真正实现了 GLVC 的核心机制？
- 是否超过了原始 I3？
- Recurrent Memory 能否实际减少码率？
- 纯时序上下文为压缩带来了多少收益？
- 和 H.264 在相同质量下相比有多少优势或劣势？
- 编码端是否真正省掉完整 Wan VAE Decoder？
- 当前最大的性能瓶颈是什么？
- 下一阶段最值得研究的体系结构加速方向是什么？

请实际执行上述实验，而不是只输出计划。保存完整执行日志，不伪造实验数据。若遇到数据、显存、训练时间或论文实现缺失等限制，明确说明，并完成当前资源允许的有效实验。