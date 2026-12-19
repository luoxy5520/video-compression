# E2.3 Resume：继续完成 GLVC-aligned Latent Video Codec

## 1. 任务说明

继续执行此前 E2.3 实验，不要重新开始整个实验，不要仅输出新的实验计划。

远端工作目录：

`/home/luoxiangyu/video-compression-e2/experiment_2/e2_3_glvc_alignment/`

上一次远端流水线已经返回 `complete_current_scope`，但由于 SSH 连接中断，本地报告仍然是中间快照。

当前已经完成：

- A0–A6 量化和结构控制。
- I3 七个 2k lambda 点。
- G1 五个 2k lambda 点。
- G1 学习率对照。
- 四个 I3 权重迁移对照。
- I3/G1 各 10k 中期训练。
- 共25个正式配置、66,000个优化步骤。
- 100步 smoke test。
- 4×18 固定符号概率建模对照。

已确认的重要结果：

固定相同整数符号时，上一切片概率参考相对于无历史模型，平均真实总字节减少23.327%，95%视频级 bootstrap CI 为17.243%–29.601%，覆盖18/18条历史开发视频。

递归 EMA 没有优于上一切片参考，但尚未执行 GLVC 的可学习神经 Recurrent Memory。

本次任务是恢复实验状态，并完成尚未执行的 E2.3b–E2.3g。

## 2. Phase 0：恢复服务器与最终实验状态

首先尝试重新连接113Server。

连接成功后，读取：

- `metrics/finish_pipeline.json`
- `metrics/gates.json`
- `REPORT_zh.md`
- `completed_report.md`（若存在）
- 最新 RD 汇总。
- 10k 训练结果。
- 梯度诊断结果。
- 整数量化符号与 CDF 审计结果。
- ACTION_LOG、DECISIONS、FAILURE_LOG。

执行增量同步：

```sh
rsync -az --exclude artifacts --exclude checkpoints \
  113Server:/home/luoxiangyu/video-compression-e2/experiment_2/e2_3_glvc_alignment/ \
  video-compression-e2/experiment_2/e2_3_glvc_alignment/
```

检查远端文件时间、Git commit、checkpoint 完整性和实验配置对应关系。

不要重复执行已经完成且有效的25个正式配置。

不要根据本地中间快照推断最终10k实验结果。

如果 SSH 仍无法连接，记录实际错误，仅执行不依赖远端状态的代码和文献检查，不要伪造训练结果或无限重试。

## 3. Phase 1：依据最终结果决定基础 Codec

完整分析 E2.3a 的最终结果，明确：

1. I3 与 G1 的10k训练是否收敛。
2. G1 相对于 I3 的退化是否已经解决。
3. Noise、STE、Noise→STE 哪一种量化训练策略更有效。
4. 不同 lambda 是否产生有效 RD 区间。
5. I3 权重迁移是否改善 G1。
6. Hyperprior 额外开销是否得到控制。
7. 估计码率和真实码率是否一致。
8. Main/Hyper Symbols 和 CDF 是否精确一致。

依据实测结果选择后续基础模型：

- 如果 G1 已接近或超过 I3，则使用最佳 G1 checkpoint。
- 如果 G1 仍显著弱于 I3，则优先基于 I3 实现时序概率模型，并保留 G1 作为结构诊断分支。
- 如果10k训练仍明显未收敛，则仅对有潜力的配置继续训练至20k或50k。
- 不要求重新训练所有 lambda 配置。

生成 `resume_baseline_selection.md`，记录模型选择依据及所有未通过门禁。

## 4. Phase 2：优先实现可学习的 Temporal Entropy Prior

目前固定符号实验已经证明上一片参考具有真实省码率潜力。

首先将其转化为一个正式可训练、闭环可解码的熵概率模型，而不是直接增加复杂 Recurrent Memory。

实验配置：

| 配置 | 模型 |
|---|---|
| R0 | 最优基础 Codec，原始概率模型 |
| R1 | 基础 Codec + 无历史神经概率模型 |
| R2 | 基础 Codec + 上一切片概率参考，复现已验证机制 |
| R3 | 基础 Codec + 可学习上一切片 Temporal Prior |
| R4 | R3 + Hyperprior 联合概率估计 |
| R5 | R3 + 减少 Hyperprior 容量 |

其中 R1 与 R3 尽可能保持相同网络容量，以隔离纯时序信息收益。

严格核查已有23.327%收益的实现：

- 使用的历史符号究竟是什么。
- 概率分布如何生成。
- 是否使用了当前真实符号进行拟合。
- 是否存在未来信息泄漏。
- 所有额外概率参数是否需要传输。
- Hyperprior 输入一致性修复是否已经生效。
- 编解码双方是否能够独立复现概率表。

不能将存在额外信息泄漏或未计入传输成本的结果当作正式 Codec 收益。

### 训练阶段

阶段A：冻结基础编码变换与解码变换，仅训练概率模型，保持量化符号一致。

阶段B：允许熵概率模型与 Codec 联合微调。

分别报告阶段A与阶段B结果，区分纯概率收益和联合率失真收益。

### 评价

使用18条历史开发视频：

- Actual main bytes。
- Actual hyper bytes。
- Metadata bytes。
- Total bytes。
- Estimated bits。
- Latent MSE。
- PSNR-Y。
- PSNR-RGB。
- SSIM。
- 每切片码量。
- 独立解码正确性。

阶段A必须验证重建结果不变。

本阶段核心目标是判断已有23.327%的固定符号收益，在正式神经概率模型中能够保留多少。

## 5. Phase 3：完成 GLVC Unified Intra/Inter 结构

阅读 GLVC 原文 `2510.09987_fulltext.txt`，核对 Shared DC Blocks、Intra-Inter Switch、Memory Adaptor 的具体结构。

完成 GLVC 机制对齐的统一 Codec：

- 第一切片使用 Intra Switch。
- 后续切片使用 Inter Switch。
- 共享主要 Encoder DC Blocks。
- 共享主要 Decoder DC Blocks。
- 统一编码潜空间。
- 使用 Phase 2 中通过验证的概率模型。

执行以下对照：

| 配置 | 结构 |
|---|---|
| U0 | 最优独立切片基础 Codec |
| U1 | 共享 DC Blocks，不使用 Switch |
| U2 | 共享 DC Blocks + Intra-Inter Switch |
| U3 | U2 + 上一切片 Temporal Prior |
| U4 | U3 + 条件编码与条件解码 |

分别验证：

- 共享权重是否影响首片质量。
- Intra-Inter Switch 是否有效。
- 时序信息作用于概率模型和条件变换的收益差别。
- 新结构是否相对于基础 Codec 产生明显退化。

优先采用有效 checkpoint 迁移和分阶段训练，避免重复进行大规模随机初始化搜索。

## 6. Phase 4：实现真正的 GLVC Recurrent Memory

本阶段是核心论文机制对齐实验。

必须区别于已经执行过的递归 EMA 诊断。

参考 GLVC 的实际 Memory Adaptor 与状态更新结构，实现可学习的神经时序状态。

实验配置：

| 配置 | 历史状态 |
|---|---|
| M0 | 无历史状态 |
| M1 | 上一切片重建 latent 或已解码特征 |
| M2 | 最近两个切片的重建信息 |
| M3 | 已完成的递归 EMA 诊断 |
| M4 | GLVC-style 可学习 Recurrent Memory |
| M5 | M4 + 条件变换及 Temporal Entropy Prior |

M3 如果已有有效结果则直接复用，不重复执行。

M4 与 M1 是最重要的对照。

具体状态更新公式必须依据 GLVC 原文；如果需要适配 Wan latent，记录适配后的公式、维度以及与原文的差异。

保证：

- 编码端和解码端从相同的已解码信息更新 Memory。
- 不使用未传输的原始 latent 构造解码端状态。
- 不使用未来时间切片。
- 每个独立视频开始时重置状态。
- Memory 不需要逐切片额外传输；若需要则计入码率。
- 状态、CDF 和整数符号满足独立解码一致性。

### 训练方式

首先加载最优上一切片 Temporal Prior checkpoint。

比较：

1. Memory 更新后 detach。
2. Truncated BPTT，窗口2或3。
3. 完整5切片 BPTT。

对有效候选进行更长训练。

禁止仅因为短训练未超过简单上一片参考，就认定神经 Memory 无效。

### 核心问题

神经 Recurrent Memory 是否比单切片参考提供了更多有效历史信息？

如果没有，分析：

- 5切片视频是否太短。
- Memory 容量是否不足。
- 训练梯度是否被截断。
- 历史信息是否已经包含在上一切片的特征中。
- Memory 是否学习了无效的历史平均。
- 时序相关性是否随时间间隔快速衰减。

增加 T=9、17 或实际数据支持的更长 latent 序列进行验证。

## 7. Phase 5：DCVC-HEM 时空混合概率模型

在上一片 Temporal Prior 和神经 Memory 实验基础上，继续引入 Spatial Prior。

优先比较：

| 配置 | 概率来源 |
|---|---|
| H0 | Hyperprior |
| H1 | Temporal Prior |
| H2 | Hyperprior + Temporal Prior |
| H3 | Hyperprior + Spatial Prior |
| H4 | Hyperprior + Temporal + Spatial Prior |
| H5 | Recurrent Memory + Temporal/Spatial Prior + 精简 Hyperprior |

复用已有等价配置，不重复训练。

参考 DCVC-HEM 的可并行分组熵解码方式。

同时报告：

- 真实总码流收益。
- Hyperprior 成本。
- 概率模型计算成本。
- 串行解码依赖。
- GPU kernel 数量。
- 实际编解码延时。

如果 HEM 的额外计算开销超过其压缩价值，保留简单 Temporal Prior 作为低复杂度模型。

不能默认最复杂的模型一定是最终最优模型。

## 8. Phase 6：GLVC/GNVC-VD 分阶段训练

在选定有效的 Latent Codec 之后，继续完成此前未执行的 VAE-aware 训练。

保持原始 Wan DiT 和 Wan VAE 参数冻结。

对照：

- F0：Latent RD Loss。
- F1：Latent RD + Pixel MSE。
- F2：Latent RD + Pixel MSE + LPIPS。
- F3：F2 + Temporal Consistency Loss。

训练参考图像来自原始未压缩 latent 经过同一 Wan VAE Decoder 的输出。

编码端实际推理不允许执行完整 Wan VAE Decoder。

训练过程中允许梯度经过冻结的 VAE Decoder 返回 Codec。

先用短训练验证 Loss 与梯度，再进行有效候选的长训练。

如果显存不足，采用 gradient checkpointing、gradient accumulation 或可验证的局部训练方法，并记录实际影响。

同时参考 GLVC Training Strategy 和 GNVC-VD Section 3.4、4.1，补全文献机制对齐报告。

暂不默认引入完整扩散重建网络，避免混淆 Codec 自身收益与生成式细节恢复收益。

## 9. Phase 7：独立测试与体系结构 Profiling

在历史开发集完成模型选择后，冻结最终模型和评价协议。

建立独立测试集，建议至少32条未见过的 prompt/seed 视频。

最终比较：

- Uniform。
- I3。
- TP2。
- E2.2 G2。
- 最优上一切片 Temporal Prior。
- GLVC-style Recurrent Memory Codec。
- Hybrid Entropy Model。
- VAE-aware 最终 Codec。
- H.264 medium 多QP基线。

至少获得4–6个有效 RD 点。

报告等质量码流节省、等码率质量提升、有效区间内 BD-rate、LPIPS、DISTS、PSNR、SSIM 和时间一致性。

所有结果必须基于真实码流。

体系结构 Profiling 重点统计：

- Shared DC Blocks。
- Intra-Inter Switch。
- Recurrent Memory。
- Memory Adaptor。
- Temporal Context。
- Hyperprior。
- Spatial Prior。
- CDF 生成。
- 真实熵编码。
- CPU/GPU 同步。
- Memory 状态大小。
- 实测 HBM/DRAM 流量。
- 算子延时、FLOPs、kernel launch。
- 端到端文生视频输出延时。

对比完整路径：

传统路径：

`DiT Final Latent → Wan VAE Decoder → RGB/YUV → H.264 Encoder → Bitstream`

自定义路径：

`DiT Final Latent → GLVC-aligned Latent Codec → Bitstream`

接收端解码和视频重建延时单独报告。

## 10. 实验门禁

Gate 0：恢复远端最终报告并确认基础实验状态。

Gate 1：完成正式概率模型，固定符号下保留可验证的真实总字节收益。

Gate 2：统一 Codec 相对于 I3 不产生不可接受的 RD 退化。

Gate 3：闭环 Temporal Prior 在同质量比较中具有稳定真实省码率。

Gate 4：神经 Recurrent Memory 相对于上一切片参考具有额外 RD 收益、时间一致性收益或长序列优势。

Gate 5：完整 Codec 在独立测试集获得有效 RD 曲线和可重复结果。

Gate 6：建立完整算子和访存 Profiling。

历史23.327%收益不是最终模型的验收结果，也不强制最终模型必须达到完全相同的比例。

如果某阶段未获得正收益，保留负结果；在完成合理诊断后，可以继续执行不依赖该阶段成功的其他实验，不要无限停留在基础门禁。

## 11. 实验记录与最终交付

继续使用原有 E2.3 目录，不覆盖已经完成的结果。

新增：

- `RESUME_REPORT.md`
- `resume_baseline_selection.md`
- `paper_alignment_updated.md`
- `metrics/resume_progress.json`
- 各阶段配置、训练日志、真实码流、模型权重。
- 更新后的 `metrics/gates.json`
- 更新后的 `REPORT_zh.md`
- 更新后的 `completed_report.md`

每个实验结束后及时保存 checkpoint、指标和执行命令。

所有长训练必须支持断点恢复。

各阶段结束后进行增量同步，避免再次出现远端完成但本地仅有旧快照的问题。

严格区分：

- 已完成且已验证。
- 已完成但未同步。
- 正在执行。
- 尚未执行。
- 实验失败。
- 未通过验收门禁。

最终报告必须明确说明：

1. 原有 G1 退化的具体原因是什么？
2. 固定符号23.327%的收益在正式 Codec 中保留了多少？
3. 上一切片 Temporal Prior 是否已经有效？
4. 真正的 GLVC Recurrent Memory 是否超过上一片参考？
5. GLVC 的共享结构是否有效？
6. HEM 是否进一步减少真实总码流？
7. VAE-aware 训练是否提高了实际视频质量？
8. 与 I3、H.264 相比的最终收益是什么？
9. 编码端节省了多少时间？
10. 哪些模块最值得进行体系结构加速？

请从恢复113Server连接和读取最终10k报告开始，实际继续执行实验，不要只生成计划。