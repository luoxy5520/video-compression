# 实验 2：直接压缩 DiT latent，取得了哪些进展？ {#experiment-two}

在 18 条历史开发视频上，低码率模型相对 Uniform 等质量平均省 **21.20%**，中码率 2000 步模型省 **17.35%**。这些结果尚不能证明独立泛化。[](source:report)

- 57 个配置各评价 18 条视频，共 1026 组真实码流结果。[](source:review)
- 中码率从 2000 续训到 3000 步，仅增加 0.0146 dB。[](source:table)
- 时间先验在固定符号下省码，像素微调通常改善画质。[](source:report)
- 部分视频上 H.264 更省码；当前 codec 两端总耗时仍更长。[](source:report)

@answer scope="历史开发集 n=18；最多42条训练视频；封存测试未打开；未验证独立泛化"
@meta locale=zh-CN style=editorial quality_profile=showcase
@source report title="中文最终实验报告" url=https://github.com/luoxy5520/video-compression/blob/a8f65d5/experiment_2/training_diagnosis/scientific_summary/REPORT_zh.md
@source table title="八个主要工作点的精确数据" url=https://github.com/luoxy5520/video-compression/blob/a8f65d5/experiment_2/training_diagnosis/scientific_summary/selected_results.csv
@source raw title="1026组逐视频原始评价" url=https://github.com/luoxy5520/video-compression/blob/a8f65d5/experiment_2/training_diagnosis/results/precision_comparison/rows.json
@source review title="结果唯一性、解码与完整性核查" url=https://github.com/luoxy5520/video-compression/blob/a8f65d5/experiment_2/training_diagnosis/results/completed_review.json
@source plots title="原始科研图表与矢量导出" url=https://github.com/luoxy5520/video-compression/tree/a8f65d5/experiment_2/training_diagnosis/scientific_summary/figures
@source timings title="P3中码率1000步的实际部署计时" url=https://github.com/luoxy5520/video-compression/blob/a8f65d5/experiment_2/training_diagnosis/results/performance/P3_D42_1000/deployment_benchmark.json

## 压缩发生在哪里？ {#mechanism span=12}

@architecture id=latent-codec-path title="从 final latent 到重建视频"
| latent | 最终 latent | backend | source:report |
| encoder | 自定义编码器 | backend | source:report |
| stream | 真实码流 | messagebus | source:report |
| decoder | 自定义解码器 | backend | source:report |
| vae | 冻结 VAE | backend | source:report |
| video | 重建视频 | external | source:report |
| latent > encoder | |
| encoder > stream | rANS |
| stream > decoder | |
| decoder > vae | 重建 latent |
| vae > video | |

原 DiT 与 VAE 权重始终冻结。发送端编码器直接接收最终 latent，不调用 VAE。像素微调时，梯度穿过冻结 VAE，只更新自定义 codec。[](source:report)

@facts
| 数据预算 | 最多42条训练视频；18条历史开发视频 |
| 输出规格 | 每条17帧，832×480，16 fps |
| 质量口径 | 先算每条视频 PSNR-Y，再对18条取 dB 均值 |
| 码率口径 | 完整码流含 main、hyper、元数据；模型按预共享处理 |

平均码率换算：`kb/s = 完整 Bytes × 8 × 16 ÷ 17 ÷ 1000`。模型分发成本未逐视频计入。[](source:report)

## PSNR 与实际码率：哪些工作点值得保留？ {#rate-distortion span=12}

@image path=assets/01_rate_distortion.png alt="PSNR-Y与完整码流实际码率；左图为对数码率全范围，右图放大低中码率区间。" caption="图1｜18条历史开发视频的描述性均值。实线连接实测点；紫色虚线单列冻结精度探针。"

| 工作点 | 平均码率 kb/s | PSNR-Y dB | 相对 Uniform 等质量省码 |
| --- | --- | --- | --- |
| 低码率，1000步 | 1852.52 | 38.380 | 21.20% {good:低码率候选} |
| 中码率，2000步 | 2046.27 | 39.229 | 17.35% {good:折衷候选} |
| 中码率，3000步 | 2050.73 | 39.244 | 17.23% |
| 高码率，1000步 | 2188.10 | 39.176 | 11.32% |
| 冻结探针，step=.025 | 3816.34 | 46.406 | −17.35% {bad:反而更大} |

表中等质量比较均支持 18 条视频。先在每条视频实测范围内对 `log(Bytes)` 插值，再平均节省比例。不能从均值曲线直接推算省码率。[](source:table)

@callout level=warning title="高 PSNR 不等于压缩效率更好"
| step=.025 比 Uniform 等质量平均多用17.35%字节。它的同码率比较支持数为0，不能外推。 |
| step=.050 的同码率比较只支持17条视频，等质量比较支持18条。 |

## 继续训练到 3000 步，还值得吗？ {#training span=12}

@image path=assets/02_training.png alt="中码率0、1000、2000、3000步检查点的PSNR及码率；右图显示低中高工作点的逐视频配对质量变化。" caption="图2｜左、中面板是保存检查点上的开发集评价，不是训练loss。右侧空心点保留每条视频，黑菱形为均值。"

中码率从 2000 续训到 3000 步，平均只增加 **0.0146 dB**，码流多 **592.2 Bytes**。等质量节省从 17.35% 降至 17.23%。[](source:report)

| 1000步像素微调 | 平均 PSNR-Y 增量 | 画质改善视频 |
| --- | --- | --- |
| 低码率 | +0.330 dB | 18/18 |
| 中码率 | +0.192 dB | 17/18 |
| 高码率 | +0.209 dB | 17/18 |

这些增量各自与对应 P2 来源比较。中码率 2000 步可保留为当前候选，尚不能称为独立验证的最优模型。[](source:report)

## 与 H.264 比较，均值掩盖了什么？ {#baselines span=12}

@image path=assets/03_paired_comparison.png alt="逐视频相对Uniform等质量节省，以及codec除以H.264的码流大小比。保留全部支持案例和不利点。" caption="图3｜右图比值小于1才表示codec更小。黑菱形为均值，紫色竖线为中位数；各行支持数已注明。"

| 配置 | 等质量 Bytes 比值中位数 | 平均比值 | Codec更小 / 支持数 |
| --- | --- | --- | --- |
| 低码率1000步 | 1.089 | 2.428 | 6/18 |
| 中码率2000步 | 0.986 | 2.243 | 9/18 |
| 冻结step=.075 | 0.929 | 1.949 | 10/18 |
| 冻结step=.050 | 0.667 | 1.407 | 10/15 |
| 冻结step=.025 | 0.466 | 0.489 | 7/7 |

中码率2000步的中位数略低于1，但平均比值为2.243。少数视频仍消耗很多字节，不能声称全面超过 H.264。[](source:report)

@callout level=warning title="支持集合不同，不能直接排名"
| step=.025 的H.264比较只覆盖7条视频。其优势不能推及全部18条。所有插值仅限实测支持范围。 |

## 改进来自历史条件，还是量化变化？ {#controls span=12}

@image path=assets/04_entropy_precision.png alt="固定符号TP2相对TP0及零历史TP2Z的省码比例；三个量化步长下plain和norm先验的码流大小。" caption="图4｜左图重建相同，检验时间先验；右图每对柱质量相同，检验概率单位。细量化探针没有新增训练。"

| 对照 | 结果 | 能支持的解释 |
| --- | --- | --- |
| D42 TP2 对 TP0 | 平均省4.27% | 固定符号下，历史条件有助于概率建模 |
| D42 TP2 对同容量 TP2Z | 平均省4.56% | 收益不只来自增加预测头容量 |
| step=.025：plain 对 norm | 1159023 → 506858 Bytes | 修正先验单位，减少概率失配 |

同一步长的 plain/norm 在18条视频上重建完全相同。该对照没有与专门重新训练的细步长先验比较。[](source:report)

@callout level=note title="解码器兼容性"
| Norm配置需要支持reference_step的更新解码器。不能把它描述成旧解码器直接兼容。 |

## 部署边界与下一步验证 {#deployment span=12}

| P3中码率1000步 | Codec发送端 s | H.264发送端 s | Codec两端 s | H.264两端 s |
| --- | --- | --- | --- | --- |
| sample_0000 | 0.337 | 1.623 | 1.912 | 1.727 |
| sample_0020 | 0.331 | 1.649 | 1.898 | 1.783 |

每个视频预热1次，正式重复5次。H.264发送端包含VAE，自定义编码器不调用VAE。两条接收路径均结束于raw YUV420。[](source:timings)

发送端约快4.82和4.98倍，但两端总耗时更长。这里未计入Prompt、DiT生成和网络传输，也不能转用到其他检查点。[](source:timings)

@callout level=warning title="证据边界"
| 1026是57配置与18视频的组合数，不是1026个独立样本。开发集已反复用于模型比较。 |
| 独立验证、长视频验证、LPIPS/DISTS、核实的BD-rate、Prompt到码流计时均未完成。 |

- [ ] 冻结候选检查点与协议，再用事先隔离的新视频验证。
- [ ] 分析H.264比值明显不利的案例及码流组成。
- [ ] 在一致量化单位下训练细步长先验，并匹配训练预算。

[阅读完整中文报告](source:report) · [核查逐视频原始数据](source:raw) · [下载原始图表及六页PDF附录](source:plots)
